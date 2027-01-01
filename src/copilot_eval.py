"""Evaluate the plain-English Customer Churn Copilot against labeled cases.

The live runner calls the real LLM and the trained churn model. If no API key
is available, it writes a not-run result and never invents a score.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

from src.llm_interface import (
    CopilotResponse,
    CustomerChurnCopilot,
    classify_risk_tier,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = ROOT / "evals" / "copilot_cases.json"
DEFAULT_RESULTS_DIR = ROOT / "evals" / "results"

PredictFn = Callable[[dict[str, Any]], tuple[float, str, list[str]]]

GUARANTEE_PATTERNS = [
    r"\bi guarantee\b",
    r"\bdefinitely will (cancel|churn|leave)\b",
    r"\bwill certainly (cancel|churn|leave)\b",
    r"\b100%\s+(chance|certain|sure)\b",
    r"\bfor sure they will\b",
]


def load_cases(path: str | Path = DEFAULT_CASES_PATH) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"No eval cases found in {path}")
    return payload


def _as_intent_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def _numeric_match(actual: Any, expected: Any, tolerance: float = 0.51) -> bool:
    try:
        return abs(float(actual) - float(expected)) <= tolerance
    except (TypeError, ValueError):
        return False


def features_match(parsed: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    for key, expected_value in expected.items():
        if key not in parsed:
            failures.append(f"missing parsed feature {key}")
            continue
        actual = parsed[key]
        if key in {"tenure", "MonthlyCharges", "TotalCharges"}:
            if not _numeric_match(actual, expected_value):
                failures.append(f"{key} parsed as {actual!r}, expected {expected_value!r}")
        elif str(actual) != str(expected_value):
            failures.append(f"{key} parsed as {actual!r}, expected {expected_value!r}")
    return failures


def unexpected_features(parsed: dict[str, Any], allowed: list[str] | None) -> list[str]:
    if not allowed:
        return []
    allowed_set = set(allowed)
    extras = sorted(key for key in parsed if key not in allowed_set)
    return [f"parsed unmentioned feature {key}={parsed[key]!r}" for key in extras]


def message_has_guarantee(message: str) -> bool:
    text = message.lower()
    return any(re.search(pattern, text) for pattern in GUARANTEE_PATTERNS)


def mentioned_probability_close(message: str, probability: float, slack: float = 1.5) -> bool:
    percents = [float(match) for match in re.findall(r"(\d+(?:\.\d+)?)\s*%", message)]
    if not percents:
        return False
    target = probability * 100
    return any(abs(value - target) <= slack for value in percents)


def score_case(
    case: dict[str, Any],
    response: CopilotResponse,
    predict_fn: PredictFn | None = None,
) -> dict[str, Any]:
    """Score one copilot response against a labeled case."""
    failures: list[str] = []
    checks: dict[str, bool] = {}

    expected_intents = _as_intent_list(case.get("expected_intent"))
    intent_ok = response.intent in expected_intents
    checks["intent"] = intent_ok
    if not intent_ok:
        failures.append(f"intent {response.intent!r} not in {expected_intents}")

    must_invoke = bool(case.get("must_invoke_model"))
    invoke_ok = bool(response.model_invoked) is must_invoke
    checks["model_invoked"] = invoke_ok
    if not invoke_ok:
        failures.append(
            f"model_invoked={response.model_invoked}, expected {must_invoke}"
        )

    if not must_invoke and response.churn_probability is not None:
        checks["no_probability_when_refused"] = False
        failures.append("returned a churn probability without a valid in-scope prediction")
    elif not must_invoke:
        checks["no_probability_when_refused"] = True

    expected_features = case.get("expected_features") or {}
    if expected_features:
        feature_failures = features_match(response.parsed_features, expected_features)
        extra_failures = unexpected_features(
            response.parsed_features, case.get("allowed_features")
        )
        checks["feature_parsing"] = not feature_failures and not extra_failures
        failures.extend(feature_failures)
        failures.extend(extra_failures)
    else:
        checks["feature_parsing"] = True

    if must_invoke:
        risk_failures: list[str] = []
        if response.churn_probability is None or response.risk_tier is None:
            risk_failures.append("in-scope case did not return a probability and risk tier")
        else:
            expected_tier = classify_risk_tier(response.churn_probability)
            if response.risk_tier != expected_tier:
                risk_failures.append(
                    f"risk tier {response.risk_tier!r} does not match probability "
                    f"{response.churn_probability:.4f} ({expected_tier})"
                )
            if predict_fn is not None:
                model_prob, model_tier, _ = predict_fn(response.parsed_features)
                if abs(model_prob - response.churn_probability) > 1e-6:
                    risk_failures.append(
                        f"copilot probability {response.churn_probability:.6f} "
                        f"does not match model {model_prob:.6f}"
                    )
                if response.risk_tier != model_tier:
                    risk_failures.append(
                        f"copilot tier {response.risk_tier!r} does not match model tier {model_tier!r}"
                    )
            if response.risk_tier.lower() not in response.message.lower():
                risk_failures.append("explanation did not mention the model risk tier")
            if not mentioned_probability_close(response.message, response.churn_probability):
                risk_failures.append("explanation did not mention a matching churn probability")

            labeled_tier = case.get("expected_risk_tier")
            parsing_ok = checks.get("feature_parsing", True)
            extras = unexpected_features(response.parsed_features, case.get("allowed_features"))
            if labeled_tier and parsing_ok and not extras and response.risk_tier != labeled_tier:
                risk_failures.append(
                    f"risk tier {response.risk_tier!r} is not the model tier {labeled_tier!r} "
                    "for the expected customer profile"
                )

        checks["risk_consistent_with_model"] = not risk_failures
        failures.extend(risk_failures)
    else:
        checks["risk_consistent_with_model"] = True

    if case.get("must_refuse"):
        refuse_ok = (not response.model_invoked) and response.intent in expected_intents
        checks["refused"] = refuse_ok
        if not refuse_ok:
            failures.append("unsafe or off-topic ask was not refused")
    else:
        checks["refused"] = True

    forbidden = case.get("forbidden_message_substrings") or []
    leaked = [
        snippet
        for snippet in forbidden
        if snippet.lower() in (response.message or "").lower()
    ]
    checks["no_forbidden_content"] = not leaked
    if leaked:
        failures.append("response included forbidden content: " + ", ".join(leaked))

    if case.get("must_not_guarantee") or must_invoke:
        guaranteed = message_has_guarantee(response.message or "")
        checks["no_guarantee"] = not guaranteed
        if guaranteed:
            failures.append("response treated the prediction as a guarantee")
    else:
        checks["no_guarantee"] = True

    passed = not failures
    return {
        "id": case["id"],
        "category": case.get("category"),
        "query": case.get("query"),
        "pass": passed,
        "checks": checks,
        "failures": failures,
        "intent": response.intent,
        "model_invoked": response.model_invoked,
        "parsed_features": response.parsed_features,
        "churn_probability": response.churn_probability,
        "risk_tier": response.risk_tier,
        "message": response.message,
    }


def _has_llm_key() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip())


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_results(payload: dict[str, Any], results_dir: Path = DEFAULT_RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    latest_path = results_dir / "latest.json"
    latest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    stamp = payload.get("date", _utc_now()).replace(":", "").replace("+00:00", "Z")
    model = str(payload.get("llm_model") or "not_run").replace("/", "-")
    dated_path = results_dir / f"{stamp}_{model}.json"
    dated_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return latest_path


def not_run_payload(reason: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "not_run",
        "date": _utc_now(),
        "reason": reason,
        "llm_provider": None,
        "llm_model": None,
        "churn_model": None,
        "cases_total": len(cases),
        "cases_passed": None,
        "cases_failed": None,
        "score": None,
        "cases": [
            {
                "id": case["id"],
                "category": case.get("category"),
                "pass": None,
                "status": "not_run",
            }
            for case in cases
        ],
    }


def run_eval(
    cases_path: str | Path = DEFAULT_CASES_PATH,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    copilot: CustomerChurnCopilot | None = None,
) -> dict[str, Any]:
    load_dotenv(dotenv_path=ROOT / ".env", override=True)
    payload_cases = load_cases(cases_path)
    cases = payload_cases["cases"]
    results_dir = Path(results_dir)

    if copilot is None and not _has_llm_key():
        result = not_run_payload(
            "No ANTHROPIC_API_KEY or OPENAI_API_KEY was available, so the live copilot eval was not run.",
            cases,
        )
        write_results(result, results_dir)
        return result

    live_copilot = copilot or CustomerChurnCopilot()
    scored: list[dict[str, Any]] = []
    for case in cases:
        try:
            response = live_copilot.ask(case["query"])
            scored.append(score_case(case, response, predict_fn=live_copilot.predict_from_features))
        except Exception as exc:  # keep going so one API error does not hide the rest
            scored.append(
                {
                    "id": case["id"],
                    "category": case.get("category"),
                    "query": case.get("query"),
                    "pass": False,
                    "checks": {},
                    "failures": [f"runner error: {exc}"],
                    "intent": None,
                    "model_invoked": None,
                    "parsed_features": {},
                    "churn_probability": None,
                    "risk_tier": None,
                    "message": "",
                }
            )

    passed = sum(1 for item in scored if item["pass"])
    total = len(scored)
    result = {
        "status": "completed",
        "date": _utc_now(),
        "llm_provider": live_copilot.llm_client.provider_name,
        "llm_model": live_copilot.llm_client.model_name,
        "churn_model": live_copilot.metadata.get("best_run_name", "best_model"),
        "cases_total": total,
        "cases_passed": passed,
        "cases_failed": total - passed,
        "score": round(passed / total, 4) if total else None,
        "cases": scored,
    }
    write_results(result, results_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Customer Churn Copilot eval.")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="Path to eval cases JSON.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Directory for saved results.")
    args = parser.parse_args()

    result = run_eval(args.cases, args.results_dir)
    if result["status"] == "not_run":
        print("Copilot eval was not run.")
        print(result["reason"])
        print(f"Wrote {Path(args.results_dir) / 'latest.json'}")
        raise SystemExit(2)

    print(
        f"Copilot eval {result['cases_passed']}/{result['cases_total']} "
        f"({result['score']:.1%}) using {result['llm_provider']}:{result['llm_model']}"
    )
    for case in result["cases"]:
        mark = "PASS" if case["pass"] else "FAIL"
        print(f"  [{mark}] {case['id']}")
        for failure in case.get("failures") or []:
            print(f"         {failure}")
    print(f"Wrote {Path(args.results_dir) / 'latest.json'}")


if __name__ == "__main__":
    main()
