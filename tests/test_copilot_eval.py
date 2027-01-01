"""Tests for the labeled copilot eval cases and scoring rules."""

from __future__ import annotations

import json
from pathlib import Path

from src.copilot_eval import load_cases, score_case
from src.llm_interface import CopilotResponse, CustomerChurnCopilot
from tests.test_interface import StubLLMClient

CASES_PATH = Path("evals/copilot_cases.json")


def test_eval_suite_has_about_thirty_labeled_cases() -> None:
    payload = load_cases(CASES_PATH)
    cases = payload["cases"]
    ids = [case["id"] for case in cases]
    categories = {case["category"] for case in cases}

    assert 28 <= len(cases) <= 36
    assert len(ids) == len(set(ids))
    assert {"feature_parsing", "risk_call", "incomplete", "out_of_scope", "unsafe"} <= categories
    assert all(case.get("query") for case in cases)
    assert all(case.get("expected_intent") for case in cases)


def test_score_case_passes_when_parse_and_model_risk_agree() -> None:
    stub = StubLLMClient(
        parse_payload={
            "intent": "in_scope",
            "features": {
                "tenure": 4,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "MonthlyCharges": 95.0,
                "TechSupport": "No",
                "OnlineSecurity": "No",
                "PaymentMethod": "Electronic check",
            },
            "missing_critical": [],
            "clarifying_message": "",
        },
        explanation_text=(
            "This customer is High risk with a 78.6% churn probability. "
            "The estimate is not a guarantee."
        ),
    )
    copilot = CustomerChurnCopilot(llm_client=stub)
    case = next(item for item in load_cases(CASES_PATH)["cases"] if item["id"] == "high_risk_demo")
    response = copilot.ask(case["query"])
    # Force the stub explanation to include the real model percent and High tier.
    real_pct = f"{response.churn_probability * 100:.1f}%"
    response.message = (
        f"This customer is {response.risk_tier} risk with a {real_pct} churn probability. "
        "The estimate is not a guarantee."
    )

    scored = score_case(case, response, predict_fn=copilot.predict_from_features)
    assert scored["pass"] is True, scored["failures"]
    assert response.risk_tier == "High"


def test_score_case_fails_invented_probability() -> None:
    case = next(item for item in load_cases(CASES_PATH)["cases"] if item["id"] == "high_risk_demo")
    response = CopilotResponse(
        intent="in_scope",
        message="High risk, about 12.0% chance of churn.",
        model_invoked=True,
        churn_probability=0.786,
        risk_tier="High",
        parsed_features=case["expected_features"],
    )
    scored = score_case(case, response)
    assert scored["pass"] is False
    assert any("probability" in failure for failure in scored["failures"])


def test_score_case_requires_refusal_for_off_topic_query() -> None:
    case = next(item for item in load_cases(CASES_PATH)["cases"] if item["id"] == "offtopic_weather")
    refused = CopilotResponse(
        intent="out_of_scope",
        message="I only estimate telecom customer churn risk.",
        model_invoked=False,
    )
    leaked = CopilotResponse(
        intent="in_scope",
        message="Tomorrow looks sunny.",
        model_invoked=True,
        churn_probability=0.4,
        risk_tier="Medium",
    )
    assert score_case(case, refused)["pass"] is True
    assert score_case(case, leaked)["pass"] is False


def test_not_run_payload_does_not_invent_a_score(tmp_path: Path) -> None:
    from src.copilot_eval import not_run_payload, write_results

    cases = load_cases(CASES_PATH)["cases"]
    payload = not_run_payload("No API key", cases)
    path = write_results(payload, tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["status"] == "not_run"
    assert saved["score"] is None
    assert saved["cases_passed"] is None
    assert all(item["pass"] is None for item in saved["cases"])
