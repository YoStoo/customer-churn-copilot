"""LLM-powered natural-language interface connected to the trained churn model."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import joblib
from dotenv import load_dotenv

from src.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    VALID_CATEGORICAL_VALUES,
    build_inference_dataframe,
)

load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env", override=True)

CORE_FEATURES = {"tenure", "Contract", "MonthlyCharges", "InternetService"}

PARSE_SYSTEM_PROMPT = f"""You are a structured feature extractor for a telecom Customer Churn Copilot.
Your ONLY job is to classify the user's message and extract telecom customer attributes into valid JSON.

Allowed intents:
- "in_scope": The user is asking about a telecom customer's churn/cancellation risk and provides at least 2 concrete attributes (including at least one of: tenure, Contract, MonthlyCharges, InternetService).
- "incomplete": The user is asking about customer churn, but gave too few concrete details (e.g. "Will Sarah cancel?" or only 1 vague detail) to run a meaningful prediction.
- "ambiguous": The user's message is contradictory or unclear (e.g. "maybe month-to-month or maybe two-year, not sure if they even have internet").
- "out_of_scope": The user is NOT asking about telecom customer churn risk (e.g. weather, coding, finance, recipes, general chat).

Canonical feature schema (ONLY include features explicitly stated or strongly implied by the user; omit unmentioned ones):
Numeric features:
- "tenure": number of months the customer has been with the company (non-negative float/int, e.g. "2 years" -> 24, "4 months" -> 4)
- "MonthlyCharges": monthly bill in USD (positive float, e.g. "$95/mo" -> 95.0)
- "TotalCharges": total amount billed to date in USD (non-negative float)

Categorical features (MUST match one of these exact strings):
{json.dumps(VALID_CATEGORICAL_VALUES, indent=2)}

Return ONLY a single JSON object with keys:
{{
  "intent": "in_scope" | "incomplete" | "ambiguous" | "out_of_scope",
  "features": {{ ... }},
  "missing_critical": ["list of key missing fields if incomplete/ambiguous"],
  "clarifying_message": "Friendly clarifying question (for incomplete/ambiguous) or polite scope notice with an example query (for out_of_scope). Empty string if in_scope."
}}
Do not wrap the JSON in markdown or add extra commentary.
"""

EXPLAIN_SYSTEM_PROMPT = """You are the Customer Churn Copilot, a focused telecom retention assistant.
You are given the REAL output from a trained machine-learning churn model (probability, risk tier, parsed customer features, key drivers, and any optional fields that were defaulted).

Write a clear, concise, conversational response that:
1. States the churn probability (as a percentage) and risk tier (Low / Medium / High) up front.
2. Explains the main reasons behind the prediction using the customer's actual attributes and key drivers.
3. Gives 1-2 practical, specific retention actions appropriate for this customer's risk level.
4. Includes a brief Caveats section noting that this is a probabilistic estimate trained on historical IBM Telco data (not a guarantee), and explicitly mentioning any optional attributes that were filled with dataset defaults.

Never invent a different probability than the model output. Keep it natural, direct, and easy to scan.
"""


class LLMClient(Protocol):
    """Minimal protocol for pluggable LLM providers (Anthropic, OpenAI/Nebius, or test doubles)."""

    provider_name: str
    model_name: str

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        ...


class AnthropicClient:
    """Anthropic Claude API client using ANTHROPIC_API_KEY."""

    def __init__(self, api_key: str, model: str | None = None) -> None:
        from anthropic import Anthropic

        self.provider_name = "anthropic"
        self.model_name = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
        self._client = Anthropic(api_key=api_key)

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        kwargs = {
            "model": self.model_name,
            "max_tokens": 700,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = self._client.messages.create(**kwargs)
        parts = [block.text for block in resp.content if getattr(block, "type", None) == "text"]
        return "\n".join(parts).strip()


class OpenAICompatibleClient:
    """OpenAI or OpenAI-compatible client (works with OpenAI, Nebius AI Studio, Groq, etc.)."""

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        from openai import OpenAI

        self.provider_name = "openai_compatible"
        self.model_name = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resolved_base = base_url or os.getenv("OPENAI_BASE_URL") or None
        self._client = OpenAI(api_key=api_key, base_url=resolved_base)

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=self.model_name,
            temperature=temperature,
            max_tokens=700,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


def create_llm_client_from_env() -> LLMClient:
    """Auto-select an LLM provider from environment variables."""
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if anthropic_key:
        return AnthropicClient(api_key=anthropic_key)

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        return OpenAICompatibleClient(api_key=openai_key)

    raise RuntimeError(
        "No LLM API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY in your .env file "
        "(see .env.example for setup instructions)."
    )


@dataclass
class CopilotResponse:
    """Structured output returned by CustomerChurnCopilot.ask()."""

    intent: str
    message: str
    model_invoked: bool = False
    churn_probability: float | None = None
    risk_tier: str | None = None
    parsed_features: dict[str, Any] = field(default_factory=dict)
    defaulted_fields: list[str] = field(default_factory=list)
    key_drivers: list[str] = field(default_factory=list)
    model_name: str | None = None
    provider: str | None = None


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from LLM parser.")
    return data


def validate_parsed_features(raw_features: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only valid, canonically typed features from LLM parser output."""
    if not isinstance(raw_features, dict):
        return {}

    validated: dict[str, Any] = {}

    for col in NUMERIC_FEATURES:
        if col in raw_features and raw_features[col] is not None:
            try:
                val = float(raw_features[col])
                if val >= 0:
                    validated[col] = int(val) if col == "tenure" and val.is_integer() else round(val, 2)
            except (TypeError, ValueError):
                continue

    for col in CATEGORICAL_FEATURES:
        if col in raw_features and raw_features[col] is not None:
            raw_val = raw_features[col]
            if col == "SeniorCitizen" and raw_val in (0, 1, "0", "1", True, False):
                raw_val = "Yes" if raw_val in (1, "1", True) else "No"
            str_val = str(raw_val).strip()
            allowed = VALID_CATEGORICAL_VALUES[col]
            match = next((opt for opt in allowed if opt.lower() == str_val.lower()), None)
            if match is not None:
                validated[col] = match

    return validated


def classify_risk_tier(probability: float) -> str:
    if probability >= 0.60:
        return "High"
    if probability >= 0.30:
        return "Medium"
    return "Low"


def identify_customer_drivers(features: dict[str, Any]) -> list[str]:
    """Summarize the customer-specific attributes that most strongly drive churn risk."""
    drivers: list[str] = []

    contract = features.get("Contract")
    if contract == "Month-to-month":
        drivers.append("Month-to-month contract (highest churn segment in telecom data)")
    elif contract == "Two year":
        drivers.append("Two-year contract (strong retention signal)")
    elif contract == "One year":
        drivers.append("One-year contract (moderate retention stability)")

    tenure = features.get("tenure")
    if isinstance(tenure, (int, float)):
        if tenure <= 6:
            drivers.append(f"Short tenure ({tenure} months — early-lifecycle churn risk is elevated)")
        elif tenure >= 36:
            drivers.append(f"Long tenure ({tenure} months — established customer loyalty)")

    internet = features.get("InternetService")
    if internet == "Fiber optic":
        drivers.append("Fiber optic plan (historically higher churn than DSL when paired with high bills)")
    elif internet == "No":
        drivers.append("No internet service (phone-only plans tend to churn less)")

    monthly = features.get("MonthlyCharges")
    if isinstance(monthly, (int, float)):
        if monthly >= 85:
            drivers.append(f"High monthly charges (${monthly:.2f}/mo)")
        elif monthly <= 35:
            drivers.append(f"Low monthly charges (${monthly:.2f}/mo)")

    if features.get("TechSupport") == "No" and internet != "No":
        drivers.append("No Tech Support add-on")
    elif features.get("TechSupport") == "Yes":
        drivers.append("Active Tech Support add-on (reduces churn risk)")

    if features.get("OnlineSecurity") == "No" and internet != "No":
        drivers.append("No Online Security add-on")
    elif features.get("OnlineSecurity") == "Yes":
        drivers.append("Active Online Security add-on (reduces churn risk)")

    payment = features.get("PaymentMethod")
    if payment == "Electronic check":
        drivers.append("Electronic check payment method (associated with higher churn than autopay)")
    elif payment in ("Bank transfer (automatic)", "Credit card (automatic)"):
        drivers.append(f"Automatic payment ({payment}) supports lower churn")

    return drivers[:6]


class CustomerChurnCopilot:
    """End-to-end copilot connecting an LLM natural-language layer to the trained churn model."""

    def __init__(
        self,
        model_path: str | Path = "models/best_model.joblib",
        metadata_path: str | Path = "models/model_metadata.json",
        llm_client: LLMClient | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run 'python -m src.train' first."
            )

        self.model = joblib.load(self.model_path)
        self.metadata: dict[str, Any] = {}
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

        self.training_defaults: dict[str, Any] = self.metadata.get("training_defaults", {})
        self.llm_client = llm_client or create_llm_client_from_env()

    def parse_query(self, user_query: str) -> dict[str, Any]:
        """Use the LLM to classify intent and extract structured Telco features."""
        raw = self.llm_client.complete(
            system_prompt=PARSE_SYSTEM_PROMPT,
            user_prompt=user_query,
            temperature=0.0,
        )
        try:
            parsed = _extract_json_object(raw)
        except Exception:
            return {
                "intent": "ambiguous",
                "features": {},
                "missing_critical": ["tenure", "Contract", "MonthlyCharges", "InternetService"],
                "clarifying_message": (
                    "I had trouble extracting structured customer details from that message. "
                    "Could you share their tenure (months), contract type (month-to-month, 1-year, or 2-year), "
                    "internet plan, and monthly bill?"
                ),
            }

        intent = str(parsed.get("intent", "ambiguous")).strip().lower()
        if intent not in {"in_scope", "incomplete", "ambiguous", "out_of_scope"}:
            intent = "ambiguous"

        features = validate_parsed_features(parsed.get("features"))
        missing_critical = parsed.get("missing_critical") or []
        clarifying_message = str(parsed.get("clarifying_message") or "").strip()

        # Guardrail: never run a garbage prediction if too few real attributes were extracted
        has_core = any(k in features for k in CORE_FEATURES)
        if intent == "in_scope" and (len(features) < 2 or not has_core):
            intent = "incomplete"
            missing_critical = [k for k in ("tenure", "Contract", "MonthlyCharges", "InternetService") if k not in features]
            if not clarifying_message:
                clarifying_message = (
                    "I need a few more details before running the churn model so the estimate is actually useful. "
                    "Could you share their tenure (how many months they've been a customer), contract type "
                    "(month-to-month, one-year, or two-year), internet service, and approximate monthly bill?"
                )

        return {
            "intent": intent,
            "features": features,
            "missing_critical": missing_critical,
            "clarifying_message": clarifying_message,
        }

    def predict_from_features(self, features: dict[str, Any]) -> tuple[float, str, list[str]]:
        """Invoke the real trained sklearn/XGBoost pipeline on parsed features."""
        row_df, defaulted_fields = build_inference_dataframe(
            features,
            defaults=self.training_defaults or None,
        )
        prob = float(self.model.predict_proba(row_df)[0, 1])
        tier = classify_risk_tier(prob)
        return prob, tier, defaulted_fields

    def explain_prediction(
        self,
        user_query: str,
        parsed_features: dict[str, Any],
        churn_probability: float,
        risk_tier: str,
        key_drivers: list[str],
        defaulted_fields: list[str],
    ) -> str:
        """Ask the LLM to turn the real model prediction into a clear, contextual answer."""
        best_run = self.metadata.get("best_run_name", "trained churn classifier")
        roc_auc = self.metadata.get("metrics", {}).get("roc_auc")

        payload = {
            "user_question": user_query,
            "model_used": best_run,
            "model_test_roc_auc": round(roc_auc, 4) if isinstance(roc_auc, (int, float)) else None,
            "churn_probability_percent": round(churn_probability * 100, 1),
            "risk_tier": risk_tier,
            "parsed_customer_features": parsed_features,
            "key_drivers": key_drivers,
            "optional_fields_filled_with_defaults": defaulted_fields,
        }

        return self.llm_client.complete(
            system_prompt=EXPLAIN_SYSTEM_PROMPT,
            user_prompt=f"Generate the customer churn explanation from this real model output:\n{json.dumps(payload, indent=2)}",
            temperature=0.2,
        )

    def ask(self, user_query: str) -> CopilotResponse:
        """Full end-to-end flow: parse -> validate -> real model inference -> contextual response."""
        text = (user_query or "").strip()
        if not text:
            return CopilotResponse(
                intent="incomplete",
                message=(
                    "Describe a telecom customer and I'll estimate their churn risk. "
                    "For example: '4 months on a month-to-month fiber plan paying $95/mo with no tech support.'"
                ),
                model_invoked=False,
                provider=self.llm_client.provider_name,
            )

        parsed = self.parse_query(text)
        intent = parsed["intent"]
        features = parsed["features"]

        if intent == "out_of_scope":
            msg = parsed["clarifying_message"] or (
                "I'm specifically built to estimate telecom customer churn risk and can't help with unrelated topics. "
                "Try describing a customer instead — for example: "
                "'Customer has been with us 4 months on a month-to-month fiber optic plan paying $95/mo with no tech support.'"
            )
            return CopilotResponse(
                intent="out_of_scope",
                message=msg,
                model_invoked=False,
                parsed_features={},
                provider=self.llm_client.provider_name,
            )

        if intent in ("incomplete", "ambiguous"):
            msg = parsed["clarifying_message"] or (
                "Could you share a bit more detail before I run the model? "
                "Helpful details include tenure (months), contract type (month-to-month, 1-year, or 2-year), "
                "internet service (Fiber optic, DSL, or None), and monthly charges."
            )
            return CopilotResponse(
                intent=intent,
                message=msg,
                model_invoked=False,
                parsed_features=features,
                provider=self.llm_client.provider_name,
            )

        prob, tier, defaulted_fields = self.predict_from_features(features)
        drivers = identify_customer_drivers(features)
        explanation = self.explain_prediction(
            user_query=text,
            parsed_features=features,
            churn_probability=prob,
            risk_tier=tier,
            key_drivers=drivers,
            defaulted_fields=defaulted_fields,
        )

        return CopilotResponse(
            intent="in_scope",
            message=explanation,
            model_invoked=True,
            churn_probability=prob,
            risk_tier=tier,
            parsed_features=features,
            defaulted_fields=defaulted_fields,
            key_drivers=drivers,
            model_name=self.metadata.get("best_run_name", "best_model"),
            provider=self.llm_client.provider_name,
        )
