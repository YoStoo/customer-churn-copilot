"""Unit & integration tests for the LLM-powered Customer Churn Copilot interface."""

from __future__ import annotations

import json

from src.llm_interface import CustomerChurnCopilot, validate_parsed_features


class StubLLMClient:
    """Deterministic LLM double that simulates structured parsing and explanation calls."""

    provider_name = "stub"
    model_name = "stub-v1"

    def __init__(self, parse_payload: dict, explanation_text: str = "") -> None:
        self.parse_payload = parse_payload
        self.explanation_text = explanation_text
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        self.calls.append((system_prompt, user_prompt))
        if len(self.calls) == 1:
            return json.dumps(self.parse_payload)
        if self.explanation_text:
            return self.explanation_text
        return (
            "Based on the trained churn model, this customer's predicted churn risk reflects their "
            "contract structure, tenure, and monthly charges. Caveat: this is a probabilistic estimate "
            "trained on historical IBM Telco data."
        )


def test_parse_and_real_model_inference_high_risk() -> None:
    """Valid NL input parses features, invokes the REAL trained model, and returns probability + explanation."""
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
        }
    )
    copilot = CustomerChurnCopilot(llm_client=stub)

    res = copilot.ask(
        "4 months on a month-to-month fiber plan paying $95/mo with no tech support and electronic check."
    )

    assert res.intent == "in_scope"
    assert res.model_invoked is True
    assert res.churn_probability is not None
    assert 0.50 <= res.churn_probability <= 1.0
    assert res.risk_tier in {"Medium", "High"}
    assert res.parsed_features["Contract"] == "Month-to-month"
    assert res.parsed_features["tenure"] == 4
    assert len(res.key_drivers) >= 2
    assert len(stub.calls) == 2  # 1 parse call + 1 explanation call


def test_parse_and_real_model_inference_low_risk() -> None:
    """Loyal two-year customer invokes real model and returns Low risk tier."""
    stub = StubLLMClient(
        parse_payload={
            "intent": "in_scope",
            "features": {
                "tenure": 54,
                "Contract": "Two year",
                "InternetService": "DSL",
                "MonthlyCharges": 55.0,
                "TechSupport": "Yes",
                "OnlineSecurity": "Yes",
                "PaymentMethod": "Credit card (automatic)",
            },
            "missing_critical": [],
            "clarifying_message": "",
        }
    )
    copilot = CustomerChurnCopilot(llm_client=stub)

    res = copilot.ask("54-month customer on a two-year DSL plan paying $55/mo with autopay and tech support.")

    assert res.model_invoked is True
    assert res.churn_probability is not None
    assert res.churn_probability < 0.20
    assert res.risk_tier == "Low"


def test_incomplete_query_asks_clarifying_questions_without_calling_model() -> None:
    """Incomplete query ('Will Sarah cancel?') does NOT invoke the model and asks for details."""
    stub = StubLLMClient(
        parse_payload={
            "intent": "incomplete",
            "features": {},
            "missing_critical": ["tenure", "Contract", "MonthlyCharges", "InternetService"],
            "clarifying_message": "Could you share Sarah's tenure, contract type, internet plan, and monthly bill?",
        }
    )
    copilot = CustomerChurnCopilot(llm_client=stub)

    res = copilot.ask("Will Sarah cancel?")

    assert res.intent == "incomplete"
    assert res.model_invoked is False
    assert res.churn_probability is None
    assert "tenure" in res.message.lower()
    assert len(stub.calls) == 1  # No explanation call made


def test_guardrail_blocks_under_specified_in_scope_prediction() -> None:
    """Even if an LLM mistakenly marks a 1-feature query as in_scope, the guardrail blocks inference."""
    stub = StubLLMClient(
        parse_payload={
            "intent": "in_scope",
            "features": {"gender": "Female"},
            "missing_critical": [],
            "clarifying_message": "",
        }
    )
    copilot = CustomerChurnCopilot(llm_client=stub)

    res = copilot.ask("Female customer — will she churn?")

    assert res.intent == "incomplete"
    assert res.model_invoked is False
    assert res.churn_probability is None


def test_out_of_scope_query_handled_politely_without_calling_model() -> None:
    """Out-of-scope query is declined politely with guidance and never calls the churn model."""
    stub = StubLLMClient(
        parse_payload={
            "intent": "out_of_scope",
            "features": {},
            "missing_critical": [],
            "clarifying_message": (
                "I only estimate telecom customer churn risk. Try describing a customer's tenure, "
                "contract, internet service, and monthly charges."
            ),
        }
    )
    copilot = CustomerChurnCopilot(llm_client=stub)

    res = copilot.ask("What is the weather in Indianapolis tomorrow?")

    assert res.intent == "out_of_scope"
    assert res.model_invoked is False
    assert res.churn_probability is None
    assert "churn" in res.message.lower()


def test_feature_validator_normalizes_and_drops_invalid_values() -> None:
    """validate_parsed_features normalizes case/types and rejects invalid categories or negative numbers."""
    cleaned = validate_parsed_features(
        {
            "tenure": "12",
            "MonthlyCharges": -50,  # invalid negative
            "Contract": "month-to-month",  # case-insensitive match
            "SeniorCitizen": 1,  # 0/1 normalized to Yes/No
            "InternetService": "Satellite",  # invalid category dropped
        }
    )
    assert cleaned["tenure"] == 12
    assert "MonthlyCharges" not in cleaned
    assert cleaned["Contract"] == "Month-to-month"
    assert cleaned["SeniorCitizen"] == "Yes"
    assert "InternetService" not in cleaned
