from types import SimpleNamespace

from licita_bench.extract import predict
from licita_bench.profile import BenchItem, TenderProfile

PROFILE = TenderProfile(is_works=False, rubros=["PRODUCTOS DE PAPEL"], region="Maule", duration_months=None)
ITEM = BenchItem(code="a", name="n", description="d", silver=PROFILE)


def client_returning(stop_reason, parsed):
    response = SimpleNamespace(
        stop_reason=stop_reason,
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    return SimpleNamespace(messages=SimpleNamespace(parse=lambda **_: response))


def test_complete_response_is_ok():
    pred = predict(client_returning("end_turn", PROFILE), "m", ITEM)
    assert pred.outcome == "ok" and pred.profile == PROFILE


def test_truncated_response_is_invalid_not_ok():
    pred = predict(client_returning("max_tokens", None), "m", ITEM)
    assert pred.outcome == "invalid" and pred.profile is None
    assert "max_tokens" in pred.error


def test_refusal_is_its_own_outcome():
    assert predict(client_returning("refusal", None), "m", ITEM).outcome == "refusal"
