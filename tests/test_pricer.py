import pytest
from src.pricer import price_american_put_crr, price_american_put_discrete


def test_discrete_model_matches_excel_benchmark() -> None:
    res = price_american_put_discrete(
        spot=25.0,
        strike=25.0,
        maturity=1.0,
        risk_free_rate=0.02,
        up_return=0.05,
        down_return=-0.03,
        steps=12,
    )
    assert res.price == pytest.approx(1.154789, rel=1e-6)
    assert res.risk_neutral_prob == pytest.approx(0.395833, rel=1e-6)
    assert len(res.early_exercise_nodes) == 16


def test_crr_american_put_exceeds_intrinsic_value() -> None:
    res = price_american_put_crr(
        spot=90.0, strike=100.0, maturity=1.0, risk_free_rate=0.05, volatility=0.20, steps=12
    )
    assert res.price >= 10.0
    assert len(res.early_exercise_nodes) > 0


def test_crr_zero_rate_no_early_exercise() -> None:
    res = price_american_put_crr(
        spot=100.0, strike=100.0, maturity=1.0, risk_free_rate=0.0, volatility=0.25, steps=12
    )
    assert res.early_exercise_nodes == []


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        price_american_put_crr(
            spot=-100.0, strike=100.0, maturity=1.0, risk_free_rate=0.05, volatility=0.20, steps=12
        )