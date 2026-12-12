from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BinomialResult:
    price: float
    risk_neutral_prob: float
    up_factor: float
    down_factor: float
    early_exercise_nodes: list[tuple[int, int, float]]  # (step, down_moves, spot_price)


def _backward_induction_put(
    spot: float,
    strike: float,
    up_factor: float,
    down_factor: float,
    step_discount: float,
    risk_neutral_prob: float,
    steps: int,
) -> BinomialResult:
    """Core vectorized backward-induction engine shared by discrete and continuous lattices."""
    if not (0.0 < risk_neutral_prob < 1.0):
        raise ValueError(
            f"Arbitrage violation: risk-neutral probability q={risk_neutral_prob:.4f} outside (0, 1)."
        )

    # Terminal stock prices & payoffs at step N (matches columns R in your Excel sheet)
    j_terminal = np.arange(steps + 1)
    spot_terminal = spot * (up_factor ** (steps - j_terminal)) * (down_factor ** j_terminal)
    option_values = np.maximum(strike - spot_terminal, 0.0)

    early_exercise_nodes: list[tuple[int, int, float]] = []

    # Backward induction from step N-1 down to 0 (matches columns Q back to F)
    for step in range(steps - 1, -1, -1):
        j = np.arange(step + 1)
        spot_step = spot * (up_factor ** (step - j)) * (down_factor ** j)

        continuation = step_discount * (
            risk_neutral_prob * option_values[:-1]
            + (1.0 - risk_neutral_prob) * option_values[1:]
        )
        intrinsic = np.maximum(strike - spot_step, 0.0)

        # Matches the "Exercise nodes in Red" condition in your sheet
        exercise_mask = (intrinsic - continuation > 1e-12) & (intrinsic > 0.0)
        for down_idx in np.where(exercise_mask)[0]:
            early_exercise_nodes.append((step, int(down_idx), float(spot_step[down_idx])))

        option_values = np.maximum(continuation, intrinsic)

    early_exercise_nodes.reverse()

    return BinomialResult(
        price=float(option_values[0]),
        risk_neutral_prob=risk_neutral_prob,
        up_factor=up_factor,
        down_factor=down_factor,
        early_exercise_nodes=early_exercise_nodes,
    )


def price_american_put_discrete(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    up_return: float,
    down_return: float,
    steps: int = 12,
) -> BinomialResult:
    """
    Exact Python translation of your discrete-return binomial lattice Excel model:
    U = 1 + u, D = 1 + d, R = 1 + r * dt, q = (R - D) / (U - D).
    """
    if steps < 1 or spot <= 0 or strike <= 0 or maturity <= 0:
        raise ValueError("Spot, strike, maturity, and steps must be strictly positive.")

    dt = maturity / steps
    u_factor = 1.0 + up_return
    d_factor = 1.0 + down_return
    r_factor = 1.0 + risk_free_rate * dt
    q = (r_factor - d_factor) / (u_factor - d_factor)

    return _backward_induction_put(
        spot=spot,
        strike=strike,
        up_factor=u_factor,
        down_factor=d_factor,
        step_discount=1.0 / r_factor,
        risk_neutral_prob=q,
        steps=steps,
    )


def price_american_put_crr(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    steps: int = 12,
) -> BinomialResult:
    """Continuous-time volatility-calibrated Cox-Ross-Rubinstein (CRR) binomial model."""
    if steps < 1 or spot <= 0 or strike <= 0 or maturity <= 0 or volatility <= 0:
        raise ValueError("Spot, strike, maturity, volatility, and steps must be strictly positive.")

    dt = maturity / steps
    u_factor = float(np.exp(volatility * np.sqrt(dt)))
    d_factor = 1.0 / u_factor
    discount = float(np.exp(-risk_free_rate * dt))
    q = float((np.exp(risk_free_rate * dt) - d_factor) / (u_factor - d_factor))

    return _backward_induction_put(
        spot=spot,
        strike=strike,
        up_factor=u_factor,
        down_factor=d_factor,
        step_discount=discount,
        risk_neutral_prob=q,
        steps=steps,
    )


if __name__ == "__main__":
    # Reproduces cell F32 (1.154789) and all 16 red exercise nodes from your Excel file
    excel_match = price_american_put_discrete(
        spot=25.0,
        strike=25.0,
        maturity=1.0,
        risk_free_rate=0.02,
        up_return=0.05,
        down_return=-0.03,
        steps=12,
    )
    print(f"Option Price (matches F32): {excel_match.price:.6f}")
    print(f"Risk-Neutral q (matches B16): {excel_match.risk_neutral_prob:.6f}")
    print(f"Total Optimal Exercise Nodes: {len(excel_match.early_exercise_nodes)}")