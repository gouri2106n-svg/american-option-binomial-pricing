# American Put Option Pricing — 12-Step Binomial Lattice (Excel)

Dynamic Excel implementation of a multi-period Cox-Ross-Rubinstein binomial pricing model for an American put option, featuring backward induction and optimal early-exercise boundary identification.

## Model Structure
- **Parameterization & Risk-Neutral Measure:** Computes step size (`dt`), up/down growth factors (`U`, `D`), per-period compounding factor (`R`), and risk-neutral probability (`q`).
- **Underlying Stock Lattice:** Projects asset price paths over 12 monthly steps from `S₀ = 25`.
- **Intrinsic Payoff Grid:** Evaluates immediate exercise value `max(K - Sₜ, 0)` at every node.
- **Backward Induction & Early Exercise:** Computes American option values recursively via `max(Intrinsic Value, e^(-rΔt) × [q·Vᵤ + (1 - q)·V_d])` and highlights early-exercise nodes in red.
