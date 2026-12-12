# American Put Option Pricing — Binomial Lattice (Python)

Vectorized NumPy implementation of a multi-period binomial lattice for pricing American put options and identifying optimal early-exercise nodes via backward induction.

## Features
- **Discrete-Return Lattice (`price_american_put_discrete`)**: Replicates the 12-step asymmetric return model ($U = 1 + u$, $D = 1 + d$, $R = 1 + r\Delta t$), verified against an Excel benchmark ($1.154789$, 16 early-exercise nodes).
- **Continuous CRR Lattice (`price_american_put_crr`)**: Volatility-calibrated Cox-Ross-Rubinstein model ($u = e^{\sigma\sqrt{\Delta t}}$, $d = 1/u$).
- **Early-Exercise Boundary Tracking**: Flags every `(step, down_moves, spot_price)` node where immediate exercise strictly dominates continuation value.

## Quickstart
```bash
pip install numpy pytest
python src/pricer.py
pytest