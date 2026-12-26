# Changelog

## 0.2.1

- A pole on the imaginary axis is no longer taken as stable because rounding put it a hair to the left. `is_hurwitz` and what rests on it, the Gramians, `h_inf_norm` and LQR/LQG now treat a matrix within rounding of the boundary as not stable. Before, LQR could report success although a marginal mode could not be moved.
- `is_bibo_stable` was wrong for some systems whose reachable part is smaller than the state.
- A zero `A` of size 3 or more has eigenvalues again, so it is reported as Lyapunov stable.

## 0.2.0

- LQR (and so LQG) solves the Riccati equation correctly and fails when there is no stabilising solution.
- Feedback, parallel connection, polynomial roots and state-space conversion corrected; `delay` honours its order.
- Pole placement keeps complex poles; Bass-Gura and the multi-input case corrected.
- `closed_loop` keeps its input; H-infinity norm finds resonances; `design` is now H-infinity state feedback; sensitivity norms are computed.
- Gramians no longer stop early; unstable A gives NaN. Tall observability matrices no longer panic.
- `stability_margins` returns NaN (not computed). `solve_minimum_time` is exact for the cases it supports and rejects others.
- Cohen-Coon, setpoint weighting, settling time, discretisation and PBH tests corrected.
