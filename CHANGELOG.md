# Changelog

## 0.2.0

- LQR (and so LQG) solves the Riccati equation correctly and fails when there is no stabilising solution.
- Feedback, parallel connection, polynomial roots and state-space conversion corrected; `delay` honours its order.
- Pole placement keeps complex poles; Bass-Gura and the multi-input case corrected.
- `closed_loop` keeps its input; H-infinity norm finds resonances; `design` is now H-infinity state feedback; sensitivity norms are computed.
- Gramians no longer stop early; unstable A gives NaN. Tall observability matrices no longer panic.
- `stability_margins` returns NaN (not computed). `solve_minimum_time` is exact for the cases it supports and rejects others.
- Cohen-Coon, setpoint weighting, settling time, discretisation and PBH tests corrected.
