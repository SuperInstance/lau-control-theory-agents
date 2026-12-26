# lau-control-theory-agents

**Classical and modern control theory for agents — stability, controllability, observability, optimal control, robustness.**

A Rust library implementing state-space control design for Linear Time-Invariant (LTI) systems: PID controllers, LQR/LQG optimal control, H∞ robust control, pole placement, Pontryagin's maximum principle, stability analysis (Lyapunov, Hurwitz), controllability/observability Gramians, and transfer function analysis — all built on the standard ẋ = Ax + Bu framework.

---

## What This Does

Control theory provides principled methods for designing agents that behave predictably and optimally. This library covers the full pipeline:

1. **Model** agent dynamics as a state-space system ẋ = Ax + Bu, y = Cx + Du
2. **Analyze** stability (eigenvalues, Lyapunov), controllability (can we steer anywhere?), observability (can we infer the state?)
3. **Design** controllers: PID, LQR, LQG, pole placement, H∞, Pontryagin
4. **Validate** with frequency-domain analysis via transfer functions

## Key Idea

The state-space representation ẋ = Ax + Bu captures agent dynamics in matrix form. Everything else follows from linear algebra: stability = eigenvalues of A have negative real parts; controllability = [B, AB, A²B, ...] has full rank; optimal control = solve the Riccati equation; robustness = minimize the H∞ norm.

## Install

```toml
[dependencies]
lau-control-theory-agents = "0.2"
```

Requires Rust 2021 edition. Dependencies: `nalgebra` (with serde), `num-complex`, `num-traits`, `serde`.

## Quick Start

```rust
use lau_control_theory_agents::{StateSpace, Lqr, Controllability, Stability, PidController};
use nalgebra::{DMatrix, DVector};

fn main() {
    // Double integrator: ẍ = u → state [x, ẋ]
    let a = DMatrix::from_row_slice(2, 2, &[
        0.0, 1.0,
        0.0, 0.0,
    ]);
    let b = DMatrix::from_row_slice(2, 1, &[0.0, 1.0]);
    let c = DMatrix::from_row_slice(1, 2, &[1.0, 0.0]);
    let d = DMatrix::zeros(1, 1);

    let sys = StateSpace::new(a, b, c, d).unwrap();

    // Check system properties
    println!("Controllable: {}", Controllability::is_controllable(&sys));
    println!("Stable: {}", Stability::is_hurwitz(&sys.a));

    // Design LQR controller
    let q = DMatrix::identity(2, 2);  // state cost
    let r = DMatrix::identity(1, 1);  // control cost
    let lqr = Lqr::solve(&sys, &q, &r).unwrap();
    println!("LQR gain K:\n{}", lqr.k);

    // Simulate closed-loop response
    let closed = sys.closed_loop(&lqr.k).unwrap();
    let x0 = DVector::from_vec(vec![1.0, 0.0]);
    let inputs = vec![DVector::zeros(1); 200];
    let response = closed.simulate_rk4(&x0, &inputs, 0.01);
    println!("Final state: {}", response.last().unwrap());
}
```

## API Reference

Full signatures are in the rustdoc.

| Module | Main items |
|---|---|
| `state_space` | `StateSpace::{new, state_derivative, output, euler_step, rk4_step, simulate_euler, simulate_rk4, eigenvalues, matrix_exp_at, discretize, closed_loop, is_consistent}`, `matrix_exp` |
| `controllability` | `Controllability::{controllability_matrix, is_controllable, rank, controllability_gramian, controllability_index}`, `solve_lyapunov` |
| `observability` | `Observability::{observability_matrix, is_observable, is_observable_dual, observability_gramian, observability_index, unobservable_modes}` |
| `stability` | `Stability::{is_hurwitz, is_lyapunov_stable, is_asymptotically_stable, is_exponentially_stable, is_bibo_stable, exponential_stability_margin, lyapunov_test, system_stability, damping_ratio, natural_frequency}` |
| `lqr` | `Lqr::{solve, optimal_cost, closed_loop_eigenvalues}` |
| `lqg` | `Lqg::{design, simulate}` |
| `h_infinity` | `HInfinity::{h_inf_norm, max_singular_value_at_freq, design, sensitivity_norm, complementary_sensitivity_norm, satisfies_h_inf_bound, mu_upper_bound}` |
| `pole_placement` | `PolePlacement::{ackermann, bass_gura, place_poles_mimo, verify_poles}` |
| `transfer_function` | `TransferFunction::{new, gain, first_order, second_order, integrator, differentiator, delay, evaluate, frequency_response, bode, poles, zeros, is_stable, series, parallel, unity_feedback, feedback_with, to_state_space, step_response, impulse_response}` |
| `pid` | `PidController::{new, update, reset, simulate_with_plant, ziegler_nichols, cohen_coon, to_transfer_function}` and `with_*` builders |
| `pontryagin` | `Pontryagin::{solve_lqp, simulate_optimal, hamiltonian, verify_conditions, solve_minimum_time}` |

### Limits

- Matrices are dense and small; the Riccati and Lyapunov solver takes at most 200 states.
- Gramians exist only for a stable A; otherwise they are NaN.
- `design` is H∞ state feedback for `x' = Ax + Bu + w`, `z = [x; u]`, at a gamma you choose. There is no output-feedback or mixed-sensitivity synthesis.
- `solve_minimum_time` handles one-state systems and the double integrator only.
- `stability_margins` returns NaN: gain and phase margins are not computed.

## How It Works

The library is structured around the standard control theory pipeline:

1. **`state_space`** — Foundation. The state-space model ẋ = Ax + Bu, y = Cx + Du captures LTI dynamics in matrix form. All dimensions are validated on construction. Simulation offers forward Euler and RK4.

2. **`controllability`** — The controllability matrix C = [B, AB, A²B, ...] must have full rank n for the system to be reachable from any initial state to any target. The controllability Gramian Wc (solved via the Lyapunov equation AW + WA^T = −BB^T) quantifies how "easy" it is to control each state direction.

3. **`observability`** — The dual concept: the observability matrix O = [C; CA; CA²; ...] must have full rank. The system is observable iff the dual system (A^T, C^T) is controllable. The observability Gramian quantifies output sensitivity to each state.

4. **`stability`** — Eigenvalue analysis of A: Hurwitz (all Re < 0), Lyapunov (all Re ≤ 0, no defective imaginary eigenvalues), stability margin (distance to imaginary axis).  Lyapunov functions found by solving A^TP + PA = −Q.

5. **`lqr`** — The Linear Quadratic Regulator minimizes J = ∫(x^TQx + u^TRu) dt by solving the Continuous-time Algebraic Riccati Equation (CARE): A^TP + PA − PBR⁻¹B^TP + Q = 0. The optimal gain is K = R⁻¹B^TP. The CARE is solved with the matrix sign function of the Hamiltonian.

6. **`lqg`** — When states aren't directly measurable, LQG combines LQR with a Kalman filter. The Kalman filter gain L is found by solving the dual Riccati equation (using V as process noise and W as measurement noise). The combined controller uses estimated states: u = −Kx̂.

7. **`h_infinity`** — Robust control minimizes the worst-case disturbance amplification ‖G‖∞ = sup_ω σ_max(G(jω)). `design` solves the state-feedback H∞ Riccati equation for a chosen γ.

8. **`pole_placement`** — Directly assigns closed-loop eigenvalues via state feedback K. Ackermann's formula: K = e_n^T · C⁻¹ · α(A), where α(A) is the desired characteristic polynomial evaluated at A. Bass-Gura provides an alternative formula.

9. **`transfer_function`** — Frequency-domain representation H(s) = num(s)/den(s). Supports Bode plots, step/impulse response, pole/zero computation, stability checking, series/parallel/feedback interconnections, and conversion to state-space.

10. **`pid`** — The workhorse of industrial control. Implements u(t) = Kp·e(t) + Ki·∫e·dt + Kd·de/dt with practical features: output clamping, anti-windup (back-calculation), derivative filter (first-order low-pass), and setpoint weighting. Auto-tuning via Ziegler-Nichols and Cohen-Coon methods.

11. **`pontryagin`** — Pontryagin's Maximum Principle provides necessary conditions for optimality: the Hamiltonian H = x^TQx + u^TRu + λ^T(Ax+Bu) must be minimized pointwise. For LQP, this reduces to the Riccati differential equation integrated backward from S(T) = S_final.

## The Math

### State-Space
ẋ(t) = Ax(t) + Bu(t), y(t) = Cx(t) + Du(t). The transfer matrix is G(s) = C(sI − A)⁻¹B + D.

### Controllability
The system is controllable iff rank[B, AB, ..., Aⁿ⁻¹B] = n. The controllability Gramian Wc = ∫₀^∞ e^{At}BB^Te^{A^Tt}dt satisfies the Lyapunov equation AWc + WcA^T = −BB^T.

### LQR
Minimize J = ∫₀^∞ (x^TQx + u^TRu) dt. Solution: solve CARE A^TP + PA − PBR⁻¹B^TP + Q = 0, then K = R⁻¹B^TP. Closed-loop: ẋ = (A − BK)x.

### LQG
LQR + Kalman filter. Observer: ẋ̂ = Ax̂ + Bu + L(y − ŷ). Kalman gain L = PC^TW⁻¹ where P solves the filter Riccati AP + PA^T − PC^TW⁻¹CP + V = 0. Separation principle guarantees stability.

### H∞
‖G‖∞ = sup_ω σ_max(G(jω)). State feedback solves A^TP + PA + I − P(BB^T − γ⁻²I)P = 0, K = B^TP.

### Pole Placement
Given desired eigenvalues {λ₁, ..., λₙ}, Ackermann's formula gives K = e_n^T · C⁻¹ · α(A) where α(s) = Π(s − λᵢ).

### PID
u(t) = Kp·e(t) + Ki·∫₀^t e(τ)dτ + Kd·de/dt. Transfer function: C(s) = Kp + Ki/s + Kd·s. Ziegler-Nichols tuning: set Ki = 0, Kd = 0, increase Kp until sustained oscillation at Ku, period Tu, then Kp = 0.6Ku, Ki = 2Kp/Tu, Kd = KpTu/8.

### Pontryagin
For minimize J = φ(x(T)) + ∫₀^T L(x,u)dt subject to ẋ = f(x,u): define H = L + λ^Tf. Necessary conditions: ẋ = ∂H/∂λ, λ̇ = −∂H/∂x, u* = argmin H, λ(T) = ∂φ/∂x. For LQP: reduces to the Riccati differential equation Ṡ = −A^TS − SA + SBR⁻¹B^TS − Q.

## License

MIT
