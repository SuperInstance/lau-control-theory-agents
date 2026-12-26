//! Pontryagin's Maximum Principle: necessary conditions for optimality

use crate::state_space::StateSpace;
use nalgebra::{DMatrix, DVector};

/// Pontryagin's Maximum Principle solver.
///
/// For the optimal control problem:
///   minimize J = φ(x(T)) + ∫₀^T L(x(t), u(t)) dt
///   subject to: ẋ = f(x, u)
///
/// The necessary conditions are:
/// 1. State equation: ẋ = ∂H/∂λ = f(x, u*)
/// 2. Costate equation: λ̇ = -∂H/∂x
/// 3. Optimality: u* = argmin_u H(x, λ, u)
/// 4. Transversality: λ(T) = ∂φ/∂x|_{t=T}
pub struct Pontryagin;

impl Pontryagin {
    /// Finite-horizon LQ problem by the backward Riccati equation (RK4).
    pub fn solve_lqp(
        sys: &StateSpace,
        q: &DMatrix<f64>,
        r: &DMatrix<f64>,
        s_final: &DMatrix<f64>,
        t_final: f64,
        num_steps: usize,
    ) -> Result<PontryaginResult, String> {
        let n = sys.num_states();
        let m = sys.num_inputs();
        if !sys.is_consistent()
            || q.shape() != (n, n)
            || s_final.shape() != (n, n)
            || r.shape() != (m, m)
        {
            return Err("Q and S must be n × n and R m × m".into());
        }
        if !(t_final > 0.0 && t_final.is_finite()) || !(1..=100_000).contains(&num_steps) {
            return Err("need a positive horizon and 1 to 100000 steps".into());
        }
        let r_inv = r.clone().try_inverse().ok_or("R must be invertible")?;
        let dt = t_final / num_steps as f64;
        let sub_steps = 10;
        let dt_fine = dt / sub_steps as f64;
        let mut s_matrices = Vec::with_capacity(num_steps + 1);
        let mut s = s_final.clone();
        s_matrices.push(s.clone());
        for _ in 0..num_steps {
            for _ in 0..sub_steps {
                let ds1 = Self::riccati_derivative(&sys.a, &sys.b, q, &r_inv, &s);
                let s2 = &s - &ds1.scale(dt_fine / 2.0);
                let ds2 = Self::riccati_derivative(&sys.a, &sys.b, q, &r_inv, &s2);
                let s3 = &s - &ds2.scale(dt_fine / 2.0);
                let ds3 = Self::riccati_derivative(&sys.a, &sys.b, q, &r_inv, &s3);
                let s4 = &s - &ds3.scale(dt_fine);
                let ds4 = Self::riccati_derivative(&sys.a, &sys.b, q, &r_inv, &s4);
                s = &s - (ds1 + ds2.scale(2.0) + ds3.scale(2.0) + ds4).scale(dt_fine / 6.0);
            }
            if s.iter().any(|x| !x.is_finite()) {
                return Err("the Riccati integration blew up; use more steps".into());
            }
            s_matrices.push(s.clone());
        }
        s_matrices.reverse();
        let k_matrices: Vec<DMatrix<f64>> = s_matrices
            .iter()
            .map(|s_mat| &r_inv * sys.b.transpose() * s_mat)
            .collect();
        Ok(PontryaginResult {
            s_matrices,
            k_matrices,
            dt,
            num_steps,
        })
    }

    /// Riccati differential equation derivative.
    fn riccati_derivative(
        a: &DMatrix<f64>,
        b: &DMatrix<f64>,
        q: &DMatrix<f64>,
        r_inv: &DMatrix<f64>,
        s: &DMatrix<f64>,
    ) -> DMatrix<f64> {
        let brinvbt = b * r_inv * b.transpose();
        // Ṡ = -A^T S - S A + S B R^{-1} B^T S - Q
        -a.transpose() * s - s * a + s * &brinvbt * s - q
    }

    /// Follows the feedback law from x0. An x0 or result that does not fit the
    /// system gives NaN states.
    pub fn simulate_optimal(
        sys: &StateSpace,
        result: &PontryaginResult,
        x0: &DVector<f64>,
    ) -> OptimalTrajectory {
        let dt = result.dt;
        let n = sys.num_states();
        let shape = (sys.num_inputs(), n);
        let fits = x0.len() == n
            && !result.k_matrices.is_empty()
            && result.k_matrices.len() == result.s_matrices.len()
            && result.k_matrices.iter().all(|k| k.shape() == shape)
            && result.s_matrices.iter().all(|s| s.shape() == (n, n));
        let mut x = if fits {
            x0.clone()
        } else {
            DVector::from_element(n, f64::NAN)
        };
        let mut states = vec![x.clone()];
        let mut controls = Vec::new();
        let mut costates = Vec::new();
        let mut times = vec![0.0];
        if !fits {
            controls.push(DVector::from_element(sys.num_inputs(), f64::NAN));
        }
        let count = if fits { result.k_matrices.len() } else { 0 };
        for i in 0..count {
            let u = -&result.k_matrices[i] * &x;
            controls.push(u.clone());
            costates.push(&result.s_matrices[i] * &x);
            if i + 1 < count {
                x = sys.rk4_step(&x, &u, dt);
                states.push(x.clone());
                times.push((i + 1) as f64 * dt);
            }
        }
        OptimalTrajectory {
            times,
            states,
            controls,
            costates,
        }
    }

    /// Compute the Hamiltonian: H = L + λ^T f
    /// For LQ: H = ½(x^T Q x + u^T R u) + λ^T(Ax + Bu)
    pub fn hamiltonian(
        x: &DVector<f64>,
        u: &DVector<f64>,
        lambda: &DVector<f64>,
        q: &DMatrix<f64>,
        r: &DMatrix<f64>,
        a: &DMatrix<f64>,
        b: &DMatrix<f64>,
    ) -> f64 {
        let (n, m) = (x.len(), u.len());
        if lambda.len() != n
            || q.shape() != (n, n)
            || r.shape() != (m, m)
            || a.shape() != (n, n)
            || b.shape() != (n, m)
        {
            return f64::NAN;
        }
        let lx = 0.5 * x.dot(&(q * x));
        let lu = 0.5 * u.dot(&(r * u));
        lx + lu + lambda.dot(&(a * x + b * u))
    }

    /// Checks only the stationarity condition R u + Bᵀλ = 0.
    pub fn verify_conditions(
        trajectory: &OptimalTrajectory,
        sys: &StateSpace,
        _q: &DMatrix<f64>,
        r: &DMatrix<f64>,
        tolerance: f64,
    ) -> ConditionCheck {
        let mut violations = Vec::new();
        let count = trajectory.controls.len();
        let m = sys.num_inputs();
        if count == 0 || trajectory.costates.len() != count || r.shape() != (m, m) {
            violations.push("nothing to check, or sizes do not fit".into());
        } else {
            for (i, (u, lambda)) in trajectory
                .controls
                .iter()
                .zip(&trajectory.costates)
                .enumerate()
            {
                let norm = if u.len() == m && lambda.len() == sys.num_states() {
                    (r * u + sys.b.transpose() * lambda).norm()
                } else {
                    f64::NAN
                };
                if !(norm <= tolerance) {
                    violations.push(format!("step {i}: ∂H/∂u = {norm:.6} (should be ~0)"));
                }
            }
        }
        ConditionCheck {
            passed: violations.is_empty(),
            violations,
        }
    }

    /// Time-optimal control from rest at the origin with |u| ≤ u_max, for two
    /// cases only: a one-state system, and a double integrator (x1' = x2,
    /// x2' = b u) moving to a target at rest. Other systems are not supported.
    pub fn solve_minimum_time(
        sys: &StateSpace,
        u_max: f64,
        x_target: &DVector<f64>,
        dt: f64,
        max_steps: usize,
    ) -> Result<MinimumTimeResult, String> {
        let n = sys.num_states();
        let unsupported = "not supported: only one-state systems and the double integrator";
        if !sys.is_consistent() || sys.num_inputs() != 1 || n > 2 || x_target.len() != n {
            return Err(unsupported.into());
        }
        if !(u_max > 0.0 && u_max.is_finite() && dt > 0.0 && dt.is_finite())
            || x_target.iter().any(|x| !x.is_finite())
        {
            return Err("u_max and dt must be positive and the target finite".into());
        }
        let (a, b) = (&sys.a, &sys.b);
        // The first input value, the time it is held, and the total time.
        let (first, switch, t_final) = if n == 1 {
            let (a, b, target) = (a[(0, 0)], b[(0, 0)], x_target[0]);
            let u = u_max * (target * b).signum();
            let time = if target == 0.0 {
                0.0
            } else if a == 0.0 {
                target / (b * u)
            } else {
                (a * target / (b * u)).ln_1p() / a
            };
            (u, time, time)
        } else {
            let integrator = a[(0, 0)] == 0.0
                && a[(0, 1)] == 1.0
                && a[(1, 0)] == 0.0
                && a[(1, 1)] == 0.0
                && b[(0, 0)] == 0.0;
            if !integrator || x_target[1] != 0.0 {
                return Err(unsupported.into());
            }
            let (b, distance) = (b[(1, 0)], x_target[0]);
            let half = (distance.abs() / (b.abs() * u_max)).sqrt();
            (u_max * (distance * b).signum(), half, 2.0 * half)
        };
        if !(t_final >= 0.0 && t_final.is_finite()) {
            return Err("the target cannot be reached".into());
        }
        let steps = (t_final / dt).ceil();
        if !(steps <= max_steps.min(1_000_000) as f64) {
            return Err("max_steps is too small for this target".into());
        }
        // Exact motion under a constant input for a time h.
        let advance = |x: &DVector<f64>, u: f64, h: f64| {
            let mut block = DMatrix::zeros(n + 1, n + 1);
            block.view_mut((0, 0), (n, n)).copy_from(a);
            block.view_mut((0, n), (n, 1)).copy_from(b);
            let e = crate::state_space::matrix_exp(&(block * h));
            e.view((0, 0), (n, n)) * x + e.view((0, n), (n, 1)).column(0) * u
        };
        let mut x = DVector::zeros(n);
        let mut states = vec![x.clone()];
        let mut controls = Vec::new();
        let mut times = vec![0.0];
        let mut t = 0.0;
        for step in 1..=steps as usize {
            let next = if step == steps as usize {
                t_final
            } else {
                step as f64 * dt
            };
            let u = if t < switch { first } else { -first };
            x = if t < switch && switch < next {
                advance(&advance(&x, first, switch - t), -first, next - switch)
            } else {
                advance(&x, u, next - t)
            };
            t = next;
            controls.push(DVector::from_element(1, u));
            states.push(x.clone());
            times.push(t);
        }
        Ok(MinimumTimeResult {
            states,
            controls,
            times,
            t_final,
        })
    }
}

/// Result of Pontryagin's principle solver.
#[derive(Debug, Clone)]
pub struct PontryaginResult {
    /// Time-varying Riccati solution S(t)
    pub s_matrices: Vec<DMatrix<f64>>,
    /// Time-varying gain matrices K(t) = R^{-1} B^T S(t)
    pub k_matrices: Vec<DMatrix<f64>>,
    /// Time step
    pub dt: f64,
    /// Number of time steps
    pub num_steps: usize,
}

/// Optimal trajectory from Pontryagin's principle.
#[derive(Debug, Clone)]
pub struct OptimalTrajectory {
    pub times: Vec<f64>,
    pub states: Vec<DVector<f64>>,
    pub controls: Vec<DVector<f64>>,
    pub costates: Vec<DVector<f64>>,
}

impl OptimalTrajectory {
    /// Left Riemann sum of the running cost; the last sample ends the horizon.
    pub fn total_cost(&self, q: &DMatrix<f64>, r: &DMatrix<f64>, dt: f64) -> f64 {
        let intervals = self.states.len().saturating_sub(1).min(self.controls.len());
        let mut cost = 0.0;
        for (x, u) in self.states.iter().zip(&self.controls).take(intervals) {
            if q.shape() != (x.len(), x.len()) || r.shape() != (u.len(), u.len()) {
                return f64::NAN;
            }
            cost += 0.5 * (x.dot(&(q * x)) + u.dot(&(r * u))) * dt;
        }
        cost
    }

    /// Panics only for a trajectory built by hand with no states.
    pub fn final_state(&self) -> &DVector<f64> {
        &self.states[self.states.len() - 1]
    }

    /// Get final control.
    pub fn final_control(&self) -> &DVector<f64> {
        &self.controls[self.controls.len() - 1]
    }
}

/// Result of condition verification.
#[derive(Debug, Clone)]
pub struct ConditionCheck {
    pub passed: bool,
    pub violations: Vec<String>,
}

/// Result of minimum-time problem.
#[derive(Debug, Clone)]
pub struct MinimumTimeResult {
    pub states: Vec<DVector<f64>>,
    pub controls: Vec<DVector<f64>>,
    pub times: Vec<f64>,
    pub t_final: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dmatrix;
    use nalgebra::dvector;

    fn double_integrator() -> StateSpace {
        let a = dmatrix![0.0, 1.0; 0.0, 0.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        StateSpace::new(a, b, c, d).unwrap()
    }

    #[test]
    fn test_solve_lqp() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2);
        let result = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 100);
        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.s_matrices.len(), 101);
        assert_eq!(result.k_matrices.len(), 101);
    }

    #[test]
    fn test_simulate_optimal() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2);
        let presult = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 100).unwrap();
        let x0 = dvector![1.0, 0.0];
        let traj = Pontryagin::simulate_optimal(&sys, &presult, &x0);
        assert_eq!(traj.states.len(), 101);
        assert_eq!(traj.controls.len(), 101);
    }

    #[test]
    fn test_hamiltonian() {
        let x = dvector![1.0, 0.0];
        let u = dvector![0.5];
        let lambda = dvector![0.0, 1.0];
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let a = dmatrix![0.0, 1.0; 0.0, 0.0];
        let b = dmatrix![0.0; 1.0];
        let h = Pontryagin::hamiltonian(&x, &u, &lambda, &q, &r, &a, &b);
        assert!(h.is_finite());
    }

    #[test]
    fn test_verify_conditions() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2);
        let presult = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 100).unwrap();
        let x0 = dvector![1.0, 0.0];
        let traj = Pontryagin::simulate_optimal(&sys, &presult, &x0);
        let check = Pontryagin::verify_conditions(&traj, &sys, &q, &r, 0.1);
        // Should pass for LQ problem
        assert!(check.passed);
    }

    #[test]
    fn test_riccati_s_final() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2);
        let result = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 100).unwrap();
        // Last S matrix should equal S_final
        let s_last = result.s_matrices.last().unwrap();
        assert_relative_eq!(s_last[(0, 0)], 1.0, epsilon = 0.01);
    }

    #[test]
    fn test_optimal_control_drives_to_zero() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2) * 10.0;
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2) * 100.0;
        let presult = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 200).unwrap();
        let x0 = dvector![5.0, 2.0];
        let traj = Pontryagin::simulate_optimal(&sys, &presult, &x0);
        let final_state = traj.final_state();
        // State should be driven toward zero
        assert!(final_state.norm() < x0.norm());
    }

    #[test]
    fn test_total_cost() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2);
        let presult = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 100).unwrap();
        let x0 = dvector![1.0, 0.0];
        let traj = Pontryagin::simulate_optimal(&sys, &presult, &x0);
        let cost = traj.total_cost(&q, &r, presult.dt);
        assert!(cost >= 0.0);
    }

    #[test]
    fn test_minimum_time() {
        let sys = double_integrator();
        let result = Pontryagin::solve_minimum_time(&sys, 1.0, &dvector![1.0, 0.0], 0.01, 1000);
        assert!(result.is_ok());
        let result = result.unwrap();
        assert!(result.t_final > 0.0);
    }

    #[test]
    fn test_gain_shape() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2);
        let result = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 100).unwrap();
        for k in &result.k_matrices {
            assert_eq!(k.nrows(), 1);
            assert_eq!(k.ncols(), 2);
        }
    }

    #[test]
    fn test_costate_shape() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let r = dmatrix![1.0];
        let s_final = DMatrix::identity(2, 2);
        let presult = Pontryagin::solve_lqp(&sys, &q, &r, &s_final, 5.0, 100).unwrap();
        let x0 = dvector![1.0, 0.0];
        let traj = Pontryagin::simulate_optimal(&sys, &presult, &x0);
        for lambda in &traj.costates {
            assert_eq!(lambda.nrows(), 2);
        }
    }
}
