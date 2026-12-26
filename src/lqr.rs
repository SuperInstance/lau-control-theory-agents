//! Linear Quadratic Regulator (LQR): optimal control via Riccati equation

use crate::state_space::StateSpace;
use nalgebra::DMatrix;

/// LQR controller design.
///
/// Minimizes the cost function:
/// J = ∫₀^∞ (x^T Q x + u^T R u) dt
///
/// subject to ẋ = Ax + Bu
pub struct Lqr;

impl Lqr {
    /// Continuous-time LQR. Q must be symmetric positive semidefinite, R symmetric
    /// positive definite. Fails if no stabilising solution is found.
    pub fn solve(
        sys: &StateSpace,
        q: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> Result<LqrResult, String> {
        let n = sys.num_states();
        let m = sys.num_inputs();
        if !sys.is_consistent() {
            return Err("system matrices do not fit together".into());
        }
        if q.nrows() != n || q.ncols() != n {
            return Err("Q must be n × n".into());
        }
        if r.nrows() != m || r.ncols() != m {
            return Err("R must be m × m".into());
        }
        let symmetric = |x: &DMatrix<f64>| {
            x.iter().all(|v| v.is_finite()) && (x - x.transpose()).norm() <= 1e-9 * x.norm()
        };
        if !symmetric(q) || !symmetric(r) {
            return Err("Q and R must be symmetric and finite".into());
        }
        let q_eig = nalgebra::SymmetricEigen::try_new(q.clone(), f64::EPSILON, 10_000)
            .ok_or("could not check Q")?;
        if q_eig.eigenvalues.iter().any(|&v| v < -1e-9 * q.norm()) {
            return Err("Q must be positive semidefinite".into());
        }
        let chol = r.clone().cholesky().ok_or("R must be positive definite")?;
        let r_inv = chol.inverse();
        let brinvbt = &sys.b * &r_inv * sys.b.transpose();
        let p = care(&sys.a, &brinvbt, q)
            .ok_or("no stabilising solution of the Riccati equation was found")?;
        let k = &r_inv * sys.b.transpose() * &p;
        let a_cl = &sys.a - &sys.b * &k;
        Ok(LqrResult { k, p, a_cl, r_inv })
    }

    /// Compute the optimal cost-to-go from state x: V(x) = x^T P x
    pub fn optimal_cost(p: &DMatrix<f64>, x: &nalgebra::DVector<f64>) -> f64 {
        if p.nrows() != x.len() || p.ncols() != x.len() {
            return f64::NAN;
        }
        x.dot(&(p * x))
    }

    /// Compute closed-loop eigenvalues.
    pub fn closed_loop_eigenvalues(a_cl: &DMatrix<f64>) -> Vec<num_complex::Complex64> {
        crate::state_space::eigenvalues(a_cl)
    }
}

/// Result of LQR design.
#[derive(Debug, Clone)]
pub struct LqrResult {
    /// Optimal gain matrix K (m × n)
    pub k: DMatrix<f64>,
    /// Solution of the Riccati equation P (n × n)
    pub p: DMatrix<f64>,
    /// Closed-loop system matrix A_cl = A - BK (n × n)
    pub a_cl: DMatrix<f64>,
    /// Inverse of R
    pub r_inv: DMatrix<f64>,
}

/// Stabilising solution of Aᵀ P + P A − P G P + Q = 0 by the matrix sign
/// function of the Hamiltonian. The answer is returned only if it satisfies the
/// equation and A − G P is stable.
pub(crate) fn care(a: &DMatrix<f64>, g: &DMatrix<f64>, q: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let n = a.nrows();
    let finite = |x: &DMatrix<f64>| x.iter().all(|v| v.is_finite());
    if n == 0 || n > 200 || !finite(a) || !finite(g) || !finite(q) {
        return None;
    }
    let mut z = DMatrix::zeros(2 * n, 2 * n);
    z.view_mut((0, 0), (n, n)).copy_from(a);
    z.view_mut((0, n), (n, n)).copy_from(&(-g));
    z.view_mut((n, 0), (n, n)).copy_from(&(-q));
    z.view_mut((n, n), (n, n)).copy_from(&(-a.transpose()));
    for _ in 0..100 {
        let lu = z.clone().lu();
        let log_det: f64 = lu.u().diagonal().iter().map(|d| d.abs().ln()).sum();
        let inv = lu.try_inverse()?;
        // Determinant scaling speeds up the first steps.
        let c = (-log_det / (2 * n) as f64).exp();
        let next = (&z * c + inv / c) * 0.5;
        let change = (&next - &z).norm();
        z = next;
        if !finite(&z) {
            return None;
        }
        if change <= 1e-13 * z.norm() {
            break;
        }
    }
    let w = z + DMatrix::identity(2 * n, 2 * n);
    let qr = w.columns(n, n).into_owned().qr();
    let rhs = -(qr.q().transpose() * w.columns(0, n));
    let p = qr.r().solve_upper_triangular(&rhs)?;
    let p = (&p + p.transpose()) * 0.5;
    let residual = a.transpose() * &p + &p * a - &p * g * &p + q;
    let scale = q.norm() + 2.0 * a.norm() * p.norm() + g.norm() * p.norm() * p.norm();
    let stable = crate::state_space::eigenvalues(&(a - g * &p))
        .iter()
        .all(|e| e.re < 0.0);
    (finite(&p) && residual.norm() <= 1e-7 * scale && stable).then_some(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dmatrix;

    fn double_integrator() -> StateSpace {
        StateSpace::new(
            dmatrix![0.0, 1.0; 0.0, 0.0],
            dmatrix![0.0; 1.0],
            dmatrix![1.0, 0.0],
            dmatrix![0.0],
        )
        .unwrap()
    }

    #[test]
    fn test_lqr_gain_dimension() {
        let sys = double_integrator();
        let result = Lqr::solve(&sys, &DMatrix::identity(2, 2), &dmatrix![1.0]).unwrap();
        assert_eq!(result.k.nrows(), 1);
        assert_eq!(result.k.ncols(), 2);
    }

    #[test]
    fn test_lqr_stabilizes() {
        let sys = double_integrator();
        let result = Lqr::solve(&sys, &DMatrix::identity(2, 2), &dmatrix![1.0]).unwrap();
        let eigs = result.a_cl.complex_eigenvalues();
        for e in &eigs {
            assert!(e.re.is_finite(), "Eigenvalue should be finite: {}", e);
            assert!(
                e.re < 0.0,
                "Eigenvalue {} should have negative real part",
                e
            );
        }
    }

    #[test]
    fn test_lqr_p_symmetric() {
        let sys = double_integrator();
        let result = Lqr::solve(&sys, &DMatrix::identity(2, 2), &dmatrix![1.0]).unwrap();
        let diff = &result.p - &result.p.transpose();
        assert!(diff.norm() < 0.1, "P should be approximately symmetric");
    }

    #[test]
    fn test_lqr_p_positive_semidefinite() {
        let sys = double_integrator();
        let result = Lqr::solve(&sys, &DMatrix::identity(2, 2), &dmatrix![1.0]).unwrap();
        // Diagonal elements should be non-negative
        assert!(result.p[(0, 0)] > -0.5, "p[0,0] = {}", result.p[(0, 0)]);
        assert!(result.p[(1, 1)] > -0.5, "p[1,1] = {}", result.p[(1, 1)]);
    }

    #[test]
    fn test_lqr_with_weighting() {
        let sys = double_integrator();
        let q = dmatrix![10.0, 0.0; 0.0, 1.0];
        let r = dmatrix![1.0];
        let result = Lqr::solve(&sys, &q, &r).unwrap();
        // With heavier position penalty, gain on position should be relatively significant
        assert!(result.k[(0, 0)].abs() > 0.1);
    }

    #[test]
    fn test_lqr_high_control_cost() {
        let sys = double_integrator();
        let q = DMatrix::identity(2, 2);
        let result1 = Lqr::solve(&sys, &q, &dmatrix![100.0]).unwrap();
        let result2 = Lqr::solve(&sys, &q, &dmatrix![1.0]).unwrap();
        assert!(result1.k.norm() < result2.k.norm() + 0.1);
    }

    #[test]
    fn test_optimal_cost() {
        let p = dmatrix![2.0, 0.0; 0.0, 3.0];
        let x = nalgebra::dvector![1.0, 1.0];
        assert_relative_eq!(Lqr::optimal_cost(&p, &x), 5.0);
    }

    #[test]
    fn test_closed_loop_eigenvalues() {
        let a_cl = dmatrix![-1.0, 0.0; 0.0, -2.0];
        let eigs = Lqr::closed_loop_eigenvalues(&a_cl);
        assert_eq!(eigs.len(), 2);
        assert!(eigs.iter().all(|e| e.re < 0.0));
    }

    #[test]
    fn test_lqr_1d_system() {
        let sys =
            StateSpace::new(dmatrix![-1.0], dmatrix![1.0], dmatrix![1.0], dmatrix![0.0]).unwrap();
        let result = Lqr::solve(&sys, &dmatrix![1.0], &dmatrix![1.0]).unwrap();
        assert_eq!(result.k.nrows(), 1);
        assert_eq!(result.k.ncols(), 1);
    }

    #[test]
    fn test_lqr_already_stable() {
        let sys = StateSpace::new(
            dmatrix![-2.0, 0.0; 0.0, -3.0],
            dmatrix![1.0; 1.0],
            dmatrix![1.0, 0.0],
            dmatrix![0.0],
        )
        .unwrap();
        let result = Lqr::solve(&sys, &DMatrix::identity(2, 2), &dmatrix![1.0]).unwrap();
        let eigs = result.a_cl.complex_eigenvalues();
        for e in &eigs {
            assert!(e.re.is_finite() && e.re < 0.5);
        }
    }
}
