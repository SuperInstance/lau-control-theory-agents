//! Controllability analysis: can we reach any state from any initial state?

use crate::state_space::StateSpace;
use nalgebra::DMatrix;

/// Controllability analysis for LTI systems.
pub struct Controllability;

impl Controllability {
    /// Build the controllability matrix: C = [B, AB, A²B, ..., A^(n-1)B]
    pub fn controllability_matrix(sys: &StateSpace) -> DMatrix<f64> {
        let n = sys.num_states();
        let m = sys.num_inputs();
        if !sys.is_consistent() {
            return DMatrix::from_element(n, n * m, f64::NAN);
        }
        let mut mat = DMatrix::zeros(n, n * m);
        let mut ab = sys.b.clone();
        for i in 0..n {
            mat.view_mut((0, i * m), (n, m)).copy_from(&ab);
            ab = &sys.a * &ab;
        }
        mat
    }

    /// Check if the system is controllable (controllability matrix has full row rank).
    pub fn is_controllable(sys: &StateSpace) -> bool {
        let cm = Self::controllability_matrix(sys);
        sys.is_consistent() && Self::rank(&cm) == sys.num_states()
    }

    /// Numerical rank; 0 for an empty or non-finite matrix.
    pub fn rank(m: &DMatrix<f64>) -> usize {
        if m.is_empty() || m.iter().any(|x| !x.is_finite()) {
            return 0;
        }
        let Some(svd) = m.clone().try_svd(false, false, f64::EPSILON, 10_000) else {
            return 0;
        };
        let values = svd.singular_values;
        let threshold = m.nrows().max(m.ncols()) as f64 * values.max() * f64::EPSILON * 100.0;
        values.iter().filter(|&&s| s > threshold).count()
    }

    /// The infinite-horizon gramian. It exists only for a stable A; otherwise all NaN.
    pub fn controllability_gramian(sys: &StateSpace) -> DMatrix<f64> {
        let n = sys.num_states();
        if !sys.is_consistent() {
            return DMatrix::from_element(n, n, f64::NAN);
        }
        let q = &sys.b * sys.b.transpose();
        solve_lyapunov(&sys.a, &q).unwrap_or_else(|| DMatrix::from_element(n, n, f64::NAN))
    }

    /// Fewest blocks [B, AB, …] that reach rank n; 0 if the system is not controllable.
    pub fn controllability_index(sys: &StateSpace) -> usize {
        let n = sys.num_states();
        let m = sys.num_inputs();
        let mat = Self::controllability_matrix(sys);
        (1..=n)
            .find(|&i| Self::rank(&mat.columns(0, i * m).into_owned()) == n)
            .unwrap_or(0)
    }
}

/// Solve A X + X Aᵀ + Q = 0 for a stable A. `None` if A is not stable, the
/// sizes do not match, or no accurate solution was found.
pub fn solve_lyapunov(a: &DMatrix<f64>, q: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let n = a.nrows();
    if a.ncols() != n || q.shape() != (n, n) {
        return None;
    }
    // A Lyapunov equation is a Riccati equation without the quadratic term.
    crate::lqr::care(&a.transpose(), &DMatrix::zeros(n, n), q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dmatrix;

    fn double_integrator() -> StateSpace {
        let a = dmatrix![0.0, 1.0; 0.0, 0.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        StateSpace::new(a, b, c, d).unwrap()
    }

    fn uncontrollable_system() -> StateSpace {
        // Second state is not controllable
        let _a = dmatrix![0.0, 1.0; 0.0, -1.0];
        let _b = dmatrix![1.0; 0.0]; // Only affects first state, but A coupling makes it tricky
                                     // Actually: B = [1; 0], A*B = [0; 0] => C = [[1, 0], [0, 0]] rank 1
                                     // Let's make a truly uncontrollable one
        let a = dmatrix![0.0, 0.0; 0.0, -1.0];
        let b = dmatrix![1.0; 0.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        StateSpace::new(a, b, c, d).unwrap()
    }

    #[test]
    fn test_controllable_system() {
        let sys = double_integrator();
        assert!(Controllability::is_controllable(&sys));
    }

    #[test]
    fn test_uncontrollable_system() {
        let sys = uncontrollable_system();
        assert!(!Controllability::is_controllable(&sys));
    }

    #[test]
    fn test_controllability_matrix_size() {
        let sys = double_integrator();
        let cm = Controllability::controllability_matrix(&sys);
        assert_eq!(cm.nrows(), 2);
        assert_eq!(cm.ncols(), 2);
    }

    #[test]
    fn test_controllability_matrix_values() {
        let sys = double_integrator();
        let cm = Controllability::controllability_matrix(&sys);
        assert_relative_eq!(cm[(0, 0)], 0.0);
        assert_relative_eq!(cm[(1, 0)], 1.0);
        assert_relative_eq!(cm[(0, 1)], 1.0);
        assert_relative_eq!(cm[(1, 1)], 0.0);
    }

    #[test]
    fn test_controllability_index() {
        let sys = double_integrator();
        let idx = Controllability::controllability_index(&sys);
        assert_eq!(idx, 2);
    }

    #[test]
    fn test_rank_identity() {
        let m = DMatrix::identity(3, 3);
        assert_eq!(Controllability::rank(&m), 3);
    }

    #[test]
    fn test_rank_zero() {
        let m = DMatrix::zeros(3, 3);
        assert_eq!(Controllability::rank(&m), 0);
    }

    #[test]
    fn test_rank_singular() {
        let m = dmatrix![1.0, 2.0; 2.0, 4.0]; // rank 1
        assert_eq!(Controllability::rank(&m), 1);
    }

    #[test]
    fn test_controllability_mimo() {
        // Fully actuated 2-state system
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![1.0, 0.0; 0.0, 1.0];
        let c = dmatrix![1.0, 0.0; 0.0, 1.0];
        let d = DMatrix::zeros(2, 2);
        let sys = StateSpace::new(a, b, c, d).unwrap();
        assert!(Controllability::is_controllable(&sys));
    }
}
