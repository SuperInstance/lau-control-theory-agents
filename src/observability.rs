//! Observability analysis: can we determine the state from outputs?

use crate::controllability::Controllability;
use crate::state_space::StateSpace;
use nalgebra::DMatrix;

/// Observability analysis for LTI systems.
pub struct Observability;

impl Observability {
    /// Build the observability matrix: O = [C; CA; CA²; ...; CA^(n-1)]
    pub fn observability_matrix(sys: &StateSpace) -> DMatrix<f64> {
        let n = sys.num_states();
        let p = sys.num_outputs();
        if !sys.is_consistent() {
            return DMatrix::from_element(n * p, n, f64::NAN);
        }
        let mut mat = DMatrix::zeros(n * p, n);
        let mut cak = sys.c.clone();
        for i in 0..n {
            mat.view_mut((i * p, 0), (p, n)).copy_from(&cak);
            cak = &cak * &sys.a;
        }
        mat
    }

    /// Check if the system is observable (observability matrix has full column rank).
    pub fn is_observable(sys: &StateSpace) -> bool {
        let om = Self::observability_matrix(sys);
        sys.is_consistent() && Controllability::rank(&om) == sys.num_states()
    }

    /// The infinite-horizon gramian. It exists only for a stable A; otherwise all NaN.
    pub fn observability_gramian(sys: &StateSpace) -> DMatrix<f64> {
        let n = sys.num_states();
        if !sys.is_consistent() {
            return DMatrix::from_element(n, n, f64::NAN);
        }
        let q = sys.c.transpose() * &sys.c;
        crate::controllability::solve_lyapunov(&sys.a.transpose(), &q)
            .unwrap_or_else(|| DMatrix::from_element(n, n, f64::NAN))
    }

    /// Check observability using the dual system property.
    /// A system (A, B, C, D) is observable iff the dual (A^T, C^T, B^T, D^T) is controllable.
    pub fn is_observable_dual(sys: &StateSpace) -> bool {
        if !sys.is_consistent() {
            return false;
        }
        let dual = StateSpace {
            a: sys.a.transpose(),
            b: sys.c.transpose(),
            c: sys.b.transpose(),
            d: sys.d.transpose(),
        };
        Controllability::is_controllable(&dual)
    }

    /// Fewest blocks [C; CA; …] that reach rank n; 0 if the system is not observable.
    pub fn observability_index(sys: &StateSpace) -> usize {
        let n = sys.num_states();
        let p = sys.num_outputs();
        let mat = Self::observability_matrix(sys);
        (1..=n)
            .find(|&i| Controllability::rank(&mat.rows(0, i * p).into_owned()) == n)
            .unwrap_or(0)
    }

    /// Eigenvalues of A that fail the Popov-Belevitch-Hautus test. If the
    /// eigenvalues cannot be computed, the answer is a single NaN.
    pub fn unobservable_modes(sys: &StateSpace) -> Vec<num_complex::Complex64> {
        let n = sys.num_states();
        let eigs = sys.eigenvalues();
        if !sys.is_consistent() || eigs.iter().any(|e| !e.re.is_finite()) {
            return vec![num_complex::Complex64::new(f64::NAN, f64::NAN)];
        }
        eigs.into_iter()
            .filter(|&lambda| {
                let combined = DMatrix::from_fn(n + sys.num_outputs(), n, |i, j| {
                    if i < n {
                        let shift = if i == j { lambda } else { 0.0.into() };
                        num_complex::Complex64::from(sys.a[(i, j)]) - shift
                    } else {
                        sys.c[(i - n, j)].into()
                    }
                });
                crate::stability::complex_rank(&combined, 1e-7) < n
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dmatrix;

    fn observable_system() -> StateSpace {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        StateSpace::new(a, b, c, d).unwrap()
    }

    fn unobservable_system() -> StateSpace {
        // Second state doesn't appear in output and doesn't couple to first
        let a = dmatrix![-1.0, 0.0; 0.0, -2.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0]; // Only sees first state
        let d = dmatrix![0.0];
        StateSpace::new(a, b, c, d).unwrap()
    }

    #[test]
    fn test_observable_system() {
        let sys = observable_system();
        assert!(Observability::is_observable(&sys));
    }

    #[test]
    fn test_unobservable_system() {
        let sys = unobservable_system();
        assert!(!Observability::is_observable(&sys));
    }

    #[test]
    fn test_observability_matrix_size() {
        let sys = observable_system();
        let om = Observability::observability_matrix(&sys);
        // n * p rows: one output, two states.
        assert_eq!(om.nrows(), 2);
        assert_eq!(om.ncols(), 2);
    }

    #[test]
    fn test_observability_matrix_values() {
        let sys = observable_system();
        let om = Observability::observability_matrix(&sys);
        // Row 0: C = [1, 0]
        assert_relative_eq!(om[(0, 0)], 1.0);
        assert_relative_eq!(om[(0, 1)], 0.0);
        // Row 1: CA = [0, 1]
        assert_relative_eq!(om[(1, 0)], 0.0);
        assert_relative_eq!(om[(1, 1)], 1.0);
    }

    #[test]
    fn test_observability_dual() {
        let sys = observable_system();
        assert!(Observability::is_observable_dual(&sys));
    }

    #[test]
    fn test_unobservable_dual() {
        let sys = unobservable_system();
        assert!(!Observability::is_observable_dual(&sys));
    }

    #[test]
    fn test_observability_index() {
        let sys = observable_system();
        let idx = Observability::observability_index(&sys);
        assert_eq!(idx, 2);
    }

    #[test]
    fn test_unobservable_modes_observable() {
        let sys = observable_system();
        let modes = Observability::unobservable_modes(&sys);
        assert!(modes.is_empty());
    }

    #[test]
    fn test_unobservable_modes_unobservable() {
        let sys = unobservable_system();
        let modes = Observability::unobservable_modes(&sys);
        assert!(!modes.is_empty());
    }

    #[test]
    fn test_observability_gramian() {
        let sys = observable_system();
        let wo = Observability::observability_gramian(&sys);
        assert_eq!(wo.nrows(), 2);
        assert_eq!(wo.ncols(), 2);
        // Should be positive definite for stable observable system
        assert!(wo[(0, 0)] > 0.0);
        assert!(wo[(1, 1)] > 0.0);
    }
}
