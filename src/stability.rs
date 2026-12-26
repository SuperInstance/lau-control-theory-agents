//! Stability analysis: Lyapunov, asymptotic, exponential stability

use crate::controllability::{solve_lyapunov, Controllability};
use crate::state_space::StateSpace;
use nalgebra::DMatrix;

/// Stability analysis for LTI systems.
pub struct Stability;

impl Stability {
    /// Check if a matrix A has all eigenvalues with negative real parts (Hurwitz).
    /// An eigenvalue that is on the imaginary axis up to rounding does not count
    /// as left of it.
    pub fn is_hurwitz(a: &DMatrix<f64>) -> bool {
        crate::state_space::clearly_stable(a, a.norm())
    }

    /// No eigenvalue in the right half plane, and each one on the imaginary axis
    /// has as many independent eigenvectors as its multiplicity.
    pub fn is_lyapunov_stable(a: &DMatrix<f64>) -> bool {
        let eigs = crate::state_space::eigenvalues(a);
        let n = a.nrows();
        // Numerical tolerance: a repeated eigenvalue is only found to about
        // half of the machine precision.
        let tol = 1e-7 * a.norm().max(1.0);
        if !eigs.iter().all(|e| e.re <= tol) {
            return false;
        }
        eigs.iter().filter(|e| e.re.abs() <= tol).all(|&lambda| {
            let multiplicity = eigs.iter().filter(|&&e| (e - lambda).norm() <= tol).count();
            let shifted = DMatrix::from_fn(n, n, |i, j| {
                let shift = if i == j { lambda } else { 0.0.into() };
                num_complex::Complex64::from(a[(i, j)]) - shift
            });
            complex_rank(&shifted, 1e-7) + multiplicity <= n
        })
    }

    /// Check asymptotic stability: all eigenvalues have strictly negative real parts.
    pub fn is_asymptotically_stable(a: &DMatrix<f64>) -> bool {
        Self::is_hurwitz(a)
    }

    /// Check exponential stability: all eigenvalues have real parts < -α for some α > 0.
    /// Returns Some(α) if exponentially stable, None otherwise.
    pub fn exponential_stability_margin(a: &DMatrix<f64>) -> Option<f64> {
        if !Self::is_hurwitz(a) {
            return None;
        }
        let eigs = crate::state_space::eigenvalues(a);
        let max_real = eigs.iter().map(|e| e.re).fold(f64::NEG_INFINITY, f64::max);
        Some(-max_real)
    }

    /// Check exponential stability.
    pub fn is_exponentially_stable(a: &DMatrix<f64>) -> bool {
        Self::exponential_stability_margin(a).is_some()
    }

    /// Lyapunov equation test for stability.
    /// A is asymptotically stable iff for any Q > 0, the Lyapunov equation
    /// A^T P + P A + Q = 0 has a unique solution P > 0.
    pub fn lyapunov_test(a: &DMatrix<f64>) -> LyapunovResult {
        // Quick check: if A is not Hurwitz, it's not asymptotically stable
        if !Self::is_hurwitz(a) {
            return LyapunovResult {
                solution_exists: false,
                is_positive_definite: false,
                is_asymptotically_stable: false,
                p: DMatrix::zeros(a.nrows(), a.nrows()),
            };
        }

        let n = a.nrows();
        let q = DMatrix::identity(n, n);
        match solve_lyapunov(&a.transpose(), &q) {
            Some(p) => {
                let is_positive_definite = Self::is_positive_definite(&p);
                LyapunovResult {
                    solution_exists: true,
                    is_positive_definite,
                    is_asymptotically_stable: is_positive_definite,
                    p,
                }
            }
            None => LyapunovResult {
                solution_exists: false,
                is_positive_definite: false,
                is_asymptotically_stable: false,
                p: DMatrix::zeros(n, n),
            },
        }
    }

    /// Check if a symmetric matrix is positive definite using Cholesky.
    pub fn is_positive_definite(m: &DMatrix<f64>) -> bool {
        if !m.is_square() || m.iter().any(|x| !x.is_finite()) {
            return false;
        }
        let sym = (m + m.transpose()).scale(0.5);
        sym.cholesky().is_some()
    }

    /// Compute the damping ratio for a given eigenvalue λ = -σ ± jω.
    /// ζ = -σ / √(σ² + ω²)
    pub fn damping_ratio(eigenvalue: num_complex::Complex64) -> f64 {
        let sigma = -eigenvalue.re;
        let omega = eigenvalue.im;
        let wn = (sigma * sigma + omega * omega).sqrt();
        if wn.abs() < 1e-15 {
            return 0.0;
        }
        sigma / wn
    }

    /// Compute natural frequency for a given eigenvalue.
    pub fn natural_frequency(eigenvalue: num_complex::Complex64) -> f64 {
        (eigenvalue.re * eigenvalue.re + eigenvalue.im * eigenvalue.im).sqrt()
    }

    /// Check stability of a system.
    pub fn system_stability(sys: &StateSpace) -> SystemStability {
        let a = &sys.a;
        SystemStability {
            is_lyapunov_stable: Self::is_lyapunov_stable(a),
            is_asymptotically_stable: Self::is_asymptotically_stable(a),
            is_exponentially_stable: Self::is_exponentially_stable(a),
            is_bibo_stable: Self::is_bibo_stable(sys),
            stability_margin: Self::exponential_stability_margin(a),
            eigenvalues: sys.eigenvalues(),
        }
    }

    /// Only the modes that the input can reach and the output can see count.
    pub fn is_bibo_stable(sys: &StateSpace) -> bool {
        if !sys.is_consistent() {
            return false;
        }
        if Self::is_hurwitz(&sys.a) {
            return true;
        }
        // Keep the controllable part, then the observable part of that.
        let Some(reach) = range_basis(&Controllability::controllability_matrix(sys)) else {
            return false;
        };
        if reach.ncols() == 0 {
            return true;
        }
        let a = reach.transpose() * &sys.a * &reach;
        let c = &sys.c * &reach;
        // Nothing reachable is seen: what is left of C is rounding noise.
        if c.norm() <= 1e-10 * sys.c.norm() {
            return true;
        }
        let (p, n) = c.shape();
        let mut seen = DMatrix::zeros(n, n * p);
        let mut block = c.transpose();
        for i in 0..n {
            seen.view_mut((0, i * p), (n, p)).copy_from(&block);
            block = a.transpose() * &block;
        }
        match range_basis(&seen) {
            Some(v) if v.ncols() == 0 => true,
            // Judged at the size of the full A, which the noise comes from.
            Some(v) => crate::state_space::clearly_stable(&(v.transpose() * &a * &v), sys.a.norm()),
            None => false,
        }
    }

    /// Gain and phase margins are not computed by this crate: a state-space
    /// model alone does not say where the loop is broken. Returns (NaN, NaN).
    pub fn stability_margins(_sys: &StateSpace) -> (f64, f64) {
        (f64::NAN, f64::NAN)
    }
}

/// Result of Lyapunov stability test.
#[derive(Debug, Clone)]
pub struct LyapunovResult {
    pub solution_exists: bool,
    pub is_positive_definite: bool,
    pub is_asymptotically_stable: bool,
    pub p: DMatrix<f64>,
}

/// Comprehensive stability report for a system.
#[derive(Debug, Clone)]
pub struct SystemStability {
    pub is_lyapunov_stable: bool,
    pub is_asymptotically_stable: bool,
    pub is_exponentially_stable: bool,
    pub is_bibo_stable: bool,
    pub stability_margin: Option<f64>,
    pub eigenvalues: Vec<num_complex::Complex64>,
}

/// Orthonormal columns spanning the range of `m`, by Gram-Schmidt with column
/// pivoting. (nalgebra's SVD returns wrong factors for some rank-deficient
/// matrices when the vectors are asked for.)
fn range_basis(m: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    if m.is_empty() || m.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut rest = m.clone();
    let threshold = 1e-10 * rest.column_iter().map(|c| c.norm()).fold(0.0, f64::max);
    let mut basis: Vec<nalgebra::DVector<f64>> = Vec::new();
    while basis.len() < m.nrows().min(m.ncols()) {
        let (best, size) = rest
            .column_iter()
            .map(|c| c.norm())
            .enumerate()
            .fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        if !(size > threshold) {
            break;
        }
        let mut q = rest.column(best).into_owned() / size;
        // Once more against the earlier vectors, to stay orthogonal.
        for p in &basis {
            q.axpy(-p.dot(&q), p, 1.0);
        }
        q /= q.norm();
        for mut column in rest.column_iter_mut() {
            let along = q.dot(&column);
            column.axpy(-along, &q, 1.0);
        }
        basis.push(q);
    }
    Some(if basis.is_empty() {
        DMatrix::zeros(m.nrows(), 0)
    } else {
        DMatrix::from_columns(&basis)
    })
}

/// Rank with singular values below `relative` times the larger of 1 and the
/// largest one counted as zero.
pub(crate) fn complex_rank(m: &DMatrix<num_complex::Complex64>, relative: f64) -> usize {
    match m.clone().try_svd(false, false, f64::EPSILON, 10_000) {
        Some(svd) => {
            let threshold = relative * svd.singular_values.max().max(1.0);
            svd.singular_values
                .iter()
                .filter(|&&s| s > threshold)
                .count()
        }
        None => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dmatrix;

    #[test]
    fn test_hurwitz_stable() {
        let a = dmatrix![-1.0, 0.0; 0.0, -2.0];
        assert!(Stability::is_hurwitz(&a));
    }

    #[test]
    fn test_hurwitz_unstable() {
        let a = dmatrix![1.0, 0.0; 0.0, -1.0];
        assert!(!Stability::is_hurwitz(&a));
    }

    #[test]
    fn test_lyapunov_stable_oscillator() {
        // Pure oscillator: eigenvalues on imaginary axis
        let a = dmatrix![0.0, 1.0; -1.0, 0.0];
        assert!(Stability::is_lyapunov_stable(&a));
    }

    #[test]
    fn test_not_lyapunov_stable() {
        let a = dmatrix![1.0, 0.0; 0.0, 2.0];
        assert!(!Stability::is_lyapunov_stable(&a));
    }

    #[test]
    fn test_asymptotically_stable() {
        let a = dmatrix![-1.0, 0.0; 0.0, -2.0];
        assert!(Stability::is_asymptotically_stable(&a));
    }

    #[test]
    fn test_not_asymptotically_stable() {
        let a = dmatrix![0.0, 1.0; -1.0, 0.0];
        assert!(!Stability::is_asymptotically_stable(&a));
    }

    #[test]
    fn test_exponential_stability_margin() {
        let a = dmatrix![-1.0, 0.0; 0.0, -3.0];
        let margin = Stability::exponential_stability_margin(&a);
        assert!(margin.is_some());
        assert_relative_eq!(margin.unwrap(), 1.0, epsilon = 0.01);
    }

    #[test]
    fn test_not_exponentially_stable() {
        let a = dmatrix![1.0, 0.0; 0.0, -1.0];
        assert!(!Stability::is_exponentially_stable(&a));
    }

    #[test]
    fn test_lyapunov_test_stable() {
        let a = dmatrix![-2.0, 0.0; 0.0, -3.0];
        let result = Stability::lyapunov_test(&a);
        assert!(result.is_asymptotically_stable);
    }

    #[test]
    fn test_lyapunov_test_unstable() {
        let a = dmatrix![1.0, 0.0; 0.0, -1.0];
        let result = Stability::lyapunov_test(&a);
        // Unstable system - solution may not exist or not be PD
        assert!(!result.is_asymptotically_stable);
    }

    #[test]
    fn test_positive_definite() {
        let m = dmatrix![2.0, 0.0; 0.0, 3.0];
        assert!(Stability::is_positive_definite(&m));
    }

    #[test]
    fn test_not_positive_definite() {
        let m = dmatrix![-1.0, 0.0; 0.0, 2.0];
        assert!(!Stability::is_positive_definite(&m));
    }

    #[test]
    fn test_damping_ratio_overdamped() {
        let eig = num_complex::Complex64::new(-2.0, 0.0);
        let zeta = Stability::damping_ratio(eig);
        assert_relative_eq!(zeta, 1.0);
    }

    #[test]
    fn test_damping_ratio_underdamped() {
        let eig = num_complex::Complex64::new(-1.0, 1.0);
        let zeta = Stability::damping_ratio(eig);
        assert_relative_eq!(zeta, 1.0 / 2.0_f64.sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_natural_frequency() {
        let eig = num_complex::Complex64::new(-1.0, 1.0);
        let wn = Stability::natural_frequency(eig);
        assert_relative_eq!(wn, 2.0_f64.sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_system_stability() {
        let a = dmatrix![-1.0, 0.0; 0.0, -2.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let stab = Stability::system_stability(&sys);
        assert!(stab.is_asymptotically_stable);
        assert!(stab.is_exponentially_stable);
        assert!(stab.is_bibo_stable);
    }

    #[test]
    fn test_bibo_stable() {
        let a = dmatrix![-5.0];
        let b = dmatrix![1.0];
        let c = dmatrix![1.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        assert!(Stability::is_bibo_stable(&sys));
    }
}
