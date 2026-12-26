//! Pole placement: assign eigenvalues for desired response characteristics

use crate::controllability::Controllability;
use crate::state_space::StateSpace;
use nalgebra::DMatrix;

/// Pole placement for state feedback design.
///
/// Given a controllable system ẋ = Ax + Bu, find gain K such that
/// A - BK has desired eigenvalues (poles).
pub struct PolePlacement;

impl PolePlacement {
    /// Place poles using Ackermann's formula (SISO systems).
    ///
    /// Given desired characteristic polynomial α(s), the gain is:
    /// K = [0, 0, ..., 0, 1] * C⁻¹ * α(A)
    /// where C is the controllability matrix and α(A) is the desired polynomial evaluated at A.
    pub fn ackermann(
        sys: &StateSpace,
        desired_poles: &[num_complex::Complex64],
    ) -> Result<DMatrix<f64>, String> {
        let n = sys.num_states();
        let m = sys.num_inputs();
        if m != 1 {
            return Err("Ackermann formula requires SISO (m=1)".into());
        }
        if desired_poles.len() != n {
            return Err(format!("Need {} poles, got {}", n, desired_poles.len()));
        }
        let coeffs = Self::characteristic_polynomial_coefficients(desired_poles)?;
        if !Controllability::is_controllable(sys) {
            return Err("System not controllable".into());
        }
        let cm = Controllability::controllability_matrix(sys);
        let cm_inv = cm.try_inverse().ok_or("System not controllable")?;
        let alpha_a = Self::evaluate_polynomial_at_matrix(&sys.a, &coeffs);
        let mut e_n = DMatrix::zeros(1, n);
        e_n[(0, n - 1)] = 1.0;
        Ok(e_n * cm_inv * alpha_a)
    }

    /// Place poles using Bass-Gura formula (SISO).
    pub fn bass_gura(
        sys: &StateSpace,
        desired_poles: &[num_complex::Complex64],
    ) -> Result<DMatrix<f64>, String> {
        let n = sys.num_states();
        if sys.num_inputs() != 1 {
            return Err("Bass-Gura requires a single input".into());
        }
        if desired_poles.len() != n {
            return Err(format!("Need {} poles, got {}", n, desired_poles.len()));
        }
        let desired = Self::characteristic_polynomial_coefficients(desired_poles)?;
        if !Controllability::is_controllable(sys) {
            return Err("Not controllable".into());
        }
        // Faddeev-LeVerrier: det(sI - A) = sⁿ + open[1] sⁿ⁻¹ + … + open[n].
        let identity = DMatrix::<f64>::identity(n, n);
        let mut open = vec![1.0];
        let mut aux = identity.clone();
        for k in 1..=n {
            let product = &sys.a * &aux;
            open.push(-product.trace() / k as f64);
            aux = product + &identity * open[k];
        }
        // K = (desired - open) (C W)⁻¹, W upper triangular Toeplitz.
        let w = DMatrix::from_fn(n, n, |i, j| if j >= i { open[j - i] } else { 0.0 });
        let delta = DMatrix::from_fn(1, n, |_, j| desired[n - 1 - j] - open[j + 1]);
        let t = Controllability::controllability_matrix(sys) * w;
        let inv = t.try_inverse().ok_or("Not controllable")?;
        Ok(delta * inv)
    }

    /// Ascending coefficients of Π (s − pole). The poles must be finite and
    /// complex ones must come in conjugate pairs.
    fn characteristic_polynomial_coefficients(
        poles: &[num_complex::Complex64],
    ) -> Result<Vec<f64>, String> {
        let zero = num_complex::Complex64::new(0.0, 0.0);
        let mut poly = vec![num_complex::Complex64::new(1.0, 0.0)];
        for &pole in poles {
            let mut new_poly = vec![zero; poly.len() + 1];
            for j in 0..poly.len() {
                new_poly[j] -= pole * poly[j];
                new_poly[j + 1] += poly[j];
            }
            poly = new_poly;
        }
        if poly
            .iter()
            .any(|c| !c.re.is_finite() || !(c.im.abs() <= 1e-8 * c.norm().max(1.0)))
        {
            return Err("Poles must be finite and closed under conjugation".into());
        }
        Ok(poly.iter().map(|c| c.re).collect())
    }

    /// Evaluate polynomial at matrix A.
    /// coeffs = [a_0, a_1, ..., a_n], where α(A) = a_n A^n + ... + a_1 A + a_0 I
    fn evaluate_polynomial_at_matrix(a: &DMatrix<f64>, coeffs: &[f64]) -> DMatrix<f64> {
        let n = a.nrows();
        let mut result = DMatrix::zeros(n, n);
        let mut a_power = DMatrix::identity(n, n);

        for &coeff in coeffs {
            result += &a_power * coeff;
            a_power = &a_power * a;
        }

        result
    }

    /// Build Toeplitz matrix from polynomial coefficients.
    fn greedy_match(
        actual: &[num_complex::Complex64],
        desired: &[num_complex::Complex64],
        tolerance: f64,
    ) -> bool {
        let mut left = actual.to_vec();
        desired.iter().all(|d| {
            let found = left.iter().position(|a| (a - d).norm() <= tolerance);
            found.map(|i| left.swap_remove(i)).is_some()
        })
    }

    /// Verify that the closed-loop system has the desired poles.
    pub fn verify_poles(
        sys: &StateSpace,
        k: &DMatrix<f64>,
        desired_poles: &[num_complex::Complex64],
        tolerance: f64,
    ) -> bool {
        let Ok(closed) = sys.closed_loop(k) else {
            return false;
        };
        let actual = closed.eigenvalues();
        actual.len() == desired_poles.len() && Self::greedy_match(&actual, desired_poles, tolerance)
    }

    /// For several inputs, places the poles through one fixed combination of
    /// them. Fails when no tried combination can reach every state.
    pub fn place_poles_mimo(
        sys: &StateSpace,
        desired_poles: &[num_complex::Complex64],
    ) -> Result<DMatrix<f64>, String> {
        let n = sys.num_states();
        let m = sys.num_inputs();
        if desired_poles.len() != n {
            return Err(format!("Need {} poles, got {}", n, desired_poles.len()));
        }
        if !sys.is_consistent() || m == 0 {
            return Err("system matrices do not fit together".into());
        }
        let units = (0..m).map(|j| DMatrix::from_fn(m, 1, |i, _| f64::from(u8::from(i == j))));
        let mixed = DMatrix::from_fn(m, 1, |i, _| 1.0 / (i + 1) as f64);
        for v in units.chain([mixed]) {
            let single = StateSpace {
                a: sys.a.clone(),
                b: &sys.b * &v,
                c: sys.c.clone(),
                d: &sys.d * &v,
            };
            if Controllability::is_controllable(&single) {
                return Ok(v * Self::ackermann(&single, desired_poles)?);
            }
        }
        Err("not supported: no single input combination controls the system".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dmatrix;

    fn controllable_siso() -> StateSpace {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        StateSpace::new(a, b, c, d).unwrap()
    }

    #[test]
    fn test_ackermann() {
        let sys = controllable_siso();
        let poles = vec![
            num_complex::Complex64::new(-5.0, 0.0),
            num_complex::Complex64::new(-6.0, 0.0),
        ];
        let k = PolePlacement::ackermann(&sys, &poles);
        assert!(k.is_ok());
        let k = k.unwrap();
        assert_eq!(k.nrows(), 1);
        assert_eq!(k.ncols(), 2);
    }

    #[test]
    fn test_ackermann_verification() {
        let sys = controllable_siso();
        let poles = vec![
            num_complex::Complex64::new(-5.0, 0.0),
            num_complex::Complex64::new(-6.0, 0.0),
        ];
        let k = PolePlacement::ackermann(&sys, &poles).unwrap();
        assert!(PolePlacement::verify_poles(&sys, &k, &poles, 0.1));
    }

    #[test]
    fn test_ackermann_complex_poles() {
        let sys = controllable_siso();
        let poles = vec![
            num_complex::Complex64::new(-3.0, 2.0),
            num_complex::Complex64::new(-3.0, -2.0),
        ];
        let k = PolePlacement::ackermann(&sys, &poles);
        assert!(k.is_ok());
    }

    #[test]
    fn test_wrong_pole_count() {
        let sys = controllable_siso();
        let poles = vec![num_complex::Complex64::new(-5.0, 0.0)];
        assert!(PolePlacement::ackermann(&sys, &poles).is_err());
    }

    #[test]
    fn test_characteristic_polynomial() {
        let poles = vec![
            num_complex::Complex64::new(-1.0, 0.0),
            num_complex::Complex64::new(-2.0, 0.0),
        ];
        let coeffs = PolePlacement::characteristic_polynomial_coefficients(&poles).unwrap();
        // (s+1)(s+2) = s² + 3s + 2 → [2, 3, 1]
        assert_relative_eq!(coeffs[0], 2.0, epsilon = 1e-10);
        assert_relative_eq!(coeffs[1], 3.0, epsilon = 1e-10);
        assert_relative_eq!(coeffs[2], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_bass_gura() {
        let sys = controllable_siso();
        let poles = vec![
            num_complex::Complex64::new(-4.0, 0.0),
            num_complex::Complex64::new(-5.0, 0.0),
        ];
        let k = PolePlacement::bass_gura(&sys, &poles);
        assert!(k.is_ok());
        let k = k.unwrap();
        assert_eq!(k.nrows(), 1);
        assert_eq!(k.ncols(), 2);
    }

    #[test]
    fn test_place_poles_mimo() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![1.0, 0.0; 0.0, 1.0];
        let c = dmatrix![1.0, 0.0; 0.0, 1.0];
        let d = DMatrix::zeros(2, 2);
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let poles = vec![
            num_complex::Complex64::new(-5.0, 0.0),
            num_complex::Complex64::new(-6.0, 0.0),
        ];
        let k = PolePlacement::place_poles_mimo(&sys, &poles);
        assert!(k.is_ok());
    }

    #[test]
    fn test_faster_poles_stabilize() {
        let sys = controllable_siso();
        // Original poles: -1, -2
        let fast_poles = vec![
            num_complex::Complex64::new(-10.0, 0.0),
            num_complex::Complex64::new(-20.0, 0.0),
        ];
        let k = PolePlacement::ackermann(&sys, &fast_poles).unwrap();
        let a_cl = &sys.a - &sys.b * &k;
        let eigs = a_cl.complex_eigenvalues();
        for e in &eigs {
            assert!(e.re < -5.0);
        }
    }
}
