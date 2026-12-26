//! H∞ control: robust control minimizing worst-case disturbance amplification

use crate::state_space::StateSpace;
use nalgebra::DMatrix;
use num_complex::Complex64;

/// H∞ robust controller design.
///
/// Minimizes the H∞ norm of the transfer function from disturbance w to
/// regulated output z, providing guaranteed performance bounds under
/// worst-case disturbances.
pub struct HInfinity;

impl HInfinity {
    /// Largest gain over all frequencies, found by sampling around the poles and
    /// refining the peaks. Infinity if A is not stable, NaN if it is not known.
    pub fn h_inf_norm(sys: &StateSpace, num_freqs: usize) -> f64 {
        let eigs = sys.eigenvalues();
        if !sys.is_consistent() || eigs.iter().any(|e| !e.re.is_finite()) {
            return f64::NAN;
        }
        if !crate::stability::Stability::is_hurwitz(&sys.a) {
            return f64::INFINITY;
        }
        let slow = eigs.iter().map(|e| e.norm()).fold(f64::INFINITY, f64::min);
        let fast = eigs.iter().map(|e| e.norm()).fold(0.0, f64::max);
        let (low, high) = (slow * 1e-3, fast * 1e3);
        let count = num_freqs.clamp(200, 100_000);
        let mut freqs: Vec<f64> = (0..count)
            .map(|i| low * (high / low).powf(i as f64 / (count - 1) as f64))
            .chain(eigs.iter().flat_map(|e| [e.norm(), e.im.abs()]))
            .chain([0.0])
            .collect();
        freqs.sort_by(f64::total_cmp);
        let gain = |w| Self::max_singular_value_at_freq(sys, w);
        let gains: Vec<f64> = freqs.iter().map(|&w| gain(w)).collect();
        if gains.iter().any(|g| g.is_nan()) {
            return f64::NAN;
        }
        // The value at infinite frequency is the gain of D.
        let mut best = gains
            .iter()
            .cloned()
            .fold(largest_gain(&sys.d.map(Complex64::from)), f64::max);
        let mut peaks: Vec<usize> = (1..freqs.len() - 1)
            .filter(|&i| gains[i] >= gains[i - 1] && gains[i] >= gains[i + 1])
            .collect();
        peaks.sort_by(|&i, &j| gains[j].total_cmp(&gains[i]));
        for &i in peaks.iter().take(16) {
            let (mut a, mut b) = (freqs[i - 1], freqs[i + 1]);
            for _ in 0..80 {
                let third = (b - a) / 3.0;
                if gain(a + third) < gain(b - third) {
                    a += third;
                } else {
                    b -= third;
                }
            }
            best = best.max(gain(0.5 * (a + b)));
        }
        best
    }

    /// Largest singular value of C (jωI − A)⁻¹ B + D.
    pub fn max_singular_value_at_freq(sys: &StateSpace, omega: f64) -> f64 {
        if !sys.is_consistent() || !omega.is_finite() {
            return f64::NAN;
        }
        let n = sys.num_states();
        let resolvent = DMatrix::from_fn(n, n, |i, j| {
            let jw = if i == j { omega } else { 0.0 };
            Complex64::new(-sys.a[(i, j)], jw)
        });
        let Some(x) = resolvent.lu().solve(&sys.b.map(Complex64::from)) else {
            return f64::INFINITY;
        };
        largest_gain(&(sys.c.map(Complex64::from) * x + sys.d.map(Complex64::from)))
    }

    /// Compute the structured singular value (μ) upper bound.
    /// For robustness analysis under structured uncertainty.
    pub fn mu_upper_bound(sys: &StateSpace, num_freqs: usize) -> f64 {
        Self::h_inf_norm(sys, num_freqs)
    }

    /// Check if the H∞ norm is less than a given gamma (performance bound).
    pub fn satisfies_h_inf_bound(sys: &StateSpace, gamma: f64, num_freqs: usize) -> bool {
        Self::h_inf_norm(sys, num_freqs) < gamma
    }

    /// State feedback u = −K x for x' = Ax + Bu + w with z = [x; u], from the
    /// H∞ Riccati equation. Fails if the gain from w to z cannot be kept below γ.
    /// `closed_loop` in the result is that system from w to z.
    pub fn design(sys: &StateSpace, gamma: f64) -> Result<HInfResult, String> {
        let n = sys.num_states();
        let m = sys.num_inputs();
        if !sys.is_consistent() || !(gamma > 0.0 && gamma.is_finite()) {
            return Err("need a consistent system and a positive, finite gamma".into());
        }
        let identity = DMatrix::identity(n, n);
        let g = &sys.b * sys.b.transpose() - &identity / (gamma * gamma);
        let unreachable = || format!("no state feedback found for gamma = {gamma}");
        let p = crate::lqr::care(&sys.a, &g, &identity).ok_or_else(unreachable)?;
        if p.clone().cholesky().is_none() {
            return Err(unreachable());
        }
        let k = sys.b.transpose() * &p;
        let mut c = DMatrix::zeros(n + m, n);
        c.view_mut((0, 0), (n, n)).copy_from(&identity);
        c.view_mut((n, 0), (m, n)).copy_from(&(-&k));
        let cl = StateSpace {
            a: &sys.a - &sys.b * &k,
            b: identity,
            c,
            d: DMatrix::zeros(n + m, n),
        };
        let norm = Self::h_inf_norm(&cl, 200);
        if !(norm < gamma) {
            return Err(unreachable());
        }
        Ok(HInfResult {
            k,
            gamma,
            achieved_h_inf_norm: norm,
            closed_loop: cl,
        })
    }

    /// Norm of S = (I + L)⁻¹ at the plant input, L = K (sI − A)⁻¹ B.
    /// NaN if K does not fit, infinity if A − BK is not stable.
    pub fn sensitivity_norm(sys: &StateSpace, k: &DMatrix<f64>, num_freqs: usize) -> f64 {
        let Ok(mut cl) = sys.closed_loop(k) else {
            return f64::NAN;
        };
        cl.c = -k;
        cl.d = DMatrix::identity(sys.num_inputs(), sys.num_inputs());
        Self::h_inf_norm(&cl, num_freqs)
    }

    /// Norm of T = I − S. NaN and infinity as for `sensitivity_norm`.
    pub fn complementary_sensitivity_norm(
        sys: &StateSpace,
        k: &DMatrix<f64>,
        num_freqs: usize,
    ) -> f64 {
        let Ok(mut cl) = sys.closed_loop(k) else {
            return f64::NAN;
        };
        cl.c = k.clone();
        cl.d = DMatrix::zeros(sys.num_inputs(), sys.num_inputs());
        Self::h_inf_norm(&cl, num_freqs)
    }
}

/// Result of H∞ controller design.
#[derive(Debug, Clone)]
pub struct HInfResult {
    /// Controller gain K
    pub k: DMatrix<f64>,
    /// Design gamma (target H∞ bound)
    pub gamma: f64,
    /// Achieved H∞ norm of closed-loop system
    pub achieved_h_inf_norm: f64,
    /// Closed-loop system
    pub closed_loop: StateSpace,
}

fn largest_gain(m: &DMatrix<Complex64>) -> f64 {
    if m.is_empty() {
        return 0.0;
    }
    if m.iter().any(|x| !x.re.is_finite() || !x.im.is_finite()) {
        return f64::NAN;
    }
    match m.clone().try_svd(false, false, f64::EPSILON, 10_000) {
        Some(svd) => svd.singular_values.max(),
        None => f64::NAN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::dmatrix;

    fn stable_system() -> StateSpace {
        let a = dmatrix![-1.0, 0.0; 0.0, -2.0];
        let b = dmatrix![1.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        StateSpace::new(a, b, c, d).unwrap()
    }

    #[test]
    fn test_h_inf_norm_stable() {
        let sys = stable_system();
        let norm = HInfinity::h_inf_norm(&sys, 100);
        assert!(norm.is_finite());
        assert!(norm >= 0.0);
    }

    #[test]
    fn test_max_singular_value_dc() {
        let sys = stable_system();
        let sv = HInfinity::max_singular_value_at_freq(&sys, 0.001);
        assert!(sv >= 0.0);
    }

    #[test]
    fn test_h_inf_bound_satisfied() {
        let sys = stable_system();
        let norm = HInfinity::h_inf_norm(&sys, 100);
        // Stable system should have finite H∞ norm
        assert!(HInfinity::satisfies_h_inf_bound(&sys, norm + 1.0, 100));
    }

    #[test]
    fn test_h_inf_bound_not_satisfied() {
        let sys = stable_system();
        let norm = HInfinity::h_inf_norm(&sys, 100);
        assert!(!HInfinity::satisfies_h_inf_bound(&sys, norm * 0.1, 100));
    }

    #[test]
    fn test_h_inf_design() {
        let sys = stable_system();
        let result = HInfinity::design(&sys, 10.0);
        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.k.nrows(), 1);
        assert_eq!(result.k.ncols(), 2);
    }

    #[test]
    fn test_sensitivity_norm() {
        let sys = stable_system();
        let k = dmatrix![1.0, 1.0];
        let norm = HInfinity::sensitivity_norm(&sys, &k, 50);
        assert!(norm >= 0.0);
    }

    #[test]
    fn test_complementary_sensitivity() {
        let sys = stable_system();
        let k = dmatrix![1.0, 1.0];
        let norm = HInfinity::complementary_sensitivity_norm(&sys, &k, 50);
        assert!(norm >= 0.0);
    }

    #[test]
    fn test_mu_upper_bound() {
        let sys = stable_system();
        let mu = HInfinity::mu_upper_bound(&sys, 100);
        assert!(mu >= 0.0);
    }

    #[test]
    fn test_h_inf_1d_system() {
        let a = dmatrix![-1.0];
        let b = dmatrix![1.0];
        let c = dmatrix![1.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let norm = HInfinity::h_inf_norm(&sys, 100);
        // For G(s) = 1/(s+1), H∞ norm = 1
        assert!((norm - 1.0).abs() < 0.1);
    }
}
