//! Transfer functions: frequency-domain analysis (Laplace transform)

use nalgebra::DMatrix;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::fmt;

/// A transfer function represented as a ratio of polynomials in s.
///
/// H(s) = b_m s^m + ... + b_1 s + b_0
///        ----------------------------
///        a_n s^n + ... + a_1 s + a_0
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferFunction {
    /// Numerator coefficients [b_0, b_1, ..., b_m]
    pub numerator: Vec<f64>,
    /// Denominator coefficients [a_0, a_1, ..., a_n]
    pub denominator: Vec<f64>,
}

impl TransferFunction {
    /// Coefficients are in ascending powers of s.
    pub fn new(numerator: Vec<f64>, denominator: Vec<f64>) -> Result<Self, String> {
        if denominator.is_empty() {
            return Err("Denominator cannot be empty".into());
        }
        if denominator.iter().all(|&c| c == 0.0) {
            return Err("Denominator cannot be all zeros".into());
        }
        if numerator.iter().chain(&denominator).any(|c| !c.is_finite()) {
            return Err("Coefficients must be finite".into());
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }

    /// Create a gain transfer function: H(s) = K
    pub fn gain(k: f64) -> Self {
        Self {
            numerator: vec![k],
            denominator: vec![1.0],
        }
    }

    /// Create a first-order transfer function: H(s) = K / (τs + 1)
    pub fn first_order(k: f64, tau: f64) -> Result<Self, String> {
        if tau <= 0.0 {
            return Err("Time constant must be positive".into());
        }
        Ok(Self {
            numerator: vec![k],
            denominator: vec![1.0, tau],
        })
    }

    /// Create a second-order transfer function: H(s) = ω_n² / (s² + 2ζω_n s + ω_n²)
    pub fn second_order(wn: f64, zeta: f64) -> Result<Self, String> {
        if wn <= 0.0 {
            return Err("Natural frequency must be positive".into());
        }
        if zeta < 0.0 {
            return Err("Damping ratio must be non-negative".into());
        }
        Ok(Self {
            numerator: vec![wn * wn],
            denominator: vec![wn * wn, 2.0 * zeta * wn, 1.0],
        })
    }

    /// Create an integrator: H(s) = K/s
    pub fn integrator(k: f64) -> Self {
        Self {
            numerator: vec![k],
            denominator: vec![0.0, 1.0],
        }
    }

    /// Create a differentiator: H(s) = Ks
    pub fn differentiator(k: f64) -> Self {
        Self {
            numerator: vec![0.0, k],
            denominator: vec![1.0],
        }
    }

    /// Padé (n, n) approximation of e^(−ts); the order is capped at 10.
    pub fn delay(t: f64, order: usize) -> Self {
        if t <= 0.0 || order == 0 {
            return Self::gain(1.0);
        }
        let n = order.min(10);
        let mut den = vec![1.0];
        for k in 1..=n {
            den.push(den[k - 1] * t * (n - k + 1) as f64 / (k * (2 * n - k + 1)) as f64);
        }
        let num = den
            .iter()
            .enumerate()
            .map(|(k, &c)| if k % 2 == 0 { c } else { -c })
            .collect();
        Self {
            numerator: num,
            denominator: den,
        }
    }

    /// H(s). Infinite at a pole; NaN where both polynomials vanish.
    pub fn evaluate(&self, s: Complex64) -> Complex64 {
        let num = Self::eval_poly(&self.numerator, s);
        let den = Self::eval_poly(&self.denominator, s);
        if den == Complex64::new(0.0, 0.0) {
            let v = if num == den { f64::NAN } else { f64::INFINITY };
            Complex64::new(v, 0.0)
        } else {
            num / den
        }
    }

    /// Evaluate polynomial at complex point.
    fn eval_poly(coeffs: &[f64], s: Complex64) -> Complex64 {
        let mut result = Complex64::new(0.0, 0.0);
        let mut s_power = Complex64::new(1.0, 0.0);
        for &coeff in coeffs {
            result += coeff * s_power;
            s_power *= s;
        }
        result
    }

    /// Compute the frequency response for a range of frequencies.
    /// Returns (magnitude, phase) pairs.
    pub fn frequency_response(&self, frequencies: &[f64]) -> Vec<(f64, f64)> {
        frequencies
            .iter()
            .map(|&omega| {
                let s = Complex64::new(0.0, omega);
                let h = self.evaluate(s);
                (h.norm(), h.arg().to_degrees())
            })
            .collect()
    }

    /// Log-spaced response. At most 1,000,000 points; a range that is not
    /// positive and finite gives no points.
    pub fn bode(&self, freq_range: (f64, f64), num_points: usize) -> BodeData {
        let (f_min, f_max) = freq_range;
        let valid = f_min > 0.0 && f_max >= f_min && f_max.is_finite() && num_points <= 1_000_000;
        let frequencies: Vec<f64> = (0..if valid { num_points } else { 0 })
            .map(|i| {
                let t = i as f64 / num_points.saturating_sub(1).max(1) as f64;
                f_min * (f_max / f_min).powf(t)
            })
            .collect();
        let mut magnitudes_db = Vec::with_capacity(frequencies.len());
        let mut phases_deg = Vec::with_capacity(frequencies.len());
        for &omega in &frequencies {
            let h = self.evaluate(Complex64::new(0.0, omega));
            magnitudes_db.push(20.0 * h.norm().log10());
            phases_deg.push(h.arg().to_degrees());
        }
        BodeData {
            frequencies,
            magnitudes_db,
            phases_deg,
        }
    }

    /// Compute poles (roots of denominator).
    pub fn poles(&self) -> Vec<Complex64> {
        Self::find_roots(&self.denominator)
    }

    /// Compute zeros (roots of numerator).
    pub fn zeros(&self) -> Vec<Complex64> {
        Self::find_roots(&self.numerator)
    }

    /// Find roots of a polynomial using companion matrix eigenvalues.
    fn trimmed(coeffs: &[f64]) -> &[f64] {
        let len = coeffs.iter().rposition(|&c| c != 0.0).map_or(0, |i| i + 1);
        &coeffs[..len]
    }

    /// Roots of a polynomial in ascending powers; NaN if they are not known.
    fn find_roots(coeffs: &[f64]) -> Vec<Complex64> {
        let trimmed = Self::trimmed(coeffs);
        if trimmed.len() <= 1 {
            return vec![];
        }
        let n = trimmed.len() - 1;
        if n > 200 {
            return vec![Complex64::new(f64::NAN, f64::NAN)];
        }
        let mut companion = DMatrix::zeros(n, n);
        for i in 1..n {
            companion[(i, i - 1)] = 1.0;
        }
        for i in 0..n {
            companion[(0, i)] = -trimmed[n - 1 - i] / trimmed[n];
        }
        crate::state_space::eigenvalues(&companion)
    }

    /// Check if the transfer function is stable (all poles in left half-plane).
    pub fn is_stable(&self) -> bool {
        !Self::trimmed(&self.denominator).is_empty() && self.poles().iter().all(|p| p.re < 0.0)
    }

    /// Check if the transfer function is minimum phase (all zeros in LHP).
    pub fn is_minimum_phase(&self) -> bool {
        self.zeros().iter().all(|p| p.re < 0.0)
    }

    /// Get the system order (degree of denominator).
    pub fn order(&self) -> usize {
        Self::trimmed(&self.denominator).len().saturating_sub(1)
    }

    /// Get the DC gain (H(0)).
    pub fn dc_gain(&self) -> f64 {
        self.evaluate(Complex64::new(0.0, 0.0)).re
    }

    /// Series connection: H(s) = H1(s) * H2(s)
    pub fn series(&self, other: &TransferFunction) -> TransferFunction {
        let num = Self::convolve(&self.numerator, &other.numerator);
        let den = Self::convolve(&self.denominator, &other.denominator);
        TransferFunction {
            numerator: num,
            denominator: den,
        }
    }

    /// Parallel connection: H(s) = H1(s) + H2(s)
    pub fn parallel(&self, other: &TransferFunction) -> TransferFunction {
        let num1 = Self::convolve(&self.numerator, &other.denominator);
        let num2 = Self::convolve(&other.numerator, &self.denominator);
        TransferFunction {
            numerator: Self::add(&num1, &num2),
            denominator: Self::convolve(&self.denominator, &other.denominator),
        }
    }

    /// H / (1 + H).
    pub fn unity_feedback(&self) -> TransferFunction {
        TransferFunction {
            numerator: self.numerator.clone(),
            denominator: Self::add(&self.denominator, &self.numerator),
        }
    }

    /// Unity feedback around the controller and plant in series: GC / (1 + GC).
    pub fn feedback_with(&self, controller: &TransferFunction) -> TransferFunction {
        let open_loop = self.series(controller);
        open_loop.unity_feedback()
    }

    /// Convolve two polynomials.
    fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
        if a.is_empty() || b.is_empty() {
            return vec![];
        }
        let mut result = vec![0.0; a.len() + b.len() - 1];
        for i in 0..a.len() {
            for j in 0..b.len() {
                result[i + j] += a[i] * b[j];
            }
        }
        result
    }

    /// Pad vector to given length with zeros.
    fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
        (0..a.len().max(b.len()))
            .map(|i| a.get(i).unwrap_or(&0.0) + b.get(i).unwrap_or(&0.0))
            .collect()
    }

    /// Controllable canonical form. An improper transfer function (or one of
    /// order above 200) has no such form; its D is then NaN.
    pub fn to_state_space(&self) -> crate::state_space::StateSpace {
        let den = Self::trimmed(&self.denominator);
        let num = Self::trimmed(&self.numerator);
        let n = den.len().saturating_sub(1);
        let proper = !den.is_empty() && n <= 200 && num.len() <= den.len();
        let size = if proper { n.max(1) } else { 1 };
        let mut a = DMatrix::zeros(size, size);
        let mut b = DMatrix::zeros(size, 1);
        let mut c = DMatrix::zeros(1, size);
        let mut d = DMatrix::from_element(1, 1, f64::NAN);
        if proper {
            let leading = den[n];
            let get = |i: usize| num.get(i).copied().unwrap_or(0.0) / leading;
            d[(0, 0)] = get(n);
            if n > 0 {
                b[(0, 0)] = 1.0;
                for i in 1..n {
                    a[(i, i - 1)] = 1.0;
                }
                for i in 0..n {
                    a[(0, i)] = -den[n - 1 - i] / leading;
                    c[(0, i)] = get(n - 1 - i) - den[n - 1 - i] / leading * get(n);
                }
            }
        }
        crate::state_space::StateSpace { a, b, c, d }
    }

    /// Unit step response. No points for a time step that is not positive and
    /// finite, or for more than 1,000,000 steps.
    pub fn step_response(&self, t_end: f64, dt: f64) -> Vec<(f64, f64)> {
        let Some(n_steps) = step_count(t_end, dt) else {
            return vec![];
        };
        let ss = self.to_state_space();
        let u = nalgebra::dvector![1.0];
        let mut x = nalgebra::DVector::zeros(ss.num_states());
        let mut result = Vec::new();
        for i in 0..=n_steps {
            result.push((i as f64 * dt, ss.output(&x, &u)[0]));
            x = ss.rk4_step(&x, &u, dt);
        }
        result
    }

    /// C e^(At) B, the impulse response without the D δ(t) term.
    pub fn impulse_response(&self, t_end: f64, dt: f64) -> Vec<(f64, f64)> {
        let Some(n_steps) = step_count(t_end, dt) else {
            return vec![];
        };
        let ss = self.to_state_space();
        let u = nalgebra::dvector![0.0];
        let mut x = ss.b.column(0).into_owned();
        let mut result = Vec::new();
        for i in 0..=n_steps {
            result.push((i as f64 * dt, ss.output(&x, &u)[0]));
            x = ss.rk4_step(&x, &u, dt);
        }
        result
    }
}

impl fmt::Display for TransferFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "H(s) = [")?;
        for (i, &c) in self.numerator.iter().enumerate() {
            if i > 0 {
                write!(f, " + ")?;
            }
            if i == 0 {
                write!(f, "{:.4}", c)?;
            } else if i == 1 {
                write!(f, "{:.4}s", c)?;
            } else {
                write!(f, "{:.4}s^{}", c, i)?;
            }
        }
        write!(f, "] / [")?;
        for (i, &c) in self.denominator.iter().enumerate() {
            if i > 0 {
                write!(f, " + ")?;
            }
            if i == 0 {
                write!(f, "{:.4}", c)?;
            } else if i == 1 {
                write!(f, "{:.4}s", c)?;
            } else {
                write!(f, "{:.4}s^{}", c, i)?;
            }
        }
        write!(f, "]")
    }
}

/// Bode plot data.
#[derive(Debug, Clone)]
pub struct BodeData {
    pub frequencies: Vec<f64>,
    pub magnitudes_db: Vec<f64>,
    pub phases_deg: Vec<f64>,
}

/// Number of steps of size `dt` up to `t_end`, if it is a usable number.
pub(crate) fn step_count(t_end: f64, dt: f64) -> Option<usize> {
    let steps = t_end / dt;
    (dt > 0.0 && (0.0..=1_000_000.0).contains(&steps)).then_some((steps + 1e-9) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_gain_tf() {
        let tf = TransferFunction::gain(5.0);
        assert_relative_eq!(tf.dc_gain(), 5.0);
        assert_eq!(tf.order(), 0);
    }

    #[test]
    fn test_first_order() {
        let tf = TransferFunction::first_order(1.0, 1.0).unwrap();
        assert_relative_eq!(tf.dc_gain(), 1.0);
        assert_eq!(tf.order(), 1);
    }

    #[test]
    fn test_second_order() {
        let tf = TransferFunction::second_order(1.0, 0.5).unwrap();
        assert_relative_eq!(tf.dc_gain(), 1.0);
        assert_eq!(tf.order(), 2);
    }

    #[test]
    fn test_evaluate_dc() {
        let tf = TransferFunction::first_order(2.0, 1.0).unwrap();
        let h = tf.evaluate(Complex64::new(0.0, 0.0));
        assert_relative_eq!(h.re, 2.0);
    }

    #[test]
    fn test_evaluate_high_freq() {
        let tf = TransferFunction::first_order(1.0, 1.0).unwrap();
        let h = tf.evaluate(Complex64::new(0.0, 1000.0));
        assert!(h.norm() < 0.01);
    }

    #[test]
    fn test_poles() {
        let tf = TransferFunction::first_order(1.0, 1.0).unwrap();
        let poles = tf.poles();
        assert_eq!(poles.len(), 1);
        assert_relative_eq!(poles[0].re, -1.0, epsilon = 0.01);
    }

    #[test]
    fn test_zeros() {
        let tf = TransferFunction::new(vec![1.0, 1.0], vec![1.0, 2.0]).unwrap(); // (s+1)/(s+2)
        let zeros = tf.zeros();
        assert_eq!(zeros.len(), 1);
        assert_relative_eq!(zeros[0].re, -1.0, epsilon = 0.01);
    }

    #[test]
    fn test_is_stable() {
        let tf = TransferFunction::first_order(1.0, 1.0).unwrap();
        assert!(tf.is_stable());
    }

    #[test]
    fn test_is_not_stable() {
        let tf = TransferFunction::new(vec![1.0], vec![1.0, -1.0]).unwrap(); // 1/(s-1)
        assert!(!tf.is_stable());
    }

    #[test]
    fn test_minimum_phase() {
        let tf = TransferFunction::new(vec![1.0, 1.0], vec![1.0, 2.0, 1.0]).unwrap();
        assert!(tf.is_minimum_phase());
    }

    #[test]
    fn test_series() {
        let h1 = TransferFunction::gain(2.0);
        let h2 = TransferFunction::gain(3.0);
        let h = h1.series(&h2);
        assert_relative_eq!(h.dc_gain(), 6.0);
    }

    #[test]
    fn test_parallel() {
        let h1 = TransferFunction::gain(2.0);
        let h2 = TransferFunction::gain(3.0);
        let h = h1.parallel(&h2);
        assert_relative_eq!(h.dc_gain(), 5.0);
    }

    #[test]
    fn test_unity_feedback() {
        let tf = TransferFunction::gain(9.0);
        let cl = tf.unity_feedback();
        assert_relative_eq!(cl.dc_gain(), 0.9, epsilon = 0.01);
    }

    #[test]
    fn test_bode() {
        let tf = TransferFunction::first_order(1.0, 1.0).unwrap();
        let bode = tf.bode((0.01, 100.0), 50);
        assert_eq!(bode.frequencies.len(), 50);
        assert_eq!(bode.magnitudes_db.len(), 50);
        assert_eq!(bode.phases_deg.len(), 50);
    }

    #[test]
    fn test_step_response() {
        let tf = TransferFunction::first_order(1.0, 0.1).unwrap();
        let resp = tf.step_response(1.0, 0.01);
        assert!(!resp.is_empty());
        // Final value should approach DC gain = 1.0
        assert_relative_eq!(resp.last().unwrap().1, 1.0, epsilon = 0.01);
    }

    #[test]
    fn test_impulse_response() {
        let tf = TransferFunction::first_order(1.0, 0.5).unwrap();
        let resp = tf.impulse_response(2.0, 0.01);
        assert!(!resp.is_empty());
    }

    #[test]
    fn test_integrator() {
        let tf = TransferFunction::integrator(1.0);
        assert_eq!(tf.order(), 1);
        assert!(!tf.is_stable()); // pole at s=0
    }

    #[test]
    fn test_differentiator() {
        let tf = TransferFunction::differentiator(1.0);
        let h = tf.evaluate(Complex64::new(0.0, 1.0));
        assert_relative_eq!(h.im, 1.0);
    }

    #[test]
    fn test_delay() {
        let tf = TransferFunction::delay(1.0, 1);
        assert_eq!(tf.order(), 1);
    }

    #[test]
    fn test_to_state_space() {
        let tf = TransferFunction::second_order(1.0, 0.7).unwrap();
        let ss = tf.to_state_space();
        assert_eq!(ss.num_states(), 2);
    }

    #[test]
    fn test_display() {
        let tf = TransferFunction::first_order(1.0, 1.0).unwrap();
        let s = format!("{}", tf);
        assert!(s.contains("H(s)"));
    }

    #[test]
    fn test_second_order_poles() {
        let tf = TransferFunction::second_order(1.0, 0.5).unwrap();
        let poles = tf.poles();
        assert_eq!(poles.len(), 2);
        // All poles should have negative real parts
        for p in &poles {
            assert!(p.re < 0.0);
        }
    }

    #[test]
    fn test_frequency_response() {
        let tf = TransferFunction::first_order(1.0, 1.0).unwrap();
        let resp = tf.frequency_response(&[0.1, 1.0, 10.0]);
        assert_eq!(resp.len(), 3);
        // Magnitude should decrease with frequency for first-order
        assert!(resp[0].0 > resp[1].0);
        assert!(resp[1].0 > resp[2].0);
    }
}
