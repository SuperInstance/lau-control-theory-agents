//! State-space representation of agent dynamics: ẋ = Ax + Bu, y = Cx + Du

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// State-space representation of a linear time-invariant (LTI) system.
///
/// Models agent dynamics as:
/// - State equation: ẋ(t) = A·x(t) + B·u(t)
/// - Output equation: y(t) = C·x(t) + D·u(t)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSpace {
    /// State matrix A (n × n)
    pub a: DMatrix<f64>,
    /// Input matrix B (n × m)
    pub b: DMatrix<f64>,
    /// Output matrix C (p × n)
    pub c: DMatrix<f64>,
    /// Feedthrough matrix D (p × m)
    pub d: DMatrix<f64>,
}

impl StateSpace {
    /// Create a new state-space model from matrices A, B, C, D.
    pub fn new(
        a: DMatrix<f64>,
        b: DMatrix<f64>,
        c: DMatrix<f64>,
        d: DMatrix<f64>,
    ) -> Result<Self, String> {
        let n = a.nrows();
        let m = b.ncols();
        let p = c.nrows();
        if n == 0 || a.ncols() != n {
            return Err("A must be square (n × n), n at least 1".into());
        }
        if b.nrows() != n {
            return Err("B must have n rows".into());
        }
        if c.ncols() != n {
            return Err("C must have n columns".into());
        }
        if d.nrows() != p || d.ncols() != m {
            return Err("D must be p × m".into());
        }
        if [&a, &b, &c, &d]
            .iter()
            .any(|x| x.iter().any(|v| !v.is_finite()))
        {
            return Err("matrix entries must be finite".into());
        }
        Ok(Self { a, b, c, d })
    }

    /// Number of states.
    pub fn num_states(&self) -> usize {
        self.a.nrows()
    }

    /// Number of inputs.
    pub fn num_inputs(&self) -> usize {
        self.b.ncols()
    }

    /// Number of outputs.
    pub fn num_outputs(&self) -> usize {
        self.c.nrows()
    }

    /// Whether the public matrices still fit together (they can be changed after `new`).
    pub fn is_consistent(&self) -> bool {
        let n = self.a.nrows();
        n > 0
            && self.a.ncols() == n
            && self.b.nrows() == n
            && self.c.ncols() == n
            && self.d.shape() == (self.c.nrows(), self.b.ncols())
    }

    /// A x + B u. A vector or matrix of the wrong size gives NaN.
    pub fn state_derivative(&self, x: &DVector<f64>, u: &DVector<f64>) -> DVector<f64> {
        let n = self.num_states();
        if !self.is_consistent() || x.len() != n || u.len() != self.num_inputs() {
            return DVector::from_element(n, f64::NAN);
        }
        &self.a * x + &self.b * u
    }

    /// C x + D u. A vector or matrix of the wrong size gives NaN.
    pub fn output(&self, x: &DVector<f64>, u: &DVector<f64>) -> DVector<f64> {
        if !self.is_consistent() || x.len() != self.num_states() || u.len() != self.num_inputs() {
            return DVector::from_element(self.num_outputs(), f64::NAN);
        }
        &self.c * x + &self.d * u
    }

    /// Euler integration step.
    pub fn euler_step(&self, x: &DVector<f64>, u: &DVector<f64>, dt: f64) -> DVector<f64> {
        let dx = self.state_derivative(x, u);
        if x.len() != dx.len() {
            return dx;
        }
        x + dx.scale(dt)
    }

    /// Runge-Kutta 4th order integration step.
    pub fn rk4_step(&self, x: &DVector<f64>, u: &DVector<f64>, dt: f64) -> DVector<f64> {
        let k1 = self.state_derivative(x, u);
        if x.len() != k1.len() {
            return k1;
        }
        let k2 = self.state_derivative(&(x + k1.scale(dt / 2.0)), u);
        let k3 = self.state_derivative(&(x + k2.scale(dt / 2.0)), u);
        let k4 = self.state_derivative(&(x + k3.scale(dt)), u);
        x + (k1 + k2.scale(2.0) + k3.scale(2.0) + k4).scale(dt / 6.0)
    }

    /// Simulate the system for `steps` time steps using Euler integration.
    pub fn simulate_euler(
        &self,
        x0: &DVector<f64>,
        inputs: &[DVector<f64>],
        dt: f64,
    ) -> Vec<DVector<f64>> {
        let mut states = Vec::with_capacity(inputs.len() + 1);
        states.push(x0.clone());
        let mut x = x0.clone();
        for u in inputs {
            x = self.euler_step(&x, u, dt);
            states.push(x.clone());
        }
        states
    }

    /// Simulate the system for `steps` time steps using RK4 integration.
    pub fn simulate_rk4(
        &self,
        x0: &DVector<f64>,
        inputs: &[DVector<f64>],
        dt: f64,
    ) -> Vec<DVector<f64>> {
        let mut states = Vec::with_capacity(inputs.len() + 1);
        states.push(x0.clone());
        let mut x = x0.clone();
        for u in inputs {
            x = self.rk4_step(&x, u, dt);
            states.push(x.clone());
        }
        states
    }

    /// Eigenvalues of A; a single NaN if they cannot be computed.
    pub fn eigenvalues(&self) -> Vec<num_complex::Complex64> {
        eigenvalues(&self.a)
    }

    /// Matrix exponential e^(At) using Padé approximation (scaling and squaring).
    pub fn matrix_exp_at(&self, t: f64) -> DMatrix<f64> {
        let at = &self.a * t;
        matrix_exp(&at)
    }

    /// Zero-order-hold discretisation, from the exponential of [[A, B], [0, 0]] ts.
    pub fn discretize(&self, ts: f64) -> StateSpace {
        let (n, m) = (self.num_states(), self.num_inputs());
        let mut block = DMatrix::zeros(n + m, n + m);
        if self.is_consistent() {
            block.view_mut((0, 0), (n, n)).copy_from(&self.a);
            block.view_mut((0, n), (n, m)).copy_from(&self.b);
        } else {
            block.fill(f64::NAN);
        }
        let e = matrix_exp(&(block * ts));
        StateSpace {
            a: e.view((0, 0), (n, n)).into_owned(),
            b: e.view((0, n), (n, m)).into_owned(),
            c: self.c.clone(),
            d: self.d.clone(),
        }
    }

    /// State feedback u = r − K x: (A − BK, B, C − DK, D), with r the new input.
    pub fn closed_loop(&self, k: &DMatrix<f64>) -> Result<StateSpace, String> {
        if !self.is_consistent() || k.nrows() != self.num_inputs() || k.ncols() != self.num_states()
        {
            return Err("K must be m × n".into());
        }
        Ok(StateSpace {
            a: &self.a - &self.b * k,
            b: self.b.clone(),
            c: &self.c - &self.d * k,
            d: self.d.clone(),
        })
    }
}

/// Compute matrix exponential using scaling and squaring with Padé approximation.
pub fn matrix_exp(a: &DMatrix<f64>) -> DMatrix<f64> {
    let (n, cols) = a.shape();
    let norm = a.norm();
    if n != cols || !norm.is_finite() {
        return DMatrix::from_element(n, cols, f64::NAN);
    }
    let mut s = 0i32;
    while norm / 2.0_f64.powi(s) > 0.5 {
        s += 1;
    }
    let scaled = a.scale(2.0_f64.powi(-s));
    let mut exp = DMatrix::identity(n, n);
    let mut term = DMatrix::identity(n, n);
    for k in 1..=20 {
        term = &term * &scaled / k as f64;
        exp += &term;
    }
    for _ in 0..s {
        exp = &exp * &exp;
    }
    exp
}

/// Whether every eigenvalue is left of the imaginary axis by more than rounding
/// can explain. `scale` is the size of the numbers `a` was computed from. A matrix
/// within rounding of one with an eigenvalue on the axis is not called stable.
pub(crate) fn clearly_stable(a: &DMatrix<f64>, scale: f64) -> bool {
    let eigs = eigenvalues(a);
    if !eigs.iter().all(|e| e.re < 0.0) {
        return false;
    }
    let tolerance = 100.0 * a.nrows() as f64 * f64::EPSILON * scale;
    // Smallest singular value of A - jωI: how far A is from having the pole jω.
    // A repeated pole on the axis comes out of the eigenvalue solver well off it,
    // so ω = 0 is always tried.
    let near = eigs
        .iter()
        .filter(|e| e.im > 0.0 && -e.re <= 1e-4 * scale)
        .map(|e| e.im);
    near.chain([0.0]).all(|omega| {
        let shifted = DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| {
            let jw = if i == j { omega } else { 0.0 };
            num_complex::Complex64::new(a[(i, j)], -jw)
        });
        nalgebra::SVD::try_new(shifted, false, false, f64::EPSILON, 10_000)
            .is_some_and(|svd| svd.singular_values.min() > tolerance)
    })
}

/// Eigenvalues of a square matrix, or a single NaN when there is no answer
/// (not square, empty, not finite, or the iteration did not finish).
pub(crate) fn eigenvalues(a: &DMatrix<f64>) -> Vec<num_complex::Complex64> {
    let unknown = vec![num_complex::Complex64::new(f64::NAN, f64::NAN)];
    if a.is_empty() || !a.is_square() || a.iter().any(|x| !x.is_finite()) {
        return unknown;
    }
    // The Schur iteration does not finish on a zero matrix larger than 2 × 2.
    if a.iter().all(|&x| x == 0.0) {
        return vec![num_complex::Complex64::new(0.0, 0.0); a.nrows()];
    }
    match nalgebra::Schur::try_new(a.clone(), f64::EPSILON, 10_000) {
        Some(s) => s.complex_eigenvalues().iter().cloned().collect(),
        None => unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::{dmatrix, dvector};

    #[test]
    fn test_new_valid_system() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d);
        assert!(sys.is_ok());
        let sys = sys.unwrap();
        assert_eq!(sys.num_states(), 2);
        assert_eq!(sys.num_inputs(), 1);
        assert_eq!(sys.num_outputs(), 1);
    }

    #[test]
    fn test_new_invalid_a_not_square() {
        let a = DMatrix::zeros(2, 3);
        let b = DMatrix::zeros(2, 1);
        let c = DMatrix::zeros(1, 2);
        let d = DMatrix::zeros(1, 1);
        assert!(StateSpace::new(a, b, c, d).is_err());
    }

    #[test]
    fn test_new_invalid_b_rows() {
        let a = DMatrix::zeros(2, 2);
        let b = DMatrix::zeros(3, 1);
        let c = DMatrix::zeros(1, 2);
        let d = DMatrix::zeros(1, 1);
        assert!(StateSpace::new(a, b, c, d).is_err());
    }

    #[test]
    fn test_state_derivative() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let x = dvector![1.0, 0.0];
        let u = dvector![0.0];
        let dx = sys.state_derivative(&x, &u);
        assert_relative_eq!(dx[0], 0.0);
        assert_relative_eq!(dx[1], -2.0);
    }

    #[test]
    fn test_output() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let x = dvector![2.0, 3.0];
        let u = dvector![1.0];
        let y = sys.output(&x, &u);
        assert_relative_eq!(y[0], 2.0);
    }

    #[test]
    fn test_euler_step() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let x = dvector![1.0, 0.0];
        let u = dvector![0.0];
        let x_next = sys.euler_step(&x, &u, 0.01);
        assert_relative_eq!(x_next[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(x_next[1], -0.02, epsilon = 1e-6);
    }

    #[test]
    fn test_rk4_step() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let x = dvector![1.0, 0.0];
        let u = dvector![0.0];
        let x_next = sys.rk4_step(&x, &u, 0.01);
        // Should be close to Euler but slightly different
        assert_relative_eq!(x_next[0], 1.0, epsilon = 1e-3);
    }

    #[test]
    fn test_simulate_euler() {
        let a = dmatrix![0.0];
        let b = dmatrix![1.0];
        let c = dmatrix![1.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let x0 = dvector![0.0];
        let inputs: Vec<_> = (0..10).map(|_| dvector![1.0]).collect();
        let states = sys.simulate_euler(&x0, &inputs, 0.1);
        assert_eq!(states.len(), 11);
        assert_relative_eq!(states[10][0], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_simulate_rk4() {
        let a = dmatrix![0.0];
        let b = dmatrix![1.0];
        let c = dmatrix![1.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let x0 = dvector![0.0];
        let inputs: Vec<_> = (0..10).map(|_| dvector![1.0]).collect();
        let states = sys.simulate_rk4(&x0, &inputs, 0.1);
        assert_eq!(states.len(), 11);
        assert_relative_eq!(states[10][0], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_matrix_exp_zero() {
        let a = DMatrix::zeros(2, 2);
        let exp = matrix_exp(&a);
        assert_relative_eq!(exp[(0, 0)], 1.0);
        assert_relative_eq!(exp[(1, 1)], 1.0);
        assert_relative_eq!(exp[(0, 1)], 0.0);
    }

    #[test]
    fn test_matrix_exp_identity() {
        let a = dmatrix![1.0, 0.0; 0.0, 1.0];
        let exp = matrix_exp(&a);
        assert_relative_eq!(exp[(0, 0)], std::f64::consts::E, epsilon = 1e-6);
        assert_relative_eq!(exp[(1, 1)], std::f64::consts::E, epsilon = 1e-6);
    }

    #[test]
    fn test_discretize() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let dsys = sys.discretize(0.1);
        assert_eq!(dsys.num_states(), 2);
        assert_eq!(dsys.num_inputs(), 1);
    }

    #[test]
    fn test_closed_loop() {
        let a = dmatrix![0.0, 1.0; -2.0, -3.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let k = dmatrix![1.0, 1.0];
        let cl = sys.closed_loop(&k).unwrap();
        // A_cl = A - BK
        assert_relative_eq!(cl.a[(0, 0)], 0.0);
        assert_relative_eq!(cl.a[(0, 1)], 1.0);
        assert_relative_eq!(cl.a[(1, 0)], -3.0);
        assert_relative_eq!(cl.a[(1, 1)], -4.0);
    }

    #[test]
    fn test_eigenvalues() {
        let a = dmatrix![-1.0, 0.0; 0.0, -2.0];
        let b = dmatrix![0.0; 1.0];
        let c = dmatrix![1.0, 0.0];
        let d = dmatrix![0.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let eigs = sys.eigenvalues();
        assert_eq!(eigs.len(), 2);
    }

    #[test]
    fn test_feedthrough() {
        let a = DMatrix::zeros(1, 1);
        let b = dmatrix![0.0];
        let c = dmatrix![0.0];
        let d = dmatrix![2.0];
        let sys = StateSpace::new(a, b, c, d).unwrap();
        let x = dvector![0.0];
        let u = dvector![3.0];
        let y = sys.output(&x, &u);
        assert_relative_eq!(y[0], 6.0);
    }
}
