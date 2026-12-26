use lau_control_theory_agents::*;
use nalgebra::{dmatrix, dvector, DMatrix};
use num_complex::Complex64;

fn scalar(a: f64) -> StateSpace {
    StateSpace::new(dmatrix![a], dmatrix![1.0], dmatrix![1.0], dmatrix![0.0]).unwrap()
}

fn chain() -> StateSpace {
    StateSpace::new(
        dmatrix![0.0, 1.0; 0.0, 0.0],
        dmatrix![0.0; 1.0],
        dmatrix![1.0, 0.0],
        dmatrix![0.0],
    )
    .unwrap()
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}

#[test]
fn scalar_lqr_matches_the_quadratic_formula() {
    // P = a + sqrt(a^2 + 1) for b = q = r = 1.
    for a in [-30.0, -2.0, 0.0, 1.0, 7.0] {
        let p = Lqr::solve(&scalar(a), &dmatrix![1.0], &dmatrix![1.0]).unwrap();
        close(p.p[(0, 0)], a + f64::sqrt(a * a + 1.0), 1e-8);
    }
}

#[test]
fn lqr_solves_random_riccati_equations() {
    let mut seed = 7u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0
    };
    for _ in 0..50 {
        let a = DMatrix::from_fn(3, 3, |_, _| next());
        let b = DMatrix::from_fn(3, 2, |_, _| next());
        let sys = StateSpace::new(
            a.clone(),
            b.clone(),
            DMatrix::identity(3, 3),
            DMatrix::zeros(3, 2),
        )
        .unwrap();
        let (q, r) = (DMatrix::identity(3, 3), DMatrix::identity(2, 2));
        let s = Lqr::solve(&sys, &q, &r).unwrap();
        let residual = a.transpose() * &s.p + &s.p * &a - &s.p * &b * b.transpose() * &s.p + q;
        assert!(residual.norm() < 1e-6 * (1.0 + s.p.norm().powi(2)));
        assert!(Stability::is_hurwitz(&s.a_cl));
    }
}

#[test]
fn polynomials_feedback_and_roots() {
    let g = TransferFunction::new(vec![1.0], vec![1.0, 1.0]).unwrap();
    close(g.unity_feedback().dc_gain(), 0.5, 1e-12);
    assert_eq!(g.unity_feedback().denominator, vec![2.0, 1.0]);
    let h = TransferFunction::second_order(2.0, 0.25).unwrap();
    for p in h.poles() {
        close(p.re, -0.5, 1e-9);
        close(p.im.abs(), f64::sqrt(3.75), 1e-9);
    }
    for e in h.to_state_space().eigenvalues() {
        close(e.re, -0.5, 1e-9);
    }
}

#[test]
fn complex_poles_are_placed() {
    let poles = [Complex64::new(-1.0, 2.0), Complex64::new(-1.0, -2.0)];
    for k in [
        PolePlacement::ackermann(&chain(), &poles).unwrap(),
        PolePlacement::bass_gura(&chain(), &poles).unwrap(),
    ] {
        close(k[(0, 0)], 5.0, 1e-9);
        close(k[(0, 1)], 2.0, 1e-9);
    }
}

#[test]
fn closed_loop_keeps_its_input_and_norms_find_resonances() {
    let cl = scalar(-1.0).closed_loop(&dmatrix![1.0]).unwrap();
    close(HInfinity::h_inf_norm(&cl, 200), 0.5, 1e-6);
    let sys = TransferFunction::second_order(0.2, 0.01)
        .unwrap()
        .to_state_space();
    let exact = 1.0 / (0.02 * f64::sqrt(1.0 - 0.0001));
    close(HInfinity::h_inf_norm(&sys, 200), exact, 1e-4);
}

#[test]
fn slow_gramians_and_tall_observability() {
    let w = Controllability::controllability_gramian(&scalar(-0.1));
    close(w[(0, 0)], 5.0, 1e-8);
    let sys = StateSpace::new(
        dmatrix![-1.0],
        dmatrix![1.0],
        dmatrix![1.0; 2.0],
        dmatrix![0.0; 0.0],
    )
    .unwrap();
    assert!(Observability::is_observable(&sys));
}

#[test]
fn margins_are_not_invented() {
    let (gain, phase) = Stability::stability_margins(&chain());
    assert!(gain.is_nan() && phase.is_nan());
}

#[test]
fn minimum_time_reaches_the_target() {
    let r = Pontryagin::solve_minimum_time(&chain(), 1.0, &dvector![1.0, 0.0], 0.03, 1000).unwrap();
    close(r.t_final, 2.0, 1e-12);
    let end = r.states.last().unwrap();
    close(end[0], 1.0, 1e-9);
    close(end[1], 0.0, 1e-9);
}

/// Q diag(..) Q^-1 for an upper-triangular-times-rotation Q, so that the zero
/// eigenvalue is only zero up to rounding.
fn skewed(d: &DMatrix<f64>, seed: u64) -> (DMatrix<f64>, DMatrix<f64>) {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let n = d.nrows();
    let q = DMatrix::from_fn(n, n, |_, _| next()).qr().q();
    let u = DMatrix::from_fn(n, n, |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Less => next(),
        std::cmp::Ordering::Equal => 1.0,
        std::cmp::Ordering::Greater => 0.0,
    });
    let t = q * u;
    let a = &t * d * t.clone().try_inverse().unwrap();
    (a, t)
}

#[test]
fn a_mode_on_the_boundary_is_never_called_stable() {
    let zero = dmatrix![0.0, 0.0, 0.0; 0.0, -1.0, 0.0; 0.0, 0.0, -2.0];
    let spin = dmatrix![0.0, 2.0, 0.0; -2.0, 0.0, 0.0; 0.0, 0.0, -1.0];
    let jordan = dmatrix![0.0, 1.0, 0.0; 0.0, 0.0, 0.0; 0.0, 0.0, -1.0];
    for d in [zero, spin, jordan] {
        for seed in 1..60 {
            let (a, t) = skewed(&d, seed);
            assert!(!Stability::is_hurwitz(&a), "seed {seed} {a}");
            // Only the last, stable mode can be driven.
            let b = &t * dmatrix![0.0; 0.0; 1.0];
            let sys =
                StateSpace::new(a, b, DMatrix::identity(3, 3), dmatrix![0.0; 0.0; 0.0]).unwrap();
            let q = DMatrix::identity(3, 3);
            assert!(Lqr::solve(&sys, &q, &dmatrix![1.0]).is_err(), "seed {seed}");
            assert!(Controllability::controllability_gramian(&sys)[(0, 0)].is_nan());
        }
    }
}

#[test]
fn bibo_looks_past_rounding_noise() {
    let bibo = |a: DMatrix<f64>, b: DMatrix<f64>, c: DMatrix<f64>| {
        let d = DMatrix::zeros(c.nrows(), b.ncols());
        Stability::is_bibo_stable(&StateSpace::new(a, b, c, d).unwrap())
    };
    // G(s) = 0: the only reachable mode is never seen.
    let zero = DMatrix::zeros(2, 2);
    assert!(bibo(zero, dmatrix![1.0; 1.0], dmatrix![1.0, -1.0]));
    // G(s) = 1/s.
    let a = dmatrix![2.0, -2.0; 0.0, 0.0];
    assert!(!bibo(a, dmatrix![1.0; 1.0], dmatrix![1.0, 0.0]));
}

#[test]
fn rank_deficient_reachability_is_read_correctly() {
    // b is an eigenvector with eigenvalue -2, so G(s) = 1 / (s + 2) although
    // the matrix A itself has an unstable eigenvalue.
    let sys = StateSpace::new(
        dmatrix![1.0, 3.0, 3.0; 0.0, -2.0, 0.0; 0.0, 0.0, -2.0],
        dmatrix![-1.0; 0.0; 1.0],
        dmatrix![0.0, 1.0, 1.0],
        dmatrix![0.0],
    )
    .unwrap();
    assert!(Stability::is_bibo_stable(&sys));
}

#[test]
fn integrators_with_no_coupling_have_eigenvalues() {
    for n in 1..6 {
        let a = DMatrix::zeros(n, n);
        assert!(Stability::is_lyapunov_stable(&a), "{n}");
        assert!(!Stability::is_hurwitz(&a), "{n}");
    }
}
