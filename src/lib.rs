//! # lau-control-theory-agents
//!
//! Classical and modern control theory for agents — stability, controllability,
//! observability, optimal control.
//!
//! This crate provides tools for designing agent controllers that are stable,
//! robust, and optimal using well-established control-theoretic principles.

// `!(a <= b)` is deliberate here: a NaN must fail the check.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod controllability;
pub mod h_infinity;
pub mod lqg;
pub mod lqr;
pub mod observability;
pub mod pid;
pub mod pole_placement;
pub mod pontryagin;
pub mod stability;
pub mod state_space;
pub mod transfer_function;

pub use controllability::Controllability;
pub use h_infinity::HInfinity;
pub use lqg::Lqg;
pub use lqr::Lqr;
pub use observability::Observability;
pub use pid::PidController;
pub use pole_placement::PolePlacement;
pub use pontryagin::Pontryagin;
pub use stability::Stability;
pub use state_space::StateSpace;
pub use transfer_function::TransferFunction;
