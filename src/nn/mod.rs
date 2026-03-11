//! 神经网络层模块

mod linear;
mod embedding;
mod layernorm;
mod activation;

pub use linear::Linear;
pub use embedding::Embedding;
pub use layernorm::{LayerNorm, RMSNorm};
pub use activation::Activation;

// 重新导出 tensor traits
pub use crate::tensor::{ActivationFunctions, MatMul, TensorOps, LinearAlgebra};
