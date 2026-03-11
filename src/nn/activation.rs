//! 激活函数模块

use crate::tensor::{Dtype, Tensor};
use crate::tensor::ActivationFunctions;
use std::f32::consts::PI;

/// 激活函数类型
#[derive(Debug, Clone, Copy)]
pub enum ActivationType {
    ReLU,
    GELU,
    Sigmoid,
    Tanh,
    Swish,
    SiLU,
}

/// 激活函数层
#[derive(Debug, Clone)]
pub struct Activation {
    kind: ActivationType,
}

impl Activation {
    /// 创建激活函数
    pub fn new(kind: ActivationType) -> Self {
        Self { kind }
    }

    /// ReLU
    pub fn relu() -> Self {
        Self::new(ActivationType::ReLU)
    }

    /// GELU
    pub fn gelu() -> Self {
        Self::new(ActivationType::GELU)
    }

    /// Sigmoid
    pub fn sigmoid() -> Self {
        Self::new(ActivationType::Sigmoid)
    }

    /// Tanh
    pub fn tanh() -> Self {
        Self::new(ActivationType::Tanh)
    }

    /// Swish
    pub fn swish() -> Self {
        Self::new(ActivationType::Swish)
    }

    /// SiLU (同 Swish)
    pub fn silu() -> Self {
        Self::new(ActivationType::SiLU)
    }

    /// 前向传播
    pub fn forward(&self, x: &Tensor) -> Tensor {
        match self.kind {
            ActivationType::ReLU => x.relu(),
            ActivationType::GELU => x.gelu(),
            ActivationType::Sigmoid => x.sigmoid(),
            ActivationType::Tanh => x.tanh(),
            ActivationType::Swish | ActivationType::SiLU => x.swish(),
        }
    }
}

/// SwiGLU (Swish Gated Linear Unit) - LLaMA 使用
#[derive(Debug, Clone)]
pub struct SwiGLU {
    /// 隐藏层维度
    pub hidden_dim: usize,
}

impl SwiGLU {
    /// 创建 SwiGLU
    pub fn new(hidden_dim: usize) -> Self {
        Self { hidden_dim }
    }

    /// 前向传播
    pub fn forward(&self, gate: &Tensor, value: &Tensor) -> Tensor {
        let swish = gate.swish();
        &swish * value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relu_activation() {
        let relu = Activation::relu();
        let x = Tensor::from_vec(vec![-1.0, 0.0, 1.0, 2.0], Dtype::F32);

        let output = relu.forward(&x);
        assert_eq!(output.data[0], 0.0);
        assert_eq!(output.data[1], 0.0);
        assert_eq!(output.data[2], 1.0);
        assert_eq!(output.data[3], 2.0);
    }

    #[test]
    fn test_gelu_activation() {
        let gelu = Activation::gelu();
        let x = Tensor::from_vec(vec![0.0, 1.0, -1.0], Dtype::F32);

        let output = gelu.forward(&x);
        assert_eq!(output.data[0], 0.0);
        // GELU(1) ≈ 0.8412
        assert!(output.data[1] > 0.8 && output.data[1] < 0.9);
    }

    #[test]
    fn test_sigmoid_activation() {
        let sigmoid = Activation::sigmoid();
        let x = Tensor::from_vec(vec![0.0, 1.0, -1.0], Dtype::F32);

        let output = sigmoid.forward(&x);
        assert_eq!(output.data[0], 0.5);
        assert!(output.data[1] > 0.7);
        assert!(output.data[2] < 0.3);
    }

    #[test]
    fn test_swish_activation() {
        let swish = Activation::swish();
        let x = Tensor::from_vec(vec![0.0, 1.0, -1.0], Dtype::F32);

        let output = swish.forward(&x);
        assert_eq!(output.data[0], 0.0);
        // Swish(1) = 1 * sigmoid(1) ≈ 0.731
        assert!(output.data[1] > 0.7 && output.data[1] < 0.8);
    }

    #[test]
    fn test_swigl() {
        let swigl = SwiGLU::new(128);
        let gate = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Dtype::F32);
        let value = Tensor::from_vec(vec![1.0, 1.0, 1.0, 1.0], Dtype::F32);

        let output = swigl.forward(&gate, &value);
        assert_eq!(output.shape(), vec![4]);

        // 验证：Swish(gate) * value
        let swish_gate = gate.swish();
        for i in 0..4 {
            assert_eq!(output.data[i], swish_gate.data[i] * value.data[i]);
        }
    }
}
