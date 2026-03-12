//! 激活函数模块

use crate::tensor::Tensor;
use crate::tensor::ActivationFunctions;

#[cfg(test)]
use crate::tensor::Dtype;

/// 激活函数类型
#[derive(Debug, Clone, Copy)]
pub enum ActivationType {
    ReLU,
    GELU,
    Sigmoid,
    Tanh,
    Swish,
    SiLU,
    LeakyReLU,
    ELU,
    SELU,
    Softplus,
    Mish,
    GELUApprox,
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

    /// 近似 GELU (用于快速推理)
    pub fn gelu_approx() -> Self {
        Self::new(ActivationType::GELUApprox)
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

    /// Leaky ReLU
    pub fn leaky_relu() -> Self {
        Self::new(ActivationType::LeakyReLU)
    }

    /// ELU
    pub fn elu() -> Self {
        Self::new(ActivationType::ELU)
    }

    /// SELU
    pub fn selu() -> Self {
        Self::new(ActivationType::SELU)
    }

    /// Softplus
    pub fn softplus() -> Self {
        Self::new(ActivationType::Softplus)
    }

    /// Mish
    pub fn mish() -> Self {
        Self::new(ActivationType::Mish)
    }

    /// 前向传播
    pub fn forward(&self, x: &Tensor) -> Tensor {
        match self.kind {
            ActivationType::ReLU => x.relu(),
            ActivationType::GELU => x.gelu(),
            ActivationType::GELUApprox => x.gelu_approx(),
            ActivationType::Sigmoid => x.sigmoid(),
            ActivationType::Tanh => x.tanh(),
            ActivationType::Swish | ActivationType::SiLU => x.swish(),
            ActivationType::LeakyReLU => x.leaky_relu(0.01),
            ActivationType::ELU => x.elu(1.0),
            ActivationType::SELU => x.selu(),
            ActivationType::Softplus => x.softplus(),
            ActivationType::Mish => x.mish(),
        }
    }
}

/// SwiGLU (Swish Gated Linear Unit) - LLaMA 使用
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SwiGLU {
    /// 隐藏层维度
    pub hidden_dim: usize,
}

impl SwiGLU {
    /// 创建 SwiGLU
    #[allow(dead_code)]
    pub fn new(hidden_dim: usize) -> Self {
        Self { hidden_dim }
    }

    /// 前向传播
    #[allow(dead_code)]
    pub fn forward(&self, gate: &Tensor, value: &Tensor) -> Tensor {
        let swish = gate.swish();
        &swish * value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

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

    #[test]
    fn test_leaky_relu() {
        let leaky = Activation::leaky_relu();
        let x = Tensor::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], Dtype::F32);
        let output = leaky.forward(&x);

        assert_relative_eq!(output.data[0], -0.02, epsilon = 1e-5);
        assert_relative_eq!(output.data[1], -0.01, epsilon = 1e-5);
        assert_eq!(output.data[2], 0.0);
        assert_eq!(output.data[3], 1.0);
        assert_eq!(output.data[4], 2.0);
    }

    #[test]
    fn test_elu() {
        let elu = Activation::elu();
        let x = Tensor::from_vec(vec![-1.0, 0.0, 1.0], Dtype::F32);
        let output = elu.forward(&x);

        // ELU(-1) = alpha * (exp(-1) - 1) ≈ -0.632
        assert!(output.data[0] < -0.6 && output.data[0] > -0.7);
        assert_eq!(output.data[1], 0.0);
        assert_eq!(output.data[2], 1.0);
    }

    #[test]
    fn test_selu() {
        let selu = Activation::selu();
        let x = Tensor::from_vec(vec![-1.0, 0.0, 1.0], Dtype::F32);
        let output = selu.forward(&x);

        // SELU 应该产生自归一化效果
        assert!(output.data[0] < 0.0);
        assert_eq!(output.data[1], 0.0);
        assert!(output.data[2] > 1.0);
    }

    #[test]
    fn test_mish() {
        let mish = Activation::mish();
        let x = Tensor::from_vec(vec![-1.0, 0.0, 1.0], Dtype::F32);
        let output = mish.forward(&x);

        // Mish 是平滑的非单调函数
        assert!(output.data[0] < 0.0);
        assert_eq!(output.data[1], 0.0);
        assert!(output.data[2] > 0.0);
    }
}
