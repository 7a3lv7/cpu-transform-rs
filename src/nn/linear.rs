//! 线性层（全连接层）

use crate::tensor::{Dtype, Tensor};
use crate::tensor::MatMul;
use ndarray::ArrayD;

/// 线性层：y = xW^T + b
#[derive(Debug, Clone)]
pub struct Linear {
    /// 权重矩阵 (out_features, in_features)
    pub weight: Tensor,
    /// 偏置向量 (out_features,)
    pub bias: Option<Tensor>,
    /// 输入特征数
    pub in_features: usize,
    /// 输出特征数
    pub out_features: usize,
}

impl Linear {
    /// 创建新的线性层
    pub fn new(in_features: usize, out_features: usize, bias: bool, dtype: Dtype) -> Self {
        let weight = Tensor::xavier(vec![out_features, in_features], dtype);
        let bias = if bias {
            Some(Tensor::zeros(vec![out_features], dtype))
        } else {
            None
        };

        Self {
            weight,
            bias,
            in_features,
            out_features,
        }
    }

    /// 从现有权重创建
    pub fn from_params(weight: Tensor, bias: Option<Tensor>) -> Self {
        let shape = weight.shape();
        assert_eq!(shape.len(), 2, "weight must be 2D");

        Self {
            in_features: shape[1],
            out_features: shape[0],
            weight,
            bias,
        }
    }

    /// 前向传播
    ///
    /// # 参数
    /// * `x` - 输入 tensor，形状为 (..., in_features)
    ///
    /// # 返回
    /// 输出 tensor，形状为 (..., out_features)
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let x_shape = x.shape();
        let ndim = x_shape.len();

        assert!(ndim >= 1, "input must have at least 1 dimension");
        assert_eq!(
            x_shape[ndim - 1],
            self.in_features,
            "input dimension mismatch: expected {}, got {}",
            self.in_features, x_shape[ndim - 1]
        );

        if ndim == 2 {
            // 简单情况：(batch, in_features) @ (out_features, in_features)^T
            // = (batch, in_features) @ (in_features, out_features)
            // = (batch, out_features)
            let output = x.matmul(&self.weight.transpose());

            if let Some(bias) = &self.bias {
                // 广播加法
                return add_bias_2d(&output, bias);
            }
            output
        } else if ndim == 3 {
            // (batch, seq_len, in_features)
            let (batch, seq_len, _) = (x_shape[0], x_shape[1], x_shape[2]);

            // 重塑为 (batch * seq_len, in_features)
            let x_2d = x.reshape(vec![batch * seq_len, self.in_features]);
            let out_2d = x_2d.matmul(&self.weight.transpose());

            if let Some(bias) = &self.bias {
                let with_bias = add_bias_2d(&out_2d, bias);
                return with_bias.reshape(vec![batch, seq_len, self.out_features]);
            }

            out_2d.reshape(vec![batch, seq_len, self.out_features])
        } else {
            todo!("Linear forward for ndim > 3");
        }
    }

    /// 设置权重
    pub fn set_weight(&mut self, weight: Tensor) {
        assert_eq!(weight.shape(), vec![self.out_features, self.in_features]);
        self.weight = weight;
    }

    /// 设置偏置
    pub fn set_bias(&mut self, bias: Tensor) {
        assert_eq!(bias.shape(), vec![self.out_features]);
        self.bias = Some(bias);
    }

    /// 获取梯度（用于训练）
    pub fn weight_grad(&self) -> Option<ArrayD<f32>> {
        self.weight.grad.clone()
    }

    pub fn bias_grad(&self) -> Option<ArrayD<f32>> {
        self.bias.as_ref().and_then(|b| b.grad.clone())
    }
}

/// 2D tensor 加偏置
fn add_bias_2d(x: &Tensor, bias: &Tensor) -> Tensor {
    let shape = x.shape();
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[1], bias.shape()[0]);

    let mut result = x.clone();
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            result.data[[i, j]] += bias.data[j];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_linear_2d() {
        let linear = Linear::new(3, 2, true, Dtype::F32);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Dtype::F32)
            .reshape(vec![2, 3]);

        let output = linear.forward(&x);
        assert_eq!(output.shape(), vec![2, 2]);
    }

    #[test]
    fn test_linear_3d() {
        let linear = Linear::new(4, 8, true, Dtype::F32);
        let x = Tensor::ones(vec![2, 3, 4], Dtype::F32);

        let output = linear.forward(&x);
        assert_eq!(output.shape(), vec![2, 3, 8]);
    }

    #[test]
    fn test_linear_no_bias() {
        let linear = Linear::new(3, 2, false, Dtype::F32);
        let x = Tensor::from_vec(vec![1.0, 0.0, 0.0], Dtype::F32)
            .reshape(vec![1, 3]);

        let output = linear.forward(&x);
        assert_eq!(output.shape(), vec![1, 2]);

        // 输出应该是权重的第一行
        assert_relative_eq!(output.data[[0, 0]], linear.weight.data[[0, 0]], epsilon = 1e-5);
        assert_relative_eq!(output.data[[0, 1]], linear.weight.data[[1, 0]], epsilon = 1e-5);
    }
}
