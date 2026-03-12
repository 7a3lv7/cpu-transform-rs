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
    /// 缓存输入（用于反向传播）
    cached_input: Option<Tensor>,
}

impl Linear {
    /// 创建新的线性层
    pub fn new(in_features: usize, out_features: usize, bias: bool, dtype: Dtype) -> Self {
        let weight = Tensor::xavier(vec![out_features, in_features], dtype);
        let bias_tensor = if bias {
            Some(Tensor::zeros(vec![out_features], dtype))
        } else {
            None
        };

        Self {
            weight,
            bias: bias_tensor,
            in_features,
            out_features,
            cached_input: None,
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
            cached_input: None,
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
            // 通用情况：支持任意维度
            // 输入形状：[..., in_features] -> 输出形状：[..., out_features]
            let in_features = x_shape[ndim - 1];
            let batch_size: usize = x_shape[..ndim - 1].iter().product();

            // 重塑为 2D 处理：(batch_size, in_features)
            let x_reshaped = x.reshape(vec![batch_size, in_features]);
            let out_reshaped = x_reshaped.matmul(&self.weight.transpose());

            if let Some(bias) = &self.bias {
                let with_bias = add_bias_2d(&out_reshaped, bias);
                // 恢复原始形状
                let mut output_shape = x_shape.clone();
                output_shape[ndim - 1] = self.out_features;
                return with_bias.reshape(output_shape);
            }

            // 恢复原始形状
            let mut output_shape = x_shape.clone();
            output_shape[ndim - 1] = self.out_features;
            out_reshaped.reshape(output_shape)
        }
    }

    /// 前向传播（缓存输入用于反向传播）
    pub fn forward_with_cache(&mut self, x: &Tensor) -> Tensor {
        self.cached_input = Some(x.clone());
        self.forward(x)
    }

    /// 反向传播
    ///
    /// # 参数
    /// * `grad_output` - 输出梯度，形状与 forward 输出相同
    ///
    /// # 返回
    /// (grad_input, grad_weight, grad_bias)
    pub fn backward(&self, grad_output: &Tensor) -> (Tensor, Tensor, Option<Tensor>) {
        let input = self.cached_input.as_ref()
            .expect("Linear: input not cached, call forward_with_cache first");

        let input_shape = input.shape();
        let ndim = input_shape.len();

        // 重塑为 2D 进行梯度计算
        let (input_2d, grad_2d, batch_size, original_shape) = if ndim == 2 {
            (input.clone(), grad_output.clone(), input_shape[0], input_shape.clone())
        } else if ndim == 3 {
            let (batch, seq_len, _) = (input_shape[0], input_shape[1], input_shape[2]);
            let input_2d = input.reshape(vec![batch * seq_len, self.in_features]);
            let grad_2d = grad_output.reshape(vec![batch * seq_len, self.out_features]);
            (input_2d, grad_2d, batch * seq_len, vec![batch, seq_len, self.in_features])
        } else {
            panic!("Linear backward unsupported for ndim > 3");
        };

        // grad_weight = grad_output^T @ input
        // (out_features, batch) @ (batch, in_features) = (out_features, in_features)
        let grad_weight = grad_2d.transpose().matmul(&input_2d);

        // grad_bias = sum(grad_output, dim=0)
        let grad_bias = if self.bias.is_some() {
            let mut bias_grad = Tensor::zeros(vec![self.out_features], Dtype::F32);
            for i in 0..batch_size {
                for j in 0..self.out_features {
                    bias_grad.data[j] += grad_2d.data[[i, j]];
                }
            }
            Some(bias_grad)
        } else {
            None
        };

        // grad_input = grad_output @ weight
        // (batch, out_features) @ (out_features, in_features) = (batch, in_features)
        let grad_input_2d = grad_2d.matmul(&self.weight);

        // 重塑回原始形状
        let grad_input = grad_input_2d.reshape(original_shape);

        (grad_input, grad_weight, grad_bias)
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
