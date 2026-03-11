//! 归一化层：LayerNorm 和 RMSNorm

use crate::tensor::{Dtype, Tensor};

/// Layer Normalization
#[derive(Debug, Clone)]
pub struct LayerNorm {
    /// 归一化维度
    pub normalized_shape: usize,
    /// 缩放参数 gamma
    pub weight: Tensor,
    /// 偏移参数 beta
    pub bias: Tensor,
    /// 数值稳定性 epsilon
    pub eps: f32,
}

impl LayerNorm {
    /// 创建 LayerNorm
    pub fn new(normalized_shape: usize, eps: f32) -> Self {
        let weight = Tensor::ones(vec![normalized_shape], Dtype::F32);
        let bias = Tensor::zeros(vec![normalized_shape], Dtype::F32);

        Self {
            normalized_shape,
            weight,
            bias,
            eps,
        }
    }

    /// 从现有参数创建
    pub fn from_params(weight: Tensor, bias: Tensor, eps: f32) -> Self {
        let shape = weight.shape();
        assert_eq!(shape.len(), 1, "weight must be 1D");

        Self {
            normalized_shape: shape[0],
            weight,
            bias,
            eps,
        }
    }

    /// 前向传播
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let ndim = shape.len();

        assert!(
            shape[ndim - 1] == self.normalized_shape,
            "last dimension must match normalized_shape"
        );

        // 计算最后一维的均值和方差
        if ndim == 2 {
            let (batch, dim) = (shape[0], shape[1]);
            let mut result = x.clone();

            for i in 0..batch {
                // 计算均值
                let sum: f32 = (0..dim).map(|j| x.data[[i, j]]).sum();
                let mean = sum / dim as f32;

                // 计算方差
                let var: f32 = (0..dim)
                    .map(|j| {
                        let diff = x.data[[i, j]] - mean;
                        diff * diff
                    })
                    .sum();
                let var = var / dim as f32;

                // 归一化
                let std = (var + self.eps).sqrt();
                for j in 0..dim {
                    result.data[[i, j]] =
                        (x.data[[i, j]] - mean) / std * self.weight.data[j] + self.bias.data[j];
                }
            }

            result
        } else if ndim == 3 {
            let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
            let mut result = x.clone();

            for b in 0..batch {
                for s in 0..seq_len {
                    // 计算均值
                    let sum: f32 = (0..dim).map(|j| x.data[[b, s, j]]).sum();
                    let mean = sum / dim as f32;

                    // 计算方差
                    let var: f32 = (0..dim)
                        .map(|j| {
                            let diff = x.data[[b, s, j]] - mean;
                            diff * diff
                        })
                        .sum();
                    let var = var / dim as f32;

                    // 归一化
                    let std = (var + self.eps).sqrt();
                    for j in 0..dim {
                        result.data[[b, s, j]] =
                            (x.data[[b, s, j]] - mean) / std * self.weight.data[j] + self.bias.data[j];
                    }
                }
            }

            result
        } else {
            todo!("LayerNorm for ndim != 2, 3");
        }
    }
}

/// RMS Normalization (更稳定，LLaMA 使用)
#[derive(Debug, Clone)]
pub struct RMSNorm {
    /// 归一化维度
    pub normalized_shape: usize,
    /// 缩放参数
    pub weight: Tensor,
    /// 数值稳定性 epsilon
    pub eps: f32,
}

impl RMSNorm {
    /// 创建 RMSNorm
    pub fn new(normalized_shape: usize, eps: f32) -> Self {
        let weight = Tensor::ones(vec![normalized_shape], Dtype::F32);

        Self {
            normalized_shape,
            weight,
            eps,
        }
    }

    /// 从现有参数创建
    pub fn from_params(weight: Tensor, eps: f32) -> Self {
        let shape = weight.shape();
        assert_eq!(shape.len(), 1, "weight must be 1D");

        Self {
            normalized_shape: shape[0],
            weight,
            eps,
        }
    }

    /// 前向传播
    ///
    /// RMSNorm 公式：x / sqrt(mean(x²) + eps) * weight
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let ndim = shape.len();

        assert!(
            shape[ndim - 1] == self.normalized_shape,
            "last dimension must match normalized_shape"
        );

        if ndim == 2 {
            let (batch, dim) = (shape[0], shape[1]);
            let mut result = x.clone();

            for i in 0..batch {
                // 计算平方和
                let sum_sq: f32 = (0..dim).map(|j| x.data[[i, j]].powi(2)).sum();
                let rms = (sum_sq / dim as f32 + self.eps).sqrt();

                // 归一化并缩放
                for j in 0..dim {
                    result.data[[i, j]] = x.data[[i, j]] / rms * self.weight.data[j];
                }
            }

            result
        } else if ndim == 3 {
            let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
            let mut result = x.clone();

            for b in 0..batch {
                for s in 0..seq_len {
                    // 计算平方和
                    let sum_sq: f32 = (0..dim).map(|j| x.data[[b, s, j]].powi(2)).sum();
                    let rms = (sum_sq / dim as f32 + self.eps).sqrt();

                    // 归一化并缩放
                    for j in 0..dim {
                        result.data[[b, s, j]] = x.data[[b, s, j]] / rms * self.weight.data[j];
                    }
                }
            }

            result
        } else {
            todo!("RMSNorm for ndim != 2, 3");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_layer_norm_2d() {
        let ln = LayerNorm::new(4, 1e-5);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], Dtype::F32)
            .reshape(vec![2, 4]);

        let output = ln.forward(&x);
        assert_eq!(output.shape(), vec![2, 4]);

        // 验证归一化后均值为 0，方差为 1
        let mean0: f32 = (0..4).map(|j| output.data[[0, j]]).sum::<f32>() / 4.0;
        let mean1: f32 = (0..4).map(|j| output.data[[1, j]]).sum::<f32>() / 4.0;

        assert_relative_eq!(mean0, 0.0, epsilon = 1e-4);
        assert_relative_eq!(mean1, 0.0, epsilon = 1e-4);
    }

    #[test]
    fn test_layer_norm_3d() {
        let ln = LayerNorm::new(8, 1e-5);
        let x = Tensor::ones(vec![2, 3, 8], Dtype::F32);

        let output = ln.forward(&x);
        assert_eq!(output.shape(), vec![2, 3, 8]);
    }

    #[test]
    fn test_rms_norm_2d() {
        let rms = RMSNorm::new(4, 1e-5);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], Dtype::F32)
            .reshape(vec![2, 4]);

        let output = rms.forward(&x);
        assert_eq!(output.shape(), vec![2, 4]);
    }

    #[test]
    fn test_rms_norm_3d() {
        let rms = RMSNorm::new(8, 1e-5);
        let x = Tensor::ones(vec![2, 3, 8], Dtype::F32);

        let output = rms.forward(&x);
        assert_eq!(output.shape(), vec![2, 3, 8]);
    }

    #[test]
    fn test_rms_norm_preserves_rms() {
        let rms = RMSNorm::new(4, 1e-5);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Dtype::F32)
            .reshape(vec![1, 4]);

        let output = rms.forward(&x);

        // 验证输出 RMS 接近 1
        let sum_sq: f32 = (0..4).map(|j| output.data[[0, j]].powi(2)).sum();
        let out_rms = (sum_sq / 4.0_f32).sqrt();

        assert_relative_eq!(out_rms, 1.0, epsilon = 1e-3);
    }
}
