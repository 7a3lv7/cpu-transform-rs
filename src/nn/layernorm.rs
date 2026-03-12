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
    /// 缓存的输入（用于反向传播）
    cached_input: Option<Tensor>,
    /// 缓存的均值（用于反向传播）
    cached_mean: Option<Vec<f32>>,
    /// 缓存的标准差（用于反向传播）
    cached_std: Option<Vec<f32>>,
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
            cached_input: None,
            cached_mean: None,
            cached_std: None,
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
            cached_input: None,
            cached_mean: None,
            cached_std: None,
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
            let mut means = vec![0.0_f32; batch];
            let mut stds = vec![0.0_f32; batch];

            for i in 0..batch {
                // 计算均值
                let sum: f32 = (0..dim).map(|j| x.data[[i, j]]).sum();
                let mean = sum / dim as f32;
                means[i] = mean;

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
                stds[i] = std;
                for j in 0..dim {
                    result.data[[i, j]] =
                        (x.data[[i, j]] - mean) / std * self.weight.data[j] + self.bias.data[j];
                }
            }

            result
        } else if ndim == 3 {
            let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
            let mut result = x.clone();
            let mut means = vec![0.0_f32; batch * seq_len];
            let mut stds = vec![0.0_f32; batch * seq_len];

            for b in 0..batch {
                for s in 0..seq_len {
                    let idx = b * seq_len + s;
                    // 计算均值
                    let sum: f32 = (0..dim).map(|j| x.data[[b, s, j]]).sum();
                    let mean = sum / dim as f32;
                    means[idx] = mean;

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
                    stds[idx] = std;
                    for j in 0..dim {
                        result.data[[b, s, j]] =
                            (x.data[[b, s, j]] - mean) / std * self.weight.data[j] + self.bias.data[j];
                    }
                }
            }

            result
        } else {
            // 通用情况：支持任意维度
            // 将最后 1 维视为 normalized_shape，其他维度视为 batch 维度
            let dim = shape[shape.len() - 1];
            let batch_size: usize = shape[..shape.len() - 1].iter().product();

            // 重塑为 2D 处理：(batch_size, dim)
            let x_reshaped = x.reshape(vec![batch_size, dim]);
            let mut result_reshaped = x_reshaped.clone();
            let mut means = vec![0.0_f32; batch_size];
            let mut stds = vec![0.0_f32; batch_size];

            for i in 0..batch_size {
                // 计算均值
                let sum: f32 = (0..dim).map(|j| x_reshaped.data[[i, j]]).sum();
                let mean = sum / dim as f32;
                means[i] = mean;

                // 计算方差
                let var: f32 = (0..dim)
                    .map(|j| {
                        let diff = x_reshaped.data[[i, j]] - mean;
                        diff * diff
                    })
                    .sum();
                let var = var / dim as f32;

                // 归一化
                let std = (var + self.eps).sqrt();
                stds[i] = std;
                for j in 0..dim {
                    result_reshaped.data[[i, j]] =
                        (x_reshaped.data[[i, j]] - mean) / std * self.weight.data[j] + self.bias.data[j];
                }
            }

            // 恢复原始形状
            result_reshaped.reshape(shape.clone())
        }
    }

    /// 前向传播（缓存输入用于反向传播）
    pub fn forward_with_cache(&mut self, x: &Tensor) -> Tensor {
        let output = self.forward(x);

        // 缓存输入、均值、标准差
        self.cached_input = Some(x.clone());

        // 重新计算均值和标准差用于缓存
        let shape = x.shape();
        let ndim = shape.len();

        if ndim == 2 {
            let (batch, dim) = (shape[0], shape[1]);
            let mut means = vec![0.0_f32; batch];
            let mut stds = vec![0.0_f32; batch];

            for i in 0..batch {
                let sum: f32 = (0..dim).map(|j| x.data[[i, j]]).sum();
                let mean = sum / dim as f32;
                let var: f32 = (0..dim).map(|j| {
                    let diff = x.data[[i, j]] - mean;
                    diff * diff
                }).sum();
                means[i] = mean;
                stds[i] = ((var / dim as f32) + self.eps).sqrt();
            }
            self.cached_mean = Some(means);
            self.cached_std = Some(stds);
        } else if ndim == 3 {
            let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
            let mut means = vec![0.0_f32; batch * seq_len];
            let mut stds = vec![0.0_f32; batch * seq_len];

            for b in 0..batch {
                for s in 0..seq_len {
                    let idx = b * seq_len + s;
                    let sum: f32 = (0..dim).map(|j| x.data[[b, s, j]]).sum();
                    let mean = sum / dim as f32;
                    let var: f32 = (0..dim).map(|j| {
                        let diff = x.data[[b, s, j]] - mean;
                        diff * diff
                    }).sum();
                    means[idx] = mean;
                    stds[idx] = ((var / dim as f32) + self.eps).sqrt();
                }
            }
            self.cached_mean = Some(means);
            self.cached_std = Some(stds);
        }

        output
    }

    /// 反向传播
    ///
    /// # 参数
    /// * `grad_output` - 输出梯度
    ///
    /// # 返回
    /// (grad_input, grad_weight, grad_bias)
    pub fn backward(&self, grad_output: &Tensor) -> (Tensor, Tensor, Tensor) {
        let input = self.cached_input.as_ref()
            .expect("LayerNorm: input not cached, call forward_with_cache first");
        let means = self.cached_mean.as_ref()
            .expect("LayerNorm: mean not cached");
        let stds = self.cached_std.as_ref()
            .expect("LayerNorm: std not cached");

        let shape = input.shape();
        let ndim = shape.len();
        let dim = self.normalized_shape;

        let mut grad_input = Tensor::zeros(shape.clone(), input.dtype);
        let mut grad_weight = Tensor::zeros(vec![dim], input.dtype);
        let mut grad_bias = Tensor::zeros(vec![dim], input.dtype);

        if ndim == 2 {
            let (batch, _) = (shape[0], shape[1]);

            for i in 0..batch {
                let mean = means[i];
                let std = stds[i];

                for j in 0..dim {
                    let x_normalized = (input.data[[i, j]] - mean) / std;
                    let grad_out = grad_output.data[[i, j]];

                    // 梯度累积到 weight 和 bias
                    grad_weight.data[j] += grad_out * x_normalized;
                    grad_bias.data[j] += grad_out;

                    // LayerNorm 反向传播公式
                    // d_input = (d_out * weight - mean(d_out * weight) - x_norm * mean(d_out * weight * x_norm)) / std
                    grad_input.data[[i, j]] = grad_out * self.weight.data[j];
                }

                // 计算归一化项
                let grad_input_row: Vec<f32> = (0..dim).map(|j| grad_input.data[[i, j]]).collect();
                let mean_grad: f32 = grad_input_row.iter().sum::<f32>() / dim as f32;
                let x_normed: Vec<f32> = (0..dim).map(|j| (input.data[[i, j]] - mean) / std).collect();
                let mean_grad_x: f32 = (0..dim).map(|j| grad_input_row[j] * x_normed[j]).sum::<f32>() / dim as f32;

                for j in 0..dim {
                    grad_input.data[[i, j]] = (grad_input_row[j] - mean_grad - x_normed[j] * mean_grad_x) / std;
                }
            }
        } else if ndim == 3 {
            let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);

            for b in 0..batch {
                for s in 0..seq_len {
                    let idx = b * seq_len + s;
                    let mean = means[idx];
                    let std = stds[idx];

                    for j in 0..dim {
                        let x_normalized = (input.data[[b, s, j]] - mean) / std;
                        let grad_out = grad_output.data[[b, s, j]];

                        grad_weight.data[j] += grad_out * x_normalized;
                        grad_bias.data[j] += grad_out;

                        grad_input.data[[b, s, j]] = grad_out * self.weight.data[j];
                    }

                    let grad_input_row: Vec<f32> = (0..dim).map(|j| grad_input.data[[b, s, j]]).collect();
                    let mean_grad: f32 = grad_input_row.iter().sum::<f32>() / dim as f32;
                    let x_normed: Vec<f32> = (0..dim).map(|j| (input.data[[b, s, j]] - mean) / std).collect();
                    let mean_grad_x: f32 = (0..dim).map(|j| grad_input_row[j] * x_normed[j]).sum::<f32>() / dim as f32;

                    for j in 0..dim {
                        grad_input.data[[b, s, j]] = (grad_input_row[j] - mean_grad - x_normed[j] * mean_grad_x) / std;
                    }
                }
            }
        }

        (grad_input, grad_weight, grad_bias)
    }

    /// 清除缓存
    pub fn clear_cache(&mut self) {
        self.cached_input = None;
        self.cached_mean = None;
        self.cached_std = None;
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
    /// 缓存的输入（用于反向传播）
    cached_input: Option<Tensor>,
    /// 缓存的 RMS 值（用于反向传播）
    cached_rms: Option<Vec<f32>>,
}

impl RMSNorm {
    /// 创建 RMSNorm
    pub fn new(normalized_shape: usize, eps: f32) -> Self {
        let weight = Tensor::ones(vec![normalized_shape], Dtype::F32);

        Self {
            normalized_shape,
            weight,
            eps,
            cached_input: None,
            cached_rms: None,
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
            cached_input: None,
            cached_rms: None,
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
            // 通用情况：支持任意维度
            // 将最后 1 维视为 normalized_shape，其他维度视为 batch 维度
            let dim = self.normalized_shape;
            let batch_size: usize = shape[..shape.len() - 1].iter().product();

            // 重塑为 2D 处理：(batch_size, dim)
            let x_reshaped = x.reshape(vec![batch_size, dim]);
            let mut result_reshaped = x_reshaped.clone();

            for i in 0..batch_size {
                // 计算平方和
                let sum_sq: f32 = (0..dim).map(|j| x_reshaped.data[[i, j]].powi(2)).sum();
                let rms = (sum_sq / dim as f32 + self.eps).sqrt();

                // 归一化并缩放
                for j in 0..dim {
                    result_reshaped.data[[i, j]] = x_reshaped.data[[i, j]] / rms * self.weight.data[j];
                }
            }

            // 恢复原始形状
            result_reshaped.reshape(shape.clone())
        }
    }

    /// 前向传播（缓存输入用于反向传播）
    pub fn forward_with_cache(&mut self, x: &Tensor) -> Tensor {
        let output = self.forward(x);

        // 缓存输入和 RMS 值
        self.cached_input = Some(x.clone());

        let shape = x.shape();
        let ndim = shape.len();
        let dim = self.normalized_shape;

        if ndim == 2 {
            let (batch, _) = (shape[0], shape[1]);
            let mut rms_vals = vec![0.0_f32; batch];

            for i in 0..batch {
                let sum_sq: f32 = (0..dim).map(|j| x.data[[i, j]].powi(2)).sum();
                rms_vals[i] = (sum_sq / dim as f32 + self.eps).sqrt();
            }
            self.cached_rms = Some(rms_vals);
        } else if ndim == 3 {
            let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);
            let mut rms_vals = vec![0.0_f32; batch * seq_len];

            for b in 0..batch {
                for s in 0..seq_len {
                    let idx = b * seq_len + s;
                    let sum_sq: f32 = (0..dim).map(|j| x.data[[b, s, j]].powi(2)).sum();
                    rms_vals[idx] = (sum_sq / dim as f32 + self.eps).sqrt();
                }
            }
            self.cached_rms = Some(rms_vals);
        }

        output
    }

    /// 反向传播
    ///
    /// # 参数
    /// * `grad_output` - 输出梯度
    ///
    /// # 返回
    /// (grad_input, grad_weight)
    pub fn backward(&self, grad_output: &Tensor) -> (Tensor, Tensor) {
        let input = self.cached_input.as_ref()
            .expect("RMSNorm: input not cached, call forward_with_cache first");
        let rms_vals = self.cached_rms.as_ref()
            .expect("RMSNorm: RMS not cached");

        let shape = input.shape();
        let ndim = shape.len();
        let dim = self.normalized_shape;

        // 验证 grad_output 形状与输入匹配
        assert_eq!(shape, grad_output.shape(),
            "RMSNorm: grad_output shape {:?} must match cached input shape {:?}",
            grad_output.shape(), shape);

        let mut grad_input = Tensor::zeros(shape.clone(), input.dtype);
        let mut grad_weight = Tensor::zeros(vec![dim], input.dtype);

        if ndim == 2 {
            let (batch, _) = (shape[0], shape[1]);

            for i in 0..batch {
                let rms = rms_vals[i];
                let sum_sq: f32 = (0..dim).map(|j| input.data[[i, j]].powi(2)).sum();
                let _rms_sq = sum_sq / dim as f32 + self.eps;

                for j in 0..dim {
                    let x = input.data[[i, j]];
                    let x_norm = x / rms;
                    let grad_out = grad_output.data[[i, j]];

                    // 梯度累积到 weight
                    grad_weight.data[j] += grad_out * x_norm;

                    // RMSNorm 反向传播公式
                    // d_input = (d_out * weight - x_norm * mean(d_out * weight * x_norm)) / rms
                    grad_input.data[[i, j]] = grad_out * self.weight.data[j];
                }

                // 计算归一化项
                let grad_input_row: Vec<f32> = (0..dim).map(|j| grad_input.data[[i, j]]).collect();
                let x_normed: Vec<f32> = (0..dim).map(|j| input.data[[i, j]] / rms).collect();

                // 计算 mean(d_out * weight * x_norm)
                let mean_grad_x: f32 = (0..dim).map(|j| grad_input_row[j] * x_normed[j]).sum::<f32>() / dim as f32;

                for j in 0..dim {
                    grad_input.data[[i, j]] = (grad_input_row[j] - x_normed[j] * mean_grad_x) / rms;
                }
            }
        } else if ndim == 3 {
            let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);

            for b in 0..batch {
                for s in 0..seq_len {
                    let idx = b * seq_len + s;
                    let rms = rms_vals[idx];
                    let dim_f32 = dim as f32;

                    for j in 0..dim {
                        let x = input.data[[b, s, j]];
                        let x_norm = x / rms;
                        let grad_out = grad_output.data[[b, s, j]];

                        grad_weight.data[j] += grad_out * x_norm;
                        grad_input.data[[b, s, j]] = grad_out * self.weight.data[j];
                    }

                    let grad_input_row: Vec<f32> = (0..dim).map(|j| grad_input.data[[b, s, j]]).collect();
                    let x_normed: Vec<f32> = (0..dim).map(|j| input.data[[b, s, j]] / rms).collect();
                    let mean_grad_x: f32 = (0..dim).map(|j| grad_input_row[j] * x_normed[j]).sum::<f32>() / dim_f32;

                    for j in 0..dim {
                        grad_input.data[[b, s, j]] = (grad_input_row[j] - x_normed[j] * mean_grad_x) / rms;
                    }
                }
            }
        }

        (grad_input, grad_weight)
    }

    /// 清除缓存
    pub fn clear_cache(&mut self) {
        self.cached_input = None;
        self.cached_rms = None;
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
    fn test_layer_norm_backward_2d() {
        let mut ln = LayerNorm::new(4, 1e-5);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], Dtype::F32)
            .reshape(vec![2, 4]);

        // 前向传播并缓存
        let _output = ln.forward_with_cache(&x);

        // 创建输出梯度
        let grad_output = Tensor::ones(vec![2, 4], Dtype::F32);

        // 反向传播
        let (_grad_input, grad_weight, grad_bias) = ln.backward(&grad_output);

        assert_eq!(grad_weight.shape(), vec![4]);
        assert_eq!(grad_bias.shape(), vec![4]);
    }

    #[test]
    fn test_layer_norm_backward_3d() {
        let mut ln = LayerNorm::new(8, 1e-5);
        let x = Tensor::ones(vec![2, 3, 8], Dtype::F32);

        // 前向传播并缓存
        let _output = ln.forward_with_cache(&x);

        // 创建输出梯度
        let grad_output = Tensor::ones(vec![2, 3, 8], Dtype::F32);

        // 反向传播
        let (_grad_input, grad_weight, grad_bias) = ln.backward(&grad_output);

        assert_eq!(grad_weight.shape(), vec![8]);
        assert_eq!(grad_bias.shape(), vec![8]);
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

    #[test]
    fn test_rms_norm_backward_2d() {
        let mut rms = RMSNorm::new(4, 1e-5);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], Dtype::F32)
            .reshape(vec![2, 4]);

        // 前向传播并缓存
        let _output = rms.forward_with_cache(&x);

        // 创建输出梯度
        let grad_output = Tensor::ones(vec![2, 4], Dtype::F32);

        // 反向传播
        let (_grad_input, grad_weight) = rms.backward(&grad_output);

        assert_eq!(grad_weight.shape(), vec![4]);
    }

    #[test]
    fn test_rms_norm_backward_3d() {
        let mut rms = RMSNorm::new(8, 1e-5);
        let x = Tensor::ones(vec![2, 3, 8], Dtype::F32);

        // 前向传播并缓存
        let _output = rms.forward_with_cache(&x);

        // 创建输出梯度
        let grad_output = Tensor::ones(vec![2, 3, 8], Dtype::F32);

        // 反向传播
        let (_grad_input, grad_weight) = rms.backward(&grad_output);

        assert_eq!(grad_weight.shape(), vec![8]);
    }
}
