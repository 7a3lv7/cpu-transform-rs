//! 损失函数

use crate::tensor::{Dtype, Tensor};

/// 损失函数 trait
pub trait Loss {
    /// 前向传播计算损失
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f32;

    /// 计算梯度
    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor;
}

/// Cross-Entropy Loss（交叉熵损失）
///
/// 适用于分类任务，支持 label smoothing
#[derive(Debug, Clone)]
pub struct CrossEntropyLoss {
    /// Label Smoothing 系数
    pub label_smoothing: f32,
    /// 忽略的 token ID（用于 padding）
    pub ignore_index: Option<usize>,
}

impl CrossEntropyLoss {
    /// 创建 Cross-Entropy Loss
    pub fn new() -> Self {
        Self {
            label_smoothing: 0.0,
            ignore_index: None,
        }
    }

    /// 设置 Label Smoothing
    pub fn with_label_smoothing(mut self, smoothing: f32) -> Self {
        self.label_smoothing = smoothing;
        self
    }

    /// 设置 Ignore Index
    pub fn with_ignore_index(mut self, index: usize) -> Self {
        self.ignore_index = Some(index);
        self
    }

    /// 计算 softmax 交叉熵（数值稳定版本）
    fn softmax_cross_entropy(&self, logits: &Tensor, targets: &Tensor) -> f32 {
        let shape = logits.shape();
        let (batch, seq_len, vocab_size) = (shape[0], shape[1], shape[2]);

        let mut total_loss = 0.0;
        let mut count = 0;

        for b in 0..batch {
            for s in 0..seq_len {
                let target_idx = targets.data[[b, s]] as usize;

                // 跳过 ignore_index
                if let Some(ignore_idx) = self.ignore_index {
                    if target_idx == ignore_idx {
                        continue;
                    }
                }

                // 找到该行最大值（数值稳定性）
                let max_logit = (0..vocab_size)
                    .map(|v| logits.data[[b, s, v]])
                    .fold(f32::NEG_INFINITY, f32::max);

                // 计算 log(sum(exp(logits - max)))
                let mut log_sum_exp = 0.0;
                for v in 0..vocab_size {
                    log_sum_exp += (logits.data[[b, s, v]] - max_logit).exp();
                }
                log_sum_exp = log_sum_exp.ln() + max_logit;

                // 损失 = -logits[target] + log(sum(exp(logits)))
                let loss = -logits.data[[b, s, target_idx]] + log_sum_exp;

                // Label smoothing
                if self.label_smoothing > 0.0 {
                    let smooth_loss = -log_sum_exp;
                    total_loss += (1.0 - self.label_smoothing) * loss + self.label_smoothing * smooth_loss;
                } else {
                    total_loss += loss;
                }

                count += 1;
            }
        }

        if count == 0 {
            0.0
        } else {
            total_loss / count as f32
        }
    }
}

impl Loss for CrossEntropyLoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f32 {
        self.softmax_cross_entropy(predictions, targets)
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let shape = predictions.shape();
        let (batch, seq_len, vocab_size) = (shape[0], shape[1], shape[2]);

        let mut grad = Tensor::zeros(vec![batch, seq_len, vocab_size], Dtype::F32);

        for b in 0..batch {
            for s in 0..seq_len {
                let target_idx = targets.data[[b, s]] as usize;

                // 跳过 ignore_index
                if let Some(ignore_idx) = self.ignore_index {
                    if target_idx == ignore_idx {
                        continue;
                    }
                }

                // 计算 softmax
                let max_logit = (0..vocab_size)
                    .map(|v| predictions.data[[b, s, v]])
                    .fold(f32::NEG_INFINITY, f32::max);

                let mut exp_sum = 0.0;
                let mut exp_vals = Vec::with_capacity(vocab_size);
                for v in 0..vocab_size {
                    let exp_val = (predictions.data[[b, s, v]] - max_logit).exp();
                    exp_vals.push(exp_val);
                    exp_sum += exp_val;
                }

                // 计算梯度：softmax - one_hot(target)
                for v in 0..vocab_size {
                    let prob = exp_vals[v] / exp_sum;
                    let target_contrib = if v == target_idx {
                        1.0 - self.label_smoothing
                    } else {
                        self.label_smoothing / (vocab_size - 1) as f32
                    };
                    grad.data[[b, s, v]] = (prob - target_contrib) / seq_len as f32;
                }
            }
        }

        // 平均 batch 梯度
        let valid_count = if self.ignore_index.is_some() {
            // 计算有效 token 数
            let mut count = 0;
            for b in 0..batch {
                for s in 0..seq_len {
                    let target_idx = targets.data[[b, s]] as usize;
                    if Some(target_idx) != self.ignore_index {
                        count += 1;
                    }
                }
            }
            count
        } else {
            batch * seq_len
        };

        if valid_count > 0 {
            grad = &grad * (valid_count as f32 / (batch * seq_len) as f32);
        }

        grad
    }
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self::new()
    }
}

/// Mean Squared Error Loss
#[derive(Debug, Clone)]
pub struct MSELoss;

impl Loss for MSELoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f32 {
        assert_eq!(predictions.shape(), targets.shape());

        let mut sum_sq = 0.0;
        for i in 0..predictions.len() {
            let diff = predictions.data[i] - targets.data[i];
            sum_sq += diff * diff;
        }

        sum_sq / predictions.len() as f32
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let diff = predictions - targets;
        let n = predictions.len() as f32;
        &diff * (2.0 / n)
    }
}

/// Binary Cross-Entropy Loss
#[derive(Debug, Clone)]
pub struct BCELoss;

impl Loss for BCELoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f32 {
        assert_eq!(predictions.shape(), targets.shape());

        let mut loss = 0.0;
        for i in 0..predictions.len() {
            let p = predictions.data[i].clamp(1e-7, 1.0 - 1e-7);
            let t = targets.data[i];
            loss -= t * p.ln() + (1.0 - t) * (1.0 - p).ln();
        }

        loss / predictions.len() as f32
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let mut grad = Tensor::zeros(predictions.shape(), predictions.dtype);

        for i in 0..predictions.len() {
            let p = predictions.data[i].clamp(1e-7, 1.0 - 1e-7);
            let t = targets.data[i];
            grad.data[i] = (p - t) / (p * (1.0 - p)) / predictions.len() as f32;
        }

        grad
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_cross_entropy_loss() {
        let loss_fn = CrossEntropyLoss::new();

        // 完美预测：logits 在 target 位置远大于其他位置
        // 3D 输入：(batch=2, seq_len=1, vocab_size=3)
        let logits = Tensor::from_vec(vec![10.0, 0.0, 0.0, 0.0, 10.0, 0.0], Dtype::F32)
            .reshape(vec![2, 1, 3]);
        let targets = Tensor::from_vec(vec![0.0, 1.0], Dtype::F32)
            .reshape(vec![2, 1]);

        let loss = loss_fn.forward(&logits, &targets);
        assert!(loss < 0.2); // 应该很小
    }

    #[test]
    fn test_cross_entropy_loss_backward() {
        let loss_fn = CrossEntropyLoss::new();

        // 3D 输入：(batch=2, seq_len=1, vocab_size=3)
        let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0], Dtype::F32)
            .reshape(vec![2, 1, 3]);
        let targets = Tensor::from_vec(vec![2.0, 0.0], Dtype::F32)
            .reshape(vec![2, 1]);

        let grad = loss_fn.backward(&logits, &targets);
        assert_eq!(grad.shape(), vec![2, 1, 3]);
    }

    #[test]
    fn test_cross_entropy_with_smoothing() {
        let loss_fn_smooth = CrossEntropyLoss::new().with_label_smoothing(0.1);
        let loss_fn_no_smooth = CrossEntropyLoss::new();

        // 3D 输入：(batch=1, seq_len=1, vocab_size=3)
        let logits = Tensor::from_vec(vec![2.0, 0.0, 0.0], Dtype::F32)
            .reshape(vec![1, 1, 3]);
        let targets = Tensor::from_vec(vec![0.0], Dtype::F32)
            .reshape(vec![1, 1]);

        let loss_smooth = loss_fn_smooth.forward(&logits, &targets);
        let loss_no_smooth = loss_fn_no_smooth.forward(&logits, &targets);

        // Label smoothing 应该改变损失值
        assert!((loss_smooth - loss_no_smooth).abs() > 1e-6,
            "Label smoothing should produce different loss");
    }

    #[test]
    fn test_cross_entropy_with_ignore_index() {
        let loss_fn = CrossEntropyLoss::new().with_ignore_index(255);

        // 3D 输入：(batch=2, seq_len=1, vocab_size=3)
        let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0], Dtype::F32)
            .reshape(vec![2, 1, 3]);
        let targets = Tensor::from_vec(vec![2.0, 255.0], Dtype::F32)
            .reshape(vec![2, 1]);

        let loss = loss_fn.forward(&logits, &targets);
        // 只计算第一个样本的损失
        assert!(loss > 0.0);
    }

    #[test]
    fn test_mse_loss() {
        let loss_fn = MSELoss;

        let pred = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        let target = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);

        let loss = loss_fn.forward(&pred, &target);
        assert_relative_eq!(loss, 0.0, epsilon = 1e-5);

        let pred2 = Tensor::from_vec(vec![2.0, 3.0, 4.0], Dtype::F32);
        let loss2 = loss_fn.forward(&pred2, &target);
        assert_relative_eq!(loss2, 1.0, epsilon = 1e-5);
    }
}
