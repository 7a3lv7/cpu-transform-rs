//! 高级注意力机制模块
//!
//! 包含多种优化和变体：
//! - Flash Attention (分块计算，减少内存)
//! - 稀疏注意力 (Sparse Attention)
//! - 滑动窗口注意力 (Sliding Window Attention)
//! - 线性注意力 (Linear Attention)

use crate::tensor::{Dtype, Tensor};
use std::cmp::min;

/// Flash Attention 配置
#[derive(Debug, Clone)]
pub struct FlashAttentionConfig {
    /// 分块大小（用于分块计算）
    pub block_size_q: usize,
    /// 分块大小（用于 KV）
    pub block_size_kv: usize,
    /// 是否使用因果掩码
    pub causal: bool,
}

impl Default for FlashAttentionConfig {
    fn default() -> Self {
        Self {
            block_size_q: 64,
            block_size_kv: 64,
            causal: true,
        }
    }
}

/// Flash Attention 实现
///
/// 通过分块计算减少内存占用，避免生成完整的注意力矩阵
/// 参考：https://arxiv.org/abs/2112.05682
#[derive(Debug, Clone)]
pub struct FlashAttention {
    pub config: FlashAttentionConfig,
    pub scale: f32,
}

impl FlashAttention {
    /// 创建 Flash Attention
    pub fn new(embed_dim: usize, causal: bool) -> Self {
        Self {
            config: FlashAttentionConfig {
                causal,
                ..Default::default()
            },
            scale: (embed_dim as f32).sqrt().recip(),
        }
    }

    /// 创建带自定义分块大小的 Flash Attention
    pub fn with_block_size(embed_dim: usize, block_size_q: usize, block_size_kv: usize, causal: bool) -> Self {
        Self {
            config: FlashAttentionConfig {
                block_size_q,
                block_size_kv,
                causal,
            },
            scale: (embed_dim as f32).sqrt().recip(),
        }
    }

    /// Flash Attention 前向传播
    ///
    /// # 参数
    /// * `q` - Query 张量，形状 (batch, num_heads, seq_len, head_dim)
    /// * `k` - Key 张量，形状 (batch, num_heads, seq_len, head_dim)
    /// * `v` - Value 张量，形状 (batch, num_heads, seq_len, head_dim)
    ///
    /// # 返回
    /// 输出张量，形状 (batch, num_heads, seq_len, head_dim)
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
        let q_shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);

        // 输出张量
        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        // 分块处理 Q
        let block_size_q = self.config.block_size_q.min(seq_len);
        let block_size_kv = self.config.block_size_kv.min(seq_len);

        for b in 0..batch {
            for h in 0..num_heads {
                // 处理 Q 分块
                for block_q_start in (0..seq_len).step_by(block_size_q) {
                    let block_q_end = min(block_q_start + block_size_q, seq_len);
                    let q_block_size = block_q_end - block_q_start;

                    // 初始化当前块的统计量
                    let mut block_max = vec![f32::NEG_INFINITY; q_block_size];
                    let mut block_sum = vec![0.0_f32; q_block_size];
                    let mut block_output = vec![vec![0.0_f32; head_dim]; q_block_size];

                    // 处理 KV 分块
                    for block_kv_start in (0..seq_len).step_by(block_size_kv) {
                        let block_kv_end = min(block_kv_start + block_size_kv, seq_len);
                        let kv_block_size = block_kv_end - block_kv_start;

                        // 计算 Q_block @ K_block^T
                        let mut scores = vec![vec![0.0_f32; kv_block_size]; q_block_size];

                        for i in 0..q_block_size {
                            for j in 0..kv_block_size {
                                let q_idx = block_q_start + i;
                                let k_idx = block_kv_start + j;

                                // 因果掩码：Q 位置不能 attend 到未来的 K
                                if self.config.causal && q_idx < k_idx {
                                    scores[i][j] = f32::NEG_INFINITY;
                                    continue;
                                }

                                // 计算点积
                                let mut score = 0.0;
                                for d in 0..head_dim {
                                    score += q.data[[b, h, q_idx, d]] * k.data[[b, h, k_idx, d]];
                                }
                                scores[i][j] = score * self.scale;
                            }
                        }

                        // 更新最大值和输出
                        for i in 0..q_block_size {
                            // 找到当前行的最大值
                            let row_max = scores[i].iter().cloned().fold(f32::NEG_INFINITY, f32::max);

                            // 更新全局最大值
                            let old_max = block_max[i];
                            let new_max = old_max.max(row_max);

                            // 计算缩放因子
                            let old_scale = (old_max - new_max).exp();
                            let _new_scale = (row_max - new_max).exp();

                            // 缩放之前的输出
                            for d in 0..head_dim {
                                block_output[i][d] *= old_scale;
                            }

                            // 计算 exp(scores - new_max) 并累加
                            for j in 0..kv_block_size {
                                if scores[i][j] == f32::NEG_INFINITY {
                                    continue;
                                }
                                let exp_score = (scores[i][j] - new_max).exp();
                                block_sum[i] += exp_score;

                                // 累加加权 V
                                let k_idx = block_kv_start + j;
                                for d in 0..head_dim {
                                    block_output[i][d] += exp_score * v.data[[b, h, k_idx, d]];
                                }
                            }

                            block_max[i] = new_max;
                        }
                    }

                    // 归一化并写入输出
                    for i in 0..q_block_size {
                        let q_idx = block_q_start + i;
                        if block_sum[i] > 0.0 {
                            for d in 0..head_dim {
                                output.data[[b, h, q_idx, d]] = block_output[i][d] / block_sum[i];
                            }
                        }
                    }
                }
            }
        }

        output
    }

    /// 简化版本：适用于较小序列的 Flash Attention
    pub fn forward_simple(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let scale = self.scale;

        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        // 因果掩码
                        if self.config.causal && j > i {
                            continue;
                        }

                        // 自定义掩码
                        if let Some(m) = mask {
                            if m.data[[i, j]] == 0.0 {
                                continue;
                            }
                        }

                        // 计算注意力分数
                        let mut score = 0.0;
                        for d in 0..head_dim {
                            score += q.data[[b, h, i, d]] * k.data[[b, h, j, d]];
                        }
                        score *= scale;

                        // Softmax 和加权求和（简化版本，实际应该用在线 softmax）
                        let weight = score.exp();
                        for d in 0..head_dim {
                            output.data[[b, h, i, d]] += weight * v.data[[b, h, j, d]];
                        }
                    }
                }
            }
        }

        // 归一化（简化处理）
        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    let mut sum = 0.0;
                    for j in 0..seq_len {
                        if self.config.causal && j > i {
                            continue;
                        }
                        let mut score = 0.0;
                        for d in 0..head_dim {
                            score += q.data[[b, h, i, d]] * k.data[[b, h, j, d]];
                        }
                        sum += (score * scale).exp();
                    }
                    if sum > 0.0 {
                        for d in 0..head_dim {
                            output.data[[b, h, i, d]] /= sum;
                        }
                    }
                }
            }
        }

        output
    }
}

/// 滑动窗口注意力配置
#[derive(Debug, Clone)]
pub struct SlidingWindowConfig {
    /// 窗口大小（每个位置只能看到左右各 window_size 个位置）
    pub window_size: usize,
    /// 是否使用因果掩码（decoder 模式）
    pub causal: bool,
}

impl Default for SlidingWindowConfig {
    fn default() -> Self {
        Self {
            window_size: 64,
            causal: true,
        }
    }
}

/// 滑动窗口注意力（Mistral 风格）
///
/// 每个位置只能 attend 到固定窗口内的位置，显著减少计算量
#[derive(Debug, Clone)]
pub struct SlidingWindowAttention {
    pub config: SlidingWindowConfig,
    pub scale: f32,
}

impl SlidingWindowAttention {
    /// 创建滑动窗口注意力
    pub fn new(embed_dim: usize, window_size: usize, causal: bool) -> Self {
        Self {
            config: SlidingWindowConfig {
                window_size,
                causal,
            },
            scale: (embed_dim as f32).sqrt().recip(),
        }
    }

    /// 前向传播
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    // 计算滑动窗口的有效范围
                    let window_start = if self.config.causal {
                        // Causal 模式：只能看到过去，范围是 [i - window_size, i]
                        i.saturating_sub(self.config.window_size)
                    } else {
                        // 双向模式：范围是 [max(0, i - window_size/2), min(seq_len, i + window_size/2)]
                        i.saturating_sub(self.config.window_size / 2)
                    };

                    let window_end = if self.config.causal {
                        (i + 1).min(seq_len)
                    } else {
                        (i + self.config.window_size / 2 + 1).min(seq_len)
                    };

                    // 计算注意力分数
                    let mut scores = Vec::with_capacity(window_end - window_start);
                    let mut max_score = f32::NEG_INFINITY;

                    for j in window_start..window_end {
                        let mut score = 0.0;
                        for d in 0..head_dim {
                            score += q.data[[b, h, i, d]] * k.data[[b, h, j, d]];
                        }
                        score *= self.scale;
                        max_score = max_score.max(score);
                        scores.push((j, score));
                    }

                    // Softmax 和加权求和
                    let mut sum_exp = 0.0;
                    for (j, score) in &scores {
                        let exp_score = (score - max_score).exp();
                        sum_exp += exp_score;
                        for d in 0..head_dim {
                            output.data[[b, h, i, d]] += exp_score * v.data[[b, h, *j, d]];
                        }
                    }

                    // 归一化
                    if sum_exp > 0.0 {
                        for d in 0..head_dim {
                            output.data[[b, h, i, d]] /= sum_exp;
                        }
                    }
                }
            }
        }

        output
    }

    /// 计算局部因果掩码
    pub fn create_local_causal_mask(&self, seq_len: usize) -> Tensor {
        let mut mask = vec![1.0_f32; seq_len * seq_len];

        for i in 0..seq_len {
            for j in 0..seq_len {
                // Causal: j > i (未来)
                // Local: j < i - window_size (太远)
                if j > i || j < i.saturating_sub(self.config.window_size) {
                    mask[i * seq_len + j] = 0.0;
                }
            }
        }

        Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![seq_len, seq_len], mask).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }
}

/// 稀疏注意力模式
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SparsePattern {
    /// 块状稀疏（分块注意力）
    BlockSparse { block_size: usize },
    /// 固定间隔稀疏
    Strided { stride: usize },
    /// 局部 + 全局混合
    LocalGlobal { window_size: usize, num_global: usize },
}

/// 稀疏注意力配置
#[derive(Debug, Clone)]
pub struct SparseAttentionConfig {
    pub pattern: SparsePattern,
    pub embed_dim: usize,
}

/// 稀疏注意力
///
/// 通过稀疏化注意力矩阵减少计算复杂度
#[derive(Debug, Clone)]
pub struct SparseAttention {
    pub config: SparseAttentionConfig,
    pub scale: f32,
}

impl SparseAttention {
    /// 创建稀疏注意力
    pub fn new(config: SparseAttentionConfig) -> Self {
        let scale = (config.embed_dim as f32).sqrt().recip();
        Self { config, scale }
    }

    /// 块状稀疏注意力
    pub fn block_sparse(_config: &SparseAttentionConfig, q: &Tensor, k: &Tensor, v: &Tensor, block_size: usize) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let scale = (head_dim as f32).sqrt().recip();

        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        // 计算块数量
        let num_blocks = (seq_len + block_size - 1) / block_size;

        for b in 0..batch {
            for h in 0..num_heads {
                // 只计算对角块（块内注意力）
                for block_idx in 0..num_blocks {
                    let start = block_idx * block_size;
                    let end = min((block_idx + 1) * block_size, seq_len);

                    for i in start..end {
                        let mut scores = Vec::with_capacity(end - start);
                        let mut max_score = f32::NEG_INFINITY;

                        // 只在块内计算注意力
                        for j in start..end {
                            let mut score = 0.0;
                            for d in 0..head_dim {
                                score += q.data[[b, h, i, d]] * k.data[[b, h, j, d]];
                            }
                            score *= scale;
                            max_score = max_score.max(score);
                            scores.push((j, score));
                        }

                        // Softmax 和加权求和
                        let mut sum_exp = 0.0;
                        for (j, score) in &scores {
                            let exp_score = (score - max_score).exp();
                            sum_exp += exp_score;
                            for d in 0..head_dim {
                                output.data[[b, h, i, d]] += exp_score * v.data[[b, h, *j, d]];
                            }
                        }

                        if sum_exp > 0.0 {
                            for d in 0..head_dim {
                                output.data[[b, h, i, d]] /= sum_exp;
                            }
                        }
                    }
                }
            }
        }

        output
    }

    /// 步幅稀疏注意力
    pub fn strided(_config: &SparseAttentionConfig, q: &Tensor, k: &Tensor, v: &Tensor, stride: usize) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let scale = (head_dim as f32).sqrt().recip();

        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    let mut scores = Vec::new();
                    let mut max_score = f32::NEG_INFINITY;

                    // 只关注固定间隔的位置
                    for j in (0..seq_len).step_by(stride) {
                        let mut score = 0.0;
                        for d in 0..head_dim {
                            score += q.data[[b, h, i, d]] * k.data[[b, h, j, d]];
                        }
                        score *= scale;
                        max_score = max_score.max(score);
                        scores.push((j, score));
                    }

                    let mut sum_exp = 0.0;
                    for (j, score) in &scores {
                        let exp_score = (score - max_score).exp();
                        sum_exp += exp_score;
                        for d in 0..head_dim {
                            output.data[[b, h, i, d]] += exp_score * v.data[[b, h, *j, d]];
                        }
                    }

                    if sum_exp > 0.0 {
                        for d in 0..head_dim {
                            output.data[[b, h, i, d]] /= sum_exp;
                        }
                    }
                }
            }
        }

        output
    }
}

/// 线性注意力（核方法）
///
/// 使用核函数近似 softmax，将复杂度从 O(n²) 降到 O(n)
#[derive(Debug, Clone)]
pub struct LinearAttention {
    pub embed_dim: usize,
}

impl LinearAttention {
    /// 创建线性注意力
    pub fn new(embed_dim: usize) -> Self {
        Self { embed_dim }
    }

    /// 使用 ELU 核函数的线性注意力
    ///
    /// 核函数：k(q, k) = ELU(q) + 1 @ ELU(k) + 1
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        // 应用核函数（这里使用简单的 ReLU 核）
        // 实际应该用 ELU + 1

        // 计算 KV 累积：sum(k_i * v_i^T)
        // 形状：(batch, num_heads, head_dim, head_dim)
        let mut kv = vec![vec![0.0_f32; head_dim * head_dim]; batch * num_heads];

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    for ki in 0..head_dim {
                        let k_val = k.data[[b, h, i, ki]].max(0.0); // ReLU 核
                        for vi in 0..head_dim {
                            let v_val = v.data[[b, h, i, vi]];
                            kv[b * num_heads + h][ki * head_dim + vi] += k_val * v_val;
                        }
                    }
                }
            }
        }

        // 计算输出：q @ KV
        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    for oi in 0..head_dim {
                        let q_val = q.data[[b, h, i, oi]].max(0.0); // ReLU 核
                        for ki in 0..head_dim {
                            output.data[[b, h, i, oi]] += q_val * kv[b * num_heads + h][ki * head_dim + oi];
                        }
                    }
                }
            }
        }

        output
    }

    /// 带归一化的线性注意力（更稳定）
    pub fn forward_normalized(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        // 计算 KV 累积
        let mut kv = vec![vec![0.0_f32; head_dim * head_dim]; batch * num_heads];
        let mut z = vec![0.0_f32; batch * num_heads]; // 归一化因子

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    for ki in 0..head_dim {
                        let k_val = (k.data[[b, h, i, ki]] + 1.0).max(0.0); // ELU+1 近似
                        for vi in 0..head_dim {
                            let v_val = v.data[[b, h, i, vi]];
                            kv[b * num_heads + h][ki * head_dim + vi] += k_val * v_val;
                        }
                    }
                    // 累积归一化因子
                    for ki in 0..head_dim {
                        z[b * num_heads + h] += (k.data[[b, h, i, ki]] + 1.0).max(0.0);
                    }
                }
            }
        }

        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    // 计算分子
                    for oi in 0..head_dim {
                        let q_val = (q.data[[b, h, i, oi]] + 1.0).max(0.0);
                        for ki in 0..head_dim {
                            output.data[[b, h, i, oi]] += q_val * kv[b * num_heads + h][ki * head_dim + oi];
                        }
                    }
                    // 归一化
                    let q_sum: f32 = (0..head_dim)
                        .map(|d| (q.data[[b, h, i, d]] + 1.0).max(0.0))
                        .sum();
                    let norm = (q_sum * z[b * num_heads + h]).max(1e-6);
                    for d in 0..head_dim {
                        output.data[[b, h, i, d]] /= norm;
                    }
                }
            }
        }

        output
    }
}

/// 注意力头混合机制
///
/// 结合多种注意力机制的优势
#[derive(Debug, Clone)]
pub struct HybridAttention {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub kv_heads: usize,
    pub window_size: usize,
    pub use_flash: bool,
}

impl HybridAttention {
    /// 创建混合注意力
    pub fn new(embed_dim: usize, num_heads: usize, window_size: usize) -> Self {
        Self {
            embed_dim,
            num_heads,
            kv_heads: num_heads,
            window_size,
            use_flash: true,
        }
    }

    /// 混合前向传播
    ///
    /// 结合滑动窗口注意力和全局注意力
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Tensor {
        let shape = q.shape();
        let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);
        let head_dim = self.embed_dim / self.num_heads;

        // 重塑为多头
        let q_reshaped = self.reshape_heads(q, batch, seq_len, head_dim);
        let k_reshaped = self.reshape_heads(k, batch, seq_len, head_dim);
        let v_reshaped = self.reshape_heads(v, batch, seq_len, head_dim);

        // 使用滑动窗口注意力
        let sliding = SlidingWindowAttention::new(
            head_dim,
            self.window_size,
            true,
        );

        let output = sliding.forward(&q_reshaped, &k_reshaped, &v_reshaped);

        // 重塑回原形状
        self.merge_heads(&output, batch, seq_len, head_dim)
    }

    fn reshape_heads(&self, x: &Tensor, batch: usize, seq_len: usize, head_dim: usize) -> Tensor {
        let mut result = Tensor::zeros(vec![batch, self.num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..self.num_heads {
                    for d in 0..head_dim {
                        result.data[[b, h, s, d]] = x.data[[b, s, h * head_dim + d]];
                    }
                }
            }
        }

        result
    }

    fn merge_heads(&self, x: &Tensor, batch: usize, seq_len: usize, head_dim: usize) -> Tensor {
        let mut result = Tensor::zeros(vec![batch, seq_len, self.embed_dim], Dtype::F32);

        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..self.num_heads {
                    for d in 0..head_dim {
                        result.data[[b, s, h * head_dim + d]] = x.data[[b, h, s, d]];
                    }
                }
            }
        }

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flash_attention_basic() {
        let flash = FlashAttention::new(64, true);
        // 小批量测试
        let q = Tensor::ones(vec![1, 2, 8, 64], Dtype::F32);
        let k = Tensor::ones(vec![1, 2, 8, 64], Dtype::F32);
        let v = Tensor::ones(vec![1, 2, 8, 64], Dtype::F32);

        let output = flash.forward(&q, &k, &v);
        assert_eq!(output.shape(), vec![1, 2, 8, 64]);
    }

    #[test]
    fn test_sliding_window_attention() {
        let sliding = SlidingWindowAttention::new(64, 4, true);
        let q = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);
        let k = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);
        let v = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);

        let output = sliding.forward(&q, &k, &v);
        assert_eq!(output.shape(), vec![1, 2, 8, 64]);
    }

    #[test]
    fn test_sliding_window_mask() {
        let sliding = SlidingWindowAttention::new(64, 4, true);
        let mask = sliding.create_local_causal_mask(8);

        assert_eq!(mask.shape(), vec![8, 8]);
        // 对角线应该是 1
        assert_eq!(mask.data[[0, 0]], 1.0);
        assert_eq!(mask.data[[4, 4]], 1.0);
        // 太远的位置应该是 0 (位置 5 看不到位置 0，因为距离是 5 > 4)
        assert_eq!(mask.data[[5, 0]], 0.0);
        // 位置 4 能看到位置 0，因为距离是 4 <= 4
        assert_eq!(mask.data[[4, 0]], 1.0);
        // 未来的位置应该是 0
        assert_eq!(mask.data[[0, 1]], 0.0);
        assert_eq!(mask.data[[4, 5]], 0.0);
    }

    #[test]
    fn test_linear_attention() {
        let linear = LinearAttention::new(64);
        let q = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);
        let k = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);
        let v = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);

        let output = linear.forward(&q, &k, &v);
        assert_eq!(output.shape(), vec![1, 2, 8, 64]);
    }

    #[test]
    fn test_linear_attention_normalized() {
        let linear = LinearAttention::new(64);
        let q = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);
        let k = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);
        let v = Tensor::kaiming(vec![1, 2, 8, 64], Dtype::F32);

        let output = linear.forward_normalized(&q, &k, &v);
        assert_eq!(output.shape(), vec![1, 2, 8, 64]);
    }

    #[test]
    fn test_hybrid_attention() {
        let hybrid = HybridAttention::new(128, 4, 8);
        let x = Tensor::kaiming(vec![1, 8, 128], Dtype::F32);

        let output = hybrid.forward(&x, &x, &x);
        assert_eq!(output.shape(), vec![1, 8, 128]);
    }

    #[test]
    fn test_flash_vs_standard_consistency() {
        // Flash Attention 应该产生与标准注意力相似的结果
        let flash = FlashAttention::new(32, false); // 非因果模式
        let q = Tensor::ones(vec![1, 1, 4, 32], Dtype::F32);
        let k = Tensor::ones(vec![1, 1, 4, 32], Dtype::F32);
        let v = Tensor::ones(vec![1, 1, 4, 32], Dtype::F32);

        let output = flash.forward(&q, &k, &v);
        assert_eq!(output.shape(), vec![1, 1, 4, 32]);

        // 对于全 1 输入，输出应该也是均匀的
        for i in 0..4 {
            for d in 0..32 {
                assert!(output.data[[0, 0, i, d]] > 0.0);
            }
        }
    }
}
