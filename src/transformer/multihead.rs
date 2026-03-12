//! Multi-Head Attention 机制

use crate::tensor::{Dtype, Tensor};
use crate::nn::Linear;

/// Multi-Head Attention 配置
#[derive(Debug, Clone)]
pub struct MultiHeadConfig {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub qkv_bias: bool,
}

impl MultiHeadConfig {
    pub fn new(embed_dim: usize, num_heads: usize) -> Self {
        assert!(
            embed_dim % num_heads == 0,
            "embed_dim must be divisible by num_heads"
        );

        Self {
            embed_dim,
            num_heads,
            head_dim: embed_dim / num_heads,
            qkv_bias: true,
        }
    }

    pub fn with_bias(mut self, bias: bool) -> Self {
        self.qkv_bias = bias;
        self
    }
}

/// Multi-Head Attention
///
/// 支持标准 Multi-Head、GQA (Grouped-Query Attention)、MQA (Multi-Query Attention)
#[derive(Debug, Clone)]
pub struct MultiHeadAttention {
    /// 配置
    pub config: MultiHeadConfig,
    /// Query 投影
    pub wq: Linear,
    /// Key 投影
    pub wk: Linear,
    /// Value 投影
    pub wv: Linear,
    /// 输出投影
    pub wo: Linear,
    /// 注意力头数（GQA/MQA 时可能小于 num_heads）
    pub kv_heads: usize,
}

impl MultiHeadAttention {
    /// 创建标准 Multi-Head Attention
    pub fn new(embed_dim: usize, num_heads: usize) -> Self {
        let config = MultiHeadConfig::new(embed_dim, num_heads);

        let wq = Linear::new(config.embed_dim, config.embed_dim, config.qkv_bias, Dtype::F32);
        let wk = Linear::new(config.embed_dim, config.embed_dim, config.qkv_bias, Dtype::F32);
        let wv = Linear::new(config.embed_dim, config.embed_dim, config.qkv_bias, Dtype::F32);
        let wo = Linear::new(config.embed_dim, config.embed_dim, config.qkv_bias, Dtype::F32);

        Self {
            config,
            wq,
            wk,
            wv,
            wo,
            kv_heads: num_heads,
        }
    }

    /// 创建 GQA (Grouped-Query Attention)
    ///
    /// GQA 使用多个 query heads，但共享较少的 key/value heads
    pub fn new_gqa(embed_dim: usize, num_heads: usize, kv_heads: usize) -> Self {
        assert!(
            embed_dim % num_heads == 0,
            "embed_dim must be divisible by num_heads"
        );
        assert!(
            num_heads % kv_heads == 0,
            "num_heads must be divisible by kv_heads"
        );

        let head_dim = embed_dim / num_heads;
        let kv_dim = kv_heads * head_dim;

        let config = MultiHeadConfig::new(embed_dim, num_heads);

        let wq = Linear::new(config.embed_dim, config.embed_dim, config.qkv_bias, Dtype::F32);
        let wk = Linear::new(config.embed_dim, kv_dim, config.qkv_bias, Dtype::F32);
        let wv = Linear::new(config.embed_dim, kv_dim, config.qkv_bias, Dtype::F32);
        let wo = Linear::new(config.embed_dim, config.embed_dim, config.qkv_bias, Dtype::F32);

        Self {
            config,
            wq,
            wk,
            wv,
            wo,
            kv_heads,
        }
    }

    /// 创建 MQA (Multi-Query Attention)
    ///
    /// MQA 是 GQA 的极端情况，只有一个 key/value head
    pub fn new_mqa(embed_dim: usize, num_heads: usize) -> Self {
        Self::new_gqa(embed_dim, num_heads, 1)
    }

    /// 前向传播
    ///
    /// # 参数
    /// * `x` - 输入张量，形状 (batch, seq_len, embed_dim)
    /// * `mask` - 可选的 attention mask
    ///
    /// # 返回
    /// 输出张量，形状 (batch, seq_len, embed_dim)
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let shape = x.shape();
        let (_batch, _seq_len, _) = (shape[0], shape[1], shape[2]);

        // 1. 线性投影
        let q = self.wq.forward(x); // (batch, seq_len, embed_dim)
        let k = self.wk.forward(x); // (batch, seq_len, kv_dim)
        let v = self.wv.forward(x); // (batch, seq_len, kv_dim)

        // 2. 重塑为多头
        let q = self.reshape_heads(&q); // (batch, num_heads, seq_len, head_dim)
        let k = self.reshape_kv_heads(&k); // (batch, kv_heads, seq_len, head_dim)
        let v = self.reshape_kv_heads(&v); // (batch, kv_heads, seq_len, head_dim)

        // 3. 计算 attention
        let attn_out = self.scaled_dot_product_attention(&q, &k, &v, mask);

        // 4. 合并头
        let attn_out = self.merge_heads(&attn_out); // (batch, seq_len, embed_dim)

        // 5. 输出投影
        self.wo.forward(&attn_out)
    }

    /// 重塑 query 为多头
    pub fn reshape_heads(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);

        // (batch, seq_len, embed_dim) -> (batch, seq_len, num_heads, head_dim)
        let reshaped = x.reshape(vec![batch, seq_len, self.config.num_heads, self.config.head_dim]);

        // (batch, seq_len, num_heads, head_dim) -> (batch, num_heads, seq_len, head_dim)
        self.transpose_for_scores(&reshaped)
    }

    /// 重塑 key/value（支持 GQA/MQA）
    pub fn reshape_kv_heads(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);

        // (batch, seq_len, kv_dim) -> (batch, seq_len, kv_heads, head_dim)
        let reshaped = x.reshape(vec![batch, seq_len, self.kv_heads, self.config.head_dim]);

        // (batch, seq_len, kv_heads, head_dim) -> (batch, kv_heads, seq_len, head_dim)
        self.transpose_for_scores(&reshaped)
    }

    /// 转置用于 attention
    fn transpose_for_scores(&self, x: &Tensor) -> Tensor {
        // (batch, seq_len, num_heads, head_dim) -> (batch, num_heads, seq_len, head_dim)
        let shape = x.shape();
        let (batch, seq_len, num_heads, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut result = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for s in 0..seq_len {
                    for d in 0..head_dim {
                        result.data[[b, h, s, d]] = x.data[[b, s, h, d]];
                    }
                }
            }
        }

        result
    }

    /// 合并头
    pub fn merge_heads(&self, x: &Tensor) -> Tensor {
        // (batch, num_heads, seq_len, head_dim) -> (batch, seq_len, embed_dim)
        let shape = x.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut result = Tensor::zeros(vec![batch, seq_len, self.config.embed_dim], Dtype::F32);

        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..num_heads {
                    for d in 0..head_dim {
                        let out_idx = h * head_dim + d;
                        result.data[[b, s, out_idx]] = x.data[[b, h, s, d]];
                    }
                }
            }
        }

        result
    }

    /// Scaled Dot-Product Attention
    pub fn scaled_dot_product_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
    ) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let scale = (head_dim as f32).sqrt().recip();

        // 处理 GQA/MQA：需要重复 k/v 以匹配 query heads
        let k_expanded = if self.kv_heads < num_heads {
            self.repeat_kv(k, num_heads / self.kv_heads)
        } else {
            k.clone()
        };

        let v_expanded = if self.kv_heads < num_heads {
            self.repeat_kv(v, num_heads / self.kv_heads)
        } else {
            v.clone()
        };

        // Q @ K^T
        // (batch, num_heads, seq_len, head_dim) @ (batch, num_heads, head_dim, seq_len)
        // = (batch, num_heads, seq_len, seq_len)
        let k_transpose = self.transpose_last_two_dims(&k_expanded);
        let attn_scores = self.batch_matmul_4d(q, &k_transpose);

        // 缩放
        let mut attn_scores = &attn_scores * scale;

        // 应用 mask
        if let Some(m) = mask {
            let mask_shape = m.shape();
            if mask_shape.len() == 2 {
                // (seq_len, seq_len) 广播到所有 batch 和 heads
                for b in 0..batch {
                    for h in 0..num_heads {
                        for i in 0..seq_len {
                            for j in 0..seq_len {
                                if m.data[[i, j]] == 0.0 {
                                    attn_scores.data[[b, h, i, j]] = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Softmax（沿最后一维）
        let attn_weights = self.softmax_4d(&attn_scores);

        // Attention @ V
        // (batch, num_heads, seq_len, seq_len) @ (batch, num_heads, seq_len, head_dim)
        // = (batch, num_heads, seq_len, head_dim)
        self.batch_matmul_4d(&attn_weights, &v_expanded)
    }

    /// 重复 KV heads（用于 GQA）
    fn repeat_kv(&self, x: &Tensor, n_rep: usize) -> Tensor {
        let shape = x.shape();
        let (batch, kv_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        if n_rep == 1 {
            return x.clone();
        }

        let num_heads = kv_heads * n_rep;
        let mut result = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..kv_heads {
                for rep in 0..n_rep {
                    for s in 0..seq_len {
                        for d in 0..head_dim {
                            result.data[[b, h * n_rep + rep, s, d]] = x.data[[b, h, s, d]];
                        }
                    }
                }
            }
        }

        result
    }

    /// 转置最后两维
    fn transpose_last_two_dims(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut result = Tensor::zeros(vec![batch, num_heads, head_dim, seq_len], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    for j in 0..head_dim {
                        result.data[[b, h, j, i]] = x.data[[b, h, i, j]];
                    }
                }
            }
        }

        result
    }

    /// 4D 批量矩阵乘法
    fn batch_matmul_4d(&self, a: &Tensor, b: &Tensor) -> Tensor {
        let a_shape = a.shape();
        let b_shape = b.shape();

        let (batch, num_heads, m, k) = (a_shape[0], a_shape[1], a_shape[2], a_shape[3]);
        let n = b_shape[3];

        let mut result = Tensor::zeros(vec![batch, num_heads, m, n], Dtype::F32);

        for bi in 0..batch {
            for h in 0..num_heads {
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = 0.0;
                        for kk in 0..k {
                            sum += a.data[[bi, h, i, kk]] * b.data[[bi, h, kk, j]];
                        }
                        result.data[[bi, h, i, j]] = sum;
                    }
                }
            }
        }

        result
    }

    /// 4D softmax
    fn softmax_4d(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, num_heads, seq_len, _) = (shape[0], shape[1], shape[2], shape[3]);

        let mut result = x.clone();

        // 沿最后一维 softmax
        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    // 找到最大值（数值稳定性）
                    let max_val = (0..shape[3])
                        .map(|j| x.data[[b, h, i, j]])
                        .fold(f32::NEG_INFINITY, f32::max);

                    // 计算 exp 和
                    let mut sum = 0.0;
                    for j in 0..shape[3] {
                        let exp_val = (x.data[[b, h, i, j]] - max_val).exp();
                        result.data[[b, h, i, j]] = exp_val;
                        sum += exp_val;
                    }

                    // 归一化
                    for j in 0..shape[3] {
                        result.data[[b, h, i, j]] /= sum;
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
    fn test_multi_head_attention() {
        let mha = MultiHeadAttention::new(512, 8);
        let x = Tensor::ones(vec![2, 10, 512], Dtype::F32);

        let output = mha.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 10, 512]);
    }

    #[test]
    fn test_gqa_attention() {
        // GQA: 8 query heads, 2 kv heads
        let mha = MultiHeadAttention::new_gqa(512, 8, 2);
        let x = Tensor::ones(vec![2, 10, 512], Dtype::F32);

        let output = mha.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 10, 512]);
    }

    #[test]
    fn test_mqa_attention() {
        // MQA: 8 query heads, 1 kv head
        let mha = MultiHeadAttention::new_mqa(512, 8);
        let x = Tensor::ones(vec![2, 10, 512], Dtype::F32);

        let output = mha.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 10, 512]);
    }

    #[test]
    fn test_multi_head_with_mask() {
        let mha = MultiHeadAttention::new(128, 4);
        let x = Tensor::ones(vec![1, 8, 128], Dtype::F32);

        // 创建 causal mask
        let mask = Tensor::ones(vec![8, 8], Dtype::F32);
        // 这里应该用实际的 mask 值

        let output = mha.forward(&x, Some(&mask));
        assert_eq!(output.shape(), vec![1, 8, 128]);
    }
}
