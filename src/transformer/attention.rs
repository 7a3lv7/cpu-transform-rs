//! Self-Attention 机制

use crate::tensor::{Dtype, Tensor};
use crate::MatMul;
use crate::ActivationFunctions;

/// Scaled Dot-Product Self-Attention
///
/// Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
#[derive(Debug, Clone)]
pub struct SelfAttention {
    /// 嵌入维度
    pub embed_dim: usize,
    /// 缩放因子 1/sqrt(d_k)
    pub scale: f32,
    /// 是否使用 causal mask（decoder 用）
    pub causal: bool,
}

impl SelfAttention {
    /// 创建 Self-Attention
    pub fn new(embed_dim: usize, causal: bool) -> Self {
        let scale = (embed_dim as f32).sqrt().recip();

        Self {
            embed_dim,
            scale,
            causal,
        }
    }

    /// 前向传播
    ///
    /// # 参数
    /// * `q` - Query 张量，形状 (batch, seq_len, embed_dim)
    /// * `k` - Key 张量，形状 (batch, seq_len, embed_dim)
    /// * `v` - Value 张量，形状 (batch, seq_len, embed_dim)
    /// * `mask` - 可选的 attention mask
    ///
    /// # 返回
    /// 输出张量，形状 (batch, seq_len, embed_dim)
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let q_shape = q.shape();
        let k_shape = k.shape();
        let v_shape = v.shape();

        let (batch, seq_len, _) = (q_shape[0], q_shape[1], q_shape[2]);

        assert_eq!(k_shape, q_shape, "k shape must match q shape");
        assert_eq!(v_shape, q_shape, "v shape must match q shape");

        // 1. 计算 QK^T
        // q: (batch, seq_len, embed_dim)
        // k_transpose: (batch, embed_dim, seq_len)
        let k_transpose = k.transpose_batch();
        let attn_scores = q.bmm(&k_transpose); // (batch, seq_len, seq_len)

        // 2. 缩放
        let mut attn_scores = &attn_scores * self.scale;

        // 3. 应用 mask
        if let Some(m) = mask {
            // mask 形状：(seq_len, seq_len) 或 (batch, seq_len, seq_len)
            if m.shape().len() == 2 {
                // 广播到 batch
                for i in 0..batch {
                    for j in 0..seq_len {
                        for l in 0..seq_len {
                            if m.data[[j, l]] == 0.0 {
                                attn_scores.data[[i, j, l]] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            } else {
                // 直接应用
                for i in 0..batch {
                    for j in 0..seq_len {
                        for l in 0..seq_len {
                            if m.data[[i, j, l]] == 0.0 {
                                attn_scores.data[[i, j, l]] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            }
        }

        // 4. Causal mask（防止 attending to future）
        if self.causal {
            let causal_mask = self.create_causal_mask(seq_len);
            for i in 0..batch {
                for j in 0..seq_len {
                    for l in 0..seq_len {
                        if causal_mask.data[[j, l]] == 0.0 {
                            attn_scores.data[[i, j, l]] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }

        // 5. Softmax
        // 沿最后一维 softmax
        let attn_weights = attn_scores.softmax(2); // (batch, seq_len, seq_len)

        // 6. Attention @ V
        let output = attn_weights.bmm(v); // (batch, seq_len, embed_dim)

        output
    }

    /// 创建 causal mask
    pub fn create_causal_mask(&self, seq_len: usize) -> Tensor {
        let mut mask = vec![1.0_f32; seq_len * seq_len];

        for i in 0..seq_len {
            for j in 0..seq_len {
                if j > i {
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

    /// 创建 padding mask
    pub fn create_padding_mask(padding: &[bool], seq_len: usize) -> Tensor {
        let mut mask = vec![1.0_f32; seq_len * seq_len];

        for i in 0..seq_len {
            if padding[i] {
                for j in 0..seq_len {
                    mask[i * seq_len + j] = 0.0;
                    mask[j * seq_len + i] = 0.0;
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

/// Multi-Head Self-Attention 的简化版本（单头）
/// 用于测试和验证
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SimpleSelfAttention {
    embed_dim: usize,
    scale: f32,
    causal: bool,
}

impl SimpleSelfAttention {
    #[allow(dead_code)]
    pub fn new(embed_dim: usize, causal: bool) -> Self {
        let scale = (embed_dim as f32).sqrt().recip();
        Self { embed_dim, scale, causal }
    }

    #[allow(dead_code)]
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Tensor {
        // 简单情况：Q = K = V = x
        self.forward_qkv(x, x, x, mask)
    }

    #[allow(dead_code)]
    pub fn forward_qkv(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let attention = SelfAttention::new(self.embed_dim, self.causal);
        attention.forward(q, k, v, mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_self_attention() {
        let attention = SelfAttention::new(8, false);
        let q = Tensor::ones(vec![2, 4, 8], Dtype::F32);
        let k = Tensor::ones(vec![2, 4, 8], Dtype::F32);
        let v = Tensor::ones(vec![2, 4, 8], Dtype::F32);

        let output = attention.forward(&q, &k, &v, None);
        assert_eq!(output.shape(), vec![2, 4, 8]);
    }

    #[test]
    fn test_causal_attention() {
        let attention = SelfAttention::new(8, true);
        let q = Tensor::ones(vec![1, 4, 8], Dtype::F32);
        let k = Tensor::ones(vec![1, 4, 8], Dtype::F32);
        let v = Tensor::ones(vec![1, 4, 8], Dtype::F32);

        let output = attention.forward(&q, &k, &v, None);
        assert_eq!(output.shape(), vec![1, 4, 8]);
    }

    #[test]
    fn test_causal_mask() {
        let attention = SelfAttention::new(8, false);
        let mask = attention.create_causal_mask(4);

        assert_eq!(mask.shape(), vec![4, 4]);
        // 对角线应该是 1
        assert_eq!(mask.data[[0, 0]], 1.0);
        assert_eq!(mask.data[[1, 1]], 1.0);
        // 上三角应该是 0
        assert_eq!(mask.data[[0, 1]], 0.0);
        assert_eq!(mask.data[[0, 3]], 0.0);
        // 下三角应该是 1
        assert_eq!(mask.data[[1, 0]], 1.0);
        assert_eq!(mask.data[[3, 0]], 1.0);
    }

    #[test]
    fn test_padding_mask() {
        let padding = [false, true, false, true];
        let mask = SelfAttention::create_padding_mask(&padding, 4);

        assert_eq!(mask.shape(), vec![4, 4]);
        // padding 位置应该全为 0
        assert_eq!(mask.data[[1, 0]], 0.0);
        assert_eq!(mask.data[[1, 1]], 0.0);
        assert_eq!(mask.data[[3, 2]], 0.0);
    }

    #[test]
    fn test_simple_self_attention() {
        let attention = SimpleSelfAttention::new(8, false);
        let x = Tensor::ones(vec![2, 4, 8], Dtype::F32);

        let output = attention.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 4, 8]);
    }
}
