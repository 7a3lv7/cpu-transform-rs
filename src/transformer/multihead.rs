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

/// Multi-Head Attention 缓存结构
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct MultiHeadCache {
    /// 缓存的输入
    pub input: Option<Tensor>,
    /// 缓存的 Q 投影
    pub q: Option<Tensor>,
    /// 缓存的 K 投影
    pub k: Option<Tensor>,
    /// 缓存的 V 投影
    pub v: Option<Tensor>,
    /// 缓存的多头 Q
    pub q_heads: Option<Tensor>,
    /// 缓存的多头 K
    pub k_heads: Option<Tensor>,
    /// 缓存的多头 V
    pub v_heads: Option<Tensor>,
    /// 缓存的 Attention 输出
    pub attn_output: Option<Tensor>,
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
    /// 缓存（用于反向传播）
    cache: Option<MultiHeadCache>,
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
            cache: None,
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
            cache: None,
        }
    }

    /// 创建 MQA (Multi-Query Attention)
    ///
    /// MQA 是 GQA 的极端情况，只有一个 key/value head
    pub fn new_mqa(embed_dim: usize, num_heads: usize) -> Self {
        Self::new_gqa(embed_dim, num_heads, 1)
    }

    /// 从已有参数创建 MultiHeadAttention
    ///
    /// # 参数
    /// * `wq` - Query 投影层
    /// * `wk` - Key 投影层
    /// * `wv` - Value 投影层
    /// * `wo` - 输出投影层
    /// * `num_heads` - Query 的头数
    /// * `kv_heads` - Key/Value 的头数（用于 GQA/MQA）
    pub fn from_params(wq: Linear, wk: Linear, wv: Linear, wo: Linear, num_heads: usize, kv_heads: usize) -> Self {
        let embed_dim = wq.in_features;
        let head_dim = embed_dim / num_heads;

        Self {
            config: MultiHeadConfig {
                embed_dim,
                num_heads,
                head_dim,
                qkv_bias: wq.bias.is_some(),
            },
            wq,
            wk,
            wv,
            wo,
            kv_heads,
            cache: None,
        }
    }

    /// 清除缓存
    pub fn clear_cache(&mut self) {
        self.cache = None;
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

    /// 前向传播（缓存输入用于反向传播）
    pub fn forward_with_cache(&mut self, x: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let shape = x.shape();
        let (_batch, _seq_len, _) = (shape[0], shape[1], shape[2]);

        // 1. 线性投影（缓存输入）
        let q = self.wq.forward_with_cache(x);
        let k = self.wk.forward_with_cache(x);
        let v = self.wv.forward_with_cache(x);

        // 2. 重塑为多头
        let q_heads = self.reshape_heads(&q);
        let k_heads = self.reshape_kv_heads(&k);
        let v_heads = self.reshape_kv_heads(&v);

        // 3. 计算 attention
        let attn_out = self.scaled_dot_product_attention(&q_heads, &k_heads, &v_heads, mask);

        // 4. 合并头
        let attn_merged = self.merge_heads(&attn_out);

        // 5. 输出投影（缓存输入）
        let output = self.wo.forward_with_cache(&attn_merged);

        // 保存缓存
        self.cache = Some(MultiHeadCache {
            input: Some(x.clone()),
            q: Some(q),
            k: Some(k),
            v: Some(v),
            q_heads: Some(q_heads),
            k_heads: Some(k_heads),
            v_heads: Some(v_heads),
            attn_output: Some(attn_merged),
        });

        output
    }

    /// 反向传播
    ///
    /// # 参数
    /// * `grad_output` - 输出梯度，形状 (batch, seq_len, embed_dim)
    ///
    /// # 返回
    /// grad_input - 输入梯度，形状 (batch, seq_len, embed_dim)
    /// 梯度同时累积到各权重参数的 grad 字段
    pub fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let cache = self.cache.as_ref()
            .expect("MultiHeadAttention: cache not set, call forward_with_cache first");

        let _input = cache.input.as_ref()
            .expect("MultiHeadAttention: input not cached");
        let q_heads = cache.q_heads.as_ref().unwrap();
        let k_heads = cache.k_heads.as_ref().unwrap();
        let v_heads = cache.v_heads.as_ref().unwrap();

        // 1. 反向传播通过输出投影层 wo
        let (grad_attn_merged, grad_wo_weight, grad_wo_bias) = self.wo.backward(grad_output);

        // 设置 wo 梯度
        if let Some(ref mut g) = self.wo.weight.grad {
            *g = &*g + &grad_wo_weight.data;
        }
        if let Some(b) = grad_wo_bias {
            if let Some(ref mut g) = self.wo.bias.as_mut().unwrap().grad {
                *g = &*g + &b.data;
            }
        }

        // 2. 反向传播通过 merge_heads（只是重塑，梯度也是重塑）
        let grad_attn_out = self.reshape_heads_backward(&grad_attn_merged);

        // 3. 反向传播通过 scaled_dot_product_attention
        let (grad_q_heads, grad_k_heads, grad_v_heads) = self.scaled_dot_product_attention_backward(
            q_heads, k_heads, v_heads, &grad_attn_out, None,
        );

        // 4. 反向传播通过 reshape_heads/reshape_kv_heads
        let grad_q = self.reshape_heads_backward(&grad_q_heads);
        let grad_k = self.reshape_kv_heads_backward(&grad_k_heads);
        let grad_v = self.reshape_kv_heads_backward(&grad_v_heads);

        // 5. 反向传播通过 Q/K/V 投影层
        let (grad_q_in, grad_wq_w, grad_wq_b) = self.wq.backward(&grad_q);
        let (grad_k_in, grad_wk_w, grad_wk_b) = self.wk.backward(&grad_k);
        let (grad_v_in, grad_wv_w, grad_wv_b) = self.wv.backward(&grad_v);

        // 设置 Q/K/V 梯度
        if let Some(ref mut g) = self.wq.weight.grad {
            *g = &*g + &grad_wq_w.data;
        }
        if let Some(b) = grad_wq_b {
            if let Some(ref mut g) = self.wq.bias.as_mut().unwrap().grad {
                *g = &*g + &b.data;
            }
        }
        if let Some(ref mut g) = self.wk.weight.grad {
            *g = &*g + &grad_wk_w.data;
        }
        if let Some(b) = grad_wk_b {
            if let Some(ref mut g) = self.wk.bias.as_mut().unwrap().grad {
                *g = &*g + &b.data;
            }
        }
        if let Some(ref mut g) = self.wv.weight.grad {
            *g = &*g + &grad_wv_w.data;
        }
        if let Some(b) = grad_wv_b {
            if let Some(ref mut g) = self.wv.bias.as_mut().unwrap().grad {
                *g = &*g + &b.data;
            }
        }

        // 6. 返回输入梯度（Q/K/V 共享输入，梯度相加）
        &(&grad_q_in + &grad_k_in) + &grad_v_in
    }

    /// Scaled Dot-Product Attention 反向传播
    ///
    /// # 返回
    /// (grad_q, grad_k, grad_v)
    fn scaled_dot_product_attention_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        grad_output: &Tensor,
        _mask: Option<&Tensor>,
    ) -> (Tensor, Tensor, Tensor) {
        let shape = q.shape();
        let (_batch, num_heads, _seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let scale = (head_dim as f32).sqrt().recip();

        // 扩展 K/V（如果是 GQA/MQA）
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

        // 计算 Q @ K^T
        let k_transpose = self.transpose_last_two_dims(&k_expanded);
        let attn_scores = self.batch_matmul_4d(q, &k_transpose);

        // 缩放
        let attn_scores_scaled = &attn_scores * scale;

        // Softmax
        let attn_weights = self.softmax_4d(&attn_scores_scaled);

        // Attention @ V = output
        // output = attn_weights @ v_expanded

        // 反向传播
        // 1. grad_v = attn_weights^T @ grad_output
        let attn_weights_t = self.transpose_last_two_dims_for_4d(&attn_weights);
        let grad_v_expanded = self.batch_matmul_4d(&attn_weights_t, grad_output);

        // 2. grad_attn_weights = grad_output @ v^T
        let v_expanded_t = self.transpose_last_two_dims_for_4d(&v_expanded);
        let grad_attn_weights = self.batch_matmul_4d(grad_output, &v_expanded_t);

        // 3. Softmax 反向传播
        let grad_attn_scores = self.softmax_4d_backward(&attn_weights, &grad_attn_weights);

        // 4. 缩放反向传播（乘以 scale）
        let grad_attn_scores_unscaled = &grad_attn_scores * scale;

        // 5. grad_q = grad_attn_scores @ K
        let grad_q = self.batch_matmul_4d(&grad_attn_scores_unscaled, &k_expanded);

        // 6. grad_k_transpose = Q^T @ grad_attn_scores
        let q_t = self.transpose_last_two_dims_for_4d(q);
        let grad_k_transpose = self.batch_matmul_4d(&q_t, &grad_attn_scores_unscaled);

        // 7. grad_k = transpose(grad_k_transpose)
        let grad_k = self.transpose_last_two_dims_for_4d(&grad_k_transpose);

        // 如果是 GQA/MQA，需要合并梯度
        if self.kv_heads < num_heads {
            let grad_k_reduced = self.reduce_kv_heads(&grad_k, num_heads / self.kv_heads);
            let grad_v_reduced = self.reduce_kv_heads(&grad_v_expanded, num_heads / self.kv_heads);
            (grad_q, grad_k_reduced, grad_v_reduced)
        } else {
            (grad_q, grad_k, grad_v_expanded)
        }
    }

    /// 减少 KV heads（反向传播时合并梯度）
    fn reduce_kv_heads(&self, x: &Tensor, n_rep: usize) -> Tensor {
        let shape = x.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let kv_heads = num_heads / n_rep;

        let mut result = Tensor::zeros(vec![batch, kv_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..kv_heads {
                for s in 0..seq_len {
                    for d in 0..head_dim {
                        let mut sum = 0.0;
                        for rep in 0..n_rep {
                            sum += x.data[[b, h * n_rep + rep, s, d]];
                        }
                        result.data[[b, h, s, d]] = sum;
                    }
                }
            }
        }

        result
    }

    /// 4D softmax 反向传播
    fn softmax_4d_backward(&self, softmax_out: &Tensor, grad_output: &Tensor) -> Tensor {
        let shape = softmax_out.shape();
        let (batch, num_heads, seq_len, dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut grad_input = Tensor::zeros(shape.clone(), Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    // 对于这个序列的每个位置
                    for j in 0..dim {
                        let s_j = softmax_out.data[[b, h, i, j]];
                        let _g_j = grad_output.data[[b, h, i, j]];

                        // 计算这个位置的梯度
                        for k in 0..dim {
                            let s_k = softmax_out.data[[b, h, i, k]];
                            let g_k = grad_output.data[[b, h, i, k]];

                            // Jacobian: s_j * (δ[j==k] - s_k)
                            let jacobian = if j == k { s_j * (1.0 - s_k) } else { -s_j * s_k };
                            grad_input.data[[b, h, i, j]] += jacobian * g_k;
                        }
                    }
                }
            }
        }

        grad_input
    }

    /// 4D 张量转置（最后两维）
    fn transpose_last_two_dims_for_4d(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, num_heads, m, n) = (shape[0], shape[1], shape[2], shape[3]);

        let mut result = Tensor::zeros(vec![batch, num_heads, n, m], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..m {
                    for j in 0..n {
                        result.data[[b, h, j, i]] = x.data[[b, h, i, j]];
                    }
                }
            }
        }

        result
    }

    /// 重塑反向传播（heads -> seq）
    /// 将 (batch, seq_len, embed_dim) 转换回 (batch, num_heads, seq_len, head_dim)
    fn reshape_heads_backward(&self, grad_merged: &Tensor) -> Tensor {
        let shape = grad_merged.shape();
        let (batch, seq_len, _embed_dim) = (shape[0], shape[1], shape[2]);

        // 重塑为 (batch, seq_len, num_heads, head_dim)
        let reshaped = grad_merged.reshape(vec![batch, seq_len, self.config.num_heads, self.config.head_dim]);

        // 转置回 (batch, num_heads, seq_len, head_dim)
        self.transpose_for_scores_backward(&reshaped)
    }

    /// 转置反向传播
    fn transpose_for_scores_backward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, seq_len, num_heads, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut result = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..num_heads {
                    for d in 0..head_dim {
                        result.data[[b, h, s, d]] = x.data[[b, s, h, d]];
                    }
                }
            }
        }

        result
    }

    /// KV 重塑反向传播
    /// 将 (batch, seq_len, kv_dim) 转换回 (batch, kv_heads, seq_len, head_dim)
    fn reshape_kv_heads_backward(&self, grad_merged: &Tensor) -> Tensor {
        let shape = grad_merged.shape();
        let (batch, seq_len, _kv_dim) = (shape[0], shape[1], shape[2]);

        // 重塑为 (batch, seq_len, kv_heads, head_dim)
        let reshaped = grad_merged.reshape(vec![batch, seq_len, self.kv_heads, self.config.head_dim]);

        // 转置回 (batch, kv_heads, seq_len, head_dim)
        self.transpose_for_scores_backward(&reshaped)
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
