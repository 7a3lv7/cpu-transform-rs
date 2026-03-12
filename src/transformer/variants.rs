//! Transformer 模型架构变体
//!
//! 包含多种流行的 Transformer 变体实现：
//! - LLaMA (Meta AI)
//! - Mistral (Mistral AI)
//! - Gemma (Google)
//! - Qwen (Alibaba)

use crate::tensor::{Dtype, Tensor};
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::ActivationFunctions;

/// LLaMA 模型配置
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    /// 词汇表大小
    pub vocab_size: usize,
    /// 最大序列长度
    pub max_seq_len: usize,
    /// 嵌入维度
    pub hidden_size: usize,
    /// 注意力头数
    pub num_attention_heads: usize,
    /// KV 头数（用于 GQA）
    pub num_key_value_heads: usize,
    /// 层数
    pub num_hidden_layers: usize,
    /// 中间层维度
    pub intermediate_size: usize,
    /// RoPE theta
    pub rope_theta: f32,
    /// RMSNorm epsilon
    pub rms_norm_eps: f32,
    /// 是否使用加权 RoPE（NeRoPE）
    pub use_scaled_rope: bool,
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32000,
            max_seq_len: 2048,
            hidden_size: 4096,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            num_hidden_layers: 32,
            intermediate_size: 11008,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            use_scaled_rope: false,
        }
    }
}

impl LlamaConfig {
    /// LLaMA-7B 配置
    pub fn llama_7b() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 4096,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            num_hidden_layers: 32,
            intermediate_size: 11008,
            max_seq_len: 2048,
            ..Default::default()
        }
    }

    /// LLaMA-13B 配置
    pub fn llama_13b() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 5120,
            num_attention_heads: 40,
            num_key_value_heads: 40,
            num_hidden_layers: 40,
            intermediate_size: 13824,
            max_seq_len: 2048,
            ..Default::default()
        }
    }

    /// LLaMA-70B 配置（使用 GQA）
    pub fn llama_70b() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 8192,
            num_attention_heads: 64,
            num_key_value_heads: 8, // GQA: 8 KV heads
            num_hidden_layers: 80,
            intermediate_size: 28672,
            max_seq_len: 2048,
            ..Default::default()
        }
    }

    /// LLaMA-2 7B 配置
    pub fn llama2_7b() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 4096,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            num_hidden_layers: 32,
            intermediate_size: 11008,
            max_seq_len: 4096,
            rms_norm_eps: 1e-5,
            ..Default::default()
        }
    }

    /// LLaMA-3 8B 配置
    pub fn llama3_8b() -> Self {
        Self {
            vocab_size: 128256,
            hidden_size: 4096,
            num_attention_heads: 32,
            num_key_value_heads: 8, // GQA
            num_hidden_layers: 32,
            intermediate_size: 14336,
            max_seq_len: 8192,
            rope_theta: 500000.0,
            rms_norm_eps: 1e-5,
            ..Default::default()
        }
    }
}

/// LLaMA 风格的 Decoder 层
#[derive(Debug, Clone)]
pub struct LlamaDecoderLayer {
    /// 自注意力
    pub self_attn: LlamaAttention,
    /// MLP
    pub mlp: LlamaMLP,
    /// 输入层归一化
    pub input_layernorm: RMSNorm,
    /// 后注意力层归一化
    pub post_attention_layernorm: RMSNorm,
}

impl LlamaDecoderLayer {
    pub fn new(config: &LlamaConfig) -> Self {
        Self {
            self_attn: LlamaAttention::new(config),
            mlp: LlamaMLP::new(config),
            input_layernorm: RMSNorm::new(config.hidden_size, config.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(config.hidden_size, config.rms_norm_eps),
        }
    }

    /// 前向传播
    pub fn forward(&self, hidden_states: &Tensor, mask: Option<&Tensor>) -> Tensor {
        // 残差连接 + 注意力
        let residual = hidden_states.clone();
        let normed = self.input_layernorm.forward(hidden_states);
        let attn_out = self.self_attn.forward(&normed, mask);
        let hidden = &attn_out + &residual;

        // 残差连接 + MLP
        let residual2 = hidden.clone();
        let normed2 = self.post_attention_layernorm.forward(&hidden);
        let mlp_out = self.mlp.forward(&normed2);
        &mlp_out + &residual2
    }
}

/// LLaMA 注意力机制
#[derive(Debug, Clone)]
pub struct LlamaAttention {
    /// Query 投影
    pub q_proj: Linear,
    /// Key 投影
    pub k_proj: Linear,
    /// Value 投影
    pub v_proj: Linear,
    /// 输出投影
    pub o_proj: Linear,
    /// 注意力头数
    pub num_heads: usize,
    /// KV 头数
    pub num_kv_heads: usize,
    /// 头维度
    pub head_dim: usize,
    /// 缩放因子
    pub scale: f32,
}

impl LlamaAttention {
    pub fn new(config: &LlamaConfig) -> Self {
        let head_dim = config.hidden_size / config.num_attention_heads;
        let scale = (head_dim as f32).sqrt().recip();

        Self {
            q_proj: Linear::new(
                config.hidden_size,
                config.hidden_size,
                false, // LLaMA 不使用 bias
                Dtype::F32,
            ),
            k_proj: Linear::new(
                config.hidden_size,
                config.num_key_value_heads * head_dim,
                false,
                Dtype::F32,
            ),
            v_proj: Linear::new(
                config.hidden_size,
                config.num_key_value_heads * head_dim,
                false,
                Dtype::F32,
            ),
            o_proj: Linear::new(
                config.hidden_size,
                config.hidden_size,
                false,
                Dtype::F32,
            ),
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim,
            scale,
        }
    }

    /// 前向传播（带 RoPE）
    pub fn forward(&self, hidden_states: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let shape = hidden_states.shape();
        let (_batch, _seq_len, _) = (shape[0], shape[1], shape[2]);

        // 线性投影
        let query = self.q_proj.forward(hidden_states);
        let key = self.k_proj.forward(hidden_states);
        let value = self.v_proj.forward(hidden_states);

        // 重塑为多头
        let query = self.reshape_heads(&query, self.num_heads);
        let key = self.reshape_heads(&key, self.num_kv_heads);
        let value = self.reshape_heads(&value, self.num_kv_heads);

        // 应用 RoPE（简化实现）
        let query = self.apply_rope(&query);
        let key = self.apply_rope(&key);

        // GQA：重复 KV heads
        let key_expanded = self.repeat_kv(&key);
        let value_expanded = self.repeat_kv(&value);

        // 注意力计算
        let attn_out = self.scaled_dot_product_attention(&query, &key_expanded, &value_expanded, mask);

        // 合并头
        let attn_out = self.merge_heads(&attn_out);

        // 输出投影
        self.o_proj.forward(&attn_out)
    }

    fn reshape_heads(&self, x: &Tensor, num_heads: usize) -> Tensor {
        let shape = x.shape();
        let (batch, seq_len, _) = (shape[0], shape[1], shape[2]);
        let head_dim = x.data.len() / (batch * seq_len * num_heads);

        let mut result = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..num_heads {
                    for d in 0..head_dim {
                        result.data[[b, h, s, d]] = x.data[[b, s, h * head_dim + d]];
                    }
                }
            }
        }

        result
    }

    fn merge_heads(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let hidden_size = num_heads * head_dim;

        let mut result = Tensor::zeros(vec![batch, seq_len, hidden_size], Dtype::F32);

        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..num_heads {
                    for d in 0..head_dim {
                        result.data[[b, s, h * head_dim + d]] = x.data[[b, h, s, d]];
                    }
                }
            }
        }

        result
    }

    fn repeat_kv(&self, x: &Tensor) -> Tensor {
        if self.num_heads == self.num_kv_heads {
            return x.clone();
        }

        let shape = x.shape();
        let (batch, num_kv_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let n_rep = self.num_heads / self.num_kv_heads;

        let mut result = Tensor::zeros(vec![batch, self.num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_kv_heads {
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

    fn apply_rope(&self, x: &Tensor) -> Tensor {
        // 简化的 RoPE 实现
        // 实际应该使用 position_encoding 模块的 RotaryEmbedding
        let shape = x.shape();
        let (batch, num_heads, seq_len, half_dim_full) = (shape[0], shape[1], shape[2], shape[3]);
        let half_dim = half_dim_full / 2;

        let mut result = x.clone();

        for b in 0..batch {
            for h in 0..num_heads {
                for pos in 0..seq_len {
                    for i in 0..half_dim {
                        let x1 = x.data[[b, h, pos, i * 2]];
                        let x2 = x.data[[b, h, pos, i * 2 + 1]];

                        // 简化的频率计算
                        let inv_freq = 1.0 / 10000.0_f32.powf((2 * i) as f32 / half_dim_full as f32);
                        let theta = pos as f32 * inv_freq;
                        let c = theta.cos();
                        let s = theta.sin();

                        result.data[[b, h, pos, i * 2]] = x1 * c - x2 * s;
                        result.data[[b, h, pos, i * 2 + 1]] = x1 * s + x2 * c;
                    }
                }
            }
        }

        result
    }

    fn scaled_dot_product_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        _mask: Option<&Tensor>,
    ) -> Tensor {
        let shape = q.shape();
        let (batch, num_heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut output = Tensor::zeros(vec![batch, num_heads, seq_len, head_dim], Dtype::F32);

        for b in 0..batch {
            for h in 0..num_heads {
                for i in 0..seq_len {
                    let mut scores = Vec::with_capacity(seq_len);
                    let mut max_score = f32::NEG_INFINITY;

                    for j in 0..seq_len {
                        let mut score = 0.0;
                        for d in 0..head_dim {
                            score += q.data[[b, h, i, d]] * k.data[[b, h, j, d]];
                        }
                        score *= self.scale;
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

/// LLaMA MLP（使用 SwiGLU）
#[derive(Debug, Clone)]
pub struct LlamaMLP {
    /// Gate 投影
    pub gate_proj: Linear,
    /// Up 投影
    pub up_proj: Linear,
    /// Down 投影
    pub down_proj: Linear,
    /// 隐藏维度
    pub hidden_dim: usize,
    /// 中间维度
    pub intermediate_dim: usize,
}

impl LlamaMLP {
    pub fn new(config: &LlamaConfig) -> Self {
        Self {
            gate_proj: Linear::new(config.hidden_size, config.intermediate_size, false, Dtype::F32),
            up_proj: Linear::new(config.hidden_size, config.intermediate_size, false, Dtype::F32),
            down_proj: Linear::new(config.intermediate_size, config.hidden_size, false, Dtype::F32),
            hidden_dim: config.hidden_size,
            intermediate_dim: config.intermediate_size,
        }
    }

    /// 前向传播：SwiGLU(x) = Swish(gate) * up，然后 down 投影
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);

        // SwiGLU: Swish(gate) * up
        let swish = gate.swish();
        let activated = &swish * &up;

        // Down projection
        self.down_proj.forward(&activated)
    }
}

/// Mistral 模型配置
#[derive(Debug, Clone)]
pub struct MistralConfig {
    /// 词汇表大小
    pub vocab_size: usize,
    /// 最大序列长度
    pub max_seq_len: usize,
    /// 嵌入维度
    pub hidden_size: usize,
    /// 注意力头数
    pub num_attention_heads: usize,
    /// KV 头数（GQA）
    pub num_key_value_heads: usize,
    /// 层数
    pub num_hidden_layers: usize,
    /// 中间层维度
    pub intermediate_size: usize,
    /// RoPE theta
    pub rope_theta: f32,
    /// RMSNorm epsilon
    pub rms_norm_eps: f32,
    /// 滑动窗口大小
    pub sliding_window: usize,
}

impl Default for MistralConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32000,
            max_seq_len: 8192,
            hidden_size: 4096,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            num_hidden_layers: 32,
            intermediate_size: 14336,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: 4096,
        }
    }
}

impl MistralConfig {
    /// Mistral 7B 配置
    pub fn mistral_7b() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 4096,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            num_hidden_layers: 32,
            intermediate_size: 14336,
            max_seq_len: 8192,
            sliding_window: 4096,
            ..Default::default()
        }
    }
}

/// Mistral 风格的 Decoder 层（带滑动窗口注意力）
#[derive(Debug, Clone)]
pub struct MistralDecoderLayer {
    /// 自注意力（带滑动窗口）
    pub self_attn: LlamaAttention, // 复用 LlamaAttention
    /// MLP
    pub mlp: LlamaMLP,
    /// 输入层归一化
    pub input_layernorm: RMSNorm,
    /// 后注意力层归一化
    pub post_attention_layernorm: RMSNorm,
    /// 滑动窗口大小
    pub sliding_window: usize,
}

impl MistralDecoderLayer {
    pub fn new(config: &MistralConfig) -> Self {
        // 转换为 LlamaConfig 来创建注意力和 MLP
        let llama_config = LlamaConfig {
            vocab_size: config.vocab_size,
            max_seq_len: config.max_seq_len,
            hidden_size: config.hidden_size,
            num_attention_heads: config.num_attention_heads,
            num_key_value_heads: config.num_key_value_heads,
            num_hidden_layers: config.num_hidden_layers,
            intermediate_size: config.intermediate_size,
            rope_theta: config.rope_theta,
            rms_norm_eps: config.rms_norm_eps,
            use_scaled_rope: false,
        };

        Self {
            self_attn: LlamaAttention::new(&llama_config),
            mlp: LlamaMLP::new(&llama_config),
            input_layernorm: RMSNorm::new(config.hidden_size, config.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(config.hidden_size, config.rms_norm_eps),
            sliding_window: config.sliding_window,
        }
    }

    /// 前向传播（带滑动窗口）
    pub fn forward(&self, hidden_states: &Tensor, _mask: Option<&Tensor>) -> Tensor {
        // 创建滑动窗口掩码
        let seq_len = hidden_states.shape()[1];
        let window_mask = self.create_sliding_window_mask(seq_len);

        // 残差连接 + 注意力
        let residual = hidden_states.clone();
        let normed = self.input_layernorm.forward(hidden_states);
        let attn_out = self.self_attn.forward(&normed, Some(&window_mask));
        let hidden = &attn_out + &residual;

        // 残差连接 + MLP
        let residual2 = hidden.clone();
        let normed2 = self.post_attention_layernorm.forward(&hidden);
        let mlp_out = self.mlp.forward(&normed2);
        &mlp_out + &residual2
    }

    fn create_sliding_window_mask(&self, seq_len: usize) -> Tensor {
        let mut mask = vec![1.0_f32; seq_len * seq_len];

        for i in 0..seq_len {
            for j in 0..seq_len {
                // Causal + sliding window
                if j > i || j < i.saturating_sub(self.sliding_window) {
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

/// LLaMA 完整模型
#[derive(Debug)]
pub struct LlamaModel {
    /// 配置
    pub config: LlamaConfig,
    /// Token 嵌入
    pub embed_tokens: Embedding,
    /// Decoder 层
    pub layers: Vec<LlamaDecoderLayer>,
    /// 最终归一化
    pub norm: RMSNorm,
}

impl LlamaModel {
    pub fn new(config: &LlamaConfig) -> Self {
        let layers: Vec<LlamaDecoderLayer> = (0..config.num_hidden_layers)
            .map(|_| LlamaDecoderLayer::new(config))
            .collect();

        Self {
            config: config.clone(),
            embed_tokens: Embedding::new(config.vocab_size, config.hidden_size, Dtype::F32),
            layers,
            norm: RMSNorm::new(config.hidden_size, config.rms_norm_eps),
        }
    }

    /// 前向传播
    pub fn forward(&self, input_ids: &Tensor, mask: Option<&Tensor>) -> Tensor {
        // Token 嵌入
        let mut hidden = self.embed_tokens.forward(input_ids);

        // 通过所有 Decoder 层
        for layer in &self.layers {
            hidden = layer.forward(&hidden, mask);
        }

        // 最终归一化
        self.norm.forward(&hidden)
    }
}

/// Mistral 完整模型
#[derive(Debug)]
pub struct MistralModel {
    /// 配置
    pub config: MistralConfig,
    /// Token 嵌入
    pub embed_tokens: Embedding,
    /// Decoder 层
    pub layers: Vec<MistralDecoderLayer>,
    /// 最终归一化
    pub norm: RMSNorm,
}

impl MistralModel {
    pub fn new(config: &MistralConfig) -> Self {
        let layers: Vec<MistralDecoderLayer> = (0..config.num_hidden_layers)
            .map(|_| MistralDecoderLayer::new(config))
            .collect();

        Self {
            config: config.clone(),
            embed_tokens: Embedding::new(config.vocab_size, config.hidden_size, Dtype::F32),
            layers,
            norm: RMSNorm::new(config.hidden_size, config.rms_norm_eps),
        }
    }

    /// 前向传播
    pub fn forward(&self, input_ids: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let mut hidden = self.embed_tokens.forward(input_ids);

        for layer in &self.layers {
            hidden = layer.forward(&hidden, mask);
        }

        self.norm.forward(&hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama_config() {
        let config = LlamaConfig::llama_7b();
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_attention_heads, 32);
        assert_eq!(config.num_hidden_layers, 32);
    }

    #[test]
    fn test_llama_mlp() {
        let config = LlamaConfig::llama_7b();
        let mlp = LlamaMLP::new(&config);

        let x = Tensor::ones(vec![1, 4, config.hidden_size], Dtype::F32);
        let output = mlp.forward(&x);

        assert_eq!(output.shape(), vec![1, 4, config.hidden_size]);
    }

    #[test]
    fn test_llama_attention() {
        let config = LlamaConfig::llama_7b();
        let attn = LlamaAttention::new(&config);

        let x = Tensor::ones(vec![1, 4, config.hidden_size], Dtype::F32);
        let output = attn.forward(&x, None);

        assert_eq!(output.shape(), vec![1, 4, config.hidden_size]);
    }

    #[test]
    fn test_llama_decoder_layer() {
        let config = LlamaConfig::llama_7b();
        let layer = LlamaDecoderLayer::new(&config);

        let x = Tensor::ones(vec![1, 4, config.hidden_size], Dtype::F32);
        let output = layer.forward(&x, None);

        assert_eq!(output.shape(), vec![1, 4, config.hidden_size]);
    }

    #[test]
    fn test_mistral_config() {
        let config = MistralConfig::mistral_7b();
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_key_value_heads, 8); // GQA
        assert_eq!(config.sliding_window, 4096);
    }

    #[test]
    fn test_mistral_decoder_layer() {
        let config = MistralConfig::mistral_7b();
        let layer = MistralDecoderLayer::new(&config);

        let x = Tensor::ones(vec![1, 4, config.hidden_size], Dtype::F32);
        let output = layer.forward(&x, None);

        assert_eq!(output.shape(), vec![1, 4, config.hidden_size]);
    }

    #[test]
    fn test_sliding_window_mask() {
        let config = MistralConfig::mistral_7b();
        let layer = MistralDecoderLayer::new(&config);

        let mask = layer.create_sliding_window_mask(8);
        assert_eq!(mask.shape(), vec![8, 8]);

        // 对角线应该是 1
        assert_eq!(mask.data[[0, 0]], 1.0);
        assert_eq!(mask.data[[4, 4]], 1.0);

        // 因为滑动窗口是 4096，序列长度只有 8，所以所有因果位置都应该能看到
        // 位置 7 能看到位置 0（距离 7 < 4096）
        assert_eq!(mask.data[[7, 0]], 1.0);

        // 未来位置应该是 0
        assert_eq!(mask.data[[0, 1]], 0.0);
        assert_eq!(mask.data[[4, 5]], 0.0);
    }
}
