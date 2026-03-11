//! Transformer Decoder 层

use crate::tensor::{Dtype, Tensor};
use crate::ActivationFunctions;
use crate::nn::{Linear, LayerNorm, RMSNorm};
use crate::transformer::MultiHeadAttention;

/// Decoder 层配置
pub type DecoderConfig = crate::transformer::encoder::EncoderConfig;

/// Transformer Decoder 层
///
/// 结构：
/// 1. Masked Self-Attention + 残差 + 归一化
/// 2. Cross-Attention (Encoder-Decoder) + 残差 + 归一化
/// 3. Feed-Forward Network + 残差 + 归一化
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    /// 配置
    pub config: DecoderConfig,
    /// Masked Self-Attention
    pub self_attention: MultiHeadAttention,
    /// Cross-Attention
    pub cross_attention: MultiHeadAttention,
    /// 归一化 1（self-attention 前）- RMSNorm
    pub norm1: RMSNorm,
    /// 归一化 2（cross-attention 前）- RMSNorm
    pub norm2: RMSNorm,
    /// 归一化 3（FFN 前）- RMSNorm
    pub norm3: RMSNorm,
    /// FFN 上行投影
    pub ffn_up: Linear,
    /// FFN 下行投影
    pub ffn_down: Linear,
    /// FFN gate 投影（SwiGLU 用）
    pub ffn_gate: Option<Linear>,
}

impl DecoderLayer {
    /// 创建 Decoder 层
    pub fn new(config: DecoderConfig) -> Self {
        // Self-attention 和 cross-attention 使用相同的头数
        let self_attention = MultiHeadAttention::new(config.embed_dim, config.num_heads);
        let cross_attention = MultiHeadAttention::new(config.embed_dim, config.num_heads);

        // 使用 RMSNorm（更简单）
        let norm1 = RMSNorm::new(config.embed_dim, config.norm_eps);
        let norm2 = RMSNorm::new(config.embed_dim, config.norm_eps);
        let norm3 = RMSNorm::new(config.embed_dim, config.norm_eps);

        // FFN 层
        let ffn_up = Linear::new(config.embed_dim, config.ffn_dim, true, Dtype::F32);
        let ffn_down = Linear::new(config.ffn_dim, config.embed_dim, true, Dtype::F32);

        let ffn_gate = if config.use_swigl {
            Some(Linear::new(config.embed_dim, config.ffn_dim, true, Dtype::F32))
        } else {
            None
        };

        Self {
            config,
            self_attention,
            cross_attention,
            norm1,
            norm2,
            norm3,
            ffn_up,
            ffn_down,
            ffn_gate,
        }
    }

    /// 前向传播
    ///
    /// # 参数
    /// * `x` - 输入张量，形状 (batch, tgt_seq_len, embed_dim)
    /// * `encoder_output` - Encoder 输出，形状 (batch, src_seq_len, embed_dim)
    /// * `causal_mask` - 可选的 causal mask
    /// * `padding_mask` - 可选的 padding mask（用于 cross-attention）
    ///
    /// # 返回
    /// 输出张量，形状 (batch, tgt_seq_len, embed_dim)
    pub fn forward(
        &self,
        x: &Tensor,
        encoder_output: &Tensor,
        causal_mask: Option<&Tensor>,
        padding_mask: Option<&Tensor>,
    ) -> Tensor {
        // 1. Masked Self-Attention + 残差
        let normed = self.norm1.forward(x);
        let self_attn_out = self.self_attention.forward(&normed, causal_mask);
        let x = x + &self_attn_out;

        // 2. Cross-Attention + 残差
        // Query 来自 decoder，Key/Value 来自 encoder
        let normed = self.norm2.forward(&x);
        let cross_attn_out = self.cross_attention_forward(&normed, encoder_output, padding_mask);
        let x = &x + &cross_attn_out;

        // 3. FFN + 残差
        let normed = self.norm3.forward(&x);
        let ffn_out = self.forward_ffn(&normed);
        let x = &x + &ffn_out;

        x
    }

    /// Cross-Attention 前向传播
    ///
    /// Q 来自 decoder，K/V 来自 encoder
    fn cross_attention_forward(
        &self,
        x: &Tensor,
        encoder_output: &Tensor,
        mask: Option<&Tensor>,
    ) -> Tensor {
        // Q 从 decoder 来
        let q = self.cross_attention.wq.forward(x);
        // K/V 从 encoder 来
        let k = self.cross_attention.wk.forward(encoder_output);
        let v = self.cross_attention.wv.forward(encoder_output);

        // 重塑为多头
        let q = self.cross_attention.reshape_heads(&q);
        let k = self.cross_attention.reshape_kv_heads(&k);
        let v = self.cross_attention.reshape_kv_heads(&v);

        // 计算 attention
        let attn_out = self.cross_attention.scaled_dot_product_attention(&q, &k, &v, mask);

        // 合并头
        let attn_out = self.cross_attention.merge_heads(&attn_out);

        // 输出投影
        self.cross_attention.wo.forward(&attn_out)
    }

    /// Feed-Forward 网络
    fn forward_ffn(&self, x: &Tensor) -> Tensor {
        if let Some(gate_proj) = &self.ffn_gate {
            // SwiGLU
            let gate = gate_proj.forward(x);
            let up = self.ffn_up.forward(x);
            let activated = gate.swish();
            let gated = &activated * &up;
            self.ffn_down.forward(&gated)
        } else {
            // 标准 FFN
            let hidden = self.ffn_up.forward(x);
            let activated = hidden.gelu();
            self.ffn_down.forward(&activated)
        }
    }
}

/// Decoder 堆叠（多层 Decoder）
#[derive(Debug, Clone)]
pub struct DecoderStack {
    pub layers: Vec<DecoderLayer>,
}

impl DecoderStack {
    /// 创建 Decoder 堆叠
    pub fn new(num_layers: usize, config: DecoderConfig) -> Self {
        let layers: Vec<DecoderLayer> = (0..num_layers)
            .map(|_| DecoderLayer::new(config.clone()))
            .collect();

        Self { layers }
    }

    /// 从现有层创建
    pub fn from_layers(layers: Vec<DecoderLayer>) -> Self {
        Self { layers }
    }

    /// 前向传播
    ///
    /// # 参数
    /// * `x` - 输入张量，形状 (batch, tgt_seq_len, embed_dim)
    /// * `encoder_output` - Encoder 输出，形状 (batch, src_seq_len, embed_dim)
    /// * `causal_mask` - 可选的 causal mask
    /// * `padding_mask` - 可选的 padding mask
    ///
    /// # 返回
    /// 输出张量，形状 (batch, tgt_seq_len, embed_dim)
    pub fn forward(
        &self,
        x: &Tensor,
        encoder_output: &Tensor,
        causal_mask: Option<&Tensor>,
        padding_mask: Option<&Tensor>,
    ) -> Tensor {
        let mut x = x.clone();
        for layer in &self.layers {
            x = layer.forward(&x, encoder_output, causal_mask, padding_mask);
        }
        x
    }

    /// 获取层数
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

/// Decoder-Only 层（GPT 风格）
#[derive(Debug, Clone)]
pub struct DecoderOnlyLayer {
    /// 配置
    pub config: DecoderConfig,
    /// Self-Attention
    pub attention: MultiHeadAttention,
    /// 归一化 1
    pub norm1: RMSNorm,
    /// 归一化 2
    pub norm2: RMSNorm,
    /// FFN 上行投影
    pub ffn_up: Linear,
    /// FFN 下行投影
    pub ffn_down: Linear,
    /// FFN gate 投影（SwiGLU 用）
    pub ffn_gate: Option<Linear>,
}

impl DecoderOnlyLayer {
    /// 创建 Decoder-Only 层
    pub fn new(config: DecoderConfig) -> Self {
        let attention = MultiHeadAttention::new(config.embed_dim, config.num_heads);
        let norm1 = RMSNorm::new(config.embed_dim, config.norm_eps);
        let norm2 = RMSNorm::new(config.embed_dim, config.norm_eps);

        let ffn_up = Linear::new(config.embed_dim, config.ffn_dim, true, Dtype::F32);
        let ffn_down = Linear::new(config.ffn_dim, config.embed_dim, true, Dtype::F32);

        let ffn_gate = if config.use_swigl {
            Some(Linear::new(config.embed_dim, config.ffn_dim, true, Dtype::F32))
        } else {
            None
        };

        Self {
            config,
            attention,
            norm1,
            norm2,
            ffn_up,
            ffn_down,
            ffn_gate,
        }
    }

    /// 前向传播（仅 self-attention）
    pub fn forward(&self, x: &Tensor, causal_mask: Option<&Tensor>) -> Tensor {
        // Self-Attention + 残差
        let normed = self.norm1.forward(x);
        let attn_out = self.attention.forward(&normed, causal_mask);
        let x = x + &attn_out;

        // FFN + 残差
        let normed = self.norm2.forward(&x);
        let ffn_out = if let Some(gate_proj) = &self.ffn_gate {
            let gate = gate_proj.forward(&normed);
            let up = self.ffn_up.forward(&normed);
            let activated = gate.swish();
            let gated = &activated * &up;
            self.ffn_down.forward(&gated)
        } else {
            let hidden = self.ffn_up.forward(&normed);
            let activated = hidden.gelu();
            self.ffn_down.forward(&activated)
        };
        let x = &x + &ffn_out;

        x
    }
}

/// Decoder-Only 堆叠（GPT 风格）
#[derive(Debug, Clone)]
pub struct DecoderOnlyStack {
    pub layers: Vec<DecoderOnlyLayer>,
    pub norm: RMSNorm,
}

impl DecoderOnlyStack {
    /// 创建 Decoder-Only 堆叠
    pub fn new(num_layers: usize, config: DecoderConfig) -> Self {
        let layers: Vec<DecoderOnlyLayer> = (0..num_layers)
            .map(|_| DecoderOnlyLayer::new(config.clone()))
            .collect();

        let norm = RMSNorm::new(config.embed_dim, config.norm_eps);

        Self { layers, norm }
    }

    /// 前向传播
    pub fn forward(&self, x: &Tensor, causal_mask: Option<&Tensor>) -> Tensor {
        let mut x = x.clone();
        for layer in &self.layers {
            x = layer.forward(&x, causal_mask);
        }
        // 最终归一化
        x = self.norm.forward(&x);
        x
    }

    /// 获取层数
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decoder_layer() {
        let config = DecoderConfig::new(128, 4);
        let layer = DecoderLayer::new(config);

        let x = Tensor::ones(vec![2, 8, 128], Dtype::F32);
        let enc_out = Tensor::ones(vec![2, 10, 128], Dtype::F32);
        let causal_mask = Tensor::ones(vec![8, 8], Dtype::F32);

        let output = layer.forward(&x, &enc_out, Some(&causal_mask), None);
        assert_eq!(output.shape(), vec![2, 8, 128]);
    }

    #[test]
    fn test_decoder_stack() {
        let config = DecoderConfig::new(256, 8);
        let stack = DecoderStack::new(4, config);

        let x = Tensor::ones(vec![1, 8, 256], Dtype::F32);
        let enc_out = Tensor::ones(vec![1, 10, 256], Dtype::F32);

        let output = stack.forward(&x, &enc_out, None, None);
        assert_eq!(output.shape(), vec![1, 8, 256]);
    }

    #[test]
    fn test_decoder_only_layer() {
        let config = DecoderConfig::new(128, 4);
        let layer = DecoderOnlyLayer::new(config);

        let x = Tensor::ones(vec![2, 8, 128], Dtype::F32);
        let output = layer.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 8, 128]);
    }

    #[test]
    fn test_decoder_only_stack() {
        let config = DecoderConfig::new(256, 8);
        let stack = DecoderOnlyStack::new(4, config);

        let x = Tensor::ones(vec![1, 16, 256], Dtype::F32);
        let output = stack.forward(&x, None);
        assert_eq!(output.shape(), vec![1, 16, 256]);
    }
}
