//! Transformer Decoder 层

use crate::tensor::{Dtype, Tensor};
use crate::ActivationFunctions;
use crate::nn::{Linear, RMSNorm};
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
    /// 缓存（用于反向传播）
    cache: DecoderOnlyLayerCache,
}

/// DecoderOnlyLayer 缓存结构（用于反向传播）
#[derive(Debug, Clone)]
pub struct DecoderOnlyLayerCache {
    /// 层输入
    pub input: Option<Tensor>,
    /// norm1 输入
    pub norm1_input: Option<Tensor>,
    /// attention 输出
    pub attention_output: Option<Tensor>,
    /// 残差后（attention）
    pub attn_residual: Option<Tensor>,
    /// norm2 输入
    pub norm2_input: Option<Tensor>,
    /// FFN gate 输出（SwiGLU 用）
    pub ffn_gate_out: Option<Tensor>,
    /// FFN up 输出
    pub ffn_up_out: Option<Tensor>,
    /// FFN 激活后
    pub ffn_activated: Option<Tensor>,
    /// FFN 输出
    pub ffn_output: Option<Tensor>,
}

impl DecoderOnlyLayerCache {
    pub fn new() -> Self {
        Self {
            input: None,
            norm1_input: None,
            attention_output: None,
            attn_residual: None,
            norm2_input: None,
            ffn_gate_out: None,
            ffn_up_out: None,
            ffn_activated: None,
            ffn_output: None,
        }
    }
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
            cache: DecoderOnlyLayerCache::new(),
        }
    }

    /// 从已有参数创建 Decoder-Only 层
    ///
    /// # 参数
    /// * `attention` - Multi-Head Attention 层
    /// * `norm1` - 第一个归一化层
    /// * `norm2` - 第二个归一化层
    /// * `ffn_up` - FFN 上行投影
    /// * `ffn_down` - FFN 下行投影
    /// * `ffn_gate` - FFN gate 投影（SwiGLU 用，可选）
    pub fn from_params(
        attention: MultiHeadAttention,
        norm1: RMSNorm,
        norm2: RMSNorm,
        ffn_up: Linear,
        ffn_down: Linear,
        ffn_gate: Option<Linear>,
    ) -> Self {
        let embed_dim = ffn_up.in_features;
        let ffn_dim = ffn_up.out_features;

        Self {
            config: DecoderConfig {
                embed_dim,
                num_heads: attention.config.num_heads,
                ffn_dim,
                dropout: 0.0,
                norm_eps: norm1.eps,
                use_rmsnorm: true,
                use_swigl: ffn_gate.is_some(),
            },
            attention,
            norm1,
            norm2,
            ffn_up,
            ffn_down,
            ffn_gate,
            cache: DecoderOnlyLayerCache::new(),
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

    /// 前向传播（缓存中间状态用于反向传播）
    pub fn forward_with_cache(&mut self, x: &Tensor, causal_mask: Option<&Tensor>) -> Tensor {
        // 缓存层输入
        self.cache.input = Some(x.clone());

        // Self-Attention + 残差（缓存）
        let normed = self.norm1.forward_with_cache(x);
        self.cache.norm1_input = Some(x.clone());

        let attn_out = self.attention.forward_with_cache(&normed, causal_mask);
        self.cache.attention_output = Some(attn_out.clone());

        let attn_residual = x + &attn_out;
        self.cache.attn_residual = Some(attn_residual.clone());

        // FFN + 残差（缓存）
        let normed = self.norm2.forward_with_cache(&attn_residual);
        self.cache.norm2_input = Some(attn_residual.clone());

        let ffn_out = if let Some(gate_proj) = &mut self.ffn_gate {
            let gate = gate_proj.forward_with_cache(&normed);
            self.cache.ffn_gate_out = Some(gate.clone());

            let up = self.ffn_up.forward_with_cache(&normed);
            self.cache.ffn_up_out = Some(up.clone());

            let activated = gate.swish();
            self.cache.ffn_activated = Some(activated.clone());

            let gated = &activated * &up;
            self.ffn_down.forward_with_cache(&gated)
        } else {
            let hidden = self.ffn_up.forward_with_cache(&normed);
            self.cache.ffn_up_out = Some(hidden.clone());

            let activated = hidden.gelu();
            self.cache.ffn_activated = Some(activated.clone());

            self.ffn_down.forward_with_cache(&activated)
        };

        self.cache.ffn_output = Some(ffn_out.clone());
        let x = &attn_residual + &ffn_out;

        x
    }

    /// 反向传播
    ///
    /// # 参数
    /// * `grad_output` - 输出梯度，形状 (batch, seq_len, embed_dim)
    /// * `causal_mask` - Causal mask（用于 attention 反向传播）
    ///
    /// # 返回
    /// grad_input - 输入梯度，形状 (batch, seq_len, embed_dim)
    pub fn backward(&mut self, grad_output: &Tensor, _causal_mask: &Tensor) -> Tensor {
        // 从缓存中获取中间状态
        let input = self.cache.input.as_ref()
            .expect("DecoderOnlyLayer: input not cached");
        let _attn_residual = self.cache.attn_residual.as_ref()
            .expect("DecoderOnlyLayer: attn_residual not cached");
        let _attention_output = self.cache.attention_output.as_ref()
            .expect("DecoderOnlyLayer: attention_output not cached");
        let _norm1_input = self.cache.norm1_input.as_ref()
            .expect("DecoderOnlyLayer: norm1_input not cached");
        let _norm2_input = self.cache.norm2_input.as_ref()
            .expect("DecoderOnlyLayer: norm2_input not cached");

        // ===== 反向传播通过第二个残差连接 =====
        // output = attn_residual + ffn_output
        // grad_attn_residual += grad_output
        // grad_ffn_output = grad_output
        let grad_ffn_output = grad_output.clone();

        // ===== 反向传播通过 FFN =====
        // 1. FFN down 反向传播
        let (grad_ffn_down_in, grad_ffn_down_w, grad_ffn_down_b) =
            self.ffn_down.backward(&grad_ffn_output);

        // 设置 ffn_down 梯度
        if let Some(ref mut g) = self.ffn_down.weight.grad {
            *g = &*g + &grad_ffn_down_w.data;
        }
        if let Some(b) = grad_ffn_down_b {
            if let Some(ref mut g) = self.ffn_down.bias.as_mut().unwrap().grad {
                *g = &*g + &b.data;
            }
        }

        // 2. FFN 激活和 up/gate 层反向传播
        let grad_norm2_from_ffn = if let (Some(gate), Some(up), Some(gate_proj)) = (
            &self.cache.ffn_gate_out,
            &self.cache.ffn_up_out,
            &mut self.ffn_gate
        ) {
            // SwiGLU: gated = swish(gate) * up
            let swish_gate = gate.swish();

            // grad_up = grad_ffn_down_in * swish(gate)
            let grad_up = &grad_ffn_down_in * &swish_gate;

            // grad_swish = grad_ffn_down_in * up
            let grad_swish = &grad_ffn_down_in * up;

            // grad_gate = grad_swish * swish'(gate)
            let gate_sigmoid = gate.sigmoid();
            let gate_swish = gate.swish();
            let ones = Tensor::ones(gate.shape(), gate.dtype);
            let grad_swish_gate = &gate_sigmoid * &(ones + gate.clone() - gate_swish);
            let grad_gate = &grad_swish * &grad_swish_gate;

            // 反向传播通过 gate 和 up 投影
            let (_, grad_gate_w, grad_gate_b) = gate_proj.backward(&grad_gate);
            let (grad_norm2_out, grad_up_w, grad_up_b) = self.ffn_up.backward(&grad_up);

            // 累积梯度
            if let Some(ref mut g) = gate_proj.weight.grad {
                *g = &*g + &grad_gate_w.data;
            }
            if let Some(b) = grad_gate_b {
                if let Some(ref mut g) = gate_proj.bias.as_mut().unwrap().grad {
                    *g = &*g + &b.data;
                }
            }
            if let Some(ref mut g) = self.ffn_up.weight.grad {
                *g = &*g + &grad_up_w.data;
            }
            if let Some(b) = grad_up_b {
                if let Some(ref mut g) = self.ffn_up.bias.as_mut().unwrap().grad {
                    *g = &*g + &b.data;
                }
            }

            grad_norm2_out
        } else if let Some(hidden) = &self.cache.ffn_up_out {
            // 标准 FFN: activated = gelu(hidden)
            // grad_hidden = gelu'(hidden) * grad_ffn_down_in
            let grad_gelu = hidden.gelu_backward(&grad_ffn_down_in);
            let (grad_norm2_out, grad_up_w, grad_up_b) = self.ffn_up.backward(&grad_gelu);

            if let Some(ref mut g) = self.ffn_up.weight.grad {
                *g = &*g + &grad_up_w.data;
            }
            if let Some(b) = grad_up_b {
                if let Some(ref mut g) = self.ffn_up.bias.as_mut().unwrap().grad {
                    *g = &*g + &b.data;
                }
            }

            grad_norm2_out
        } else {
            Tensor::zeros_like(&grad_ffn_down_in)
        };

        // ===== 反向传播通过 norm2 =====
        let (grad_norm2_in, grad_norm2_w) = self.norm2.backward(&grad_norm2_from_ffn);

        // 累积 norm2 梯度
        if let Some(ref mut g) = self.norm2.weight.grad {
            *g = &*g + &grad_norm2_w.data;
        }

        // grad_attn_residual = grad_output (从后面来的) + grad_norm2_in (从 FFN 来的)
        let mut grad_attn_residual = grad_output.clone();
        grad_attn_residual = &grad_attn_residual + &grad_norm2_in;

        // ===== 反向传播通过 Attention =====
        let grad_attn_in = self.attention.backward(&grad_attn_residual);

        // ===== 反向传播通过 norm1 =====
        let (grad_norm1_in, grad_norm1_w) = self.norm1.backward(&grad_attn_in);

        // 累积 norm1 梯度
        if let Some(ref mut g) = self.norm1.weight.grad {
            *g = &*g + &grad_norm1_w.data;
        }

        // ===== 反向传播通过第一个残差连接 =====
        // x = input + attention_output
        // grad_input = grad_attn_residual + grad_norm1_in
        let grad_input = Tensor {
            data: input.data.clone() + &grad_norm1_in.data,
            dtype: input.dtype,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        grad_input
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

    /// 前向传播（缓存中间状态用于反向传播）
    pub fn forward_with_cache(&mut self, x: &Tensor, causal_mask: Option<&Tensor>) -> Tensor {
        let mut x = x.clone();
        for layer in &mut self.layers {
            x = layer.forward_with_cache(&x, causal_mask);
        }
        // 最终归一化（缓存）
        x = self.norm.forward_with_cache(&x);
        x
    }

    /// 反向传播
    ///
    /// 从后向前逐层反向传播
    ///
    /// # 参数
    /// * `grad_output` - 输出梯度，形状 (batch, seq_len, embed_dim)
    /// * `causal_mask` - Causal mask
    ///
    /// # 返回
    /// grad_input - 输入梯度，形状 (batch, seq_len, embed_dim)
    pub fn backward(&mut self, grad_output: &Tensor, causal_mask: &Tensor) -> Tensor {
        // 1. 反向传播通过最终归一化层
        let (grad_input, grad_norm_w) = self.norm.backward(grad_output);

        // 设置 norm 梯度
        if let Some(ref mut g) = self.norm.weight.grad {
            *g = &*g + &grad_norm_w.data;
        }

        // 2. 从后向前逐层反向传播
        let mut current_grad = grad_input;
        for layer in self.layers.iter_mut().rev() {
            current_grad = layer.backward(&current_grad, causal_mask);
        }

        current_grad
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
