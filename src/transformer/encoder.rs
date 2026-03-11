//! Transformer Encoder 层

use crate::tensor::{Dtype, Tensor};
use crate::ActivationFunctions;
use crate::nn::{Linear, LayerNorm, RMSNorm};
use crate::transformer::MultiHeadAttention;

/// Encoder 层配置
#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub ffn_dim: usize,
    pub dropout: f32,
    pub norm_eps: f32,
    pub use_rmsnorm: bool,
    pub use_swigl: bool,
}

impl EncoderConfig {
    pub fn new(embed_dim: usize, num_heads: usize) -> Self {
        // 默认 FFN 维度为 4 * embed_dim（Transformer 标准）
        let ffn_dim = 4 * embed_dim;

        Self {
            embed_dim,
            num_heads,
            ffn_dim,
            dropout: 0.0,
            norm_eps: 1e-6,
            use_rmsnorm: false,
            use_swigl: false,
        }
    }

    pub fn with_dropout(mut self, dropout: f32) -> Self {
        self.dropout = dropout;
        self
    }

    pub fn with_rmsnorm(mut self, use_rmsnorm: bool) -> Self {
        self.use_rmsnorm = use_rmsnorm;
        self
    }

    pub fn with_swigl(mut self, use_swigl: bool) -> Self {
        self.use_swigl = use_swigl;
        self
    }
}

/// Transformer Encoder 层
///
/// 结构：
/// 1. Multi-Head Attention + 残差 + 归一化
/// 2. Feed-Forward Network + 残差 + 归一化
#[derive(Debug, Clone)]
pub struct EncoderLayer {
    /// 配置
    pub config: EncoderConfig,
    /// Self-Attention
    pub attention: MultiHeadAttention,
    /// 归一化 1（attention 前）
    pub norm1: Box<dyn Normalizer>,
    /// 归一化 2（FFN 前）
    pub norm2: Box<dyn Normalizer>,
    /// FFN 上行投影
    pub ffn_up: Linear,
    /// FFN 下行投影
    pub ffn_down: Linear,
    /// FFN gate 投影（SwiGLU 用）
    pub ffn_gate: Option<Linear>,
}

/// 归一化 trait（支持 LayerNorm 和 RMSNorm）
pub trait Normalizer: std::fmt::Debug + Send + Sync {
    fn forward(&self, x: &Tensor) -> Tensor;
    fn clone_box(&self) -> Box<dyn Normalizer>;
}

#[derive(Debug, Clone)]
struct LayerNormWrapper(LayerNorm);

impl Normalizer for LayerNormWrapper {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.0.forward(x)
    }
    fn clone_box(&self) -> Box<dyn Normalizer> {
        Box::new(self.clone())
    }
}

#[derive(Debug, Clone)]
struct RMSNormWrapper(RMSNorm);

impl Normalizer for RMSNormWrapper {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.0.forward(x)
    }
    fn clone_box(&self) -> Box<dyn Normalizer> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn Normalizer> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

impl EncoderLayer {
    /// 创建 Encoder 层
    pub fn new(config: EncoderConfig) -> Self {
        let attention = MultiHeadAttention::new(config.embed_dim, config.num_heads);

        // 创建归一化层
        let norm1: Box<dyn Normalizer> = if config.use_rmsnorm {
            Box::new(RMSNormWrapper(RMSNorm::new(config.embed_dim, config.norm_eps)))
        } else {
            Box::new(LayerNormWrapper(LayerNorm::new(config.embed_dim, config.norm_eps)))
        };

        let norm2: Box<dyn Normalizer> = if config.use_rmsnorm {
            Box::new(RMSNormWrapper(RMSNorm::new(config.embed_dim, config.norm_eps)))
        } else {
            Box::new(LayerNormWrapper(LayerNorm::new(config.embed_dim, config.norm_eps)))
        };

        // FFN 层
        let ffn_up = Linear::new(config.embed_dim, config.ffn_dim, true, Dtype::F32);
        let ffn_down = Linear::new(config.ffn_dim, config.embed_dim, true, Dtype::F32);

        // SwiGLU 需要额外的 gate 投影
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

    /// 前向传播
    ///
    /// # 参数
    /// * `x` - 输入张量，形状 (batch, seq_len, embed_dim)
    /// * `mask` - 可选的 attention mask
    ///
    /// # 返回
    /// 输出张量，形状 (batch, seq_len, embed_dim)
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Tensor {
        // 1. Pre-norm + Attention + 残差
        let normed = self.norm1.forward(x);
        let attn_out = self.attention.forward(&normed, mask);
        let x = x + &attn_out; // 残差连接

        // 2. Pre-norm + FFN + 残差
        let normed = self.norm2.forward(&x);
        let ffn_out = self.forward_ffn(&normed);
        let x = &x + &ffn_out; // 残差连接

        x
    }

    /// Feed-Forward 网络
    fn forward_ffn(&self, x: &Tensor) -> Tensor {
        if let Some(gate_proj) = &self.ffn_gate {
            // SwiGLU: Swish(gate) ⊗ up
            let gate = gate_proj.forward(x);
            let up = self.ffn_up.forward(x);
            let activated = self.swish(&gate);
            let gated = &activated * &up;
            self.ffn_down.forward(&gated)
        } else {
            // 标准 FFN: GELU(xW1 + b1)W2 + b2
            let hidden = self.ffn_up.forward(x);
            let activated = hidden.gelu();
            self.ffn_down.forward(&activated)
        }
    }

    /// Swish 激活
    fn swish(&self, x: &Tensor) -> Tensor {
        x.swish()
    }
}

/// Encoder 堆叠（多层 Encoder）
#[derive(Debug, Clone)]
pub struct EncoderStack {
    pub layers: Vec<EncoderLayer>,
}

impl EncoderStack {
    /// 创建 Encoder 堆叠
    pub fn new(num_layers: usize, config: EncoderConfig) -> Self {
        let layers: Vec<EncoderLayer> = (0..num_layers)
            .map(|_| EncoderLayer::new(config.clone()))
            .collect();

        Self { layers }
    }

    /// 从现有层创建
    pub fn from_layers(layers: Vec<EncoderLayer>) -> Self {
        Self { layers }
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
        let mut x = x.clone();
        for layer in &self.layers {
            x = layer.forward(&x, mask);
        }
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
    fn test_encoder_layer() {
        let config = EncoderConfig::new(128, 4);
        let layer = EncoderLayer::new(config);
        let x = Tensor::ones(vec![2, 10, 128], Dtype::F32);

        let output = layer.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 10, 128]);
    }

    #[test]
    fn test_encoder_layer_rmsnorm() {
        let config = EncoderConfig::new(128, 4).with_rmsnorm(true);
        let layer = EncoderLayer::new(config);
        let x = Tensor::ones(vec![2, 10, 128], Dtype::F32);

        let output = layer.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 10, 128]);
    }

    #[test]
    fn test_encoder_layer_swigl() {
        let config = EncoderConfig::new(128, 4).with_swigl(true);
        let layer = EncoderLayer::new(config);
        let x = Tensor::ones(vec![2, 10, 128], Dtype::F32);

        let output = layer.forward(&x, None);
        assert_eq!(output.shape(), vec![2, 10, 128]);
    }

    #[test]
    fn test_encoder_stack() {
        let config = EncoderConfig::new(256, 8);
        let stack = EncoderStack::new(4, config);
        let x = Tensor::ones(vec![1, 16, 256], Dtype::F32);

        let output = stack.forward(&x, None);
        assert_eq!(output.shape(), vec![1, 16, 256]);
    }

    #[test]
    fn test_encoder_with_mask() {
        let config = EncoderConfig::new(128, 4);
        let layer = EncoderLayer::new(config);
        let x = Tensor::ones(vec![1, 8, 128], Dtype::F32);

        // 创建 padding mask
        let mask = Tensor::ones(vec![8, 8], Dtype::F32);
        let output = layer.forward(&x, Some(&mask));
        assert_eq!(output.shape(), vec![1, 8, 128]);
    }
}
