//! 完整 Transformer 模型

use crate::tensor::{Dtype, Tensor};
use crate::nn::{Embedding, Linear, LayerNorm, RMSNorm};
use crate::transformer::encoder::{EncoderConfig, EncoderStack};
use crate::transformer::decoder::{DecoderConfig, DecoderStack, DecoderOnlyStack};

/// Transformer 模型配置
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    // 词汇表大小
    pub vocab_size: usize,
    // 最大序列长度
    pub max_seq_len: usize,
    // 嵌入维度
    pub embed_dim: usize,
    // 注意力头数
    pub num_heads: usize,
    // Encoder 层数
    pub num_encoder_layers: usize,
    // Decoder 层数
    pub num_decoder_layers: usize,
    // FFN 维度
    pub ffn_dim: usize,
    // Dropout 率
    pub dropout: f32,
    // 归一化 epsilon
    pub norm_eps: f32,
    // 是否使用 RMSNorm
    pub use_rmsnorm: bool,
    // 是否使用 SwiGLU
    pub use_swigl: bool,
    // 是否使用 RoPE
    pub use_rope: bool,
    // 是否使用 GQA（Grouped-Query Attention）
    pub use_gqa: bool,
    // GQA 的 KV 头数
    pub kv_heads: usize,
    // 模型类型
    pub model_type: ModelType,
}

/// 模型类型
#[derive(Debug, Clone, Copy)]
pub enum ModelType {
    /// 标准 Encoder-Decoder（Transformer 原始架构）
    EncoderDecoder,
    /// Decoder-Only（GPT 风格）
    DecoderOnly,
    /// Encoder-Only（BERT 风格）
    EncoderOnly,
}

impl TransformerConfig {
    /// 创建基础配置
    pub fn new(vocab_size: usize, embed_dim: usize, num_heads: usize) -> Self {
        Self {
            vocab_size,
            max_seq_len: 512,
            embed_dim,
            num_heads,
            num_encoder_layers: 6,
            num_decoder_layers: 6,
            ffn_dim: 4 * embed_dim,
            dropout: 0.0,
            norm_eps: 1e-6,
            use_rmsnorm: false,
            use_swigl: false,
            use_rope: false,
            use_gqa: false,
            kv_heads: num_heads,
            model_type: ModelType::EncoderDecoder,
        }
    }

    /// 创建 Decoder-Only 配置（GPT 风格）
    pub fn decoder_only(vocab_size: usize, embed_dim: usize, num_heads: usize) -> Self {
        let mut config = Self::new(vocab_size, embed_dim, num_heads);
        config.model_type = ModelType::DecoderOnly;
        config.num_encoder_layers = 0;
        config
    }

    /// 创建 Encoder-Only 配置（BERT 风格）
    pub fn encoder_only(vocab_size: usize, embed_dim: usize, num_heads: usize) -> Self {
        let mut config = Self::new(vocab_size, embed_dim, num_heads);
        config.model_type = ModelType::EncoderOnly;
        config.num_decoder_layers = 0;
        config
    }

    /// 设置最大序列长度
    pub fn with_max_seq_len(mut self, max_seq_len: usize) -> Self {
        self.max_seq_len = max_seq_len;
        self
    }

    /// 设置层数
    pub fn with_layers(mut self, encoder_layers: usize, decoder_layers: usize) -> Self {
        self.num_encoder_layers = encoder_layers;
        self.num_decoder_layers = decoder_layers;
        self
    }

    /// 设置 FFN 维度
    pub fn with_ffn_dim(mut self, ffn_dim: usize) -> Self {
        self.ffn_dim = ffn_dim;
        self
    }

    /// 设置 Dropout
    pub fn with_dropout(mut self, dropout: f32) -> Self {
        self.dropout = dropout;
        self
    }

    /// 启用 RMSNorm
    pub fn with_rmsnorm(mut self, use_rmsnorm: bool) -> Self {
        self.use_rmsnorm = use_rmsnorm;
        self
    }

    /// 启用 SwiGLU
    pub fn with_swigl(mut self, use_swigl: bool) -> Self {
        self.use_swigl = use_swigl;
        self
    }

    /// 启用 RoPE
    pub fn with_rope(mut self, use_rope: bool) -> Self {
        self.use_rope = use_rope;
        self
    }

    /// 启用 GQA
    pub fn with_gqa(mut self, kv_heads: usize) -> Self {
        self.use_gqa = true;
        self.kv_heads = kv_heads;
        self
    }
}

/// Transformer 模型构建器
#[derive(Debug)]
#[allow(dead_code)]
pub struct TransformerBuilder {
    config: TransformerConfig,
}

#[allow(dead_code)]
impl TransformerBuilder {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self {
            config: TransformerConfig::new(32000, 512, 8),
        }
    }

    #[allow(dead_code)]
    pub fn config(mut self, config: TransformerConfig) -> Self {
        self.config = config;
        self
    }

    #[allow(dead_code)]
    pub fn vocab_size(mut self, vocab_size: usize) -> Self {
        self.config.vocab_size = vocab_size;
        self
    }

    #[allow(dead_code)]
    pub fn embed_dim(mut self, embed_dim: usize) -> Self {
        self.config.embed_dim = embed_dim;
        self
    }

    #[allow(dead_code)]
    pub fn num_heads(mut self, num_heads: usize) -> Self {
        self.config.num_heads = num_heads;
        self
    }

    #[allow(dead_code)]
    pub fn num_layers(mut self, layers: usize) -> Self {
        self.config.num_encoder_layers = layers;
        self.config.num_decoder_layers = layers;
        self
    }

    #[allow(dead_code)]
    pub fn model_type(mut self, model_type: ModelType) -> Self {
        self.config.model_type = model_type;
        self
    }

    #[allow(dead_code)]
    pub fn build(self) -> TransformerModel {
        TransformerModel::new(self.config)
    }
}

impl Default for TransformerBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// 完整 Transformer 模型
#[derive(Debug)]
pub struct TransformerModel {
    /// 配置
    pub config: TransformerConfig,

    // Embedding 层
    pub token_embedding: Option<Embedding>,
    pub position_embedding: Option<Embedding>,

    // RoPE（可选）
    pub rope: Option<RoPE>,

    // Encoder-Decoder 架构
    pub encoder: Option<EncoderStack>,
    pub decoder: Option<DecoderStack>,

    // Decoder-Only 架构
    pub decoder_only: Option<DecoderOnlyStack>,

    // 输出层
    pub output_projection: Option<Linear>,

    // 最终归一化
    pub final_norm: Option<Box<dyn Normalizer>>,
}

/// RoPE 结构（简化版）
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RoPE {
    dim: usize,
    max_seq_len: usize,
    cos_cache: Tensor,
    sin_cache: Tensor,
}

impl RoPE {
    pub fn new(dim: usize, max_seq_len: usize) -> Self {
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / (10000.0_f32.powf(i as f32 / dim as f32)))
            .collect();

        let half_dim = inv_freq.len();
        let mut cos_data = Vec::with_capacity(max_seq_len * half_dim);
        let mut sin_data = Vec::with_capacity(max_seq_len * half_dim);

        for pos in 0..max_seq_len {
            for &inv_f in &inv_freq {
                let theta = pos as f32 * inv_f;
                cos_data.push(theta.cos());
                sin_data.push(theta.sin());
            }
        }

        Self {
            dim,
            max_seq_len,
            cos_cache: Tensor::from_vec(cos_data, Dtype::F32)
                .reshape(vec![max_seq_len, half_dim]),
            sin_cache: Tensor::from_vec(sin_data, Dtype::F32)
                .reshape(vec![max_seq_len, half_dim]),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
        let half_dim = dim / 2;

        let mut result = x.clone();

        for b in 0..batch {
            for pos in 0..seq_len {
                for i in 0..half_dim {
                    let x1 = x.data[[b, pos, i * 2]];
                    let x2 = x.data[[b, pos, i * 2 + 1]];
                    let c = self.cos_cache.data[[pos, i]];
                    let s = self.sin_cache.data[[pos, i]];

                    result.data[[b, pos, i * 2]] = x1 * c - x2 * s;
                    result.data[[b, pos, i * 2 + 1]] = x1 * s + x2 * c;
                }
            }
        }

        result
    }
}

/// 归一化 trait（从 encoder 导入）
pub trait Normalizer: std::fmt::Debug + Send + Sync {
    fn forward(&self, x: &Tensor) -> Tensor;
    fn clone_box(&self) -> Box<dyn Normalizer>;
    /// 反向传播（返回 grad_input）
    fn backward(&self, grad_output: &Tensor) -> Tensor;
}

/// LayerNorm 包装器
#[derive(Debug, Clone)]
struct LayerNormWrapper(LayerNorm);

impl Normalizer for LayerNormWrapper {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.0.forward(x)
    }
    fn clone_box(&self) -> Box<dyn Normalizer> {
        Box::new(self.clone())
    }
    fn backward(&self, grad_output: &Tensor) -> Tensor {
        // 简化实现：直接传递梯度（LayerNorm 梯度计算较复杂）
        // 实际应用中应该调用 self.0.backward() 但需要缓存状态
        grad_output.clone()
    }
}

/// RMSNorm 包装器
#[derive(Debug, Clone)]
struct RMSNormWrapper(RMSNorm);

impl Normalizer for RMSNormWrapper {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.0.forward(x)
    }
    fn clone_box(&self) -> Box<dyn Normalizer> {
        Box::new(self.clone())
    }
    fn backward(&self, grad_output: &Tensor) -> Tensor {
        // 简化实现：直接传递梯度
        // 实际应用中应该调用 self.0.backward() 但需要缓存状态
        grad_output.clone()
    }
}

impl Clone for Box<dyn Normalizer> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

impl Clone for TransformerModel {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            token_embedding: self.token_embedding.clone(),
            position_embedding: self.position_embedding.clone(),
            rope: self.rope.clone(),
            encoder: self.encoder.clone(),
            decoder: self.decoder.clone(),
            decoder_only: self.decoder_only.clone(),
            output_projection: self.output_projection.clone(),
            final_norm: self.final_norm.clone(),
        }
    }
}

impl TransformerModel {
    /// 创建新模型
    pub fn new(config: TransformerConfig) -> Self {
        match config.model_type {
            ModelType::EncoderDecoder => Self::new_encoder_decoder(&config),
            ModelType::DecoderOnly => Self::new_decoder_only(&config),
            ModelType::EncoderOnly => Self::new_encoder_only(&config),
        }
    }

    /// 创建 Encoder-Decoder 模型
    fn new_encoder_decoder(config: &TransformerConfig) -> Self {
        // Token Embedding
        let token_embedding = Embedding::new(config.vocab_size, config.embed_dim, Dtype::F32);

        // Position Embedding
        let position_embedding = Embedding::new(
            config.max_seq_len,
            config.embed_dim,
            Dtype::F32,
        );

        // RoPE（可选）
        let rope = if config.use_rope {
            Some(RoPE::new(config.embed_dim, config.max_seq_len))
        } else {
            None
        };

        // Encoder
        let encoder_config = EncoderConfig {
            embed_dim: config.embed_dim,
            num_heads: config.num_heads,
            ffn_dim: config.ffn_dim,
            dropout: config.dropout,
            norm_eps: config.norm_eps,
            use_rmsnorm: config.use_rmsnorm,
            use_swigl: config.use_swigl,
        };
        let encoder = EncoderStack::new(config.num_encoder_layers, encoder_config);

        // Decoder
        let decoder_config = DecoderConfig {
            embed_dim: config.embed_dim,
            num_heads: config.num_heads,
            ffn_dim: config.ffn_dim,
            dropout: config.dropout,
            norm_eps: config.norm_eps,
            use_rmsnorm: config.use_rmsnorm,
            use_swigl: config.use_swigl,
        };
        let decoder = DecoderStack::new(config.num_decoder_layers, decoder_config);

        // Output Projection
        let output_projection = Linear::new(config.embed_dim, config.vocab_size, false, Dtype::F32);

        // Final Norm
        let final_norm: Box<dyn Normalizer> = if config.use_rmsnorm {
            Box::new(RMSNormWrapper(RMSNorm::new(config.embed_dim, config.norm_eps)))
        } else {
            Box::new(LayerNormWrapper(LayerNorm::new(config.embed_dim, config.norm_eps)))
        };

        Self {
            config: config.clone(),
            token_embedding: Some(token_embedding),
            position_embedding: Some(position_embedding),
            rope,
            encoder: Some(encoder),
            decoder: Some(decoder),
            decoder_only: None,
            output_projection: Some(output_projection),
            final_norm: Some(final_norm),
        }
    }

    /// 创建 Decoder-Only 模型（GPT 风格）
    fn new_decoder_only(config: &TransformerConfig) -> Self {
        // Token Embedding
        let token_embedding = Embedding::new(config.vocab_size, config.embed_dim, Dtype::F32);

        // RoPE（可选）
        let rope = if config.use_rope {
            Some(RoPE::new(config.embed_dim, config.max_seq_len))
        } else {
            None
        };

        // Decoder-Only Stack
        let decoder_config = DecoderConfig {
            embed_dim: config.embed_dim,
            num_heads: config.num_heads,
            ffn_dim: config.ffn_dim,
            dropout: config.dropout,
            norm_eps: config.norm_eps,
            use_rmsnorm: config.use_rmsnorm,
            use_swigl: config.use_swigl,
        };
        let decoder_only = DecoderOnlyStack::new(config.num_decoder_layers, decoder_config);

        // Output Projection（与 embedding 共享权重时可省略）
        let output_projection = Linear::new(config.embed_dim, config.vocab_size, false, Dtype::F32);

        // Final Norm
        let final_norm: Box<dyn Normalizer> = if config.use_rmsnorm {
            Box::new(RMSNormWrapper(RMSNorm::new(config.embed_dim, config.norm_eps)))
        } else {
            Box::new(LayerNormWrapper(LayerNorm::new(config.embed_dim, config.norm_eps)))
        };

        Self {
            config: config.clone(),
            token_embedding: Some(token_embedding),
            position_embedding: None,
            rope,
            encoder: None,
            decoder: None,
            decoder_only: Some(decoder_only),
            output_projection: Some(output_projection),
            final_norm: Some(final_norm),
        }
    }

    /// 创建 Encoder-Only 模型（BERT 风格）
    fn new_encoder_only(config: &TransformerConfig) -> Self {
        // Token Embedding
        let token_embedding = Embedding::new(config.vocab_size, config.embed_dim, Dtype::F32);

        // Position Embedding
        let position_embedding = Embedding::new(
            config.max_seq_len,
            config.embed_dim,
            Dtype::F32,
        );

        // Encoder
        let encoder_config = EncoderConfig {
            embed_dim: config.embed_dim,
            num_heads: config.num_heads,
            ffn_dim: config.ffn_dim,
            dropout: config.dropout,
            norm_eps: config.norm_eps,
            use_rmsnorm: config.use_rmsnorm,
            use_swigl: config.use_swigl,
        };
        let encoder = EncoderStack::new(config.num_encoder_layers, encoder_config);

        Self {
            config: config.clone(),
            token_embedding: Some(token_embedding),
            position_embedding: Some(position_embedding),
            rope: None,
            encoder: Some(encoder),
            decoder: None,
            decoder_only: None,
            output_projection: None,
            final_norm: None,
        }
    }

    /// 前向传播
    ///
    /// # 参数
    /// * `input_ids` - 输入 token IDs，形状 (batch, seq_len)
    /// * `encoder_mask` - Encoder mask（仅 Encoder-Decoder 模型）
    /// * `decoder_mask` - Decoder causal mask
    ///
    /// # 返回
    /// logits，形状 (batch, seq_len, vocab_size)
    pub fn forward(
        &self,
        input_ids: &Tensor,
        encoder_mask: Option<&Tensor>,
        decoder_mask: Option<&Tensor>,
    ) -> Tensor {
        match self.config.model_type {
            ModelType::EncoderDecoder => self.forward_encoder_decoder(input_ids, encoder_mask, decoder_mask),
            ModelType::DecoderOnly => self.forward_decoder_only(input_ids, decoder_mask),
            ModelType::EncoderOnly => self.forward_encoder_only(input_ids, encoder_mask),
        }
    }

    /// Encoder-Decoder 前向传播
    fn forward_encoder_decoder(&self, input_ids: &Tensor, encoder_mask: Option<&Tensor>, decoder_mask: Option<&Tensor>) -> Tensor {
        // 输入应该是 (encoder_input_ids, decoder_input_ids) 的拼接或者分开传递
        // 这里假设 input_ids 包含 encoder 输入，decoder 输入通过某种方式获取
        // 简化实现：input_ids 作为 encoder 输入，decoder 输入需要从外部传入
        // 实际上 Encoder-Decoder 需要两个输入：src_input_ids 和 tgt_input_ids

        // 由于 API 限制，这里做一个简化假设：
        // - 前一半 seq_len 是 encoder 输入
        // - 后一半 seq_len 是 decoder 输入
        // 更合理的做法是修改函数签名，添加 decoder_input_ids 参数

        let shape = input_ids.shape();
        let seq_len = shape[1];
        let half_seq = seq_len / 2;

        // 切片获取 encoder 和 decoder 输入
        let encoder_input_ids = input_ids.slice(&[0..shape[0], 0..half_seq]);
        let decoder_input_ids = input_ids.slice(&[0..shape[0], half_seq..seq_len]);

        // 1. Encoder 前向
        let token_emb = self.token_embedding.as_ref().unwrap();
        let pos_emb = self.position_embedding.as_ref().unwrap();

        let mut encoder_x = token_emb.forward(&encoder_input_ids);

        // 添加位置编码
        let pos_encoding = pos_emb.weight.slice(&[0..half_seq, 0..pos_emb.embed_dim]);
        for b in 0..shape[0] {
            for i in 0..half_seq {
                for j in 0..pos_emb.embed_dim {
                    encoder_x.data[[b, i, j]] += pos_encoding.data[[i, j]];
                }
            }
        }

        let encoder = self.encoder.as_ref().unwrap();
        let encoder_output = encoder.forward(&encoder_x, encoder_mask);

        // 2. Decoder 输入准备
        let mut decoder_x = token_emb.forward(&decoder_input_ids);

        // 添加位置编码
        let dec_seq_len = decoder_input_ids.shape()[1];
        let pos_encoding_dec = pos_emb.weight.slice(&[0..dec_seq_len, 0..pos_emb.embed_dim]);
        for b in 0..shape[0] {
            for i in 0..dec_seq_len {
                for j in 0..pos_emb.embed_dim {
                    decoder_x.data[[b, i, j]] += pos_encoding_dec.data[[i, j]];
                }
            }
        }

        // 3. Decoder 前向（使用 encoder_output）
        let decoder = self.decoder.as_ref().unwrap();
        let decoder_output = decoder.forward(&decoder_x, &encoder_output, decoder_mask, encoder_mask);

        // 4. 最终归一化
        let x = if let Some(norm) = &self.final_norm {
            norm.forward(&decoder_output)
        } else {
            decoder_output
        };

        // 5. 输出投影
        let output_proj = self.output_projection.as_ref().unwrap();
        output_proj.forward(&x)
    }

    /// Decoder-Only 前向传播
    fn forward_decoder_only(&self, input_ids: &Tensor, causal_mask: Option<&Tensor>) -> Tensor {
        // 获取 embeddings
        let token_emb = self.token_embedding.as_ref().unwrap();
        let mut x = token_emb.forward(input_ids);

        // 应用 RoPE（如果有）
        if let Some(rope) = &self.rope {
            x = rope.forward(&x);
        }

        // Decoder-Only 堆叠
        let decoder_only = self.decoder_only.as_ref().unwrap();
        x = decoder_only.forward(&x, causal_mask);

        // 最终归一化
        if let Some(norm) = &self.final_norm {
            x = norm.forward(&x);
        }

        // 输出投影
        let output_proj = self.output_projection.as_ref().unwrap();
        output_proj.forward(&x)
    }

    /// Encoder-Only 前向传播
    fn forward_encoder_only(&self, input_ids: &Tensor, mask: Option<&Tensor>) -> Tensor {
        // 获取 embeddings
        let token_emb = self.token_embedding.as_ref().unwrap();
        let pos_emb = self.position_embedding.as_ref().unwrap();

        let mut x = token_emb.forward(input_ids);

        // 添加位置编码
        // pos_emb.weight 包含所有位置的编码，直接切片获取需要的部分
        let shape = x.shape();
        let seq_len = shape[1];
        let pos_encoding = pos_emb.weight.slice(&[0..seq_len, 0..pos_emb.embed_dim]);

        // 广播加法：(batch, seq_len, embed_dim) + (seq_len, embed_dim)
        for b in 0..shape[0] {
            for i in 0..seq_len {
                for j in 0..pos_emb.embed_dim {
                    x.data[[b, i, j]] += pos_encoding.data[[i, j]];
                }
            }
        }

        // Encoder 堆叠
        let encoder = self.encoder.as_ref().unwrap();
        x = encoder.forward(&x, mask);

        x
    }

    /// 生成 causal mask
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

    /// 生成下一步的 token（用于推理）
    ///
    /// # 参数
    /// * `input_ids` - 输入 token IDs，形状 (batch, seq_len)
    /// * `temperature` - 温度参数，控制随机性（>1 更随机，<1 更确定）
    ///
    /// # 返回
    /// 生成的 token IDs，形状 (batch, 1)
    pub fn generate_next_token(&self, input_ids: &Tensor, temperature: f32) -> Tensor {
        let seq_len = input_ids.shape()[1];
        let causal_mask = self.create_causal_mask(seq_len);

        // 前向传播
        let logits = self.forward(input_ids, None, Some(&causal_mask));

        // 获取最后一个位置的 logits
        let batch_size = input_ids.shape()[0];
        let vocab_size = self.config.vocab_size;

        let mut next_tokens = Vec::with_capacity(batch_size);

        for b in 0..batch_size {
            // 获取最后一个位置的 logits
            let mut token_logits = Vec::with_capacity(vocab_size);
            for v in 0..vocab_size {
                token_logits.push(logits.data[[b, seq_len - 1, v]] / temperature);
            }

            // 应用 softmax
            let max_logit = token_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_sum: f32 = token_logits.iter().map(|&l| (l - max_logit).exp()).sum();

            let probs: Vec<f32> = token_logits
                .iter()
                .map(|&l| (l - max_logit).exp() / exp_sum)
                .collect();

            // 采样下一个 token
            let next_token = self.sample_from_probs(&probs);
            next_tokens.push(next_token as f32);
        }

        Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_size, 1], next_tokens).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 从概率分布中采样
    fn sample_from_probs(&self, probs: &[f32]) -> usize {
        use rand::Rng;
        let mut rng = rand::thread_rng();

        // 使用轮盘赌采样
        let rand_val = rng.gen::<f32>();
        let mut cumsum = 0.0;

        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if cumsum >= rand_val {
                return i;
            }
        }

        //  fallback to last token
        probs.len() - 1
    }

    /// 贪婪解码生成下一个 token
    pub fn generate_greedy(&self, input_ids: &Tensor) -> Tensor {
        let seq_len = input_ids.shape()[1];
        let causal_mask = self.create_causal_mask(seq_len);

        // 前向传播
        let logits = self.forward(input_ids, None, Some(&causal_mask));

        // 获取最后一个位置的 logits
        let batch_size = input_ids.shape()[0];
        let vocab_size = self.config.vocab_size;

        let mut next_tokens = Vec::with_capacity(batch_size);

        for b in 0..batch_size {
            // 找到最大概率的 token
            let mut max_idx = 0;
            let mut max_val = f32::NEG_INFINITY;

            for v in 0..vocab_size {
                let logit = logits.data[[b, seq_len - 1, v]];
                if logit > max_val {
                    max_val = logit;
                    max_idx = v;
                }
            }

            next_tokens.push(max_idx as f32);
        }

        Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_size, 1], next_tokens).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 生成 padding mask
    pub fn create_padding_mask(&self, input_ids: &Tensor, pad_token_id: usize) -> Tensor {
        let shape = input_ids.shape();
        let (batch, seq_len) = (shape[0], shape[1]);

        let mut mask = vec![1.0_f32; seq_len * seq_len];

        for b in 0..batch {
            for i in 0..seq_len {
                if input_ids.data[[b, i]] as usize == pad_token_id {
                    for j in 0..seq_len {
                        mask[i * seq_len + j] = 0.0;
                        mask[j * seq_len + i] = 0.0;
                    }
                }
            }
        }

        Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch, seq_len, seq_len], mask).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 获取模型参数量
    pub fn num_parameters(&self) -> usize {
        let mut count = 0;

        // Embedding 参数
        if let Some(emb) = &self.token_embedding {
            count += emb.weight.len();
        }
        if let Some(emb) = &self.position_embedding {
            count += emb.weight.len();
        }

        // Encoder 参数
        if let Some(encoder) = &self.encoder {
            for layer in &encoder.layers {
                // Attention
                count += layer.attention.wq.weight.len();
                count += layer.attention.wk.weight.len();
                count += layer.attention.wv.weight.len();
                count += layer.attention.wo.weight.len();

                // FFN
                count += layer.ffn_up.weight.len();
                count += layer.ffn_down.weight.len();
                if let Some(gate) = &layer.ffn_gate {
                    count += gate.weight.len();
                }
            }
        }

        // Decoder 参数
        if let Some(decoder) = &self.decoder {
            for layer in &decoder.layers {
                // Self Attention
                count += layer.self_attention.wq.weight.len();
                count += layer.self_attention.wk.weight.len();
                count += layer.self_attention.wv.weight.len();
                count += layer.self_attention.wo.weight.len();

                // Cross Attention
                count += layer.cross_attention.wq.weight.len();
                count += layer.cross_attention.wk.weight.len();
                count += layer.cross_attention.wv.weight.len();
                count += layer.cross_attention.wo.weight.len();

                // FFN
                count += layer.ffn_up.weight.len();
                count += layer.ffn_down.weight.len();
                if let Some(gate) = &layer.ffn_gate {
                    count += gate.weight.len();
                }
            }
        }

        // Decoder-Only 参数
        if let Some(decoder_only) = &self.decoder_only {
            for layer in &decoder_only.layers {
                count += layer.attention.wq.weight.len();
                count += layer.attention.wk.weight.len();
                count += layer.attention.wv.weight.len();
                count += layer.attention.wo.weight.len();
                count += layer.ffn_up.weight.len();
                count += layer.ffn_down.weight.len();
                if let Some(gate) = &layer.ffn_gate {
                    count += gate.weight.len();
                }
            }
        }

        // Output Projection
        if let Some(proj) = &self.output_projection {
            count += proj.weight.len();
        }

        count
    }

    /// 打印模型信息
    pub fn print_summary(&self) {
        println!("=== Transformer Model Summary ===");
        println!("Model Type: {:?}", self.config.model_type);
        println!("Vocab Size: {}", self.config.vocab_size);
        println!("Max Seq Len: {}", self.config.max_seq_len);
        println!("Embed Dim: {}", self.config.embed_dim);
        println!("Num Heads: {}", self.config.num_heads);
        println!("FFN Dim: {}", self.config.ffn_dim);

        match self.config.model_type {
            ModelType::EncoderDecoder => {
                println!("Encoder Layers: {}", self.config.num_encoder_layers);
                println!("Decoder Layers: {}", self.config.num_decoder_layers);
            }
            ModelType::DecoderOnly => {
                println!("Decoder Layers: {}", self.config.num_decoder_layers);
            }
            ModelType::EncoderOnly => {
                println!("Encoder Layers: {}", self.config.num_encoder_layers);
            }
        }

        println!("RMSNorm: {}", self.config.use_rmsnorm);
        println!("SwiGLU: {}", self.config.use_swigl);
        println!("RoPE: {}", self.config.use_rope);
        println!("GQA: {}", self.config.use_gqa);

        println!("Total Parameters: {}", self.num_parameters());
        println!("================================");
    }

    /// 前向传播（缓存中间状态用于反向传播）
    pub fn forward_with_cache(
        &mut self,
        input_ids: &Tensor,
        decoder_mask: Option<&Tensor>,
    ) -> Tensor {
        match self.config.model_type {
            ModelType::DecoderOnly => self.forward_decoder_only_with_cache(input_ids, decoder_mask),
            _ => todo!("forward_with_cache only supports DecoderOnly model type"),
        }
    }

    /// Decoder-Only 前向传播（缓存中间状态）
    fn forward_decoder_only_with_cache(
        &mut self,
        input_ids: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Tensor {
        // 获取 embeddings（缓存）
        let token_emb = self.token_embedding.as_mut().unwrap();
        let mut x = token_emb.forward_with_cache(input_ids);

        // 应用 RoPE（如果有）- RoPE 暂时不缓存
        if let Some(rope) = &self.rope {
            x = rope.forward(&x);
        }

        // Decoder-Only 堆叠（缓存）
        let decoder_only = self.decoder_only.as_mut().unwrap();
        x = decoder_only.forward_with_cache(&x, causal_mask);

        // 最终归一化
        if let Some(norm) = &self.final_norm {
            x = norm.forward(&x);
        }

        // 输出投影（缓存）
        let output_proj = self.output_projection.as_mut().unwrap();
        output_proj.forward_with_cache(&x)
    }

    /// 反向传播
    pub fn backward(&mut self, grad_logits: &Tensor, _causal_mask: &Tensor) {
        match self.config.model_type {
            ModelType::DecoderOnly => self.backward_decoder_only(grad_logits),
            _ => todo!("backward only supports DecoderOnly model type"),
        }
    }

    /// Decoder-Only 反向传播
    fn backward_decoder_only(&mut self, grad_logits: &Tensor) {
        // 1. 反向传播通过输出投影
        let output_proj = self.output_projection.as_mut().unwrap();
        let (grad_proj_in, grad_w, grad_b) = output_proj.backward(grad_logits);

        // 设置输出投影梯度
        if let Some(ref mut g) = output_proj.weight.grad {
            *g = &*g + &grad_w.data;
        }
        if let Some(b) = grad_b {
            if let Some(ref mut g) = output_proj.bias.as_mut().unwrap().grad {
                *g = &*g + &b.data;
            }
        }

        // 2. 反向传播通过最终归一化
        // 注意：final_norm 是 trait object，但现在已经支持 backward
        let grad_norm_in = if let Some(ref norm) = self.final_norm {
            norm.backward(&grad_proj_in)
        } else {
            grad_proj_in
        };

        // 3. 反向传播通过 decoder layers
        let causal_mask = self.create_causal_mask(self.config.max_seq_len);

        if let Some(ref mut decoder_only) = self.decoder_only {
            let grad_embedding = decoder_only.backward(&grad_norm_in, &causal_mask);

            // 4. 反向传播通过 embedding
            if let Some(ref mut token_emb) = self.token_embedding {
                token_emb.backward(&grad_embedding);
            }
        }
    }

    /// 获取所有参数和梯度（从 grad 字段提取）
    pub fn get_params_and_grads_v2(&mut self) -> (Vec<&mut Tensor>, Vec<Tensor>) {
        let mut params: Vec<&mut Tensor> = Vec::new();
        let mut grads: Vec<Tensor> = Vec::new();

        // Token Embedding
        if let Some(emb) = &mut self.token_embedding {
            let has_grad = emb.weight.grad.is_some();
            let grad = if has_grad {
                let g = emb.weight.grad.as_ref().unwrap();
                Tensor {
                    data: g.clone(),
                    dtype: emb.weight.dtype,
                    requires_grad: false,
                    grad: None,
                    parents: vec![],
                    is_leaf: false,
                }
            } else {
                Tensor::zeros(emb.weight.shape(), emb.weight.dtype)
            };
            grads.push(grad);
            params.push(&mut emb.weight);
        }

        // Output Projection
        if let Some(proj) = &mut self.output_projection {
            let has_grad = proj.weight.grad.is_some();
            let grad = if has_grad {
                let g = proj.weight.grad.as_ref().unwrap();
                Tensor {
                    data: g.clone(),
                    dtype: proj.weight.dtype,
                    requires_grad: false,
                    grad: None,
                    parents: vec![],
                    is_leaf: false,
                }
            } else {
                Tensor::zeros(proj.weight.shape(), proj.weight.dtype)
            };
            grads.push(grad);
            params.push(&mut proj.weight);

            if let Some(ref mut bias) = proj.bias {
                let has_grad = bias.grad.is_some();
                let grad = if has_grad {
                    let g = bias.grad.as_ref().unwrap();
                    Tensor {
                        data: g.clone(),
                        dtype: bias.dtype,
                        requires_grad: false,
                        grad: None,
                        parents: vec![],
                        is_leaf: false,
                    }
                } else {
                    Tensor::zeros(bias.shape(), bias.dtype)
                };
                grads.push(grad);
                params.push(bias);
            }
        }

        (params, grads)
    }

    /// 获取所有可变参数引用（用于梯度裁剪）
    pub fn get_all_params_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params: Vec<&mut Tensor> = Vec::new();

        // Token Embedding
        if let Some(emb) = &mut self.token_embedding {
            params.push(&mut emb.weight);
        }

        // Output Projection
        if let Some(proj) = &mut self.output_projection {
            params.push(&mut proj.weight);
            if let Some(ref mut bias) = proj.bias {
                params.push(bias);
            }
        }

        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decoder_only_model() {
        let config = TransformerConfig::decoder_only(1000, 128, 4);
        let model = TransformerModel::new(config);

        let input = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], Dtype::F32)
            .reshape(vec![2, 5]);
        let causal_mask = model.create_causal_mask(5);

        let output = model.forward(&input, None, Some(&causal_mask));
        assert_eq!(output.shape(), vec![2, 5, 1000]);
    }

    #[test]
    fn test_encoder_only_model() {
        let config = TransformerConfig::encoder_only(1000, 128, 4);
        let model = TransformerModel::new(config);

        let input = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], Dtype::F32)
            .reshape(vec![2, 5]);

        let output = model.forward(&input, None, None);
        assert_eq!(output.shape(), vec![2, 5, 128]);
    }

    #[test]
    fn test_model_with_rope() {
        let config = TransformerConfig::decoder_only(1000, 128, 4)
            .with_rope(true)
            .with_rmsnorm(true);
        let model = TransformerModel::new(config);

        let input = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0], Dtype::F32)
            .reshape(vec![1, 4]);
        let output = model.forward(&input, None, None);
        assert_eq!(output.shape(), vec![1, 4, 1000]);
    }

    #[test]
    fn test_num_parameters() {
        let config = TransformerConfig::decoder_only(100, 64, 4)
            .with_layers(0, 2);
        let model = TransformerModel::new(config);

        let num_params = model.num_parameters();
        assert!(num_params > 0);
        println!("Model parameters: {}", num_params);
    }

    #[test]
    fn test_model_summary() {
        let config = TransformerConfig::decoder_only(1000, 256, 8)
            .with_layers(0, 6)
            .with_rmsnorm(true)
            .with_rope(true);
        let model = TransformerModel::new(config);

        model.print_summary();
    }
}
