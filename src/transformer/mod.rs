//! Transformer 模块

mod attention;
mod multihead;
mod encoder;
mod decoder;
mod model;
mod advanced_attention;
mod variants;

pub use attention::SelfAttention;
pub use multihead::{MultiHeadAttention, MultiHeadConfig};
pub use encoder::{EncoderLayer, EncoderStack};
pub use decoder::{DecoderLayer, DecoderStack, DecoderOnlyLayer, DecoderOnlyStack, DecoderConfig};
pub use model::{TransformerModel, TransformerConfig, ModelType};
pub use advanced_attention::{
    FlashAttention, FlashAttentionConfig,
    SlidingWindowAttention, SlidingWindowConfig,
    SparseAttention, SparseAttentionConfig, SparsePattern,
    LinearAttention,
    HybridAttention,
};
pub use variants::{
    LlamaConfig, LlamaModel, LlamaDecoderLayer, LlamaAttention, LlamaMLP,
    MistralConfig, MistralModel, MistralDecoderLayer,
};
