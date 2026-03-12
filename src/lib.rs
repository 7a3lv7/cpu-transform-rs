//! Rust Transformer - 纯 CPU 实现的 Transformer 架构
//!
//! 本项目从零实现完整的 Transformer 模型，用于学习目的。
//!
//! ## 模块结构
//!
//! - `tensor` - 张量核心运算
//! - `nn` - 神经网络层
//! - `transformer` - Transformer 组件
//! - `training` - 训练系统
//! - `tokenizer` - 分词器（BPE/WordPiece）
//! - `inference` - 推理优化（KV Cache）
//! - `utils` - 工具函数
//!
//! ## 示例
//!
//! ```rust
//! use rust_transformer::transformer::{TransformerModel, TransformerConfig};
//!
//! let config = TransformerConfig::decoder_only(32000, 512, 8)
//!     .with_layers(0, 6);
//! let model = TransformerModel::new(config);
//! ```

pub mod tensor;
pub mod nn;
pub mod transformer;
pub mod training;
pub mod tokenizer;
pub mod inference;
pub mod utils;

pub use tensor::Tensor;
pub use nn::*;
pub use transformer::*;
pub use training::*;
pub use tokenizer::{Tokenizer, TokenizerType, TokenizerFactory};
pub use inference::{KvCache, KvCacheConfig, IncrementalDecoder, Quantizer, QuantConfig, QuantType};
