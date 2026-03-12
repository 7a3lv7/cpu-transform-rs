//! 推理优化模块
//!
//! 包含用于加速 Transformer 推理的技术

mod kv_cache;

pub use kv_cache::{
    KvCache, KvCacheConfig, KvCacheEntry, KvCacheStats,
    IncrementalDecoder, attention_with_cache,
};
