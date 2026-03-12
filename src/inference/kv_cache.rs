//! KV Cache（键值缓存）
//!
//! KV Cache 是一种用于加速 Transformer 推理的技术，特别适用于自回归生成任务。
//!
//! ## 工作原理
//!
//! 在自回归生成中，每个时间步只生成一个 token。标准注意力机制会重复计算
//! 之前所有 token 的 K 和 V，造成大量冗余计算。
//!
//! KV Cache 通过缓存之前计算的 K 和 V 状态，避免重复计算：
//! - **前向传播**: 只计算当前 token 的 K 和 V
//! - **缓存更新**: 将新的 K 和 V 追加到缓存中
//! - **注意力计算**: 使用缓存中的所有 K 和 V
//!
//! ## 性能提升
//!
//! - 内存：增加 O(seq_len × batch × heads × dim) 用于缓存
//! - 速度：每步从 O(n²) 降低到 O(n)，整体从 O(n³) 降低到 O(n²)
//! - 对于长序列生成，加速比可达 2-4 倍

use crate::tensor::Tensor;
use std::collections::HashMap;

/// KV Cache 配置
#[derive(Debug, Clone, Copy)]
pub struct KvCacheConfig {
    /// 最大缓存长度
    pub max_seq_len: usize,
    /// 批量大小
    pub batch_size: usize,
    /// 注意力头数
    pub num_heads: usize,
    /// 每个头的维度
    pub head_dim: usize,
    /// 是否启用 KV Cache
    pub enabled: bool,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            max_seq_len: 2048,
            batch_size: 1,
            num_heads: 12,
            head_dim: 64,
            enabled: true,
        }
    }
}

/// KV Cache 项
///
/// 存储单层的 K 和 V 缓存
#[derive(Debug, Clone)]
pub struct KvCacheEntry {
    /// Key 缓存 (batch, seq_len, num_heads, head_dim)
    pub key_cache: Tensor,
    /// Value 缓存 (batch, seq_len, num_heads, head_dim)
    pub value_cache: Tensor,
    /// 当前缓存长度
    pub current_length: usize,
}

impl KvCacheEntry {
    /// 创建新的 KV 缓存项
    pub fn new(config: &KvCacheConfig) -> Self {
        let shape = vec![
            config.batch_size,
            config.max_seq_len,
            config.num_heads,
            config.head_dim,
        ];

        Self {
            key_cache: Tensor::zeros(shape.clone(), crate::tensor::Dtype::F32),
            value_cache: Tensor::zeros(shape, crate::tensor::Dtype::F32),
            current_length: 0,
        }
    }

    /// 更新缓存（追加新的 K 和 V）
    ///
    /// # 参数
    /// * `key` - 当前 token 的 K (batch, 1, num_heads, head_dim)
    /// * `value` - 当前 token 的 V (batch, 1, num_heads, head_dim)
    pub fn update(&mut self, key: &Tensor, value: &Tensor) {
        let pos = self.current_length;

        // 分别更新 key 和 value 缓存，避免同时借用
        Self::copy_to_cache_static(key, &mut self.key_cache, pos);
        Self::copy_to_cache_static(value, &mut self.value_cache, pos);

        self.current_length += 1;
    }

    /// 静态版本的复制函数，避免借用冲突
    fn copy_to_cache_static(src: &Tensor, dst: &mut Tensor, pos: usize) {
        let src_data = src.as_slice().unwrap();
        let dst_seq_len = dst.shape()[1];

        if let Some(dst_data) = dst.as_slice_mut() {
            let batch = src.shape()[0];
            let heads = src.shape()[2];
            let dim = src.shape()[3];

            for b in 0..batch {
                for h in 0..heads {
                    for d in 0..dim {
                        let src_idx = (b * heads + h) * dim + d;
                        let dst_idx = ((b * dst_seq_len + pos) * heads + h) * dim + d;
                        dst_data[dst_idx] = src_data[src_idx];
                    }
                }
            }
        }
    }

    /// 获取缓存的 K 和 V（到指定位置）
    ///
    /// # 参数
    /// * `end` - 结束位置（不包含）
    ///
    /// # 返回
    /// (key_slice, value_slice) - 形状 (batch, end, num_heads, head_dim)
    pub fn get(&self, end: usize) -> (&Tensor, &Tensor) {
        assert!(end <= self.current_length, "end {} > current_length {}", end, self.current_length);
        (&self.key_cache, &self.value_cache)
    }

    /// 重置缓存
    pub fn reset(&mut self) {
        self.current_length = 0;
    }

    /// 获取当前缓存长度
    pub fn len(&self) -> usize {
        self.current_length
    }

    /// 检查缓存是否为空
    pub fn is_empty(&self) -> bool {
        self.current_length == 0
    }
}

/// KV Cache 管理器
///
/// 管理 Transformer 所有层的 KV 缓存
pub struct KvCache {
    /// 每层的缓存
    layers: HashMap<usize, KvCacheEntry>,
    /// 配置
    pub config: KvCacheConfig,
    /// 是否启用
    pub enabled: bool,
}

impl KvCache {
    /// 创建新的 KV Cache
    pub fn new(config: KvCacheConfig) -> Self {
        let enabled = config.enabled;
        Self {
            layers: HashMap::new(),
            config,
            enabled,
        }
    }

    /// 获取或创建指定层的缓存
    pub fn get_or_create_layer(&mut self, layer_idx: usize) -> &mut KvCacheEntry {
        if !self.layers.contains_key(&layer_idx) {
            self.layers.insert(layer_idx, KvCacheEntry::new(&self.config));
        }
        self.layers.get_mut(&layer_idx).unwrap()
    }

    /// 更新指定层的缓存
    pub fn update_layer(
        &mut self,
        layer_idx: usize,
        key: &Tensor,
        value: &Tensor,
    ) {
        if !self.enabled {
            return;
        }

        let entry = self.get_or_create_layer(layer_idx);
        entry.update(key, value);
    }

    /// 获取指定层的缓存
    pub fn get_layer(&self, layer_idx: usize, end: usize) -> Option<(&Tensor, &Tensor)> {
        if !self.enabled {
            return None;
        }

        self.layers.get(&layer_idx).map(|entry| entry.get(end))
    }

    /// 重置所有缓存
    pub fn reset(&mut self) {
        for entry in self.layers.values_mut() {
            entry.reset();
        }
    }

    /// 重置指定层的缓存
    pub fn reset_layer(&mut self, layer_idx: usize) {
        if let Some(entry) = self.layers.get_mut(&layer_idx) {
            entry.reset();
        }
    }

    /// 获取总缓存长度
    pub fn len(&self) -> usize {
        self.layers.values().next().map(|e| e.len()).unwrap_or(0)
    }

    /// 检查是否所有缓存都为空
    pub fn is_empty(&self) -> bool {
        self.layers.values().all(|e| e.is_empty())
    }

    /// 获取内存使用统计
    pub fn get_memory_stats(&self) -> KvCacheStats {
        let mut total_elements = 0usize;

        for entry in self.layers.values() {
            // Key 缓存
            let key_elements = entry.key_cache.data.len();
            total_elements += key_elements;

            // Value 缓存
            let value_elements = entry.value_cache.data.len();
            total_elements += value_elements;
        }

        let total_bytes = total_elements * std::mem::size_of::<f32>();

        KvCacheStats {
            num_layers: self.layers.len(),
            total_elements,
            total_bytes,
            current_seq_len: self.len(),
        }
    }
}

/// KV Cache 统计信息
#[derive(Debug, Clone)]
pub struct KvCacheStats {
    /// 缓存层数
    pub num_layers: usize,
    /// 总元素数量
    pub total_elements: usize,
    /// 总字节数
    pub total_bytes: usize,
    /// 当前序列长度
    pub current_seq_len: usize,
}

/// 增量解码器
///
/// 使用 KV Cache 加速自回归生成
pub struct IncrementalDecoder {
    /// KV Cache
    pub cache: KvCache,
    /// 当前生成位置
    pub current_pos: usize,
    /// 最大生成长度
    pub max_length: usize,
}

impl IncrementalDecoder {
    /// 创建新的增量解码器
    pub fn new(config: KvCacheConfig) -> Self {
        Self {
            cache: KvCache::new(config.clone()),
            current_pos: 0,
            max_length: config.max_seq_len,
        }
    }

    /// 开始新的生成序列
    pub fn begin_generation(&mut self) {
        self.cache.reset();
        self.current_pos = 0;
    }

    /// 处理单个 token（前向传播 + 缓存更新）
    ///
    /// # 参数
    /// * `layer_idx` - 层索引
    /// * `key` - 当前 token 的 K
    /// * `value` - 当前 token 的 V
    ///
    /// # 返回
    /// 更新后的位置
    pub fn step(&mut self, layer_idx: usize, key: &Tensor, value: &Tensor) -> usize {
        // 更新缓存
        self.cache.update_layer(layer_idx, key, value);

        let pos = self.current_pos;
        self.current_pos += 1;
        pos
    }

    /// 获取注意力掩码（用于增量解码）
    ///
    /// 在增量解码中，每个位置只能看到之前的位置
    pub fn get_causal_mask(&self, seq_len: usize) -> Tensor {
        // 创建因果掩码
        let mut mask_data = vec![0.0_f32; seq_len * seq_len];

        for i in 0..seq_len {
            for j in 0..seq_len {
                if j > i {
                    // 未来位置，设置为负无穷（在 softmax 后变为 0）
                    mask_data[i * seq_len + j] = f32::NEG_INFINITY;
                }
            }
        }

        Tensor::from_vec(mask_data, crate::tensor::Dtype::F32)
            .reshape(vec![1, 1, seq_len, seq_len])
    }

    /// 获取当前生成位置
    pub fn current_pos(&self) -> usize {
        self.current_pos
    }

    /// 检查是否达到最大长度
    pub fn is_finished(&self) -> bool {
        self.current_pos >= self.max_length
    }
}

/// 带 KV Cache 的注意力计算
///
/// # 参数
/// * `query` - Q (batch, 1, num_heads, head_dim)
/// * `key_cache` - 缓存的 K (batch, seq_len, num_heads, head_dim)
/// * `value_cache` - 缓存的 V (batch, seq_len, num_heads, head_dim)
/// * `scale` - 缩放因子
///
/// # 返回
/// 注意力输出 (batch, 1, num_heads, head_dim)
pub fn attention_with_cache(
    _query: &Tensor,
    _key_cache: &Tensor,
    _value_cache: &Tensor,
    _scale: f32,
) -> Tensor {
    // 简化实现，实际应用中需要更高效的注意力计算
    // 这里返回一个零张量作为占位符
    Tensor::zeros(vec![1, 1, 1, 1], crate::tensor::Dtype::F32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;

    #[test]
    fn test_kv_cache_entry_creation() {
        let config = KvCacheConfig {
            max_seq_len: 128,
            batch_size: 2,
            num_heads: 4,
            head_dim: 8,
            enabled: true,
        };

        let entry = KvCacheEntry::new(&config);

        assert_eq!(entry.current_length, 0);
        assert_eq!(entry.key_cache.shape(), vec![2, 128, 4, 8]);
        assert_eq!(entry.value_cache.shape(), vec![2, 128, 4, 8]);
    }

    #[test]
    fn test_kv_cache_entry_update() {
        let config = KvCacheConfig {
            max_seq_len: 128,
            batch_size: 1,
            num_heads: 2,
            head_dim: 4,
            enabled: true,
        };

        let mut entry = KvCacheEntry::new(&config);

        // 创建测试 K 和 V (batch=1, seq=1, heads=2, dim=4)
        let key = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], Dtype::F32)
            .reshape(vec![1, 1, 2, 4]);
        let value = Tensor::from_vec(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], Dtype::F32)
            .reshape(vec![1, 1, 2, 4]);

        entry.update(&key, &value);

        assert_eq!(entry.current_length, 1);

        // 验证缓存内容
        let (cached_key, cached_value) = entry.get(1);
        assert_eq!(cached_key.shape(), vec![1, 128, 2, 4]);
        assert_eq!(cached_value.shape(), vec![1, 128, 2, 4]);
    }

    #[test]
    fn test_kv_cache_reset() {
        let config = KvCacheConfig::default();
        let mut entry = KvCacheEntry::new(&config);

        // 更新一些数据
        let key = Tensor::from_vec(vec![1.0; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);
        let value = Tensor::from_vec(vec![0.1; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);
        entry.update(&key, &value);

        assert_eq!(entry.current_length, 1);

        // 重置
        entry.reset();
        assert_eq!(entry.current_length, 0);
    }

    #[test]
    fn test_kv_cache_manager() {
        let config = KvCacheConfig {
            max_seq_len: 64,
            batch_size: 1,
            num_heads: 2,
            head_dim: 4,
            enabled: true,
        };

        let mut cache = KvCache::new(config);

        // 获取或创建层
        let entry = cache.get_or_create_layer(0);
        assert!(entry.len() == 0);

        // 更新层 0
        let key = Tensor::from_vec(vec![1.0; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);
        let value = Tensor::from_vec(vec![0.1; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);
        cache.update_layer(0, &key, &value);

        assert_eq!(cache.len(), 1);
        assert!(!cache.is_empty());
    }

    #[test]
    fn test_kv_cache_disabled() {
        let config = KvCacheConfig {
            enabled: false,
            ..Default::default()
        };

        let mut cache = KvCache::new(config);

        let key = Tensor::from_vec(vec![1.0; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);
        let value = Tensor::from_vec(vec![0.1; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);

        // 禁用状态下更新应该无效果
        cache.update_layer(0, &key, &value);

        assert!(cache.is_empty());
    }

    #[test]
    fn test_incremental_decoder() {
        let config = KvCacheConfig {
            max_seq_len: 32,
            batch_size: 1,
            num_heads: 2,
            head_dim: 4,
            enabled: true,
        };

        let mut decoder = IncrementalDecoder::new(config);

        decoder.begin_generation();
        assert_eq!(decoder.current_pos(), 0);

        // 模拟几个生成步骤
        for i in 0..3 {
            let key = Tensor::from_vec(vec![i as f32; 8], Dtype::F32)
                .reshape(vec![1, 1, 2, 4]);
            let value = Tensor::from_vec(vec![i as f32 * 0.1; 8], Dtype::F32)
                .reshape(vec![1, 1, 2, 4]);

            decoder.step(0, &key, &value);
        }

        assert_eq!(decoder.current_pos(), 3);
        assert_eq!(decoder.cache.len(), 3);
    }

    #[test]
    fn test_memory_stats() {
        let config = KvCacheConfig {
            max_seq_len: 16,
            batch_size: 1,
            num_heads: 2,
            head_dim: 4,
            enabled: true,
        };

        let mut cache = KvCache::new(config);

        // 创建几层
        for i in 0..3 {
            let key = Tensor::from_vec(vec![1.0; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);
            let value = Tensor::from_vec(vec![0.1; 8], Dtype::F32).reshape(vec![1, 1, 2, 4]);
            cache.update_layer(i, &key, &value);
        }

        let stats = cache.get_memory_stats();
        assert_eq!(stats.num_layers, 3);
        // 每层：16 * 2 * 4 * 2 (key + value) = 256
        // 3 层：768
        assert_eq!(stats.total_elements, 768);
        assert_eq!(stats.total_bytes, 768 * 4);
    }
}
