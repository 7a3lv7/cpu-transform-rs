//! 梯度检查点（Gradient Checkpointing）
//!
//! 梯度检查点是一种内存优化技术，通过牺牲计算时间来减少显存使用。
//!
//! ## 工作原理
//!
//! 1. **前向传播**: 只保存部分中间结果（检查点），其他结果被丢弃
//! 2. **反向传播**: 需要中间结果时，从最近的检查点重新计算
//!
//! ## 内存 vs 时间权衡
//!
//! - 标准反向传播：内存 O(n)，时间 O(1)
//! - 梯度检查点：内存 O(√n)，时间 O(√n)
//!
//! 对于深层网络，可以显著减少显存使用（通常 2-4 倍）

use crate::tensor::Tensor;
use std::collections::HashMap;

/// 梯度检查点策略
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointStrategy {
    /// 每 N 层保存一个检查点
    EveryNLayers(usize),
    /// 只保存第一层和最后一层
    FirstLast,
    /// 保存所有层（不使用检查点）
    All,
    /// 不保存任何中间结果（极端模式，需要重新计算所有）
    None,
    /// 自定义检查点
    Custom(Vec<usize>),
}

impl Default for CheckpointStrategy {
    fn default() -> Self {
        // 默认每 4 层保存一个检查点
        CheckpointStrategy::EveryNLayers(4)
    }
}

/// 检查点配置
#[derive(Debug, Clone)]
pub struct CheckpointConfig {
    /// 检查点策略
    pub strategy: CheckpointStrategy,
    /// 是否启用梯度检查点
    pub enabled: bool,
    /// 重新计算时的精度（可选，用于混合精度训练）
    pub recompute_dtype: Option<crate::tensor::Dtype>,
}

impl Default for CheckpointConfig {
    fn default() -> Self {
        Self {
            strategy: CheckpointStrategy::default(),
            enabled: true,
            recompute_dtype: None,
        }
    }
}

/// 检查点管理器
///
/// 负责管理中间激活的保存和重新计算
pub struct CheckpointManager {
    /// 保存的激活值
    saved_activations: HashMap<String, Tensor>,
    /// 检查点配置
    pub config: CheckpointConfig,
    /// 当前层索引
    current_layer: usize,
    /// 总层数
    total_layers: usize,
    /// 前向传播是否已完成
    forward_completed: bool,
}

impl CheckpointManager {
    /// 创建新的检查点管理器
    pub fn new(config: CheckpointConfig) -> Self {
        Self {
            saved_activations: HashMap::new(),
            config,
            current_layer: 0,
            total_layers: 0,
            forward_completed: false,
        }
    }

    /// 设置总层数
    pub fn set_total_layers(&mut self, total: usize) {
        self.total_layers = total;
    }

    /// 确定当前层是否需要保存检查点
    pub fn should_save_checkpoint(&self, layer_idx: usize) -> bool {
        if !self.config.enabled {
            return true; // 不启用检查点，保存所有
        }

        match self.config.strategy {
            CheckpointStrategy::EveryNLayers(n) => layer_idx % n == 0 || layer_idx == self.total_layers - 1,
            CheckpointStrategy::FirstLast => layer_idx == 0 || layer_idx == self.total_layers - 1,
            CheckpointStrategy::All => true,
            CheckpointStrategy::None => false,
            CheckpointStrategy::Custom(ref layers) => layers.contains(&layer_idx),
        }
    }

    /// 保存激活值
    pub fn save_activation(&mut self, key: String, activation: &Tensor) {
        if self.should_save_checkpoint(self.current_layer) {
            self.saved_activations.insert(key, activation.clone());
        }
    }

    /// 获取保存的激活值（如果存在）
    pub fn get_activation(&self, key: &str) -> Option<&Tensor> {
        self.saved_activations.get(key)
    }

    /// 获取保存的激活值（可变引用）
    pub fn get_activation_mut(&mut self, key: &str) -> Option<&mut Tensor> {
        self.saved_activations.get_mut(key)
    }

    /// 前进到下一层
    pub fn next_layer(&mut self) {
        self.current_layer += 1;
    }

    /// 重置检查点管理器（用于新的前向传播）
    pub fn reset(&mut self) {
        self.saved_activations.clear();
        self.current_layer = 0;
        self.forward_completed = false;
    }

    /// 标记前向传播完成
    pub fn mark_forward_completed(&mut self) {
        self.forward_completed = true;
    }

    /// 检查是否需要重新计算
    pub fn needs_recomputation(&self, key: &str) -> bool {
        !self.saved_activations.contains_key(key)
    }

    /// 获取内存使用统计
    pub fn get_memory_stats(&self) -> CheckpointStats {
        let mut total_elements = 0usize;
        let mut total_bytes = 0usize;

        for activation in self.saved_activations.values() {
            let elements = activation.data.len();
            let bytes = elements * std::mem::size_of::<f32>();
            total_elements += elements;
            total_bytes += bytes;
        }

        CheckpointStats {
            num_checkpoints: self.saved_activations.len(),
            total_elements,
            total_bytes,
        }
    }
}

/// 检查点统计信息
#[derive(Debug, Clone)]
pub struct CheckpointStats {
    /// 保存的检查点数量
    pub num_checkpoints: usize,
    /// 总元素数量
    pub total_elements: usize,
    /// 总字节数（估计）
    pub total_bytes: usize,
}

/// 可检查点的层
///
/// 实现此 trait 的层支持梯度检查点
pub trait CheckpointableLayer {
    /// 前向传播（可能保存检查点）
    fn forward_with_checkpoint(
        &self,
        input: &Tensor,
        manager: &mut CheckpointManager,
    ) -> Tensor;

    /// 重新计算前向传播（用于反向传播）
    fn recompute_forward(&self, input: &Tensor) -> Tensor;
}

/// 梯度检查点辅助函数

/// 保存或获取激活值
///
/// 如果激活值已保存，直接返回；否则标记为需要重新计算
pub fn get_or_recompute_activation<F>(
    manager: &mut CheckpointManager,
    key: &str,
    compute_fn: F,
) -> Tensor
where
    F: FnOnce() -> Tensor,
{
    if let Some(activation) = manager.get_activation(key) {
        return activation.clone();
    }

    // 需要重新计算
    compute_fn()
}

/// 为 Decoder 层实现梯度检查点
///
/// # 参数
/// * `layers` - Decoder 层列表
/// * `x` - 输入
/// * `_mask` - 注意力掩码
/// * `manager` - 检查点管理器
///
/// # 返回
/// 输出激活值
pub fn forward_through_decoder_stack<F>(
    layers: &[F],
    x: &Tensor,
    _mask: Option<&Tensor>,
    manager: &mut CheckpointManager,
) -> Tensor
where
    F: CheckpointableLayer,
{
    let mut hidden = x.clone();

    for (i, layer) in layers.iter().enumerate() {
        manager.current_layer = i;

        // 保存输入到该层的激活
        let input_key = format!("decoder_layer_{}_input", i);
        manager.save_activation(input_key, &hidden);

        // 前向传播通过该层
        hidden = layer.forward_with_checkpoint(&hidden, manager);

        // 保存输出激活
        let output_key = format!("decoder_layer_{}_output", i);
        manager.save_activation(output_key, &hidden);

        manager.next_layer();
    }

    manager.mark_forward_completed();
    hidden
}

/// 重新计算通过 decoder 的反向传播所需的激活
///
/// # 参数
/// * `layer_idx` - 层索引
/// * `input` - 该层的输入
/// * `layer` - Decoder 层
///
/// # 返回
/// 重新计算的输出
#[allow(dead_code)]
pub fn recompute_layer_output<F: CheckpointableLayer>(
    layer: &F,
    input: &Tensor,
) -> Tensor {
    layer.recompute_forward(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;

    #[test]
    fn test_checkpoint_manager_creation() {
        let config = CheckpointConfig::default();
        let manager = CheckpointManager::new(config);

        assert_eq!(manager.current_layer, 0);
        assert_eq!(manager.total_layers, 0);
        assert!(!manager.forward_completed);
    }

    #[test]
    fn test_should_save_checkpoint() {
        // EveryNLayers 策略
        let config = CheckpointConfig {
            strategy: CheckpointStrategy::EveryNLayers(2),
            enabled: true,
            recompute_dtype: None,
        };
        let mut manager = CheckpointManager::new(config);
        manager.total_layers = 6;

        assert!(manager.should_save_checkpoint(0)); // 0 % 2 == 0
        assert!(!manager.should_save_checkpoint(1)); // 1 % 2 != 0
        assert!(manager.should_save_checkpoint(2)); // 2 % 2 == 0
        assert!(!manager.should_save_checkpoint(3)); // 3 % 2 != 0
        assert!(manager.should_save_checkpoint(4)); // 4 % 2 == 0
        assert!(manager.should_save_checkpoint(5)); // 最后一层
    }

    #[test]
    fn test_first_last_strategy() {
        let config = CheckpointConfig {
            strategy: CheckpointStrategy::FirstLast,
            enabled: true,
            recompute_dtype: None,
        };
        let mut manager = CheckpointManager::new(config);
        manager.total_layers = 6;

        assert!(manager.should_save_checkpoint(0)); // 第一层
        assert!(!manager.should_save_checkpoint(1));
        assert!(!manager.should_save_checkpoint(2));
        assert!(!manager.should_save_checkpoint(3));
        assert!(!manager.should_save_checkpoint(4));
        assert!(manager.should_save_checkpoint(5)); // 最后一层
    }

    #[test]
    fn test_save_and_get_activation() {
        let config = CheckpointConfig {
            strategy: CheckpointStrategy::All,
            enabled: true,
            recompute_dtype: None,
        };
        let mut manager = CheckpointManager::new(config);

        let activation = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        manager.save_activation("test_key".to_string(), &activation);

        let retrieved = manager.get_activation("test_key");
        assert!(retrieved.is_some());

        let retrieved = retrieved.unwrap();
        assert_eq!(retrieved.as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_checkpoint_disabled() {
        let config = CheckpointConfig {
            strategy: CheckpointStrategy::EveryNLayers(2),
            enabled: false,
            recompute_dtype: None,
        };
        let manager = CheckpointManager::new(config);

        // 禁用时应该保存所有层
        assert!(manager.should_save_checkpoint(0));
        assert!(manager.should_save_checkpoint(1));
        assert!(manager.should_save_checkpoint(2));
    }

    #[test]
    fn test_memory_stats() {
        let config = CheckpointConfig {
            strategy: CheckpointStrategy::All,
            enabled: true,
            recompute_dtype: None,
        };
        let mut manager = CheckpointManager::new(config);

        // 保存一些激活
        for i in 0..3 {
            let activation = Tensor::from_vec(vec![1.0; 100], Dtype::F32);
            manager.save_activation(format!("key_{}", i), &activation);
        }

        let stats = manager.get_memory_stats();
        assert_eq!(stats.num_checkpoints, 3);
        assert_eq!(stats.total_elements, 300);
        assert_eq!(stats.total_bytes, 300 * 4); // f32 是 4 字节
    }

    #[test]
    fn test_reset() {
        let config = CheckpointConfig {
            strategy: CheckpointStrategy::All,
            enabled: true,
            recompute_dtype: None,
        };
        let mut manager = CheckpointManager::new(config);

        // 保存一些激活
        let activation = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        manager.save_activation("test".to_string(), &activation);
        manager.current_layer = 5;
        manager.forward_completed = true;

        // 重置
        manager.reset();

        assert_eq!(manager.current_layer, 0);
        assert!(!manager.forward_completed);
        assert!(manager.get_activation("test").is_none());
    }

    #[test]
    fn test_custom_strategy() {
        let config = CheckpointConfig {
            strategy: CheckpointStrategy::Custom(vec![0, 3, 7]),
            enabled: true,
            recompute_dtype: None,
        };
        let mut manager = CheckpointManager::new(config);
        manager.total_layers = 10;

        assert!(manager.should_save_checkpoint(0));
        assert!(!manager.should_save_checkpoint(1));
        assert!(!manager.should_save_checkpoint(2));
        assert!(manager.should_save_checkpoint(3));
        assert!(!manager.should_save_checkpoint(4));
        assert!(!manager.should_save_checkpoint(5));
        assert!(!manager.should_save_checkpoint(6));
        assert!(manager.should_save_checkpoint(7));
        assert!(!manager.should_save_checkpoint(8));
        assert!(!manager.should_save_checkpoint(9));
    }
}
