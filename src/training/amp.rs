//! 混合精度训练（Automatic Mixed Precision, AMP）
//!
//! 混合精度训练使用 FP16（半精度）和 FP32（单精度）的组合来加速训练并减少显存使用。
//!
//! ## 关键技术点
//!
//! 1. **FP16 权重副本**: 维护一份 FP16 权重用于前向/反向传播
//! 2. **FP32 主权重**: 维护 FP32 主权重用于精确的参数更新
//! 3. **损失缩放**: 放大损失值以避免 FP16 梯度下溢
//! 4. **梯度 unscale**: 在更新前将梯度缩回到原始范围
//! 5. **溢出检查**: 检测梯度溢出并跳过无效的更新

use crate::tensor::Tensor;
use std::collections::HashMap;

/// AMP 训练配置
#[derive(Debug, Clone)]
pub struct AmpConfig {
    /// 初始损失缩放因子
    pub initial_scale: f32,
    /// 最小损失缩放因子
    pub min_scale: f32,
    /// 最大损失缩放因子
    pub max_scale: f32,
    /// 溢出后缩放因子的衰减率
    pub scale_down_factor: f32,
    /// 无溢出时缩放因子的增长率
    pub scale_up_factor: f32,
    /// 连续无溢出次数后增加缩放因子
    pub growth_interval: usize,
    /// 是否启用 AMP
    pub enabled: bool,
}

impl Default for AmpConfig {
    fn default() -> Self {
        Self {
            initial_scale: 65536.0, // 2^16
            min_scale: 1.0,
            max_scale: 65536.0,
            scale_down_factor: 0.5,
            scale_up_factor: 2.0,
            growth_interval: 2000,
            enabled: true,
        }
    }
}

/// AMP 训练器
///
/// 负责管理 FP16/FP32 混合精度训练的状态和逻辑
pub struct AmpTrainer {
    /// FP32 主权重（用于精确更新）
    master_weights: HashMap<String, Tensor>,
    /// FP16 模型权重（用于前向/反向传播）
    fp16_weights: HashMap<String, Tensor>,
    /// 损失缩放器
    pub scaler: LossScaler,
    /// AMP 配置
    pub config: AmpConfig,
    /// 连续无溢出的步数
    steps_without_overflow: usize,
    /// 总步数
    pub step: usize,
}

impl AmpTrainer {
    /// 创建新的 AMP 训练器
    pub fn new(config: AmpConfig) -> Self {
        Self {
            master_weights: HashMap::new(),
            fp16_weights: HashMap::new(),
            scaler: LossScaler::new(config.initial_scale, config.min_scale, config.max_scale),
            config,
            steps_without_overflow: 0,
            step: 0,
        }
    }

    /// 注册需要 AMP 管理的权重
    ///
    /// # 参数
    /// * `name` - 权重名称（唯一标识符）
    /// * `weight` - FP32 权重
    pub fn register_weight(&mut self, name: String, weight: &Tensor) {
        // 创建 FP16 副本
        let fp16_weight = Self::convert_to_fp16(weight);

        // 存储 FP32 主权重
        self.master_weights.insert(name.clone(), weight.clone());
        self.fp16_weights.insert(name, fp16_weight);
    }

    /// 将权重转换为 FP16（模拟，实际存储仍为 f32）
    fn convert_to_fp16(weight: &Tensor) -> Tensor {
        // 注意：Rust 没有原生 FP16 支持，这里模拟 FP16 行为
        // 实际应用中可以使用 half::f16 类型
        let fp16_weight = weight.clone();

        // 模拟 FP16 精度限制（可选）
        // 这里只是简单复制，因为 ndarray 使用 f32 存储
        fp16_weight
    }

    /// 获取 FP16 权重（用于前向传播）
    pub fn get_fp16_weight(&self, name: &str) -> Option<&Tensor> {
        self.fp16_weights.get(name)
    }

    /// 获取 FP32 主权重（用于更新）
    pub fn get_master_weight(&self, name: &str) -> Option<&Tensor> {
        self.master_weights.get(name)
    }

    /// 缩放损失
    pub fn scale_loss(&self, loss: &Tensor) -> Tensor {
        self.scaler.scale_loss(loss)
    }

    /// 反缩放梯度
    pub fn unscale_gradients(&self, gradients: &mut [&mut Tensor]) {
        self.scaler.unscale_gradients(gradients);
    }

    /// 检查梯度是否有效（无溢出）
    pub fn check_gradients(&self, gradients: &[&Tensor]) -> bool {
        self.scaler.check_gradients_finite(gradients)
    }

    /// 更新损失缩放因子（基于梯度是否有效）
    pub fn update_scale(&mut self, gradients_finite: bool) {
        if gradients_finite {
            self.steps_without_overflow += 1;

            // 如果连续无溢出达到阈值，增加缩放因子
            if self.steps_without_overflow >= self.config.growth_interval {
                self.scaler.increase_scale(self.config.scale_up_factor);
                self.steps_without_overflow = 0;
            }
        } else {
            // 梯度溢出，减小缩放因子并重置计数
            self.scaler.decrease_scale(self.config.scale_down_factor);
            self.steps_without_overflow = 0;
        }

        self.step += 1;
    }

    /// 从 FP32 主权重更新 FP16 权重
    pub fn sync_weights(&mut self) {
        for (name, master) in &self.master_weights {
            if let Some(fp16) = self.fp16_weights.get_mut(name) {
                // 将 FP32 权重复制到 FP16
                fp16.data = master.data.clone();
            }
        }
    }

    /// 应用梯度更新（使用优化器）
    ///
    /// # 参数
    /// * `gradients` - 梯度列表
    /// * `optimizer` - 优化器闭包
    ///
    /// # 返回
    /// 是否成功更新（梯度有效）
    pub fn step<F>(
        &mut self,
        gradients: &mut [&mut Tensor],
        mut optimizer: F,
    ) -> bool
    where
        F: FnMut(&mut [&mut Tensor])
    {
        // 检查梯度是否有效
        let gradients_finite = {
            let grad_refs: Vec<&Tensor> = gradients.iter().map(|g| &**g).collect();
            self.check_gradients(&grad_refs)
        };

        if gradients_finite {
            // 反缩放梯度
            self.unscale_gradients(gradients);

            // 应用优化器更新
            optimizer(gradients);
        }

        // 更新损失缩放因子
        self.update_scale(gradients_finite);

        // 同步权重
        self.sync_weights();

        gradients_finite
    }
}

/// 损失缩放器
///
/// 用于防止 FP16 梯度下溢的损失缩放工具
#[derive(Debug, Clone)]
pub struct LossScaler {
    /// 当前缩放因子
    scale: f32,
    /// 最小缩放因子
    min_scale: f32,
    /// 最大缩放因子
    max_scale: f32,
}

impl LossScaler {
    /// 创建新的损失缩放器
    pub fn new(initial_scale: f32, min_scale: f32, max_scale: f32) -> Self {
        Self {
            scale: initial_scale,
            min_scale,
            max_scale,
        }
    }

    /// 获取当前缩放因子
    pub fn get_scale(&self) -> f32 {
        self.scale
    }

    /// 缩放损失
    pub fn scale_loss(&self, loss: &Tensor) -> Tensor {
        let mut scaled = loss.clone();
        if let Some(data) = scaled.as_slice_mut() {
            for val in data.iter_mut() {
                *val *= self.scale;
            }
        }
        scaled
    }

    /// 反缩放梯度
    pub fn unscale_gradients(&self, gradients: &mut [&mut Tensor]) {
        let inv_scale = 1.0 / self.scale;
        for grad in gradients.iter_mut() {
            if let Some(data) = grad.as_slice_mut() {
                for val in data.iter_mut() {
                    *val *= inv_scale;
                }
            }
        }
    }

    /// 检查梯度是否有限（无 NaN/Inf）
    pub fn check_gradients_finite(&self, gradients: &[&Tensor]) -> bool {
        for grad in gradients {
            if let Some(data) = grad.as_slice() {
                for &val in data.iter() {
                    if !val.is_finite() {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// 增加缩放因子
    pub fn increase_scale(&mut self, factor: f32) {
        self.scale = (self.scale * factor).min(self.max_scale);
    }

    /// 减小缩放因子
    pub fn decrease_scale(&mut self, factor: f32) {
        self.scale = (self.scale * factor).max(self.min_scale);
    }
}

/// 将 Tensor 转换为半精度（模拟）
pub fn to_fp16(tensor: &Tensor) -> Tensor {
    // 注意：Rust 标准库没有 FP16 类型
    // 实际应用中可以使用 half::f16 或 cudnn 的 FP16 支持
    // 这里仅做接口预留，实际存储仍为 f32
    tensor.clone()
}

/// 将 Tensor 转换为单精度
pub fn to_fp32(tensor: &Tensor) -> Tensor {
    tensor.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;

    #[test]
    fn test_loss_scaler_creation() {
        let scaler = LossScaler::new(1024.0, 1.0, 65536.0);
        assert_eq!(scaler.get_scale(), 1024.0);
    }

    #[test]
    fn test_scale_loss() {
        let scaler = LossScaler::new(2.0, 1.0, 65536.0);
        let loss = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);

        let scaled = scaler.scale_loss(&loss);
        let data = scaled.as_slice().unwrap();

        assert!((data[0] - 2.0).abs() < 1e-5);
        assert!((data[1] - 4.0).abs() < 1e-5);
        assert!((data[2] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_unscale_gradients() {
        let scaler = LossScaler::new(2.0, 1.0, 65536.0);
        let mut grad = Tensor::from_vec(vec![2.0, 4.0, 6.0], Dtype::F32);

        scaler.unscale_gradients(&mut [&mut grad]);
        let data = grad.as_slice().unwrap();

        assert!((data[0] - 1.0).abs() < 1e-5);
        assert!((data[1] - 2.0).abs() < 1e-5);
        assert!((data[2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn test_check_finite() {
        let scaler = LossScaler::new(1.0, 1.0, 65536.0);

        // 有限梯度
        let grad_finite = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        assert!(scaler.check_gradients_finite(&[&grad_finite]));

        // 包含 Inf
        let grad_inf = Tensor::from_vec(vec![1.0, f32::INFINITY, 3.0], Dtype::F32);
        assert!(!scaler.check_gradients_finite(&[&grad_inf]));

        // 包含 NaN
        let grad_nan = Tensor::from_vec(vec![1.0, f32::NAN, 3.0], Dtype::F32);
        assert!(!scaler.check_gradients_finite(&[&grad_nan]));
    }

    #[test]
    fn test_scale_adjustment() {
        let mut scaler = LossScaler::new(1024.0, 1.0, 65536.0);

        // 增加缩放
        scaler.increase_scale(2.0);
        assert_eq!(scaler.get_scale(), 2048.0);

        // 减少缩放
        scaler.decrease_scale(0.5);
        assert_eq!(scaler.get_scale(), 1024.0);

        // 测试边界 - 使用足够小的因子确保达到 min_scale
        scaler.decrease_scale(0.0001);
        assert_eq!(scaler.get_scale(), 1.0); // 不低于 min_scale
    }

    #[test]
    fn test_amp_trainer_creation() {
        let config = AmpConfig::default();
        let trainer = AmpTrainer::new(config);

        assert_eq!(trainer.step, 0);
        assert_eq!(trainer.steps_without_overflow, 0);
        assert!(trainer.config.enabled);
    }

    #[test]
    fn test_amp_register_weight() {
        let config = AmpConfig::default();
        let mut trainer = AmpTrainer::new(config);

        let weight = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        trainer.register_weight("test_weight".to_string(), &weight);

        assert!(trainer.get_fp16_weight("test_weight").is_some());
        assert!(trainer.get_master_weight("test_weight").is_some());
    }
}
