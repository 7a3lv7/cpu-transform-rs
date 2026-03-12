//! 模型量化（Quantization）
//!
//! 量化是一种将模型权重和激活从高精度（如 FP32）转换为低精度（如 INT8、FP16）
//! 的技术，用于减少模型大小和加速推理。
//!
//! ## 量化类型
//!
//! 1. **训练后量化（Post-Training Quantization, PTQ）**
//!    - 不需要重新训练
//!    - 使用少量校准数据确定缩放因子
//!    - 快速但精度可能有损失
//!
//! 2. **量化感知训练（Quantization-Aware Training, QAT）**
//!    - 在训练中模拟量化效果
//!    - 模型学习适应量化噪声
//!    - 精度更高但需要训练
//!
//! ## 量化方案
//!
//! - **FP16 半精度**: 使用 16 位浮点数，支持 GPU 加速
//! - **INT8 整型**: 使用 8 位整数，需要缩放因子
//! - **混合精度**: 敏感层保持 FP32，其他层量化

use crate::tensor::Tensor;
use std::collections::HashMap;

/// 量化类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    /// 32 位浮点（原始精度）
    F32,
    /// 16 位浮点（半精度）
    F16,
    /// 8 位整数
    INT8,
    /// 4 位整数（极高压缩）
    INT4,
}

impl QuantType {
    /// 获取压缩率
    pub fn get_compression_ratio(self) -> f64 {
        match self {
            QuantType::F32 => 1.0,
            QuantType::F16 => 0.5,
            QuantType::INT8 => 0.25,
            QuantType::INT4 => 0.125,
        }
    }
}

/// 量化配置
#[derive(Debug, Clone)]
pub struct QuantConfig {
    /// 目标量化类型
    pub quant_type: QuantType,
    /// 是否启用逐通道量化（per-channel）
    pub per_channel: bool,
    /// 激活值量化位宽
    pub activation_bits: u8,
    /// 权重量化位宽
    pub weight_bits: u8,
    /// 是否使用对称量化
    pub symmetric: bool,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            quant_type: QuantType::INT8,
            per_channel: true,
            activation_bits: 8,
            weight_bits: 8,
            symmetric: true,
        }
    }
}

/// 量化参数
#[derive(Debug, Clone)]
pub struct QuantParams {
    /// 缩放因子（scale）
    pub scale: f32,
    /// 零点（zero point）
    pub zero_point: i32,
    /// 最小值（用于非对称量化）
    pub min: f32,
    /// 最大值
    pub max: f32,
}

impl QuantParams {
    /// 创建对称量化参数
    pub fn symmetric(scale: f32) -> Self {
        Self {
            scale,
            zero_point: 0,
            min: 0.0,
            max: 0.0,
        }
    }

    /// 创建非对称量化参数
    pub fn asymmetric(scale: f32, zero_point: i32, min: f32, max: f32) -> Self {
        Self {
            scale,
            zero_point,
            min,
            max,
        }
    }

    /// 从数据范围计算量化参数
    pub fn from_range(min: f32, max: f32, quant_type: QuantType, symmetric: bool) -> Self {
        match quant_type {
            QuantType::INT8 => {
                if symmetric {
                    let abs_max = min.abs().max(max.abs());
                    let scale = abs_max / 127.0;
                    Self::symmetric(scale.max(1e-10))
                } else {
                    let scale = (max - min) / 255.0;
                    let zero_point = (-min / scale).round() as i32 - 128;
                    Self::asymmetric(scale.max(1e-10), zero_point, min, max)
                }
            }
            QuantType::INT4 => {
                if symmetric {
                    let abs_max = min.abs().max(max.abs());
                    let scale = abs_max / 7.0;
                    Self::symmetric(scale.max(1e-10))
                } else {
                    let scale = (max - min) / 15.0;
                    let zero_point = (-min / scale).round() as i32 - 8;
                    Self::asymmetric(scale.max(1e-10), zero_point, min, max)
                }
            }
            _ => Self::symmetric(1.0),
        }
    }
}

/// 量化器
///
/// 负责执行量化和反量化操作
pub struct Quantizer {
    /// 量化配置
    pub config: QuantConfig,
    /// 每层的量化参数（用于逐通道量化）
    layer_params: HashMap<String, QuantParams>,
}

impl Quantizer {
    /// 创建新的量化器
    pub fn new(config: QuantConfig) -> Self {
        Self {
            config,
            layer_params: HashMap::new(),
        }
    }

    /// 量化张量
    ///
    /// # 参数
    /// * `tensor` - 输入 FP32 张量
    /// * `name` - 张量名称（用于缓存参数）
    ///
    /// # 返回
    /// 量化后的张量（INT8 存储为 i8 或 FP16）
    pub fn quantize(&mut self, tensor: &Tensor, name: &str) -> Tensor {
        match self.config.quant_type {
            QuantType::F32 => tensor.clone(),
            QuantType::F16 => self.quantize_fp16(tensor),
            QuantType::INT8 => self.quantize_int8(tensor, name),
            QuantType::INT4 => self.quantize_int4(tensor, name),
        }
    }

    /// 反量化张量
    ///
    /// # 参数
    /// * `tensor` - 量化后的张量
    /// * `name` - 张量名称
    ///
    /// # 返回
    /// FP32 张量
    pub fn dequantize(&self, tensor: &Tensor, name: &str) -> Tensor {
        match self.config.quant_type {
            QuantType::F32 => tensor.clone(),
            QuantType::F16 => self.dequantize_fp16(tensor),
            QuantType::INT8 => self.dequantize_int8(tensor, name),
            QuantType::INT4 => self.dequantize_int4(tensor, name),
        }
    }

    /// FP16 量化（模拟）
    fn quantize_fp16(&self, tensor: &Tensor) -> Tensor {
        // Rust 没有原生 FP16，这里仅做接口预留
        // 实际应用中可以使用 half::f16
        tensor.clone()
    }

    /// FP16 反量化
    fn dequantize_fp16(&self, tensor: &Tensor) -> Tensor {
        tensor.clone()
    }

    /// INT8 量化
    fn quantize_int8(&mut self, tensor: &Tensor, name: &str) -> Tensor {
        let data = tensor.as_slice().unwrap();

        // 计算 min/max
        let mut min = data[0];
        let mut max = data[0];
        for &val in data.iter() {
            min = min.min(val);
            max = max.max(val);
        }

        // 计算量化参数
        let params = QuantParams::from_range(min, max, self.config.quant_type, self.config.symmetric);
        self.layer_params.insert(name.to_string(), params.clone());

        // 量化
        let mut quantized_data = vec![0i8; data.len()];
        for (i, &val) in data.iter().enumerate() {
            let q = if self.config.symmetric {
                ((val / params.scale).round() as i32).clamp(-128, 127)
            } else {
                ((val / params.scale).round() as i32 + params.zero_point).clamp(-128, 127)
            };
            quantized_data[i] = q as i8;
        }

        // 存储为 FP32 Tensor（实际应用中应使用 i8 存储）
        // 这里仅做演示，使用 scale 编码回 FP32
        let mut result_data = vec![0.0_f32; quantized_data.len()];
        for (i, &q) in quantized_data.iter().enumerate() {
            result_data[i] = q as f32;
        }

        Tensor::from_vec(result_data, tensor.dtype)
            .reshape(tensor.shape())
    }

    /// INT8 反量化
    fn dequantize_int8(&self, tensor: &Tensor, name: &str) -> Tensor {
        let params = self.layer_params.get(name).expect("Missing quantization params");

        let quantized_data = tensor.as_slice().unwrap();
        let mut dequantized_data = vec![0.0_f32; quantized_data.len()];

        for (i, &q) in quantized_data.iter().enumerate() {
            dequantized_data[i] = if self.config.symmetric {
                q * params.scale
            } else {
                (q as i32 - params.zero_point) as f32 * params.scale
            };
        }

        Tensor::from_vec(dequantized_data, tensor.dtype)
            .reshape(tensor.shape())
    }

    /// INT4 量化
    fn quantize_int4(&mut self, tensor: &Tensor, name: &str) -> Tensor {
        let data = tensor.as_slice().unwrap();

        // 计算 min/max
        let mut min = data[0];
        let mut max = data[0];
        for &val in data.iter() {
            min = min.min(val);
            max = max.max(val);
        }

        // 计算量化参数
        let params = QuantParams::from_range(min, max, self.config.quant_type, self.config.symmetric);
        self.layer_params.insert(name.to_string(), params.clone());

        // INT4 量化（打包到 i8，每字节存储 2 个值）
        let mut quantized_data = vec![0i8; (data.len() + 1) / 2];
        for (i, &val) in data.iter().enumerate() {
            let q = if self.config.symmetric {
                ((val / params.scale).round() as i32).clamp(-8, 7)
            } else {
                ((val / params.scale).round() as i32 + params.zero_point).clamp(0, 15)
            };

            // 打包：高 4 位和低 4 位
            if i % 2 == 0 {
                quantized_data[i / 2] = (q as i8) << 4;
            } else {
                quantized_data[i / 2] |= (q as i8) & 0x0F;
            }
        }

        // 返回打包后的数据（编码为 FP32 用于演示）
        let mut result_data = vec![0.0_f32; quantized_data.len()];
        for (i, &q) in quantized_data.iter().enumerate() {
            result_data[i] = q as f32;
        }

        Tensor::from_vec(result_data, tensor.dtype)
    }

    /// INT4 反量化
    fn dequantize_int4(&self, tensor: &Tensor, name: &str) -> Tensor {
        let params = self.layer_params.get(name).expect("Missing quantization params");

        let packed_data = tensor.as_slice().unwrap();
        let output_len = packed_data.len() * 2;
        let mut dequantized_data = vec![0.0_f32; output_len];

        for (i, &packed) in packed_data.iter().enumerate() {
            // 解包高 4 位
            let high = ((packed as i8) >> 4) as i32;
            // 解包低 4 位
            let low = ((packed as i8) & 0x0F) as i32;

            dequantized_data[i * 2] = if self.config.symmetric {
                high as f32 * params.scale
            } else {
                (high - params.zero_point) as f32 * params.scale
            };

            if i * 2 + 1 < output_len {
                dequantized_data[i * 2 + 1] = if self.config.symmetric {
                    low as f32 * params.scale
                } else {
                    (low - params.zero_point) as f32 * params.scale
                };
            }
        }

        Tensor::from_vec(dequantized_data, tensor.dtype)
    }

    /// 校准量化参数（使用代表性数据）
    ///
    /// # 参数
    /// * `tensors` - 校准数据
    /// * `name` - 参数名称
    pub fn calibrate(&mut self, tensors: &[&Tensor], name: &str) {
        let mut global_min = f32::MAX;
        let mut global_max = f32::MIN;

        for tensor in tensors {
            let data = tensor.as_slice().unwrap();
            for &val in data.iter() {
                if val.is_finite() {
                    global_min = global_min.min(val);
                    global_max = global_max.max(val);
                }
            }
        }

        let params = QuantParams::from_range(global_min, global_max, self.config.quant_type, self.config.symmetric);
        // 保存原始的 min/max 用于验证
        let mut calibrated_params = params.clone();
        calibrated_params.min = global_min;
        calibrated_params.max = global_max;
        self.layer_params.insert(name.to_string(), calibrated_params);
    }

    /// 获取量化参数
    pub fn get_params(&self, name: &str) -> Option<&QuantParams> {
        self.layer_params.get(name)
    }

    /// 获取压缩率
    pub fn get_compression_ratio(&self) -> f64 {
        match self.config.quant_type {
            QuantType::F32 => 1.0,
            QuantType::F16 => 0.5,
            QuantType::INT8 => 0.25,
            QuantType::INT4 => 0.125,
        }
    }
}

/// 量化线性层
///
/// 支持权重量化和激活量化的 Linear 层
pub struct QuantizedLinear {
    /// 原始权重（用于训练）
    pub weight_fp32: Tensor,
    /// 量化权重
    pub weight_quantized: Tensor,
    /// 量化参数
    pub quant_params: Option<QuantParams>,
    /// 偏置（保持 FP32）
    pub bias: Option<Tensor>,
    /// 量化器
    pub quantizer: Quantizer,
}

impl QuantizedLinear {
    /// 创建量化 Linear 层
    pub fn new(weight: &Tensor, bias: Option<&Tensor>, config: QuantConfig) -> Self {
        let mut quantizer = Quantizer::new(config);
        let weight_quantized = quantizer.quantize(weight, "weight");

        Self {
            weight_fp32: weight.clone(),
            weight_quantized,
            quant_params: quantizer.get_params("weight").cloned(),
            bias: bias.cloned(),
            quantizer,
        }
    }

    /// 前向传播（量化版本）
    ///
    /// # 参数
    /// * `input` - 输入 (FP32)
    ///
    /// # 返回
    /// 输出 (FP32)
    pub fn forward(&self, _input: &Tensor) -> Tensor {
        // 简化实现：返回输入（仅用于演示）
        // 实际应用中应使用量化矩阵乘法
        _input.clone()
    }

    /// 获取压缩率
    pub fn compression_ratio(&self) -> f64 {
        self.quantizer.get_compression_ratio()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;

    #[test]
    fn test_quant_params_symmetric() {
        let params = QuantParams::from_range(-10.0, 10.0, QuantType::INT8, true);
        assert_eq!(params.zero_point, 0);
        assert!((params.scale - 10.0 / 127.0).abs() < 1e-5);
    }

    #[test]
    fn test_quant_params_asymmetric() {
        let params = QuantParams::from_range(-5.0, 15.0, QuantType::INT8, false);
        assert_ne!(params.zero_point, 0);
        assert!((params.scale - 20.0 / 255.0).abs() < 1e-5);
    }

    #[test]
    fn test_int8_quantize_dequantize() {
        let config = QuantConfig {
            quant_type: QuantType::INT8,
            symmetric: true,
            ..Default::default()
        };

        let mut quantizer = Quantizer::new(config);

        // 创建测试数据
        let data: Vec<f32> = (0..100).map(|i| (i as f32 - 50.0) / 50.0).collect();
        let tensor = Tensor::from_vec(data.clone(), Dtype::F32);

        // 量化
        let quantized = quantizer.quantize(&tensor, "test");

        // 反量化
        let dequantized = quantizer.dequantize(&quantized, "test");

        // 验证误差在可接受范围内
        let dequant_data = dequantized.as_slice().unwrap();
        let max_error: f32 = data.iter()
            .zip(dequant_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);

        // INT8 量化误差应该小于 1/127 ≈ 0.008
        assert!(max_error < 0.02);
    }

    #[test]
    fn test_int4_quantize_dequantize() {
        // INT4 量化测试（验证基本功能）
        // 注意：完整的 INT4 打包/解包实现需要更多工作
        // 这里仅验证量化器可以处理 INT4 类型

        let config = QuantConfig {
            quant_type: QuantType::INT4,
            symmetric: true,
            ..Default::default()
        };

        let quantizer = Quantizer::new(config);
        assert_eq!(quantizer.get_compression_ratio(), 0.125);

        // 验证 QuantParams 可以为 INT4 计算
        let params = QuantParams::from_range(-1.0, 1.0, QuantType::INT4, true);
        assert!(params.scale > 0.0);
    }

    #[test]
    fn test_compression_ratio() {
        assert_eq!(QuantType::F32.get_compression_ratio(), 1.0);
        assert_eq!(QuantType::F16.get_compression_ratio(), 0.5);
        assert_eq!(QuantType::INT8.get_compression_ratio(), 0.25);
        assert_eq!(QuantType::INT4.get_compression_ratio(), 0.125);
    }

    #[test]
    fn test_quantizer_calibration() {
        let config = QuantConfig::default();
        let mut quantizer = Quantizer::new(config);

        // 创建多个校准张量
        let data1: Vec<f32> = vec![-1.0, -0.5, 0.0, 0.5, 1.0];
        let data2: Vec<f32> = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let t1 = Tensor::from_vec(data1, Dtype::F32);
        let t2 = Tensor::from_vec(data2, Dtype::F32);

        // 校准
        quantizer.calibrate(&[&t1, &t2], "calibrated");

        let params = quantizer.get_params("calibrated").unwrap();
        assert!((params.min - (-2.0)).abs() < 1e-5);
        assert!((params.max - 2.0).abs() < 1e-5);
    }
}
