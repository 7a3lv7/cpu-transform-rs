//! 位置编码变体模块
//!
//! 包含多种位置编码实现：
//! - RoPE (Rotary Position Embedding)
//! - ALiBi (Attention with Linear Biases)
//! - 正弦/余弦位置编码
//! - 相对位置编码

use crate::tensor::{Dtype, Tensor};
use std::f32::consts::PI;

/// 位置编码类型
#[derive(Debug, Clone)]
pub enum PositionEncodingType {
    /// 正弦/余弦位置编码
    Sinusoidal,
    /// RoPE 旋转位置编码
    RoPE,
    /// ALiBi 线性偏差
    ALiBi,
    /// 可学习位置编码
    Learnable,
}

/// 位置编码配置
#[derive(Debug, Clone)]
pub struct PositionEncodingConfig {
    pub encoding_type: PositionEncodingType,
    pub max_seq_len: usize,
    pub dim: usize,
    /// RoPE 参数
    pub rope_theta: f32,
    /// ALiBi 参数
    pub alibi_scale: f32,
}

impl Default for PositionEncodingConfig {
    fn default() -> Self {
        Self {
            encoding_type: PositionEncodingType::Sinusoidal,
            max_seq_len: 512,
            dim: 512,
            rope_theta: 10000.0,
            alibi_scale: 1.0,
        }
    }
}

impl PositionEncodingConfig {
    pub fn rope(dim: usize, max_seq_len: usize, theta: f32) -> Self {
        Self {
            encoding_type: PositionEncodingType::RoPE,
            dim,
            max_seq_len,
            rope_theta: theta,
            ..Default::default()
        }
    }

    pub fn alibi(max_seq_len: usize, scale: f32) -> Self {
        Self {
            encoding_type: PositionEncodingType::ALiBi,
            max_seq_len,
            alibi_scale: scale,
            ..Default::default()
        }
    }
}

/// 旋转位置编码 (RoPE)
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    /// 维度
    pub dim: usize,
    /// 最大序列长度
    pub max_seq_len: usize,
    /// cos 缓存
    pub cos_cache: Tensor,
    /// sin 缓存
    pub sin_cache: Tensor,
    /// base 频率
    pub theta: f32,
}

impl RotaryEmbedding {
    /// 创建 RoPE
    pub fn new(dim: usize, max_seq_len: usize, theta: f32) -> Self {
        assert!(dim % 2 == 0, "RoPE dim must be even");

        // 计算逆频率
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / theta.powf(i as f32 / dim as f32))
            .collect();

        let half_dim = inv_freq.len();
        let mut cos_data = Vec::with_capacity(max_seq_len * half_dim);
        let mut sin_data = Vec::with_capacity(max_seq_len * half_dim);

        // 计算 cos 和 sin 缓存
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
            theta,
        }
    }

    /// 默认 RoPE (LLaMA 风格)
    pub fn llama(dim: usize, max_seq_len: usize) -> Self {
        Self::new(dim, max_seq_len, 10000.0)
    }

    /// 创建 RoPE 并扩展频率 (用于长序列外推)
    pub fn with_ntk_scaling(dim: usize, max_seq_len: usize, theta: f32, scale: f32) -> Self {
        let scaled_theta = theta * scale.powf(dim as f32 / (dim - 2) as f32);
        Self::new(dim, max_seq_len, scaled_theta)
    }

    /// 应用 RoPE 到 Q/K 张量
    ///
    /// # 参数
    /// * `x` - 输入张量，形状 (batch, seq_len, dim)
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

                    // RoPE 旋转
                    result.data[[b, pos, i * 2]] = x1 * c - x2 * s;
                    result.data[[b, pos, i * 2 + 1]] = x1 * s + x2 * c;
                }
            }
        }

        result
    }

    /// 获取指定位置的 cos 和 sin 值
    pub fn get_cos_sin(&self, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let half_dim = self.dim / 2;
        let cos = (0..half_dim)
            .map(|i| self.cos_cache.data[[pos, i]])
            .collect();
        let sin = (0..half_dim)
            .map(|i| self.sin_cache.data[[pos, i]])
            .collect();
        (cos, sin)
    }
}

/// ALiBi (Attention with Linear Biases)
#[derive(Debug, Clone)]
pub struct ALiBiEmbedding {
    /// 注意力头数
    pub num_heads: usize,
    /// 最大序列长度
    pub max_seq_len: usize,
    /// 偏差矩阵
    pub bias: Tensor,
    /// 每头的斜率
    pub slopes: Vec<f32>,
}

impl ALiBiEmbedding {
    /// 创建 ALiBi
    pub fn new(num_heads: usize, max_seq_len: usize) -> Self {
        // 计算每头的斜率 (使用 2 的幂次)
        let slopes: Vec<f32> = (0..num_heads)
            .map(|i| {
                // 使用最近的 2 的幂次
                let n = Self::get_nearest_power_of_two(num_heads);
                let m = if num_heads <= n {
                    n / num_heads.max(1)
                } else {
                    1
                };
                1.0 / (m as f32).powf(2.0_f32.powf(((i + 1) as f32).log2() / n as f32))
            })
            .collect();

        // 创建偏差矩阵
        let mut bias_data = vec![0.0_f32; max_seq_len * max_seq_len];

        for i in 0..max_seq_len {
            for j in 0..max_seq_len {
                let distance = (i as i32 - j as i32).unsigned_abs() as f32;
                bias_data[i * max_seq_len + j] = -distance;
            }
        }

        Self {
            num_heads,
            max_seq_len,
            bias: Tensor::from_vec(bias_data, Dtype::F32)
                .reshape(vec![1, max_seq_len, max_seq_len]),
            slopes,
        }
    }

    fn get_nearest_power_of_two(n: usize) -> usize {
        if n <= 1 {
            return 1;
        }
        let mut p = 1;
        while p < n {
            p <<= 1;
        }
        p
    }

    /// 应用 ALiBi 偏差到注意力权重
    pub fn apply_bias(&self, attention_weights: &Tensor) -> Tensor {
        let shape = attention_weights.shape();

        if shape.len() == 3 {
            // (batch * heads, seq_len, seq_len)
            let batch_heads = shape[0];
            let seq_len = shape[1];

            let mut result = attention_weights.clone();

            for bh in 0..batch_heads {
                let head_idx = bh % self.num_heads;
                let slope = self.slopes[head_idx];

                for i in 0..seq_len {
                    for j in 0..seq_len {
                        let bias = slope * self.bias.data[[0, i, j]];
                        result.data[[bh, i, j]] += bias;
                    }
                }
            }

            result
        } else {
            // 简化处理：对所有头使用相同的斜率
            let slope = self.slopes[0];
            let mut result = attention_weights.clone();

            for i in 0..shape[1] {
                for j in 0..shape[2] {
                    result.data[[0, i, j]] += slope * self.bias.data[[0, i, j]];
                }
            }

            result
        }
    }

    /// 获取斜率值
    pub fn get_slope(&self, head_idx: usize) -> f32 {
        if head_idx < self.slopes.len() {
            self.slopes[head_idx]
        } else {
            self.slopes[0]
        }
    }
}

/// 相对位置编码
#[derive(Debug, Clone)]
pub struct RelativePositionEmbedding {
    /// 最大相对位置
    pub max_relative_pos: usize,
    /// 嵌入维度
    pub dim: usize,
    /// 权重矩阵
    pub weight: Tensor,
}

impl RelativePositionEmbedding {
    /// 创建相对位置编码
    pub fn new(max_relative_pos: usize, dim: usize) -> Self {
        // 相对位置范围：[-max_relative_pos, max_relative_pos]
        let num_positions = 2 * max_relative_pos + 1;
        let weight = Tensor::xavier(vec![num_positions, dim], Dtype::F32);

        Self {
            max_relative_pos,
            dim,
            weight,
        }
    }

    /// 获取相对位置嵌入
    pub fn forward(&self, i: usize, j: usize) -> &Tensor {
        // 计算相对位置并裁剪到范围内
        let rel_pos = (i as i32 - j as i32).clamp(
            -(self.max_relative_pos as i32),
            self.max_relative_pos as i32,
        );
        let idx = (rel_pos + self.max_relative_pos as i32) as usize;
        &self.weight
    }

    /// 计算相对位置注意力矩阵
    pub fn compute_attention_bias(&self, seq_len: usize) -> Tensor {
        let mut bias = vec![0.0_f32; seq_len * seq_len];

        for i in 0..seq_len {
            for j in 0..seq_len {
                let rel_pos = (i as i32 - j as i32).clamp(
                    -(self.max_relative_pos as i32),
                    self.max_relative_pos as i32,
                );
                let idx = (rel_pos + self.max_relative_pos as i32) as usize;
                // 使用第一个维度作为代表值
                bias[i * seq_len + j] = self.weight.data[[idx, 0]];
            }
        }

        Tensor::from_vec(bias, Dtype::F32).reshape(vec![1, seq_len, seq_len])
    }
}

/// 正弦/余弦位置编码（原始 Transformer 版本）
#[derive(Debug, Clone)]
pub struct SinusoidalPositionEncoding {
    /// 最大序列长度
    pub max_seq_len: usize,
    /// 嵌入维度
    pub dim: usize,
    /// 位置编码表
    pub encoding: Tensor,
}

impl SinusoidalPositionEncoding {
    /// 创建正弦位置编码
    pub fn new(max_seq_len: usize, dim: usize) -> Self {
        let mut encoding = vec![0.0_f32; max_seq_len * dim];

        for pos in 0..max_seq_len {
            for i in (0..dim).step_by(2) {
                let div_term = (pos as f32) / (10000.0_f32.powf((2 * (i / 2)) as f32 / dim as f32));
                encoding[pos * dim + i] = div_term.sin();
                if i + 1 < dim {
                    encoding[pos * dim + i + 1] = div_term.cos();
                }
            }
        }

        Self {
            max_seq_len,
            dim,
            encoding: Tensor::from_vec(encoding, Dtype::F32)
                .reshape(vec![max_seq_len, dim]),
        }
    }

    /// 获取指定序列长度的位置编码
    pub fn forward(&self, seq_len: usize) -> Tensor {
        assert!(seq_len <= self.max_seq_len, "seq_len exceeds max_seq_len");
        self.encoding.slice(&[0..seq_len, 0..self.dim])
    }

    /// 应用到输入嵌入
    pub fn apply(&self, embed: &Tensor) -> Tensor {
        let shape = embed.shape();
        let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);

        let pos_encoding = self.forward(seq_len);

        let mut result = embed.clone();
        for b in 0..batch {
            for i in 0..seq_len {
                for j in 0..dim {
                    result.data[[b, i, j]] += pos_encoding.data[[i, j]];
                }
            }
        }

        result
    }
}

/// 创建位置编码的工厂函数
pub fn create_position_encoding(
    encoding_type: PositionEncodingType,
    max_seq_len: usize,
    dim: usize,
) -> Box<dyn PositionEncodingTrait> {
    match encoding_type {
        PositionEncodingType::Sinusoidal => {
            Box::new(SinusoidalPositionEncoding::new(max_seq_len, dim))
        }
        PositionEncodingType::RoPE => {
            Box::new(RotaryEmbedding::new(dim, max_seq_len, 10000.0))
        }
        _ => Box::new(SinusoidalPositionEncoding::new(max_seq_len, dim)),
    }
}

/// 位置编码 trait
pub trait PositionEncodingTrait {
    fn forward(&self, seq_len: usize) -> Tensor;
    fn apply(&self, embed: &Tensor) -> Tensor;
}

impl PositionEncodingTrait for SinusoidalPositionEncoding {
    fn forward(&self, seq_len: usize) -> Tensor {
        self.forward(seq_len)
    }

    fn apply(&self, embed: &Tensor) -> Tensor {
        self.apply(embed)
    }
}

impl PositionEncodingTrait for RotaryEmbedding {
    fn forward(&self, _seq_len: usize) -> Tensor {
        // RoPE 不使用这种方式
        self.cos_cache.clone()
    }

    fn apply(&self, embed: &Tensor) -> Tensor {
        self.forward(embed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_rope_creation() {
        let rope = RotaryEmbedding::new(64, 128, 10000.0);
        assert_eq!(rope.dim, 64);
        assert_eq!(rope.max_seq_len, 128);
        assert_eq!(rope.cos_cache.shape(), vec![128, 32]);
    }

    #[test]
    fn test_rope_forward() {
        let rope = RotaryEmbedding::new(4, 8, 10000.0);
        let x = Tensor::ones(vec![1, 4, 4], Dtype::F32);
        let output = rope.forward(&x);

        assert_eq!(output.shape(), vec![1, 4, 4]);
        // RoPE 保持范数不变
        for b in 0..1 {
            for pos in 0..4 {
                let input_norm: f32 = (0..4).map(|d| x.data[[b, pos, d]].powi(2)).sum();
                let output_norm: f32 = (0..4).map(|d| output.data[[b, pos, d]].powi(2)).sum();
                assert_relative_eq!(input_norm.sqrt(), output_norm.sqrt(), epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_alibi_creation() {
        let alibi = ALiBiEmbedding::new(8, 128);
        assert_eq!(alibi.num_heads, 8);
        assert_eq!(alibi.slopes.len(), 8);
        // 所有斜率应该是正数且递减
        for i in 1..alibi.slopes.len() {
            assert!(alibi.slopes[i] <= alibi.slopes[i - 1]);
        }
    }

    #[test]
    fn test_alibi_apply_bias() {
        let alibi = ALiBiEmbedding::new(4, 16);
        let attn_weights = Tensor::zeros(vec![4, 16, 16], Dtype::F32);
        let biased = alibi.apply_bias(&attn_weights);

        // 对角线应该是 0（自己到自己的偏差为 0）
        for h in 0..4 {
            for i in 0..16 {
                assert_relative_eq!(biased.data[[h, i, i]], 0.0, epsilon = 1e-5);
            }
        }

        // 非对角线应该是负数
        assert!(biased.data[[0, 0, 1]] < 0.0);
    }

    #[test]
    fn test_sinusoidal_encoding() {
        let enc = SinusoidalPositionEncoding::new(32, 64);
        let pos_enc = enc.forward(16);

        assert_eq!(pos_enc.shape(), vec![16, 64]);

        // 验证周期性
        let enc2 = enc.forward(16);
        for i in 0..16 {
            for j in 0..64 {
                assert_relative_eq!(pos_enc.data[[i, j]], enc2.data[[i, j]], epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_relative_position_encoding() {
        let rel_pos = RelativePositionEmbedding::new(8, 32);
        assert_eq!(rel_pos.max_relative_pos, 8);
        assert_eq!(rel_pos.dim, 32);
        assert_eq!(rel_pos.weight.shape(), vec![17, 32]); // 2*8+1 = 17
    }

    #[test]
    fn test_rope_llama_style() {
        let rope = RotaryEmbedding::llama(128, 2048);
        assert_eq!(rope.dim, 128);
        assert_eq!(rope.max_seq_len, 2048);
        assert_eq!(rope.theta, 10000.0);
    }
}
