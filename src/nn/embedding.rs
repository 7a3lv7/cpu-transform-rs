//! Embedding 层

use crate::tensor::{Dtype, Tensor};

/// Embedding 层：将 token ID 映射到向量
#[derive(Debug, Clone)]
pub struct Embedding {
    /// 词表大小
    pub vocab_size: usize,
    /// 嵌入维度
    pub embed_dim: usize,
    /// 权重矩阵 (vocab_size, embed_dim)
    pub weight: Tensor,
    /// 缓存输入索引（用于反向传播）
    cached_indices: Option<Tensor>,
}

impl Embedding {
    /// 创建新的 Embedding 层
    pub fn new(vocab_size: usize, embed_dim: usize, dtype: Dtype) -> Self {
        // 使用正态分布初始化
        let mut weight = Tensor::zeros(vec![vocab_size, embed_dim], dtype);

        // Xavier 初始化
        let std = (1.0 / embed_dim as f32).sqrt();
        use rand::Rng;
        use rand_distr::StandardNormal;

        let mut rng = rand::thread_rng();

        for i in 0..vocab_size {
            for j in 0..embed_dim {
                weight.data[[i, j]] = rng.sample::<f32, _>(StandardNormal) * std;
            }
        }

        Self {
            vocab_size,
            embed_dim,
            weight,
            cached_indices: None,
        }
    }

    /// 从现有权重创建
    pub fn from_params(weight: Tensor) -> Self {
        let shape = weight.shape();
        assert_eq!(shape.len(), 2, "weight must be 2D");

        Self {
            vocab_size: shape[0],
            embed_dim: shape[1],
            weight,
            cached_indices: None,
        }
    }

    /// 前向传播
    ///
    /// # 参数
    /// * `indices` - token ID 张量，形状为 (seq_len,) 或 (batch, seq_len)
    ///
    /// # 返回
    /// 嵌入张量，形状为 (seq_len, embed_dim) 或 (batch, seq_len, embed_dim)
    pub fn forward(&self, indices: &Tensor) -> Tensor {
        let indices_shape = indices.shape();

        // 一维情况：(seq_len,) -> (seq_len, embed_dim)
        if indices_shape.len() == 1 {
            let seq_len = indices_shape[0];
            let mut output = vec![0.0_f32; seq_len * self.embed_dim];

            for i in 0..seq_len {
                let idx = indices.data[i] as usize;
                assert!(idx < self.vocab_size, "token index {} out of range", idx);

                for j in 0..self.embed_dim {
                    output[i * self.embed_dim + j] = self.weight.data[[idx, j]];
                }
            }

            return Tensor {
                data: ndarray::ArrayD::from_shape_vec(vec![seq_len, self.embed_dim], output).unwrap(),
                dtype: self.weight.dtype,
                requires_grad: indices.requires_grad,
                grad: None,
                parents: vec![],
                is_leaf: false,
            };
        }

        // 二维情况：(batch, seq_len) -> (batch, seq_len, embed_dim)
        if indices_shape.len() == 2 {
            let (batch, seq_len) = (indices_shape[0], indices_shape[1]);
            let mut output = vec![0.0_f32; batch * seq_len * self.embed_dim];

            for b in 0..batch {
                for s in 0..seq_len {
                    let idx = indices.data[[b, s]] as usize;
                    assert!(idx < self.vocab_size, "token index {} out of range", idx);

                    for j in 0..self.embed_dim {
                        output[(b * seq_len + s) * self.embed_dim + j] = self.weight.data[[idx, j]];
                    }
                }
            }

            return Tensor {
                data: ndarray::ArrayD::from_shape_vec(vec![batch, seq_len, self.embed_dim], output).unwrap(),
                dtype: self.weight.dtype,
                requires_grad: indices.requires_grad,
                grad: None,
                parents: vec![],
                is_leaf: false,
            };
        }

        // 通用情况：支持任意维度
        // 输入形状：[..., seq_len] -> 输出形状：[..., embed_dim]
        let seq_len = indices_shape[indices_shape.len() - 1];
        let batch_size: usize = indices_shape[..indices_shape.len() - 1].iter().product();

        // 重塑为 2D 处理
        let reshaped = indices.reshape(vec![batch_size, seq_len]);
        let output_2d_data: Vec<f32> = (0..batch_size * seq_len * self.embed_dim)
            .map(|_| 0.0)
            .collect();

        let mut output_2d = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_size, seq_len, self.embed_dim], output_2d_data).unwrap(),
            dtype: self.weight.dtype,
            requires_grad: indices.requires_grad,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        // 执行查找
        for b in 0..batch_size {
            for s in 0..seq_len {
                let idx = reshaped.data[[b, s]] as usize;
                assert!(idx < self.vocab_size, "token index {} out of range", idx);

                for j in 0..self.embed_dim {
                    output_2d.data[[b, s, j]] = self.weight.data[[idx, j]];
                }
            }
        }

        // 恢复原始形状
        let mut output_shape = indices_shape.clone();
        output_shape[indices_shape.len() - 1] = self.embed_dim;
        output_2d.reshape(output_shape)
    }

    /// 前向传播（缓存输入用于反向传播）
    pub fn forward_with_cache(&mut self, indices: &Tensor) -> Tensor {
        self.cached_indices = Some(indices.clone());
        self.forward(indices)
    }

    /// 反向传播
    ///
    /// # 参数
    /// * `grad_output` - 输出梯度，形状 (..., embed_dim)
    ///
    /// # 返回
    /// grad_weight (vocab_size, embed_dim)，累积到 self.weight.grad
    pub fn backward(&mut self, grad_output: &Tensor) {
        let indices = self.cached_indices.as_ref()
            .expect("Embedding: input not cached, call forward_with_cache first");

        let indices_shape = indices.shape();

        // 初始化梯度（如果不存在）
        if self.weight.grad.is_none() {
            self.weight.grad = Some(ndarray::ArrayD::zeros(vec![self.vocab_size, self.embed_dim]));
        }

        // 累积梯度到 weight.grad
        let weight_grad = self.weight.grad.as_mut().unwrap();

        if indices_shape.len() == 1 {
            // 1D 情况：(seq_len,)
            let seq_len = indices_shape[0];
            for i in 0..seq_len {
                let idx = indices.data[i] as usize;
                for j in 0..self.embed_dim {
                    weight_grad[[idx, j]] += grad_output.data[[i, j]];
                }
            }
        } else if indices_shape.len() == 2 {
            // 2D 情况：(batch, seq_len)
            let (batch, seq_len) = (indices_shape[0], indices_shape[1]);
            for b in 0..batch {
                for s in 0..seq_len {
                    let idx = indices.data[[b, s]] as usize;
                    for j in 0..self.embed_dim {
                        weight_grad[[idx, j]] += grad_output.data[[b, s, j]];
                    }
                }
            }
        }
    }

    /// 清除缓存
    pub fn clear_cache(&mut self) {
        self.cached_indices = None;
    }

    /// 带位置编码的前向传播
    pub fn forward_with_pos(&self, indices: &Tensor, pos_encoding: &Tensor) -> Tensor {
        let embed = self.forward(indices);
        assert_eq!(
            embed.shape()[1..],
            pos_encoding.shape()[..],
            "embedding dim must match pos_encoding shape"
        );

        // 广播加法
        &embed + pos_encoding
    }

    /// 设置权重
    pub fn set_weight(&mut self, weight: Tensor) {
        assert_eq!(weight.shape(), vec![self.vocab_size, self.embed_dim]);
        self.weight = weight;
    }
}

/// 位置编码（正弦/余弦）
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PositionalEncoding {
    /// 最大序列长度
    pub max_len: usize,
    /// 嵌入维度
    pub dim: usize,
    /// 位置编码矩阵
    pub encoding: Tensor,
}

impl PositionalEncoding {
    #[allow(dead_code)]
    pub fn new(max_len: usize, dim: usize, _dropout: f32) -> Self {
        let encoding = Tensor::positional_encoding(max_len, dim, Dtype::F32);

        Self {
            max_len,
            dim,
            encoding,
        }
    }

    #[allow(dead_code)]
    pub fn get(&self, seq_len: usize) -> Tensor {
        assert!(seq_len <= self.max_len, "seq_len exceeds max_len");
        self.encoding.slice(&[0..seq_len, 0..self.dim])
    }

    /// 前向传播：嵌入 + 位置编码
    #[allow(dead_code)]
    pub fn forward(&self, embed: &Tensor) -> Tensor {
        let shape = embed.shape();
        let ndim = shape.len();

        assert!(ndim >= 2, "PositionalEncoding requires at least 2D input");

        let seq_len = shape[ndim - 2];
        let dim = shape[ndim - 1];

        assert!(seq_len <= self.max_len, "seq_len exceeds max_len");
        assert!(dim == self.dim, "dim mismatch");

        let pos_enc = self.get(seq_len);

        if ndim == 2 {
            // (seq_len, dim)
            embed + &pos_enc
        } else if ndim == 3 {
            // (batch, seq_len, dim) - 需要广播
            let mut result = embed.clone();
            for b in 0..shape[0] {
                for i in 0..seq_len {
                    for j in 0..self.dim {
                        result.data[[b, i, j]] += pos_enc.data[[i, j]];
                    }
                }
            }
            result
        } else {
            // 通用情况：将最后两个维度视为 (seq_len, dim)
            let batch_size: usize = shape[..ndim - 2].iter().product();

            // 重塑为 3D 处理：(batch, seq_len, dim)
            let embed_reshaped = embed.reshape(vec![batch_size, seq_len, dim]);
            let mut result_reshaped = embed_reshaped.clone();

            for b in 0..batch_size {
                for i in 0..seq_len {
                    for j in 0..self.dim {
                        result_reshaped.data[[b, i, j]] += pos_enc.data[[i, j]];
                    }
                }
            }

            result_reshaped.reshape(shape.clone())
        }
    }
}

/// RoPE (Rotary Positional Embedding)
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RotaryEmbedding {
    dim: usize,
    max_freq: f32,
    /// 余弦缓存
    pub cos_cache: Tensor,
    /// 正弦缓存
    pub sin_cache: Tensor,
}

impl RotaryEmbedding {
    /// 创建 RoPE
    #[allow(dead_code)]
    pub fn new(dim: usize, max_seq_len: usize, max_freq: f32) -> Self {
        // 计算逆频率：10000^(-2i/d)
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / (10000.0_f32.powf(i as f32 / dim as f32)))
            .collect();

        let half_dim = inv_freq.len();

        // 计算缓存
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
            max_freq,
            cos_cache: Tensor::from_vec(cos_data, Dtype::F32)
                .reshape(vec![max_seq_len, half_dim]),
            sin_cache: Tensor::from_vec(sin_data, Dtype::F32)
                .reshape(vec![max_seq_len, half_dim]),
        }
    }

    #[allow(dead_code)]
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let ndim = shape.len();

        assert!(ndim >= 2, "RoPE requires at least 2D input");

        let dim = shape[ndim - 1];
        let seq_len = shape[ndim - 2];

        assert_eq!(dim, self.dim, "RoPE dimension mismatch");

        let half_dim = dim / 2;

        if ndim == 2 {
            // (seq_len, dim)
            let mut result = x.clone();

            for pos in 0..seq_len {
                for i in 0..half_dim {
                    let x1 = x.data[[pos, i * 2]];
                    let x2 = x.data[[pos, i * 2 + 1]];
                    let c = self.cos_cache.data[[pos, i]];
                    let s = self.sin_cache.data[[pos, i]];

                    // 旋转
                    result.data[[pos, i * 2]] = x1 * c - x2 * s;
                    result.data[[pos, i * 2 + 1]] = x1 * s + x2 * c;
                }
            }

            result
        } else if ndim == 3 {
            // (batch, seq_len, dim)
            let (batch, seq_len, _dim) = (shape[0], shape[1], shape[2]);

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
        } else {
            // 通用情况：将最后两个维度视为 (seq_len, dim)
            let batch_size: usize = shape[..ndim - 2].iter().product();

            // 重塑为 3D 处理：(batch, seq_len, dim)
            let x_reshaped = x.reshape(vec![batch_size, seq_len, dim]);
            let mut result_reshaped = x_reshaped.clone();

            for b in 0..batch_size {
                for pos in 0..seq_len {
                    for i in 0..half_dim {
                        let x1 = x_reshaped.data[[b, pos, i * 2]];
                        let x2 = x_reshaped.data[[b, pos, i * 2 + 1]];
                        let c = self.cos_cache.data[[pos, i]];
                        let s = self.sin_cache.data[[pos, i]];

                        result_reshaped.data[[b, pos, i * 2]] = x1 * c - x2 * s;
                        result_reshaped.data[[b, pos, i * 2 + 1]] = x1 * s + x2 * c;
                    }
                }
            }

            result_reshaped.reshape(shape.clone())
        }
    }

    #[allow(dead_code)]
    pub fn new_for_gqa(dim: usize, max_seq_len: usize, max_freq: f32) -> Self {
        Self::new(dim, max_seq_len, max_freq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_embedding_1d() {
        let emb = Embedding::new(100, 16, Dtype::F32);
        let indices = Tensor::from_vec(vec![0.0, 1.0, 2.0], Dtype::F32);

        let output = emb.forward(&indices);
        assert_eq!(output.shape(), vec![3, 16]);
    }

    #[test]
    fn test_embedding_2d() {
        let emb = Embedding::new(100, 16, Dtype::F32);
        let indices = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], Dtype::F32)
            .reshape(vec![2, 3]);

        let output = emb.forward(&indices);
        assert_eq!(output.shape(), vec![2, 3, 16]);
    }

    #[test]
    fn test_embedding_backward_1d() {
        let mut emb = Embedding::new(100, 16, Dtype::F32);
        let indices = Tensor::from_vec(vec![0.0, 1.0, 2.0, 0.0], Dtype::F32); // 0 出现两次

        // 前向传播并缓存
        let _output = emb.forward_with_cache(&indices);

        // 创建输出梯度
        let grad_output = Tensor::ones(vec![4, 16], Dtype::F32);

        // 反向传播
        emb.backward(&grad_output);

        // 验证梯度累积
        let weight_grad = emb.weight.grad.unwrap();

        // 索引 0 出现了 2 次，所以梯度应该是 2
        for j in 0..16 {
            assert_relative_eq!(weight_grad[[0, j]], 2.0, epsilon = 1e-5);
        }
        // 索引 1 和 2 各出现 1 次
        for j in 0..16 {
            assert_relative_eq!(weight_grad[[1, j]], 1.0, epsilon = 1e-5);
            assert_relative_eq!(weight_grad[[2, j]], 1.0, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_embedding_backward_2d() {
        let mut emb = Embedding::new(100, 8, Dtype::F32);
        let indices = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], Dtype::F32)
            .reshape(vec![2, 3]);

        // 前向传播并缓存
        let _output = emb.forward_with_cache(&indices);

        // 创建输出梯度
        let grad_output = Tensor::ones(vec![2, 3, 8], Dtype::F32);

        // 反向传播
        emb.backward(&grad_output);

        // 验证梯度 - 每个索引出现 1 次
        let weight_grad = emb.weight.grad.unwrap();
        for idx in 0..6 {
            for j in 0..8 {
                assert_relative_eq!(weight_grad[[idx, j]], 1.0, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_positional_encoding() {
        let pe = PositionalEncoding::new(100, 32, 0.0);
        let embed = Tensor::ones(vec![10, 32], Dtype::F32);

        let output = pe.forward(&embed);
        assert_eq!(output.shape(), vec![10, 32]);
    }

    #[test]
    fn test_rope() {
        let rope = RotaryEmbedding::new(8, 16, 10000.0);

        // 测试 2D 输入
        let x = Tensor::ones(vec![4, 8], Dtype::F32);
        let output = rope.forward(&x);
        assert_eq!(output.shape(), vec![4, 8]);

        // 验证旋转后范数不变
        for pos in 0..4 {
            for i in 0..4 {
                let orig_norm = (x.data[[pos, i * 2]].powi(2) + x.data[[pos, i * 2 + 1]].powi(2)).sqrt();
                let rot_norm = (output.data[[pos, i * 2]].powi(2) + output.data[[pos, i * 2 + 1]].powi(2)).sqrt();
                assert_relative_eq!(orig_norm, rot_norm, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_rope_3d() {
        let rope = RotaryEmbedding::new(8, 16, 10000.0);
        let x = Tensor::ones(vec![2, 4, 8], Dtype::F32);
        let output = rope.forward(&x);
        assert_eq!(output.shape(), vec![2, 4, 8]);
    }
}
