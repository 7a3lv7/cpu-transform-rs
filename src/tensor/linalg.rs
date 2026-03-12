//! 线性代数运算

use crate::tensor::Tensor;

/// 线性代数 trait
pub trait LinearAlgebra {
    fn dot(&self, other: &Tensor) -> f32;
    fn norm(&self, p: f32) -> f32;
    fn transpose_batch(&self) -> Tensor;
}

impl LinearAlgebra for Tensor {
    fn dot(&self, other: &Tensor) -> f32 {
        assert_eq!(self.shape(), other.shape(), "shape mismatch for dot product");
        let mut sum = 0.0;
        for i in 0..self.len() {
            sum += self.data[i] * other.data[i];
        }
        sum
    }

    fn norm(&self, p: f32) -> f32 {
        if p == 2.0 {
            let sum_sq: f32 = self.data.iter().map(|&x| x * x).sum();
            sum_sq.sqrt()
        } else if p == 1.0 {
            self.data.iter().map(|&x| x.abs()).sum()
        } else {
            self.data.iter().map(|&x| x.abs().powf(p)).sum::<f32>().powf(1.0 / p)
        }
    }

    fn transpose_batch(&self) -> Tensor {
        let shape = self.shape();
        assert_eq!(shape.len(), 3, "transpose_batch requires 3D tensors");
        let (batch, m, n) = (shape[0], shape[1], shape[2]);

        let mut result = vec![0.0_f32; batch * n * m];
        for b in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    result[b * n * m + j * m + i] = self.data[[b, i, j]];
                }
            }
        }

        Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch, n, m], result).unwrap(),
            dtype: self.dtype,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }
}

/// RoPE (Rotary Positional Embedding) 实现
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RotaryEmbedding {
    dim: usize,
    cos_cache: Tensor,
    sin_cache: Tensor,
}

impl RotaryEmbedding {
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
            cos_cache: Tensor::from_vec(cos_data, crate::tensor::Dtype::F32)
                .reshape(vec![max_seq_len, half_dim]),
            sin_cache: Tensor::from_vec(sin_data, crate::tensor::Dtype::F32)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Dtype, Tensor};
    use approx::assert_relative_eq;

    #[test]
    fn test_dot_product() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        let b = Tensor::from_vec(vec![4.0, 5.0, 6.0], Dtype::F32);
        assert_eq!(a.dot(&b), 32.0);
    }

    #[test]
    fn test_l2_norm() {
        let t = Tensor::from_vec(vec![3.0, 4.0], Dtype::F32);
        assert_relative_eq!(t.norm(2.0), 5.0, epsilon = 1e-5);
    }

    #[test]
    fn test_transpose_batch() {
        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let t = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![2, 3, 4], data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        let t_t = t.transpose_batch();
        assert_eq!(t_t.shape(), vec![2, 4, 3]);
    }
}
