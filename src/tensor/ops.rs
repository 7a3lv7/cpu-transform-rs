//! Tensor 运算操作
//!
//! 包含激活函数、逐元素运算等

use crate::tensor::Tensor;
use std::f32::consts::PI;

/// 激活函数实现
pub trait ActivationFunctions {
    /// ReLU: max(0, x)
    fn relu(&self) -> Self;

    /// GELU: x * Φ(x) - Gaussian Error Linear Unit
    fn gelu(&self) -> Self;

    /// 近似 GELU: 使用快速近似公式
    fn gelu_approx(&self) -> Self;

    /// Sigmoid: 1 / (1 + exp(-x))
    fn sigmoid(&self) -> Self;

    /// Tanh: 双曲正切
    fn tanh(&self) -> Self;

    /// Softmax: 沿指定轴
    fn softmax(&self, axis: usize) -> Self;

    /// Swish: x * sigmoid(x)
    fn swish(&self) -> Self;

    /// Leaky ReLU: max(αx, x)
    fn leaky_relu(&self, alpha: f32) -> Self;

    /// ELU: Exponential Linear Unit
    fn elu(&self, alpha: f32) -> Self;

    /// SELU: Scaled ELU
    fn selu(&self) -> Self;

    /// Softplus: ln(1 + exp(x))
    fn softplus(&self) -> Self;

    /// Mish: x * tanh(softplus(x))
    fn mish(&self) -> Self;
}

impl ActivationFunctions for Tensor {
    fn relu(&self) -> Self {
        self.map_data(|x| x.max(0.0))
    }

    fn gelu(&self) -> Self {
        // 近似 GELU: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
        self.map_data(|x| {
            let sqrt_2_pi = (2.0 / PI).sqrt();
            let x3 = x * x * x;
            let tanh_arg = sqrt_2_pi * (x + 0.044715 * x3);
            0.5 * x * (1.0 + tanh_arg.tanh())
        })
    }

    fn gelu_approx(&self) -> Self {
        // 更快但稍不准确的 GELU 近似
        // GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
        self.map_data(|x| {
            if x < -3.0 {
                0.0
            } else if x > 3.0 {
                x
            } else {
                let sqrt_2_pi = (2.0 / PI).sqrt();
                let x3 = x * x * x;
                let tanh_arg = sqrt_2_pi * (x + 0.044715 * x3);
                0.5 * x * (1.0 + tanh_arg.tanh())
            }
        })
    }

    fn sigmoid(&self) -> Self {
        self.map_data(|x| 1.0 / (1.0 + (-x).exp()))
    }

    fn tanh(&self) -> Self {
        self.map_data(|x| x.tanh())
    }

    fn softmax(&self, axis: usize) -> Self {
        let shape = self.shape();
        assert!(axis < shape.len(), "axis out of bounds");

        let mut result = self.clone();

        if shape.len() == 1 {
            // 1D 情况：对整个向量做 softmax
            let dim = shape[0];
            let max_val = (0..dim).map(|j| self.data[j]).fold(f32::NEG_INFINITY, f32::max);
            let mut exp_sum = 0.0;
            for j in 0..dim {
                let exp_val = (self.data[j] - max_val).exp();
                result.data[j] = exp_val;
                exp_sum += exp_val;
            }
            for j in 0..dim {
                result.data[j] /= exp_sum;
            }
        } else if shape.len() == 2 {
            let (batch_size, dim) = (shape[0], shape[1]);

            if axis == 1 {
                for i in 0..batch_size {
                    let max_val = (0..dim).map(|j| self.data[[i, j]]).fold(f32::NEG_INFINITY, f32::max);
                    let mut exp_sum = 0.0;
                    for j in 0..dim {
                        let exp_val = (self.data[[i, j]] - max_val).exp();
                        result.data[[i, j]] = exp_val;
                        exp_sum += exp_val;
                    }
                    for j in 0..dim {
                        result.data[[i, j]] /= exp_sum;
                    }
                }
            }
        } else if shape.len() == 3 {
            let (batch_size, seq_len, dim) = (shape[0], shape[1], shape[2]);
            if axis == 2 {
                for i in 0..batch_size {
                    for j in 0..seq_len {
                        let max_val = (0..dim).map(|k| self.data[[i, j, k]]).fold(f32::NEG_INFINITY, f32::max);
                        let mut exp_sum = 0.0;
                        for k in 0..dim {
                            let exp_val = (self.data[[i, j, k]] - max_val).exp();
                            result.data[[i, j, k]] = exp_val;
                            exp_sum += exp_val;
                        }
                        for k in 0..dim {
                            result.data[[i, j, k]] /= exp_sum;
                        }
                    }
                }
            }
        }
        result
    }

    fn swish(&self) -> Self {
        let sigmoid = self.sigmoid();
        self * &sigmoid
    }

    fn leaky_relu(&self, alpha: f32) -> Self {
        self.map_data(|x| if x < 0.0 { alpha * x } else { x })
    }

    fn elu(&self, alpha: f32) -> Self {
        self.map_data(|x| if x >= 0.0 { x } else { alpha * (x.exp() - 1.0) })
    }

    fn selu(&self) -> Self {
        // SELU 参数
        let scale = 1.0507009873554804934193349852946;
        let alpha = 1.6732632423543772848170429916717;
        self.map_data(|x| if x >= 0.0 { scale * x } else { scale * alpha * (x.exp() - 1.0) })
    }

    fn softplus(&self) -> Self {
        // 数值稳定的 softplus: max(x, 0) + ln(1 + exp(-|x|))
        self.map_data(|x| {
            if x > 20.0 {
                x
            } else {
                x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
            }
        })
    }

    fn mish(&self) -> Self {
        // Mish: x * tanh(softplus(x))
        let softplus = self.softplus();
        let tanh_softplus = softplus.map_data(|x| x.tanh());
        self * &tanh_softplus
    }
}

/// 矩阵乘法 trait
pub trait MatMul {
    /// 矩阵乘法：C = A × B
    fn matmul(&self, other: &Tensor) -> Tensor;

    /// 批量矩阵乘法
    fn bmm(&self, other: &Tensor) -> Tensor;
}

impl MatMul for Tensor {
    fn matmul(&self, other: &Tensor) -> Tensor {
        let a_shape = self.shape();
        let b_shape = other.shape();

        if a_shape.len() == 2 && b_shape.len() == 2 {
            assert_eq!(a_shape[1], b_shape[0], "matrix multiplication dimension mismatch");
            let (m, k) = (a_shape[0], a_shape[1]);
            let n = b_shape[1];

            let mut result = vec![0.0_f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0;
                    for kk in 0..k {
                        sum += self.data[[i, kk]] * other.data[[kk, j]];
                    }
                    result[i * n + j] = sum;
                }
            }

            return Tensor {
                data: ndarray::ArrayD::from_shape_vec(vec![m, n], result).unwrap(),
                dtype: self.dtype,
                requires_grad: self.requires_grad || other.requires_grad,
                grad: None,
            };
        }

        if a_shape.len() == 3 && b_shape.len() == 3 {
            return self.bmm(other);
        }

        todo!("matmul for shapes {:?} x {:?}", a_shape, b_shape);
    }

    fn bmm(&self, other: &Tensor) -> Tensor {
        let a_shape = self.shape();
        let b_shape = other.shape();

        assert_eq!(a_shape.len(), 3, "bmm requires 3D tensors");
        assert_eq!(b_shape.len(), 3, "bmm requires 3D tensors");
        assert_eq!(a_shape[0], b_shape[0], "batch size mismatch");
        assert_eq!(a_shape[2], b_shape[1], "bmm dimension mismatch");

        let (batch, m, k) = (a_shape[0], a_shape[1], a_shape[2]);
        let n = b_shape[2];

        let mut result = vec![0.0_f32; batch * m * n];

        for b in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0;
                    for kk in 0..k {
                        sum += self.data[[b, i, kk]] * other.data[[b, kk, j]];
                    }
                    result[b * m * n + i * n + j] = sum;
                }
            }
        }

        Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch, m, n], result).unwrap(),
            dtype: self.dtype,
            requires_grad: self.requires_grad || other.requires_grad,
            grad: None,
        }
    }
}

/// 其他实用运算
pub trait TensorOps {
    fn abs(&self) -> Self;
    fn sqrt(&self) -> Self;
    fn square(&self) -> Self;
    fn exp(&self) -> Self;
    fn ln(&self) -> Self;
    fn dropout(&self, p: f32, training: bool) -> Self;
}

impl TensorOps for Tensor {
    fn abs(&self) -> Self {
        self.map_data(|x| x.abs())
    }

    fn sqrt(&self) -> Self {
        self.map_data(|x| x.sqrt())
    }

    fn square(&self) -> Self {
        self.map_data(|x| x * x)
    }

    fn exp(&self) -> Self {
        self.map_data(|x| x.exp())
    }

    fn ln(&self) -> Self {
        self.map_data(|x| x.ln())
    }

    fn dropout(&self, p: f32, training: bool) -> Self {
        if !training || p == 0.0 {
            return self.clone();
        }
        use rand::{Rng, thread_rng};
        let scale = 1.0 / (1.0 - p);
        self.map_data(|x| {
            if thread_rng().gen::<f32>() > p {
                x * scale
            } else {
                0.0
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;

    #[test]
    fn test_relu() {
        let t = Tensor::from_vec(vec![-1.0, 0.0, 1.0, 2.0], Dtype::F32);
        let relu = t.relu();
        assert_eq!(relu.data[0], 0.0);
        assert_eq!(relu.data[3], 2.0);
    }

    #[test]
    fn test_matmul() {
        let a = Tensor::from_2d(&[&[1.0, 2.0], &[3.0, 4.0]], Dtype::F32);
        let b = Tensor::from_2d(&[&[5.0, 6.0], &[7.0, 8.0]], Dtype::F32);
        let c = a.matmul(&b);
        assert_eq!(c.shape(), vec![2, 2]);
        assert_eq!(c.data[[0, 0]], 19.0);
        assert_eq!(c.data[[1, 1]], 50.0);
    }
}
