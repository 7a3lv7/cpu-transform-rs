//! Tensor 运算操作
//!
//! 包含激活函数、逐元素运算等，支持反向传播

use crate::tensor::Tensor;
use std::f32::consts::PI;

/// 激活函数实现
pub trait ActivationFunctions {
    /// ReLU: max(0, x)
    fn relu(&self) -> Self;

    /// ReLU 反向传播
    fn relu_backward(&self, grad_output: &Tensor) -> Tensor;

    /// GELU: x * Φ(x) - Gaussian Error Linear Unit
    fn gelu(&self) -> Self;

    /// GELU 反向传播
    fn gelu_backward(&self, grad_output: &Tensor) -> Tensor;

    /// 近似 GELU: 使用快速近似公式
    fn gelu_approx(&self) -> Self;

    /// Sigmoid: 1 / (1 + exp(-x))
    fn sigmoid(&self) -> Self;

    /// Sigmoid 反向传播
    fn sigmoid_backward(&self, grad_output: &Tensor) -> Tensor;

    /// Tanh: 双曲正切
    fn tanh(&self) -> Self;

    /// Tanh 反向传播
    fn tanh_backward(&self, grad_output: &Tensor) -> Tensor;

    /// Softmax: 沿指定轴
    fn softmax(&self, axis: usize) -> Self;

    /// Softmax 反向传播
    fn softmax_backward(&self, grad_output: &Tensor, axis: usize) -> Tensor;

    /// Swish: x * sigmoid(x)
    fn swish(&self) -> Self;

    /// Swish 反向传播
    fn swish_backward(&self, grad_output: &Tensor) -> Tensor;

    /// Leaky ReLU: max(αx, x)
    fn leaky_relu(&self, alpha: f32) -> Self;

    /// Leaky ReLU 反向传播
    fn leaky_relu_backward(&self, grad_output: &Tensor, alpha: f32) -> Tensor;

    /// ELU: Exponential Linear Unit
    fn elu(&self, alpha: f32) -> Self;

    /// ELU 反向传播
    fn elu_backward(&self, grad_output: &Tensor, alpha: f32) -> Tensor;

    /// SELU: Scaled ELU
    fn selu(&self) -> Self;

    /// SELU 反向传播
    fn selu_backward(&self, grad_output: &Tensor) -> Tensor;

    /// Softplus: ln(1 + exp(x))
    fn softplus(&self) -> Self;

    /// Softplus 反向传播
    fn softplus_backward(&self, grad_output: &Tensor) -> Tensor;

    /// Mish: x * tanh(softplus(x))
    fn mish(&self) -> Self;

    /// Mish 反向传播
    fn mish_backward(&self, grad_output: &Tensor) -> Tensor;
}

impl ActivationFunctions for Tensor {
    fn relu(&self) -> Self {
        self.map_data(|x| x.max(0.0))
    }

    fn relu_backward(&self, grad_output: &Tensor) -> Tensor {
        // ReLU 导数：x > 0 ? 1 : 0
        assert_eq!(self.shape(), grad_output.shape());
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            if self.data[i] > 0.0 {
                grad_input.data[i] = grad_output.data[i];
            }
        }
        grad_input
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

    fn gelu_backward(&self, grad_output: &Tensor) -> Tensor {
        // GELU 导数
        assert_eq!(self.shape(), grad_output.shape());
        let sqrt_2_pi = (2.0 / PI).sqrt();
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);

        let self_slice = self.as_slice().unwrap();
        let grad_slice = grad_output.as_slice().unwrap();
        let grad_input_slice = grad_input.data.as_slice_mut().unwrap();

        for i in 0..self_slice.len() {
            let x = self_slice[i];
            let x2 = x * x;
            let x3 = x * x * x;
            let tanh_arg = sqrt_2_pi * (x + 0.044715 * x3);
            let tanh_val = tanh_arg.tanh();
            let tanh_deriv = 1.0 - tanh_val * tanh_val;
            let inner_deriv = sqrt_2_pi * (1.0 + 3.0 * 0.044715 * x2);
            let deriv = 0.5 * (1.0 + tanh_val) + 0.5 * x * tanh_deriv * inner_deriv;
            grad_input_slice[i] = grad_slice[i] * deriv;
        }
        grad_input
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

    fn sigmoid_backward(&self, grad_output: &Tensor) -> Tensor {
        // Sigmoid 导数：sigmoid(x) * (1 - sigmoid(x))
        assert_eq!(self.shape(), grad_output.shape());
        let sigmoid = self.sigmoid();
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let s = sigmoid.data[i];
            let deriv = s * (1.0 - s);
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }

    fn tanh(&self) -> Self {
        self.map_data(|x| x.tanh())
    }

    fn tanh_backward(&self, grad_output: &Tensor) -> Tensor {
        // Tanh 导数：1 - tanh(x)^2
        assert_eq!(self.shape(), grad_output.shape());
        let tanh_val = self.tanh();
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let t = tanh_val.data[i];
            let deriv = 1.0 - t * t;
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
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

    fn softmax_backward(&self, grad_output: &Tensor, axis: usize) -> Tensor {
        // Softmax 导数：Jacobian 矩阵
        // 对于每个样本：d_softmax[i]/d_logit[j] = softmax[i] * (δ[i==j] - softmax[j])
        let shape = self.shape();
        let softmax_out = self.softmax(axis);
        let mut grad_input = Tensor::zeros(shape.clone(), self.dtype);

        if shape.len() == 1 {
            let dim = shape[0];
            for i in 0..dim {
                let s_i = softmax_out.data[i];
                let mut sum = 0.0;
                for j in 0..dim {
                    let s_j = softmax_out.data[j];
                    let g_j = grad_output.data[j];
                    let jacobian = if i == j { s_i * (1.0 - s_j) } else { -s_i * s_j };
                    sum += jacobian * g_j;
                }
                grad_input.data[i] = sum;
            }
        } else if shape.len() == 2 {
            let (batch, dim) = (shape[0], shape[1]);
            if axis == 1 {
                for b in 0..batch {
                    for i in 0..dim {
                        let s_i = softmax_out.data[[b, i]];
                        let mut sum = 0.0;
                        for j in 0..dim {
                            let s_j = softmax_out.data[[b, j]];
                            let g_j = grad_output.data[[b, j]];
                            let jacobian = if i == j { s_i * (1.0 - s_j) } else { -s_i * s_j };
                            sum += jacobian * g_j;
                        }
                        grad_input.data[[b, i]] = sum;
                    }
                }
            }
        } else if shape.len() == 3 {
            let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
            if axis == 2 {
                for b in 0..batch {
                    for s in 0..seq_len {
                        for i in 0..dim {
                            let s_i = softmax_out.data[[b, s, i]];
                            let mut sum = 0.0;
                            for j in 0..dim {
                                let s_j = softmax_out.data[[b, s, j]];
                                let g_j = grad_output.data[[b, s, j]];
                                let jacobian = if i == j { s_i * (1.0 - s_j) } else { -s_i * s_j };
                                sum += jacobian * g_j;
                            }
                            grad_input.data[[b, s, i]] = sum;
                        }
                    }
                }
            }
        }

        grad_input
    }

    fn swish(&self) -> Self {
        let sigmoid = self.sigmoid();
        self * &sigmoid
    }

    fn swish_backward(&self, grad_output: &Tensor) -> Tensor {
        // Swish 导数：sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
        assert_eq!(self.shape(), grad_output.shape());
        let sigmoid = self.sigmoid();
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let x = self.data[i];
            let s = sigmoid.data[i];
            let deriv = s + x * s * (1.0 - s);
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }

    fn leaky_relu(&self, alpha: f32) -> Self {
        self.map_data(|x| if x < 0.0 { alpha * x } else { x })
    }

    fn leaky_relu_backward(&self, grad_output: &Tensor, alpha: f32) -> Tensor {
        // Leaky ReLU 导数：x > 0 ? 1 : α
        assert_eq!(self.shape(), grad_output.shape());
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let deriv = if self.data[i] > 0.0 { 1.0 } else { alpha };
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }

    fn elu(&self, alpha: f32) -> Self {
        self.map_data(|x| if x >= 0.0 { x } else { alpha * (x.exp() - 1.0) })
    }

    fn elu_backward(&self, grad_output: &Tensor, alpha: f32) -> Tensor {
        // ELU 导数：x > 0 ? 1 : α * exp(x)
        assert_eq!(self.shape(), grad_output.shape());
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let deriv = if self.data[i] >= 0.0 { 1.0 } else { alpha * self.data[i].exp() };
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }

    fn selu(&self) -> Self {
        // SELU 参数
        let scale = 1.0507009873554804934193349852946;
        let alpha = 1.6732632423543772848170429916717;
        self.map_data(|x| if x >= 0.0 { scale * x } else { scale * alpha * (x.exp() - 1.0) })
    }

    fn selu_backward(&self, grad_output: &Tensor) -> Tensor {
        // SELU 导数：x > 0 ? scale : scale * α * exp(x)
        assert_eq!(self.shape(), grad_output.shape());
        let scale = 1.0507009873554804934193349852946;
        let alpha = 1.6732632423543772848170429916717;
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let deriv = if self.data[i] >= 0.0 { scale } else { scale * alpha * self.data[i].exp() };
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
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

    fn softplus_backward(&self, grad_output: &Tensor) -> Tensor {
        // Softplus 导数：sigmoid(x)
        assert_eq!(self.shape(), grad_output.shape());
        let sigmoid = self.sigmoid();
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            grad_input.data[i] = grad_output.data[i] * sigmoid.data[i];
        }
        grad_input
    }

    fn mish(&self) -> Self {
        // Mish: x * tanh(softplus(x))
        let softplus = self.softplus();
        let tanh_softplus = softplus.map_data(|x| x.tanh());
        self * &tanh_softplus
    }

    fn mish_backward(&self, grad_output: &Tensor) -> Tensor {
        // Mish 导数：x * tanh(softplus(x)) 的导数
        // = tanh(softplus(x)) + x * sech²(softplus(x)) * sigmoid(x)
        assert_eq!(self.shape(), grad_output.shape());
        let softplus = self.softplus();
        let tanh_sp = softplus.tanh();
        let sigmoid = self.sigmoid();
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let x = self.data[i];
            let tanh_val = tanh_sp.data[i];
            let sig = sigmoid.data[i];
            let sech_sq = 1.0 - tanh_val * tanh_val;
            let deriv = tanh_val + x * sech_sq * sig;
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }
}

/// 矩阵乘法 trait
pub trait MatMul {
    /// 矩阵乘法：C = A × B
    fn matmul(&self, other: &Tensor) -> Tensor;

    /// 矩阵乘法反向传播
    /// 返回 (grad_A, grad_B)
    fn matmul_backward(&self, other: &Tensor, grad_output: &Tensor) -> (Tensor, Tensor);

    /// 批量矩阵乘法
    fn bmm(&self, other: &Tensor) -> Tensor;

    /// 批量矩阵乘法反向传播
    /// 返回 (grad_A, grad_B)
    fn bmm_backward(&self, other: &Tensor, grad_output: &Tensor) -> (Tensor, Tensor);

    /// 高维矩阵乘法（4D+）
    fn matmul_high_dim(&self, other: &Tensor) -> Tensor;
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
                parents: vec![],
                is_leaf: false,
            };
        }

        if a_shape.len() == 3 && b_shape.len() == 3 {
            return self.bmm(other);
        }

        // 处理 2D x 3D: 将 2D 广播到 batch 维度
        if a_shape.len() == 2 && b_shape.len() == 3 {
            let batch = b_shape[0];
            let (m, k) = (a_shape[0], a_shape[1]);
            let n = b_shape[2];
            assert_eq!(k, b_shape[1], "matmul dimension mismatch for 2D x 3D");

            let mut result = vec![0.0_f32; batch * m * n];

            for b in 0..batch {
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = 0.0;
                        for kk in 0..k {
                            sum += self.data[[i, kk]] * other.data[[b, kk, j]];
                        }
                        result[b * m * n + i * n + j] = sum;
                    }
                }
            }

            return Tensor {
                data: ndarray::ArrayD::from_shape_vec(vec![batch, m, n], result).unwrap(),
                dtype: self.dtype,
                requires_grad: self.requires_grad || other.requires_grad,
                grad: None,
                parents: vec![],
                is_leaf: false,
            };
        }

        // 处理 3D x 2D: 将 3D 的每个 batch 与 2D 矩阵相乘
        if a_shape.len() == 3 && b_shape.len() == 2 {
            let batch = a_shape[0];
            let (m, k) = (a_shape[1], a_shape[2]);
            let n = b_shape[1];
            assert_eq!(k, b_shape[0], "matmul dimension mismatch for 3D x 2D");

            let mut result = vec![0.0_f32; batch * m * n];

            for b in 0..batch {
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = 0.0;
                        for kk in 0..k {
                            sum += self.data[[b, i, kk]] * other.data[[kk, j]];
                        }
                        result[b * m * n + i * n + j] = sum;
                    }
                }
            }

            return Tensor {
                data: ndarray::ArrayD::from_shape_vec(vec![batch, m, n], result).unwrap(),
                dtype: self.dtype,
                requires_grad: self.requires_grad || other.requires_grad,
                grad: None,
                parents: vec![],
                is_leaf: false,
            };
        }

        // 处理 4D+ 张量：使用批量处理
        // 将前 N-2 维视为 batch 维度，最后两维进行矩阵乘法
        if a_shape.len() >= 4 || b_shape.len() >= 4 {
            return self.matmul_high_dim(other);
        }

        // 理论上不会到这里，除非有未处理的形状组合
        panic!("unsupported matmul shapes: {:?} x {:?}", a_shape, b_shape);
    }

    fn matmul_backward(&self, other: &Tensor, grad_output: &Tensor) -> (Tensor, Tensor) {
        // C = A @ B
        // dL/dA = dL/dC @ B^T
        // dL/dB = A^T @ dL/dC
        let a_shape = self.shape();
        let b_shape = other.shape();
        let c_shape = grad_output.shape();

        assert_eq!(a_shape.len(), 2, "matmul_backward requires 2D tensors");
        assert_eq!(b_shape.len(), 2, "matmul_backward requires 2D tensors");
        assert_eq!(c_shape.len(), 2, "grad_output must be 2D");

        let (m, _k) = (a_shape[0], a_shape[1]);
        let n = b_shape[1];

        assert_eq!(c_shape, vec![m, n], "grad_output shape mismatch");

        // dL/dA = dL/dC @ B^T
        let grad_a = grad_output.matmul(&other.transpose());

        // dL/dB = A^T @ dL/dC
        let grad_b = self.transpose().matmul(grad_output);

        (grad_a, grad_b)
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
            parents: vec![],
            is_leaf: false,
        }
    }

    fn bmm_backward(&self, other: &Tensor, grad_output: &Tensor) -> (Tensor, Tensor) {
        // C = A @ B (batched)
        // dL/dA = dL/dC @ B^T (batched)
        // dL/dB = A^T @ dL/dC (batched)
        let a_shape = self.shape();
        let b_shape = other.shape();
        let c_shape = grad_output.shape();

        assert_eq!(a_shape.len(), 3, "bmm_backward requires 3D tensors");
        assert_eq!(b_shape.len(), 3, "bmm_backward requires 3D tensors");
        assert_eq!(c_shape.len(), 3, "grad_output must be 3D");

        let (batch, m, _k) = (a_shape[0], a_shape[1], a_shape[2]);
        let n = b_shape[2];

        assert_eq!(c_shape, vec![batch, m, n], "grad_output shape mismatch");

        // dL/dA = dL/dC @ B^T
        // B: (batch, k, n) -> B^T: (batch, n, k)
        let b_transposed = other.transpose_batch();
        let grad_a = grad_output.bmm(&b_transposed);

        // dL/dB = A^T @ dL/dC
        // A: (batch, m, k) -> A^T: (batch, k, m)
        let a_transposed = self.transpose_batch();
        let grad_b = a_transposed.bmm(grad_output);

        (grad_a, grad_b)
    }

    fn matmul_high_dim(&self, other: &Tensor) -> Tensor {
        let a_shape = self.shape();
        let b_shape = other.shape();

        // 高维矩阵乘法：将前 N-2 维视为 batch 维度
        // A: [..., m, k], B: [..., k, n] -> C: [..., m, n]
        assert!(a_shape.len() >= 2 && b_shape.len() >= 2, "tensors must have at least 2 dimensions");
        assert_eq!(a_shape[a_shape.len() - 1], b_shape[b_shape.len() - 2], "matrix multiplication dimension mismatch");

        // 检查 batch 维度兼容性（使用广播规则）
        let a_batch_dims = &a_shape[..a_shape.len() - 2];
        let b_batch_dims = &b_shape[..b_shape.len() - 2];

        // 计算输出形状
        let mut out_shape = Vec::new();
        let max_batch_dims = a_batch_dims.len().max(b_batch_dims.len());

        for i in 0..max_batch_dims {
            let a_dim = if i < a_batch_dims.len() { a_batch_dims[a_batch_dims.len() - 1 - i] } else { 1 };
            let b_dim = if i < b_batch_dims.len() { b_batch_dims[b_batch_dims.len() - 1 - i] } else { 1 };
            assert!(a_dim == b_dim || a_dim == 1 || b_dim == 1, "batch dimensions must be compatible");
            out_shape.push(a_dim.max(b_dim));
        }
        out_shape.reverse();

        let m = a_shape[a_shape.len() - 2];
        let k = a_shape[a_shape.len() - 1];
        let n = b_shape[b_shape.len() - 1];

        out_shape.push(m);
        out_shape.push(n);

        let batch_size: usize = out_shape[..out_shape.len() - 2].iter().product();

        let mut result_data = vec![0.0_f32; batch_size * m * n];

        // 将高维张量展平为 (batch_size, m, k) 和 (batch_size, k, n)
        let a_reshaped = self.reshape(vec![batch_size, m, k]);
        let b_reshaped = other.reshape(vec![batch_size, k, n]);

        // 批量矩阵乘法
        for b in 0..batch_size {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0;
                    for kk in 0..k {
                        sum += a_reshaped.data[[b, i, kk]] * b_reshaped.data[[b, kk, j]];
                    }
                    result_data[b * m * n + i * n + j] = sum;
                }
            }
        }

        Tensor {
            data: ndarray::ArrayD::from_shape_vec(out_shape, result_data).unwrap(),
            dtype: self.dtype,
            requires_grad: self.requires_grad || other.requires_grad,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }
}

/// 其他实用运算
pub trait TensorOps {
    fn abs(&self) -> Self;
    fn abs_backward(&self, grad_output: &Tensor) -> Tensor;

    fn sqrt(&self) -> Self;
    fn sqrt_backward(&self, grad_output: &Tensor) -> Tensor;

    fn square(&self) -> Self;
    fn square_backward(&self, grad_output: &Tensor) -> Tensor;

    fn exp(&self) -> Self;
    fn exp_backward(&self, grad_output: &Tensor) -> Tensor;

    fn ln(&self) -> Self;
    fn ln_backward(&self, grad_output: &Tensor) -> Tensor;

    fn dropout(&self, p: f32, training: bool) -> Self;
    fn dropout_backward(&self, grad_output: &Tensor, mask: &[bool]) -> Tensor;
}

impl TensorOps for Tensor {
    fn abs(&self) -> Self {
        self.map_data(|x| x.abs())
    }

    fn abs_backward(&self, grad_output: &Tensor) -> Tensor {
        // abs 导数：sign(x)
        assert_eq!(self.shape(), grad_output.shape());
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let deriv = if self.data[i] > 0.0 { 1.0 } else if self.data[i] < 0.0 { -1.0 } else { 0.0 };
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }

    fn sqrt(&self) -> Self {
        self.map_data(|x| x.sqrt())
    }

    fn sqrt_backward(&self, grad_output: &Tensor) -> Tensor {
        // sqrt 导数：1 / (2 * sqrt(x))
        assert_eq!(self.shape(), grad_output.shape());
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let x = self.data[i];
            let deriv = if x > 0.0 { 1.0 / (2.0 * x.sqrt()) } else { 0.0 };
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }

    fn square(&self) -> Self {
        self.map_data(|x| x * x)
    }

    fn square_backward(&self, grad_output: &Tensor) -> Tensor {
        // square 导数：2x
        assert_eq!(self.shape(), grad_output.shape());
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let deriv = 2.0 * self.data[i];
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
    }

    fn exp(&self) -> Self {
        self.map_data(|x| x.exp())
    }

    fn exp_backward(&self, grad_output: &Tensor) -> Tensor {
        // exp 导数：exp(x)
        assert_eq!(self.shape(), grad_output.shape());
        let exp_val = self.exp();
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            grad_input.data[i] = grad_output.data[i] * exp_val.data[i];
        }
        grad_input
    }

    fn ln(&self) -> Self {
        self.map_data(|x| x.ln())
    }

    fn ln_backward(&self, grad_output: &Tensor) -> Tensor {
        // ln 导数：1/x
        assert_eq!(self.shape(), grad_output.shape());
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            let x = self.data[i];
            let deriv = if x != 0.0 { 1.0 / x } else { 0.0 };
            grad_input.data[i] = grad_output.data[i] * deriv;
        }
        grad_input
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

    fn dropout_backward(&self, grad_output: &Tensor, mask: &[bool]) -> Tensor {
        // Dropout 反向传播：通过 mask 缩放梯度
        assert_eq!(self.shape(), grad_output.shape());
        let scale = 1.0 / (1.0 - mask.iter().filter(|&x| !x).count() as f32 / mask.len() as f32);
        let mut grad_input = Tensor::zeros(self.shape(), self.dtype);
        for i in 0..self.len() {
            if !mask[i] {
                grad_input.data[i] = grad_output.data[i] * scale;
            }
        }
        grad_input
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

    #[test]
    fn test_matmul_2d_x_3d() {
        // 2D x 3D: (2, 3) @ (4, 3, 5) -> (4, 2, 5)
        let a = Tensor::from_2d(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]], Dtype::F32);
        let b_data: Vec<f32> = (1..=60).map(|x| x as f32).collect();
        let b = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![4, 3, 5], b_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        let c = a.matmul(&b);
        assert_eq!(c.shape(), vec![4, 2, 5]);
    }

    #[test]
    fn test_matmul_3d_x_2d() {
        // 3D x 2D: (4, 5, 3) @ (3, 2) -> (4, 5, 2)
        let a_data: Vec<f32> = (1..=60).map(|x| x as f32).collect();
        let a = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![4, 5, 3], a_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        let b = Tensor::from_2d(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]], Dtype::F32);
        let c = a.matmul(&b);
        assert_eq!(c.shape(), vec![4, 5, 2]);
    }

    #[test]
    fn test_matmul_4d() {
        // 4D x 4D: (2, 3, 4, 5) @ (2, 3, 5, 6) -> (2, 3, 4, 6)
        let a_data: Vec<f32> = (1..=120).map(|x| x as f32).collect();
        let a = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![2, 3, 4, 5], a_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        let b_data: Vec<f32> = (1..=180).map(|x| x as f32).collect();
        let b = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![2, 3, 5, 6], b_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        let c = a.matmul(&b);
        assert_eq!(c.shape(), vec![2, 3, 4, 6]);
    }

    #[test]
    fn test_bmm() {
        // 批量矩阵乘法：(2, 3, 4) @ (2, 4, 5) -> (2, 3, 5)
        let a_data: Vec<f32> = (1..=24).map(|x| x as f32).collect();
        let a = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![2, 3, 4], a_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        let b_data: Vec<f32> = (1..=40).map(|x| x as f32).collect();
        let b = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![2, 4, 5], b_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        let c = a.matmul(&b);
        assert_eq!(c.shape(), vec![2, 3, 5]);
    }
}
