//! Tensor 结构体定义
//!
//! 支持 n 维数组，f32/f16 数据类型，包含反向传播支持

use ndarray::ArrayD;
use std::ops::{Add, Sub, Mul, Div, Neg};

/// Tensor 数据类型枚举
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}

/// Tensor 结构体
///
/// 使用 ndarray 的 ArrayD 存储数据，支持动态维度
/// 反向传播通过手动计算梯度实现
#[derive(Debug, Clone)]
pub struct Tensor {
    /// 数据
    pub data: ArrayD<f32>,
    /// 数据类型
    pub dtype: Dtype,
    /// 是否需要梯度
    pub requires_grad: bool,
    /// 梯度（用于反向传播）
    pub grad: Option<ArrayD<f32>>,
}

impl Tensor {
    /// 创建一维 Tensor
    pub fn from_vec<T: Into<f32> + Clone>(data: Vec<T>, dtype: Dtype) -> Self {
        let f32_data: Vec<f32> = data.into_iter().map(|x| x.into()).collect();
        Self {
            data: ArrayD::from_shape_vec(vec![f32_data.len()], f32_data).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 创建二维 Tensor（矩阵）
    pub fn from_2d(data: &[&[f32]], dtype: Dtype) -> Self {
        let rows = data.len();
        let cols = if rows > 0 { data[0].len() } else { 0 };
        let flat: Vec<f32> = data.iter().flat_map(|row| row.iter().copied()).collect();
        Self {
            data: ArrayD::from_shape_vec(vec![rows, cols], flat).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 从现有 ArrayD 创建 Tensor
    pub fn new(data: ArrayD<f32>, dtype: Dtype) -> Self {
        Self {
            data,
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 创建需要梯度的参数 Tensor
    pub fn param(data: ArrayD<f32>, dtype: Dtype) -> Self {
        let dim = data.len();
        Self {
            data: data.clone(),
            dtype,
            requires_grad: true,
            grad: Some(ArrayD::zeros(vec![dim])),
        }
    }

    /// 创建零 Tensor
    pub fn zeros(shape: Vec<usize>, dtype: Dtype) -> Self {
        Self {
            data: ArrayD::from_shape_vec(shape.clone(), vec![0.0; shape.iter().product()]).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 创建一 Tensor
    pub fn ones(shape: Vec<usize>, dtype: Dtype) -> Self {
        Self {
            data: ArrayD::from_shape_vec(shape.clone(), vec![1.0; shape.iter().product()]).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 使用给定值填充 Tensor
    pub fn full(shape: Vec<usize>, value: f32, dtype: Dtype) -> Self {
        let size = shape.iter().product();
        Self {
            data: ArrayD::from_shape_vec(shape.clone(), vec![value; size]).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 创建随机初始化的 Tensor（Xavier 初始化）
    pub fn xavier(shape: Vec<usize>, dtype: Dtype) -> Self {
        use rand::Rng;
        use rand_distr::StandardNormal;

        let fan_in: usize = shape.iter().take(shape.len() - 1).product();
        let fan_out: usize = shape[shape.len() - 1];
        let std = (2.0 / (fan_in + fan_out) as f32).sqrt();

        let mut rng = rand::thread_rng();
        let normal = StandardNormal;

        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| rng.sample::<f32, _>(normal) * std)
            .collect();

        Self {
            data: ArrayD::from_shape_vec(shape.clone(), data).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 创建参数 Tensor（Xavier 初始化，需要梯度）
    pub fn xavier_param(shape: Vec<usize>, dtype: Dtype) -> Self {
        use rand::Rng;
        use rand_distr::StandardNormal;

        let fan_in: usize = shape.iter().take(shape.len() - 1).product();
        let fan_out: usize = shape[shape.len() - 1];
        let std = (2.0 / (fan_in + fan_out) as f32).sqrt();

        let mut rng = rand::thread_rng();
        let normal = StandardNormal;

        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| rng.sample::<f32, _>(normal) * std)
            .collect();

        let dim = data.len();
        Self {
            data: ArrayD::from_shape_vec(shape.clone(), data).unwrap(),
            dtype,
            requires_grad: true,
            grad: Some(ArrayD::zeros(vec![dim])),
        }
    }

    /// 创建随机初始化的 Tensor（Kaiming 初始化）
    pub fn kaiming(shape: Vec<usize>, dtype: Dtype) -> Self {
        use rand::Rng;
        use rand_distr::StandardNormal;

        let fan_in: usize = shape.iter().take(shape.len() - 1).product();
        let std = (2.0 / fan_in as f32).sqrt();

        let mut rng = rand::thread_rng();
        let normal = StandardNormal;

        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| rng.sample::<f32, _>(normal) * std)
            .collect();

        Self {
            data: ArrayD::from_shape_vec(shape.clone(), data).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 创建参数 Tensor（Kaiming 初始化，需要梯度）
    pub fn kaiming_param(shape: Vec<usize>, dtype: Dtype) -> Self {
        use rand::Rng;
        use rand_distr::StandardNormal;

        let fan_in: usize = shape.iter().take(shape.len() - 1).product();
        let std = (2.0 / fan_in as f32).sqrt();

        let mut rng = rand::thread_rng();
        let normal = StandardNormal;

        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| rng.sample::<f32, _>(normal) * std)
            .collect();

        let dim = data.len();
        Self {
            data: ArrayD::from_shape_vec(shape.clone(), data).unwrap(),
            dtype,
            requires_grad: true,
            grad: Some(ArrayD::zeros(vec![dim])),
        }
    }

    /// 创建标准正态分布随机 Tensor
    pub fn randn(shape: Vec<usize>, mean: f32, std: f32, dtype: Dtype) -> Self {
        use rand::Rng;
        use rand_distr::StandardNormal;

        let mut rng = rand::thread_rng();
        let normal = StandardNormal;

        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| rng.sample::<f32, _>(normal) * std + mean)
            .collect();

        Self {
            data: ArrayD::from_shape_vec(shape.clone(), data).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 创建位置编码 Tensor（正弦/余弦）
    pub fn positional_encoding(max_len: usize, dim: usize, dtype: Dtype) -> Self {
        let mut pos_enc = vec![vec![0.0_f32; dim]; max_len];

        for pos in 0..max_len {
            for i in (0..dim).step_by(2) {
                let div_term = (pos as f32) / (10000.0_f32.powf((2 * (i / 2)) as f32 / dim as f32));
                pos_enc[pos][i] = div_term.sin();
                if i + 1 < dim {
                    pos_enc[pos][i + 1] = div_term.cos();
                }
            }
        }

        let flat: Vec<f32> = pos_enc.into_iter().flatten().collect();
        Self {
            data: ArrayD::from_shape_vec(vec![max_len, dim], flat).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 获取形状
    pub fn shape(&self) -> Vec<usize> {
        self.data.shape().to_vec()
    }

    /// 获取维度数
    pub fn ndim(&self) -> usize {
        self.data.ndim()
    }

    /// 获取元素总数
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// 检查是否为空
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// 重塑 Tensor
    pub fn reshape(&self, new_shape: Vec<usize>) -> Self {
        Self {
            data: self.data.clone().into_shape(new_shape.clone()).unwrap(),
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: self.grad.clone(),
        }
    }

    /// 转置
    pub fn transpose(&self) -> Self {
        let ndim = self.data.ndim();
        if ndim != 2 {
            panic!("transpose only supports 2D tensors");
        }
        Self {
            data: self.data.t().to_owned().into_dyn(),
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }

    /// 创建单位矩阵
    pub fn eye(n: usize, dtype: Dtype) -> Self {
        let mut data = vec![0.0_f32; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self {
            data: ArrayD::from_shape_vec(vec![n, n], data).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 设置梯度
    pub fn set_grad(&mut self, grad: ArrayD<f32>) {
        self.grad = Some(grad);
    }

    /// 清零梯度
    pub fn zero_grad(&mut self) {
        if self.requires_grad {
            self.grad = Some(ArrayD::zeros(self.data.clone().raw_dim()));
        }
    }

    /// 获取数据引用
    pub fn data(&self) -> &ArrayD<f32> {
        &self.data
    }

    /// 获取可变数据引用
    pub fn data_mut(&mut self) -> &mut ArrayD<f32> {
        &mut self.data
    }

    /// 获取数据切片（只读）
    pub fn as_slice(&self) -> Option<&[f32]> {
        self.data.as_slice()
    }

    /// 获取数据可变切片
    pub fn as_slice_mut(&mut self) -> Option<&mut [f32]> {
        self.data.as_slice_mut()
    }

    /// 克隆不含梯度的 Tensor（detach from computation graph）
    pub fn detach(&self) -> Self {
        Self {
            data: self.data.clone(),
            dtype: self.dtype,
            requires_grad: false,
            grad: None,
        }
    }

    /// 求和操作
    pub fn sum(&self) -> f32 {
        self.data.sum()
    }

    /// 均值操作
    pub fn mean(&self) -> f32 {
        self.data.sum() / self.data.len() as f32
    }

    /// 逐元素映射
    pub fn map_data<F>(&self, mut f: F) -> Self
    where
        F: FnMut(f32) -> f32,
    {
        Self {
            data: self.data.mapv(&mut f),
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }

    /// 获取最大值
    pub fn max(&self) -> f32 {
        self.data.fold(std::f32::NEG_INFINITY, |a, &b| a.max(b))
    }

    /// 获取最小值
    pub fn min(&self) -> f32 {
        self.data.fold(std::f32::INFINITY, |a, &b| a.min(b))
    }

    /// clamp 操作
    pub fn clamp(&self, min_val: f32, max_val: f32) -> Self {
        self.map_data(|x| x.clamp(min_val, max_val))
    }

    /// 切片操作
    pub fn slice(&self, ranges: &[std::ops::Range<usize>]) -> Self {
        assert_eq!(ranges.len(), self.ndim(), "slice dimension mismatch");

        let shape = self.shape();
        let new_shape: Vec<usize> = ranges.iter().map(|r| r.end - r.start).collect();

        let mut data = Vec::with_capacity(new_shape.iter().product::<usize>());

        if shape.len() == 1 {
            for i in ranges[0].clone() {
                data.push(self.data[i]);
            }
        } else if shape.len() == 2 {
            for i in ranges[0].clone() {
                for j in ranges[1].clone() {
                    data.push(self.data[[i, j]]);
                }
            }
        } else {
            todo!("slice for ndim > 2")
        }

        Self {
            data: ArrayD::from_shape_vec(new_shape, data).unwrap(),
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }

    /// 打印 Tensor 信息（调试用）
    pub fn debug(&self, name: &str) -> &Self {
        println!("Tensor '{}': shape={:?}, dtype={:?}, min={:.4}, max={:.4}",
                 name, self.shape(), self.dtype, self.min(), self.max());
        self
    }

    /// 累加梯度
    pub fn accum_grad(&mut self, grad: &ArrayD<f32>) {
        if self.requires_grad {
            if let Some(ref mut stored_grad) = self.grad {
                *stored_grad += grad;
            } else {
                self.grad = Some(grad.clone());
            }
        }
    }
}

// 实现加法
impl Add for &Tensor {
    type Output = Tensor;

    fn add(self, other: Self) -> Self::Output {
        assert_eq!(self.shape(), other.shape(), "shape mismatch for add");
        Tensor {
            data: &self.data + &other.data,
            dtype: self.dtype,
            requires_grad: self.requires_grad || other.requires_grad,
            grad: None,
        }
    }
}

impl Add for Tensor {
    type Output = Tensor;

    fn add(self, other: Self) -> Self::Output {
        &self + &other
    }
}

impl Add<f32> for &Tensor {
    type Output = Tensor;

    fn add(self, scalar: f32) -> Self::Output {
        Tensor {
            data: &self.data + scalar,
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }
}

// 实现减法
impl Sub for &Tensor {
    type Output = Tensor;

    fn sub(self, other: Self) -> Self::Output {
        assert_eq!(self.shape(), other.shape(), "shape mismatch for sub");
        Tensor {
            data: &self.data - &other.data,
            dtype: self.dtype,
            requires_grad: self.requires_grad || other.requires_grad,
            grad: None,
        }
    }
}

impl Sub for Tensor {
    type Output = Tensor;

    fn sub(self, other: Self) -> Self::Output {
        &self - &other
    }
}

impl Sub<f32> for &Tensor {
    type Output = Tensor;

    fn sub(self, scalar: f32) -> Self::Output {
        Tensor {
            data: &self.data - scalar,
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }
}

// 实现乘法
impl Mul for &Tensor {
    type Output = Tensor;

    fn mul(self, other: Self) -> Self::Output {
        assert_eq!(self.shape(), other.shape(), "shape mismatch for mul");
        Tensor {
            data: &self.data * &other.data,
            dtype: self.dtype,
            requires_grad: self.requires_grad || other.requires_grad,
            grad: None,
        }
    }
}

impl Mul for Tensor {
    type Output = Tensor;

    fn mul(self, other: Self) -> Self::Output {
        &self * &other
    }
}

impl Mul<f32> for &Tensor {
    type Output = Tensor;

    fn mul(self, scalar: f32) -> Self::Output {
        Tensor {
            data: &self.data * scalar,
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }
}

// 实现除法
impl Div for &Tensor {
    type Output = Tensor;

    fn div(self, other: Self) -> Self::Output {
        assert_eq!(self.shape(), other.shape(), "shape mismatch for div");
        Tensor {
            data: &self.data / &other.data,
            dtype: self.dtype,
            requires_grad: self.requires_grad || other.requires_grad,
            grad: None,
        }
    }
}

impl Div<f32> for &Tensor {
    type Output = Tensor;

    fn div(self, scalar: f32) -> Self::Output {
        Tensor {
            data: &self.data / scalar,
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }
}

// 实现 Neg
impl Neg for &Tensor {
    type Output = Tensor;

    fn neg(self) -> Self::Output {
        Tensor {
            data: -&self.data,
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
        }
    }
}

impl Neg for Tensor {
    type Output = Tensor;

    fn neg(self) -> Self::Output {
        -&self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_vec() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        assert_eq!(t.shape(), vec![3]);
        assert_eq!(t.data[0], 1.0);
    }

    #[test]
    fn test_from_2d() {
        let t = Tensor::from_2d(&[&[1.0, 2.0], &[3.0, 4.0]], Dtype::F32);
        assert_eq!(t.shape(), vec![2, 2]);
        assert_eq!(t.data[[0, 0]], 1.0);
    }

    #[test]
    fn test_zeros() {
        let t = Tensor::zeros(vec![2, 3], Dtype::F32);
        assert_eq!(t.shape(), vec![2, 3]);
        assert_eq!(t.data[[0, 0]], 0.0);
    }

    #[test]
    fn test_add() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        let b = Tensor::from_vec(vec![4.0, 5.0, 6.0], Dtype::F32);
        let c = &a + &b;
        assert_eq!(c.data[0], 5.0);
    }
}
