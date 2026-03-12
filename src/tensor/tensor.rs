//! Tensor 结构体定义
//!
//! 支持 n 维数组，f32/f16 数据类型，包含反向传播支持

use ndarray::ArrayD;
use std::ops::{Add, Sub, Mul, Div, Neg};
use std::sync::Arc;

/// Tensor 数据类型枚举
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}

/// 操作类型枚举（用于反向传播）
#[derive(Debug, Clone)]
pub enum OpType {
    /// 加法：a + b
    Add,
    /// 减法：a - b
    Sub,
    /// 乘法：a * b (element-wise)
    Mul,
    /// 除法：a / b
    Div,
    /// 矩阵乘法：a @ b
    MatMul,
    /// 标量乘法：a * scalar
    MulScalar(f32),
    /// 标量加法：a + scalar
    AddScalar(f32),
    /// 标量减法：a - scalar
    SubScalar(f32),
    /// 标量除法：scalar - a
    RSubScalar(f32),
    /// 标量除法：a / scalar
    DivScalar(f32),
    /// 负号：-a
    Neg,
    /// ReLU: max(0, x)
    Relu,
    /// GELU
    Gelu,
    /// Sigmoid
    Sigmoid,
    /// Tanh
    Tanh,
    /// Softmax
    Softmax(usize),
    /// Swish
    Swish,
    /// Leaky ReLU
    LeakyRelu(f32),
    /// ELU
    ELU(f32),
    /// SELU
    SELU,
    /// Softplus
    Softplus,
    /// Mish
    Mish,
    /// Abs
    Abs,
    /// Sqrt
    Sqrt,
    /// Square
    Square,
    /// Exp
    Exp,
    /// Ln
    Ln,
    /// Dropout
    Dropout(f32, Arc<[bool]>),
    /// Reshape
    Reshape(Vec<usize>, Vec<usize>), // (old_shape, new_shape)
    /// Transpose
    Transpose,
    /// Slice
    Slice(Vec<std::ops::Range<usize>>),
    /// Sum
    Sum,
    /// Mean
    Mean,
    /// Max
    Max,
    /// Min
    Min,
}

/// 计算图节点
#[derive(Debug, Clone)]
pub struct TensorNode {
    /// 操作类型
    pub op: OpType,
    /// 输入张量（用于反向传播）
    pub input: Tensor,
    /// 输出张量的梯度
    pub output_grad: Option<ArrayD<f32>>,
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
    /// 父节点（用于反向传播）
    pub parents: Vec<TensorNode>,
    /// 是否是叶子节点（参数张量）
    pub is_leaf: bool,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 从现有 ArrayD 创建 Tensor
    pub fn new(data: ArrayD<f32>, dtype: Dtype) -> Self {
        Self {
            data,
            dtype,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 创建需要梯度的参数 Tensor（叶子节点）
    pub fn param(data: ArrayD<f32>, dtype: Dtype) -> Self {
        let dim = data.len();
        Self {
            data: data.clone(),
            dtype,
            requires_grad: true,
            grad: Some(ArrayD::zeros(vec![dim])),
            parents: vec![],
            is_leaf: true,
        }
    }

    /// 创建零 Tensor
    pub fn zeros(shape: Vec<usize>, dtype: Dtype) -> Self {
        Self {
            data: ArrayD::from_shape_vec(shape.clone(), vec![0.0; shape.iter().product()]).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 创建一个与给定 Tensor 形状相同的零 Tensor
    pub fn zeros_like(other: &Tensor) -> Self {
        Self::zeros(other.shape().to_vec(), other.dtype)
    }

    /// 创建一 Tensor
    pub fn ones(shape: Vec<usize>, dtype: Dtype) -> Self {
        Self {
            data: ArrayD::from_shape_vec(shape.clone(), vec![1.0; shape.iter().product()]).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: true,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: true,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 转置（2D）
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
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 批量转置：(batch, seq, dim) -> (batch, dim, seq)
    pub fn transpose_batch(&self) -> Self {
        let shape = self.shape();
        if shape.len() != 3 {
            panic!("transpose_batch only supports 3D tensors");
        }
        let (batch, seq, dim) = (shape[0], shape[1], shape[2]);
        let mut result = Tensor::zeros(vec![batch, dim, seq], self.dtype);
        for b in 0..batch {
            for i in 0..dim {
                for j in 0..seq {
                    result.data[[b, i, j]] = self.data[[b, j, i]];
                }
            }
        }
        result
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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

    /// 逐元素映射（不追踪梯度）
    pub fn map_data<F>(&self, mut f: F) -> Self
    where
        F: FnMut(f32) -> f32,
    {
        Self {
            data: self.data.mapv(&mut f),
            dtype: self.dtype,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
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

    /// 切片操作（支持任意维度）
    pub fn slice(&self, ranges: &[std::ops::Range<usize>]) -> Self {
        assert_eq!(ranges.len(), self.ndim(), "slice dimension mismatch");

        let new_shape: Vec<usize> = ranges.iter().map(|r| r.end - r.start).collect();
        let total_size = new_shape.iter().product::<usize>();

        let mut data = Vec::with_capacity(total_size);

        // 使用递归方式处理任意维度
        self.slice_recursive(&mut data, ranges, &mut vec![]);

        Self {
            data: ArrayD::from_shape_vec(new_shape, data).unwrap(),
            dtype: self.dtype,
            requires_grad: self.requires_grad,
            grad: None,
            parents: vec![],
            is_leaf: false,
        }
    }

    /// 递归辅助函数：收集切片数据
    fn slice_recursive(
        &self,
        data: &mut Vec<f32>,
        ranges: &[std::ops::Range<usize>],
        indices: &mut Vec<usize>,
    ) {
        let dim = indices.len();
        if dim == ranges.len() {
            // 已经收集了所有维度的索引，访问元素
            // 使用 ndarray 的 IxDyn 进行多维索引
            use ndarray::IxDyn;
            let idx = IxDyn(indices);
            data.push(self.data[idx]);
            return;
        }

        // 遍历当前维度的索引
        for i in ranges[dim].clone() {
            indices.push(i);
            self.slice_recursive(data, ranges, indices);
            indices.pop();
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

    /// 设置 requires_grad 标志
    pub fn set_requires_grad(&mut self, requires_grad: bool) -> &Self {
        self.requires_grad = requires_grad;
        if requires_grad && self.grad.is_none() {
            self.grad = Some(ArrayD::zeros(self.data.clone().raw_dim()));
        }
        self
    }

    /// 从梯度中分离（保留数据，清除梯度和父节点）
    pub fn clear_grad(&mut self) {
        self.grad = None;
        self.parents.clear();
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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
            parents: vec![],
            is_leaf: false,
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

    #[test]
    fn test_slice_1d() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], Dtype::F32);
        let sliced = t.slice(&[1..4]);
        assert_eq!(sliced.shape(), vec![3]);
        assert_eq!(sliced.data[0], 2.0);
        assert_eq!(sliced.data[1], 3.0);
        assert_eq!(sliced.data[2], 4.0);
    }

    #[test]
    fn test_slice_2d() {
        let t = Tensor::from_2d(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 9.0]], Dtype::F32);
        let sliced = t.slice(&[0..2, 1..3]);
        assert_eq!(sliced.shape(), vec![2, 2]);
        assert_eq!(sliced.data[[0, 0]], 2.0);
        assert_eq!(sliced.data[[0, 1]], 3.0);
        assert_eq!(sliced.data[[1, 0]], 5.0);
        assert_eq!(sliced.data[[1, 1]], 6.0);
    }

    #[test]
    fn test_slice_3d() {
        // 创建一个简单的 3D 张量：[2, 2, 3]
        // 使用顺序数字便于验证
        let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let t = Tensor {
            data: ArrayD::from_shape_vec(vec![2, 2, 3], data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        // 打印原始张量形状
        println!("Original shape: {:?}", t.shape());
        println!("Original data: {:?}", t.data.as_slice().unwrap());

        // 切片 [1..2, 0..2, 1..3]
        let sliced = t.slice(&[1..2, 0..2, 1..3]);
        println!("Sliced shape: {:?}", sliced.shape());
        println!("Sliced data: {:?}", sliced.data.as_slice().unwrap());

        assert_eq!(sliced.shape(), vec![1, 2, 2]);
        // 验证切片结果 - 手动计算索引
        // 原张量 [1, :, 1:] 对应第二层的第 1-2 列
        assert_eq!(sliced.data[[0, 0, 0]], 7.0); // [1, 0, 1]
        assert_eq!(sliced.data[[0, 0, 1]], 8.0); // [1, 0, 2]
        assert_eq!(sliced.data[[0, 1, 0]], 10.0); // [1, 1, 1]
        assert_eq!(sliced.data[[0, 1, 1]], 11.0); // [1, 1, 2]
    }

    #[test]
    fn test_slice_4d() {
        // 创建一个简单的 4D 张量：[2, 2, 2, 2]
        let data: Vec<f32> = (0..16).map(|x| x as f32).collect();
        let t = Tensor {
            data: ArrayD::from_shape_vec(vec![2, 2, 2, 2], data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        println!("4D Original shape: {:?}", t.shape());
        println!("4D Original data: {:?}", t.data.as_slice().unwrap());

        // 切片 [0..1, 1..2, 0..2, 0..1]
        let sliced = t.slice(&[0..1, 1..2, 0..2, 0..1]);
        println!("4D Sliced shape: {:?}", sliced.shape());
        println!("4D Sliced data: {:?}", sliced.data.as_slice().unwrap());

        assert_eq!(sliced.shape(), vec![1, 1, 2, 1]);
        // 验证结果
        assert_eq!(sliced.data[[0, 0, 0, 0]], 4.0); // [0, 1, 0, 0]
        assert_eq!(sliced.data[[0, 0, 1, 0]], 6.0); // [0, 1, 1, 0]
    }
}
