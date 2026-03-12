//! 调试工具

use crate::tensor::{Tensor, LinearAlgebra};

/// 打印 Tensor 信息
pub fn print_tensor(tensor: &Tensor, name: &str) {
    println!("=== Tensor: {} ===", name);
    println!("Shape: {:?}", tensor.shape());
    println!("Dtype: {:?}", tensor.dtype);
    println!("Min: {:.6}", tensor.min());
    println!("Max: {:.6}", tensor.max());
    println!("Mean: {:.6}", tensor.mean());

    // 简化的标准差计算
    let mean = tensor.mean();
    let var: f32 = tensor.data.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / tensor.len() as f32;
    println!("Std: {:.6}", var.sqrt());

    // 如果有 NaN 或 Inf
    let has_nan = tensor.data.iter().any(|&x| x.is_nan());
    let has_inf = tensor.data.iter().any(|&x| x.is_infinite());

    if has_nan {
        println!("⚠️  Contains NaN!");
    }
    if has_inf {
        println!("⚠️  Contains Inf!");
    }

    // 打印前几个元素
    if tensor.len() <= 20 {
        println!("Data: {:?}", tensor.data);
    } else {
        println!("Data (first 10): {:?}", &tensor.data.iter().take(10).collect::<Vec<_>>());
    }
    println!();
}

/// 调试形状
pub fn debug_shape(tensor: &Tensor, name: &str) {
    println!("{}: shape={:?}, ndim={}", name, tensor.shape(), tensor.ndim());
}

/// 检查 NaN
pub fn check_nan(tensor: &Tensor, name: &str) -> bool {
    let has_nan = tensor.data.iter().any(|&x| x.is_nan());
    if has_nan {
        println!("❌ {} contains NaN!", name);
    }
    has_nan
}

/// 检查梯度爆炸
#[allow(dead_code)]
pub fn check_grad_norm(grad: &Tensor, threshold: f32) -> bool {
    let norm = grad.norm(2.0);
    if norm > threshold {
        println!("⚠️  Gradient norm {:.4} exceeds threshold {:.4}", norm, threshold);
        return true;
    }
    false
}

/// 计算 Tensor 的 L2 范数
#[allow(dead_code)]
pub fn tensor_norm(tensor: &Tensor) -> f32 {
    tensor.norm(2.0)
}

/// 比较两个 Tensor
#[allow(dead_code)]
pub fn compare_tensors(a: &Tensor, b: &Tensor, name: &str) -> bool {
    assert_eq!(a.shape(), b.shape(), "{} shape mismatch", name);

    let mut max_diff: f32 = 0.0;
    let mut mean_diff: f32 = 0.0;

    for i in 0..a.len() {
        let diff = (a.data[i] - b.data[i]).abs();
        max_diff = max_diff.max(diff);
        mean_diff += diff;
    }

    mean_diff /= a.len() as f32;

    println!("{} comparison:", name);
    println!("  Max diff: {:.8}", max_diff);
    println!("  Mean diff: {:.8}", mean_diff);

    max_diff < 1e-5
}

/// 打印注意力权重（用于可视化）
#[allow(dead_code)]
pub fn print_attention_weights(weights: &Tensor, seq_len: usize) {
    println!("=== Attention Weights ({}x{}) ===", seq_len, seq_len);

    for i in 0..seq_len {
        print!("  [{:2}] ", i);
        for j in 0..seq_len {
            let w = weights.data[[i, j]];
            if w < 0.01 {
                print!("  0.00");
            } else if w < 0.1 {
                print!("  {:.2}", w);
            } else if w < 1.0 {
                print!("  {:.2}", w);
            } else {
                print!("  {:.1}", w);
            }
        }
        println!();
    }
    println!();
}

/// 训练进度条
#[allow(dead_code)]
pub struct TrainingProgress {
    pub epoch: usize,
    pub total_epochs: usize,
    pub step: usize,
    pub total_steps: usize,
    pub loss: f32,
}

impl TrainingProgress {
    #[allow(dead_code)]
    pub fn print(&self) {
        let progress = self.step as f32 / self.total_steps as f32;
        let bar_width = 30;
        let filled = (progress * bar_width as f32) as usize;

        print!("\rEpoch [{}/{}] Step [{}/{}] [",
               self.epoch, self.total_epochs,
               self.step, self.total_steps);

        for i in 0..bar_width {
            if i < filled {
                print!("█");
            } else {
                print!("░");
            }
        }

        print!("] Loss: {:.4}", self.loss);

        if self.step >= self.total_steps {
            println!();
        }

        use std::io::{self, Write};
        io::stdout().flush().unwrap();
    }
}

/// 格式化字节大小
#[allow(dead_code)]
pub fn format_bytes(bytes: usize) -> String {
    const KB: usize = 1024;
    const MB: usize = KB * 1024;
    const GB: usize = MB * 1024;

    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

/// 计算模型大小（字节）
#[allow(dead_code)]
pub fn model_size_bytes(num_params: usize, dtype_size: usize) -> usize {
    num_params * dtype_size
}

/// 打印模型大小
#[allow(dead_code)]
pub fn print_model_size(num_params: usize) {
    let f32_size = model_size_bytes(num_params, 4);
    let f16_size = model_size_bytes(num_params, 2);

    println!("Model Parameters: {}", format_number(num_params));
    println!("Model Size (F32): {}", format_bytes(f32_size));
    println!("Model Size (F16): {}", format_bytes(f16_size));
}

/// 格式化数字（添加逗号分隔）
#[allow(dead_code)]
pub fn format_number(n: usize) -> String {
    let s = n.to_string();
    let mut result = String::new();

    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }

    result.chars().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;

    #[test]
    fn test_check_nan() {
        let clean = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        assert!(!check_nan(&clean, "clean_tensor"));

        let nan_tensor = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![3], vec![1.0, f32::NAN, 3.0]).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };
        assert!(check_nan(&nan_tensor, "nan_tensor"));
    }

    #[test]
    fn test_tensor_norm() {
        let t = Tensor::from_vec(vec![3.0, 4.0], Dtype::F32);
        let norm = tensor_norm(&t);
        assert!((norm - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_compare_tensors() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);

        assert!(compare_tensors(&a, &b, "same_tensors"));

        let c = Tensor::from_vec(vec![1.0, 2.1, 3.0], Dtype::F32);
        assert!(!compare_tensors(&a, &c, "diff_tensors"));
    }

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(1024), "1.00 KB");
        assert_eq!(format_bytes(1048576), "1.00 MB");
        assert_eq!(format_bytes(1073741824), "1.00 GB");
    }

    #[test]
    fn test_format_number() {
        assert_eq!(format_number(1000), "1,000");
        assert_eq!(format_number(1000000), "1,000,000");
        assert_eq!(format_number(1234567), "1,234,567");
    }
}
