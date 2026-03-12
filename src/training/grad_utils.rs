//! 梯度工具
//!
//! 包含梯度裁剪、梯度范数计算等功能

use crate::tensor::Tensor;

/// 梯度裁剪方式
#[derive(Debug, Clone, Copy)]
pub enum GradientClipMode {
    /// 按范数裁剪（最常用）
    Norm(f32),
    /// 按值裁剪
    Value(f32),
}

/// 梯度裁剪工具
pub struct GradientClipper {
    mode: GradientClipMode,
}

impl GradientClipper {
    /// 创建按范数裁剪的裁剪器
    pub fn new_norm(max_norm: f32) -> Self {
        Self {
            mode: GradientClipMode::Norm(max_norm),
        }
    }

    /// 创建按值裁剪的裁剪器
    pub fn new_value(max_value: f32) -> Self {
        Self {
            mode: GradientClipMode::Value(max_value),
        }
    }

    /// 裁剪梯度
    ///
    /// # 参数
    /// * `grads` - 梯度张量列表
    ///
    /// # 返回
    /// 裁剪前的梯度范数（用于日志记录）
    pub fn clip(&self, grads: &mut [&mut Tensor]) -> f32 {
        match self.mode {
            GradientClipMode::Norm(max_norm) => self.clip_by_norm(grads, max_norm),
            GradientClipMode::Value(max_value) => self.clip_by_value(grads, max_value),
        }
    }

    /// 按范数裁剪
    fn clip_by_norm(&self, grads: &mut [&mut Tensor], max_norm: f32) -> f32 {
        // 计算总梯度范数
        let mut total_norm_sq = 0.0f32;
        for grad in grads.iter() {
            if let Some(data) = grad.as_slice() {
                for &g in data.iter() {
                    total_norm_sq += g * g;
                }
            }
        }
        let total_norm = total_norm_sq.sqrt();

        // 如果超过最大范数，则裁剪
        if total_norm > max_norm {
            let scale = max_norm / (total_norm + 1e-8);
            for grad in grads.iter_mut() {
                if let Some(data) = grad.as_slice_mut() {
                    for g in data.iter_mut() {
                        *g *= scale;
                    }
                }
            }
        }

        total_norm
    }

    /// 按值裁剪
    fn clip_by_value(&self, grads: &mut [&mut Tensor], max_value: f32) -> f32 {
        let mut total_norm_sq = 0.0f32;

        for grad in grads.iter_mut() {
            if let Some(data) = grad.as_slice_mut() {
                for g in data.iter_mut() {
                    *g = g.clamp(-max_value, max_value);
                    total_norm_sq += (*g) * (*g);
                }
            }
        }

        total_norm_sq.sqrt()
    }
}

/// 计算梯度范数（不修改梯度）
pub fn compute_grad_norm(grads: &[&Tensor]) -> f32 {
    let mut norm_sq = 0.0f32;
    for grad in grads {
        if let Some(data) = grad.as_slice() {
            for &g in data.iter() {
                norm_sq += g * g;
            }
        }
    }
    norm_sq.sqrt()
}

/// 检查是否有梯度爆炸
pub fn has_gradient_explosion(grads: &[&Tensor], threshold: f32) -> bool {
    compute_grad_norm(grads) > threshold
}

/// 检查是否有梯度消失
pub fn has_gradient_vanishing(grads: &[&Tensor], threshold: f32) -> bool {
    compute_grad_norm(grads) < threshold
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;

    #[test]
    fn test_gradient_clipper_norm() {
        // 创建大梯度
        let mut grad = Tensor::from_vec(vec![10.0, 10.0, 10.0, 10.0], Dtype::F32);
        let original_norm = compute_grad_norm(&[&grad]);

        let clipper = GradientClipper::new_norm(1.0);
        clipper.clip(&mut [&mut grad]);

        let clipped_norm = compute_grad_norm(&[&grad]);
        assert!(clipped_norm <= 1.0 + 1e-5);
        assert!(clipped_norm < original_norm);
    }

    #[test]
    fn test_gradient_clipper_value() {
        // 创建大梯度
        let mut grad = Tensor::from_vec(vec![-5.0, -1.0, 0.0, 1.0, 5.0], Dtype::F32);

        let clipper = GradientClipper::new_value(2.0);
        clipper.clip(&mut [&mut grad]);

        let data = grad.as_slice().unwrap();
        for &g in data.iter() {
            assert!(g >= -2.0 && g <= 2.0);
        }
    }

    #[test]
    fn test_compute_grad_norm() {
        let grad = Tensor::from_vec(vec![3.0, 4.0], Dtype::F32);
        let norm = compute_grad_norm(&[&grad]);
        assert!((norm - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_has_gradient_explosion() {
        let grad = Tensor::from_vec(vec![100.0, 100.0], Dtype::F32);
        assert!(has_gradient_explosion(&[&grad], 10.0));
        assert!(!has_gradient_explosion(&[&grad], 200.0));
    }

    #[test]
    fn test_has_gradient_vanishing() {
        let grad = Tensor::from_vec(vec![0.001, 0.001], Dtype::F32);
        assert!(has_gradient_vanishing(&[&grad], 0.1));
        assert!(!has_gradient_vanishing(&[&grad], 0.0001));
    }
}
