//! 优化器

use crate::tensor::Tensor;
use std::collections::HashMap;

/// 优化器 trait
pub trait Optimizer {
    /// 执行一步优化
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]);

    /// 清零梯度
    fn zero_grad(&mut self, params: &mut [&mut Tensor]);

    /// 获取学习率
    fn get_lr(&self) -> f32;

    /// 设置学习率
    fn set_lr(&mut self, lr: f32);
}

/// SGD (随机梯度下降) 优化器
#[derive(Debug)]
pub struct SGD {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    velocities: HashMap<usize, Tensor>,
}

impl SGD {
    pub fn new(lr: f32, momentum: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            momentum,
            weight_decay,
            velocities: HashMap::new(),
        }
    }

    pub fn with_momentum(lr: f32, momentum: f32) -> Self {
        Self::new(lr, momentum, 0.0)
    }
}

impl Optimizer for SGD {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        for (i, param) in params.iter_mut().enumerate() {
            if i >= grads.len() {
                break;
            }

            let grad = grads[i];

            // 权重衰减
            if self.weight_decay > 0.0 {
                if let Some(param_data) = param.as_slice_mut() {
                    for x in param_data.iter_mut() {
                        *x *= 1.0 - self.weight_decay;
                    }
                }
            }

            // 动量
            if self.momentum > 0.0 {
                let param_id = param.as_slice().unwrap().as_ptr() as usize;

                let velocity = self.velocities.entry(param_id).or_insert_with(|| {
                    Tensor::zeros(param.shape(), param.dtype)
                });

                // v = momentum * v + grad
                {
                    let vel_data = velocity.as_slice_mut().unwrap();
                    let grad_data = grad.as_slice().unwrap();
                    for (v, g) in vel_data.iter_mut().zip(grad_data.iter()) {
                        *v = self.momentum * *v + *g;
                    }
                }

                // param -= lr * v
                {
                    let param_data = param.as_slice_mut().unwrap();
                    let vel_data = velocity.as_slice().unwrap();
                    for (p, v) in param_data.iter_mut().zip(vel_data.iter()) {
                        *p -= self.lr * *v;
                    }
                }
            } else {
                // 简单 SGD
                let param_data = param.as_slice_mut().unwrap();
                let grad_data = grad.as_slice().unwrap();
                for (p, g) in param_data.iter_mut().zip(grad_data.iter()) {
                    *p -= self.lr * *g;
                }
            }
        }
    }

    fn zero_grad(&mut self, params: &mut [&mut Tensor]) {
        for param in params.iter_mut() {
            param.zero_grad();
        }
    }

    fn get_lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// Adam 优化器
#[derive(Debug)]
pub struct Adam {
    pub lr: f32,
    pub betas: (f32, f32),
    pub eps: f32,
    pub weight_decay: f32,
    pub step: usize,
    exp_avg: HashMap<usize, Tensor>,
    exp_avg_sq: HashMap<usize, Tensor>,
}

impl Adam {
    pub fn new(lr: f32, betas: (f32, f32), eps: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            betas,
            eps,
            weight_decay,
            step: 0,
            exp_avg: HashMap::new(),
            exp_avg_sq: HashMap::new(),
        }
    }

    pub fn default_params(lr: f32) -> Self {
        Self::new(lr, (0.9, 0.999), 1e-8, 0.0)
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        self.step += 1;
        let t = self.step as f32;

        let beta1 = self.betas.0;
        let beta2 = self.betas.1;

        // 偏差修正
        let bias_correction1 = 1.0 - beta1.powf(t);
        let bias_correction2 = 1.0 - beta2.powf(t);

        for (i, param) in params.iter_mut().enumerate() {
            if i >= grads.len() {
                break;
            }

            let grad = grads[i];
            let param_id = param.as_slice().unwrap().as_ptr() as usize;

            // 初始化状态
            let exp_avg = self.exp_avg.entry(param_id).or_insert_with(|| {
                Tensor::zeros(param.shape(), param.dtype)
            });
            let exp_avg_sq = self.exp_avg_sq.entry(param_id).or_insert_with(|| {
                Tensor::zeros(param.shape(), param.dtype)
            });

            // 使用可变切片访问数据
            let param_data = param.as_slice_mut().unwrap();
            let grad_data = grad.as_slice().unwrap();
            let exp_avg_data = exp_avg.as_slice_mut().unwrap();
            let exp_avg_sq_data = exp_avg_sq.as_slice_mut().unwrap();

            // 更新有偏一阶矩估计
            for j in 0..param_data.len() {
                exp_avg_data[j] = beta1 * exp_avg_data[j] + (1.0 - beta1) * grad_data[j];
            }

            // 更新有偏二阶矩估计
            for j in 0..param_data.len() {
                exp_avg_sq_data[j] = beta2 * exp_avg_sq_data[j] + (1.0 - beta2) * grad_data[j] * grad_data[j];
            }

            // 更新参数
            for j in 0..param_data.len() {
                let denom = (exp_avg_sq_data[j].sqrt() / bias_correction2.sqrt()) + self.eps;
                let step_size = self.lr / bias_correction1;
                param_data[j] -= step_size * exp_avg_data[j] / denom;
            }
        }
    }

    fn zero_grad(&mut self, params: &mut [&mut Tensor]) {
        for param in params.iter_mut() {
            param.zero_grad();
        }
    }

    fn get_lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// AdamW 优化器（解耦权重衰减）
#[derive(Debug)]
pub struct AdamW {
    pub lr: f32,
    pub betas: (f32, f32),
    pub eps: f32,
    pub weight_decay: f32,
    pub step: usize,
    exp_avg: HashMap<usize, Tensor>,
    exp_avg_sq: HashMap<usize, Tensor>,
}

impl AdamW {
    pub fn new(lr: f32, betas: (f32, f32), eps: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            betas,
            eps,
            weight_decay,
            step: 0,
            exp_avg: HashMap::new(),
            exp_avg_sq: HashMap::new(),
        }
    }

    pub fn default_params(lr: f32, weight_decay: f32) -> Self {
        Self::new(lr, (0.9, 0.999), 1e-8, weight_decay)
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        self.step += 1;
        let t = self.step as f32;

        let beta1 = self.betas.0;
        let beta2 = self.betas.1;

        // 偏差修正
        let bias_correction1 = 1.0 - beta1.powf(t);
        let bias_correction2 = 1.0 - beta2.powf(t);

        for (i, param) in params.iter_mut().enumerate() {
            if i >= grads.len() {
                break;
            }

            let grad = grads[i];
            let param_id = param.as_slice().unwrap().as_ptr() as usize;

            // 初始化状态
            let exp_avg = self.exp_avg.entry(param_id).or_insert_with(|| {
                Tensor::zeros(param.shape(), param.dtype)
            });
            let exp_avg_sq = self.exp_avg_sq.entry(param_id).or_insert_with(|| {
                Tensor::zeros(param.shape(), param.dtype)
            });

            // 使用可变切片访问数据
            let param_data = param.as_slice_mut().unwrap();
            let grad_data = grad.as_slice().unwrap();
            let exp_avg_data = exp_avg.as_slice_mut().unwrap();
            let exp_avg_sq_data = exp_avg_sq.as_slice_mut().unwrap();

            // 更新有偏一阶矩估计
            for j in 0..param_data.len() {
                exp_avg_data[j] = beta1 * exp_avg_data[j] + (1.0 - beta1) * grad_data[j];
            }

            // 更新有偏二阶矩估计
            for j in 0..param_data.len() {
                exp_avg_sq_data[j] = beta2 * exp_avg_sq_data[j] + (1.0 - beta2) * grad_data[j] * grad_data[j];
            }

            // 更新参数（解耦权重衰减）
            for j in 0..param_data.len() {
                let denom = (exp_avg_sq_data[j].sqrt() / bias_correction2.sqrt()) + self.eps;
                let step_size = self.lr / bias_correction1;

                // Adam 更新
                let adam_update = step_size * exp_avg_data[j] / denom;

                // 权重衰减（直接应用到参数）
                let wd_update = self.lr * self.weight_decay * param_data[j];

                param_data[j] -= adam_update + wd_update;
            }
        }
    }

    fn zero_grad(&mut self, params: &mut [&mut Tensor]) {
        for param in params.iter_mut() {
            param.zero_grad();
        }
    }

    fn get_lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgd() {
        use crate::tensor::Dtype;
        let mut opt = SGD::with_momentum(0.01, 0.9);
        let mut param = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        let grad = Tensor::from_vec(vec![0.1, 0.2, 0.3], Dtype::F32);

        let initial = param.data.clone();
        let mut params = [&mut param];
        let grads = [&grad];

        opt.step(&mut params, &grads);

        // 参数应该减小
        for i in 0..3 {
            assert!(param.data[i] < initial[i]);
        }
    }

    #[test]
    fn test_adam() {
        use crate::tensor::Dtype;
        let mut opt = Adam::default_params(0.001);
        let mut param = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        let grad = Tensor::from_vec(vec![0.1, 0.2, 0.3], Dtype::F32);

        let initial = param.data.clone();
        let mut params = [&mut param];
        let grads = [&grad];

        opt.step(&mut params, &grads);

        // 参数应该有所变化
        assert_ne!(param.data[0], initial[0]);
    }

    #[test]
    fn test_adamw() {
        use crate::tensor::Dtype;
        let mut opt = AdamW::default_params(0.001, 0.01);
        let mut param = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        let grad = Tensor::from_vec(vec![0.1, 0.2, 0.3], Dtype::F32);

        let initial = param.data.clone();
        let mut params = [&mut param];
        let grads = [&grad];

        opt.step(&mut params, &grads);

        // 参数应该有所变化
        assert_ne!(param.data[0], initial[0]);
    }

    #[test]
    fn test_zero_grad() {
        use crate::tensor::Dtype;
        let mut opt = Adam::default_params(0.001);
        let mut param = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        param.requires_grad = true;
        param.zero_grad();

        let mut params = [&mut param];
        opt.zero_grad(&mut params);

        assert!(param.grad.is_some());
        if let Some(ref grad) = param.grad {
            for i in 0..grad.len() {
                assert_eq!(grad[i], 0.0);
            }
        }
    }
}
