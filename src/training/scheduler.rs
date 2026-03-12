//! 学习率调度器

/// 学习率调度器 trait
pub trait LRScheduler {
    /// 获取当前学习率
    fn get_lr(&self) -> f32;

    /// 更新学习率（基于 step）
    fn step(&mut self, step: usize);
}

/// Warmup 调度器
///
/// 线性 warmup 到目标学习率
#[derive(Debug, Clone)]
pub struct WarmupScheduler {
    pub base_lr: f32,
    pub warmup_steps: usize,
    pub current_step: usize,
}

impl WarmupScheduler {
    pub fn new(base_lr: f32, warmup_steps: usize) -> Self {
        Self {
            base_lr,
            warmup_steps,
            current_step: 0,
        }
    }

    pub fn get_warmup_lr(&self, step: usize) -> f32 {
        if step < self.warmup_steps {
            self.base_lr * (step + 1) as f32 / self.warmup_steps as f32
        } else {
            self.base_lr
        }
    }
}

impl LRScheduler for WarmupScheduler {
    fn get_lr(&self) -> f32 {
        self.get_warmup_lr(self.current_step)
    }

    fn step(&mut self, step: usize) {
        self.current_step = step;
    }
}

/// Warmup + Cosine Decay 调度器
///
/// Transformer 标准学习率调度
#[derive(Debug, Clone)]
pub struct WarmupDecayScheduler {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
    pub current_step: usize,
}

impl WarmupDecayScheduler {
    pub fn new(base_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            base_lr,
            min_lr,
            warmup_steps,
            total_steps,
            current_step: 0,
        }
    }

    /// Transformer 风格的学习率调度
    ///
    /// 公式：lr = base_lr * min(sqrt(step_num / warmup_steps), cos(decay))
    pub fn get_transformer_lr(&self, step: usize) -> f32 {
        let step = step + 1; // 1-indexed

        if step <= self.warmup_steps {
            // Warmup 阶段：线性增长
            self.base_lr * step as f32 / self.warmup_steps as f32
        } else {
            // Decay 阶段：余弦衰减
            let decay_steps = self.total_steps - self.warmup_steps;
            let decay_step = (step - self.warmup_steps) as f32 / decay_steps as f32;

            // 余弦衰减
            let cosine_decay = 0.5 * (1.0 + std::f32::consts::PI.cos() * decay_step);
            self.base_lr * cosine_decay.max(self.min_lr / self.base_lr)
        }
    }

    /// 简化版本：线性 warmup + 线性 decay
    pub fn get_linear_lr(&self, step: usize) -> f32 {
        let step = step + 1;

        if step <= self.warmup_steps {
            self.base_lr * step as f32 / self.warmup_steps as f32
        } else {
            let decay_steps = self.total_steps - self.warmup_steps;
            let progress = (step - self.warmup_steps) as f32 / decay_steps as f32;
            self.base_lr * (1.0 - progress) + self.min_lr * progress
        }
    }
}

impl LRScheduler for WarmupDecayScheduler {
    fn get_lr(&self) -> f32 {
        self.get_transformer_lr(self.current_step)
    }

    fn step(&mut self, step: usize) {
        self.current_step = step;
    }
}

/// 逆平方根调度器（Transformer 原始论文使用）
///
/// lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
#[derive(Debug, Clone)]
pub struct InverseSquareRootScheduler {
    pub d_model: usize,
    pub warmup_steps: usize,
    pub factor: f32,
    pub current_step: usize,
}

impl InverseSquareRootScheduler {
    pub fn new(d_model: usize, warmup_steps: usize) -> Self {
        let factor = (d_model as f32).powf(-0.5);
        Self {
            d_model,
            warmup_steps,
            factor,
            current_step: 0,
        }
    }

    pub fn get_lr(&self, step: usize) -> f32 {
        let step = (step + 1) as f32;
        let warmup = self.warmup_steps as f32;

        self.factor * (step.powf(-0.5)).min(step * warmup.powf(-1.5))
    }
}

impl LRScheduler for InverseSquareRootScheduler {
    fn get_lr(&self) -> f32 {
        self.get_lr(self.current_step)
    }

    fn step(&mut self, step: usize) {
        self.current_step = step;
    }
}

/// 阶梯调度器（Step LR）
#[derive(Debug, Clone)]
pub struct StepScheduler {
    pub base_lr: f32,
    pub gamma: f32,
    pub step_size: usize,
    pub current_step: usize,
}

impl StepScheduler {
    pub fn new(base_lr: f32, gamma: f32, step_size: usize) -> Self {
        Self {
            base_lr,
            gamma,
            step_size,
            current_step: 0,
        }
    }
}

impl LRScheduler for StepScheduler {
    fn get_lr(&self) -> f32 {
        let num_decays = self.current_step / self.step_size;
        self.base_lr * self.gamma.powi(num_decays as i32)
    }

    fn step(&mut self, step: usize) {
        self.current_step = step;
    }
}

/// 余弦退火调度器
#[derive(Debug, Clone)]
pub struct CosineAnnealingScheduler {
    pub base_lr: f32,
    pub min_lr: f32,
    pub total_steps: usize,
    pub current_step: usize,
}

impl CosineAnnealingScheduler {
    pub fn new(base_lr: f32, min_lr: f32, total_steps: usize) -> Self {
        Self {
            base_lr,
            min_lr,
            total_steps,
            current_step: 0,
        }
    }
}

impl LRScheduler for CosineAnnealingScheduler {
    fn get_lr(&self) -> f32 {
        let progress = self.current_step as f32 / self.total_steps as f32;
        self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + (progress * std::f32::consts::PI).cos())
    }

    fn step(&mut self, step: usize) {
        self.current_step = step.min(self.total_steps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_warmup_scheduler() {
        let mut scheduler = WarmupScheduler::new(0.001, 1000);

        // Warmup 阶段
        scheduler.step(0);
        assert_relative_eq!(scheduler.get_lr(), 0.000001, epsilon = 1e-5);

        scheduler.step(500);
        assert_relative_eq!(scheduler.get_lr(), 0.0005, epsilon = 1e-5);

        scheduler.step(1000);
        assert_relative_eq!(scheduler.get_lr(), 0.001, epsilon = 1e-5);

        scheduler.step(2000);
        assert_relative_eq!(scheduler.get_lr(), 0.001, epsilon = 1e-5);
    }

    #[test]
    fn test_warmup_decay_scheduler() {
        let mut scheduler = WarmupDecayScheduler::new(0.001, 1e-5, 1000, 10000);

        // 初始 warmup
        scheduler.step(0);
        assert!(scheduler.get_lr() < 0.001);

        // warmup 结束（step=999 时，内部 step+1=1000，刚好达到 base_lr）
        scheduler.step(999);
        assert_relative_eq!(scheduler.get_lr(), 0.001, epsilon = 1e-4);

        // decay 阶段
        scheduler.step(5000);
        let lr_mid = scheduler.get_lr();
        assert!(lr_mid < 0.001);
        assert!(lr_mid > 1e-5);

        // 接近结束
        scheduler.step(9999);
        assert!(scheduler.get_lr() <= 1e-5 + 1e-4);
    }

    #[test]
    fn test_inverse_sqrt_scheduler() {
        let mut scheduler = InverseSquareRootScheduler::new(512, 4000);

        // 初始阶段
        let lr0 = scheduler.get_lr(0);
        scheduler.step(100);
        let lr1 = scheduler.get_lr(100);

        // warmup 阶段：逆平方根公式在早期是增长的
        assert!(lr1 > lr0, "lr1={} should be > lr0={}", lr1, lr0);

        // 过了 warmup 后应该衰减
        scheduler.step(5000);
        let lr_decay = scheduler.get_lr(5000);

        scheduler.step(10000);
        let lr_later = scheduler.get_lr(10000);
        assert!(lr_later < lr_decay, "lr_later={} should be < lr_decay={}", lr_later, lr_decay);
    }

    #[test]
    fn test_cosine_annealing() {
        let mut scheduler = CosineAnnealingScheduler::new(0.001, 1e-5, 1000);

        scheduler.step(0);
        assert_relative_eq!(scheduler.get_lr(), 0.001, epsilon = 1e-6);

        scheduler.step(500);
        let lr_mid = scheduler.get_lr();
        assert!(lr_mid < 0.001);
        assert!(lr_mid > 1e-5);

        scheduler.step(1000);
        assert_relative_eq!(scheduler.get_lr(), 1e-5, epsilon = 1e-6);
    }

    #[test]
    fn test_warmup_decay_cosine() {
        // 测试 Warmup + Cosine Decay 的组合
        let mut scheduler = WarmupDecayScheduler::new(0.001, 1e-5, 100, 1000);

        // Warmup 阶段：线性增长
        scheduler.step(0);
        let lr_start = scheduler.get_lr();
        assert!(lr_start < 0.001);

        scheduler.step(99);
        let lr_warmup_end = scheduler.get_lr();
        assert!(lr_warmup_end > 0.0009); // 接近 base_lr

        // Cosine decay 阶段
        scheduler.step(500);
        let lr_decay = scheduler.get_lr();
        assert!(lr_decay < 0.001);
        assert!(lr_decay >= 1e-5);
    }
}
