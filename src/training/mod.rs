//! 训练系统模块

mod loss;
mod optimizer;
mod scheduler;
mod trainer;

pub use loss::{CrossEntropyLoss, Loss, MSELoss, BCELoss};
pub use optimizer::{Optimizer, SGD, Adam, AdamW};
pub use scheduler::{LRScheduler, WarmupScheduler, WarmupDecayScheduler, InverseSquareRootScheduler, StepScheduler, CosineAnnealingScheduler};
pub use trainer::{Trainer, TrainingConfig, grad_utils};
