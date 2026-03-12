//! 训练系统模块

mod loss;
mod optimizer;
mod scheduler;
mod trainer;
mod grad_utils;
mod amp;
mod checkpoint;

pub use loss::{CrossEntropyLoss, Loss, MSELoss, BCELoss};
pub use optimizer::{Optimizer, SGD, Adam, AdamW};
pub use scheduler::{LRScheduler, WarmupScheduler, WarmupDecayScheduler, InverseSquareRootScheduler, StepScheduler, CosineAnnealingScheduler};
pub use trainer::{Trainer, TrainingConfig};
pub use grad_utils::{GradientClipper, GradientClipMode, compute_grad_norm, has_gradient_explosion, has_gradient_vanishing};
pub use amp::{AmpTrainer, AmpConfig, LossScaler, to_fp16, to_fp32};
pub use checkpoint::{
    CheckpointManager, CheckpointConfig, CheckpointStrategy, CheckpointStats,
    CheckpointableLayer, get_or_recompute_activation, forward_through_decoder_stack,
};
