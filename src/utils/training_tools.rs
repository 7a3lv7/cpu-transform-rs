//! 训练工具和监控模块
//!
//! 提供训练进度跟踪、指标记录、检查点保存等功能

use std::io::Write;
use std::time::{Duration, Instant};

/// 训练指标记录
#[derive(Debug, Clone)]
pub struct MetricRecord {
    /// 步骤数
    pub step: usize,
    /// 损失值
    pub loss: f32,
    /// 梯度范数
    pub grad_norm: f32,
    /// 学习率
    pub learning_rate: f32,
    /// 时间戳（秒）
    pub timestamp: f64,
}

/// 训练进度跟踪器
pub struct TrainingProgress {
    /// 总步数
    pub total_steps: usize,
    /// 当前步数
    pub current_step: usize,
    /// 当前 epoch
    pub current_epoch: usize,
    /// 总 epoch 数
    pub total_epochs: usize,
    /// 开始时间
    pub start_time: Option<Instant>,
    /// 指标历史记录
    pub metrics: Vec<MetricRecord>,
    /// 日志级别
    pub log_level: LogLevel,
}

/// 日志级别
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd)]
pub enum LogLevel {
    Silent = 0,
    Error = 1,
    Warning = 2,
    Info = 3,
    Debug = 4,
}

impl TrainingProgress {
    /// 创建新的进度跟踪器
    pub fn new(total_steps: usize, total_epochs: usize) -> Self {
        Self {
            total_steps,
            current_step: 0,
            current_epoch: 0,
            total_epochs,
            start_time: None,
            metrics: Vec::with_capacity(total_steps / 10),
            log_level: LogLevel::Info,
        }
    }

    /// 开始训练
    pub fn start(&mut self) {
        self.start_time = Some(Instant::now());
    }

    /// 记录一步训练
    pub fn record_step(&mut self, loss: f32, grad_norm: f32, lr: f32) {
        self.current_step += 1;
        let timestamp = self.start_time
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);

        self.metrics.push(MetricRecord {
            step: self.current_step,
            loss,
            grad_norm,
            learning_rate: lr,
            timestamp,
        });
    }

    /// 更新 epoch
    pub fn next_epoch(&mut self) {
        self.current_epoch += 1;
    }

    /// 获取进度百分比
    pub fn progress_percent(&self) -> f32 {
        if self.total_steps == 0 {
            return 0.0;
        }
        (self.current_step as f32 / self.total_steps as f32) * 100.0
    }

    /// 获取剩余时间估计
    pub fn eta(&self) -> Option<Duration> {
        self.start_time?;

        if self.current_step == 0 {
            return None;
        }

        let elapsed = self.start_time.unwrap().elapsed();
        let avg_time_per_step = elapsed.as_secs_f64() / self.current_step as f64;
        let remaining_steps = self.total_steps.saturating_sub(self.current_step);

        Some(Duration::from_secs_f64(avg_time_per_step * remaining_steps as f64))
    }

    /// 格式化剩余时间
    pub fn format_eta(&self) -> String {
        match self.eta() {
            Some(eta) => {
                let secs = eta.as_secs();
                let hours = secs / 3600;
                let mins = (secs % 3600) / 60;
                let secs = secs % 60;
                format!("{}h {}m {}s", hours, mins, secs)
            }
            None => "Unknown".to_string(),
        }
    }

    /// 打印训练进度
    pub fn print_status(&self) {
        if self.log_level < LogLevel::Info {
            return;
        }

        let loss = self.metrics.last().map(|m| m.loss).unwrap_or(0.0);
        let lr = self.metrics.last().map(|m| m.learning_rate).unwrap_or(0.0);

        println!(
            "[Epoch {}/{}][Step {}/{}] Loss: {:.4} | LR: {:.6} | ETA: {} | Progress: {:.1}%",
            self.current_epoch + 1,
            self.total_epochs,
            self.current_step,
            self.total_steps,
            loss,
            lr,
            self.format_eta(),
            self.progress_percent()
        );
    }

    /// 获取平均损失
    pub fn average_loss(&self, window: usize) -> f32 {
        if self.metrics.is_empty() {
            return 0.0;
        }

        let start = self.metrics.len().saturating_sub(window);
        let sum: f32 = self.metrics[start..].iter().map(|m| m.loss).sum();
        sum / (self.metrics.len() - start) as f32
    }

    /// 获取训练速度（步/秒）
    pub fn steps_per_second(&self) -> f32 {
        if let Some(start_time) = self.start_time {
            let elapsed = start_time.elapsed().as_secs_f64();
            if elapsed == 0.0 {
                return 0.0;
            }
            (self.current_step as f64 / elapsed) as f32
        } else {
            0.0
        }
    }
}

/// 训练历史管理器
pub struct TrainingHistory {
    /// 损失历史
    pub train_loss: Vec<f32>,
    /// 验证损失历史
    pub val_loss: Vec<f32>,
    /// 验证指标历史
    pub val_metrics: Vec<ValidationMetrics>,
    /// 最佳验证损失
    pub best_val_loss: Option<f32>,
    /// 改进计数（用于 early stopping）
    pub patience_counter: usize,
}

/// 验证指标
#[derive(Debug, Clone)]
pub struct ValidationMetrics {
    pub loss: f32,
    pub accuracy: Option<f32>,
    pub perplexity: Option<f32>,
}

impl TrainingHistory {
    /// 创建新的历史管理器
    pub fn new() -> Self {
        Self {
            train_loss: Vec::new(),
            val_loss: Vec::new(),
            val_metrics: Vec::new(),
            best_val_loss: None,
            patience_counter: 0,
        }
    }

    /// 记录训练损失
    pub fn record_train_loss(&mut self, loss: f32) {
        self.train_loss.push(loss);
    }

    /// 记录验证结果
    pub fn record_validation(
        &mut self,
        loss: f32,
        accuracy: Option<f32>,
        patience: usize,
    ) -> bool {
        self.val_loss.push(loss);
        self.val_metrics.push(ValidationMetrics {
            loss,
            accuracy,
            perplexity: accuracy.map(|_| loss.exp()),
        });

        // 检查是否有改进
        let improved = self.best_val_loss.map_or(true, |best| loss < best);
        if improved {
            self.best_val_loss = Some(loss);
            self.patience_counter = 0;
        } else {
            self.patience_counter += 1;
        }

        // 返回是否需要 early stopping
        self.patience_counter >= patience
    }

    /// 获取训练曲线数据
    pub fn get_training_curve(&self) -> Vec<(usize, f32)> {
        self.train_loss
            .iter()
            .enumerate()
            .map(|(i, &l)| (i + 1, l))
            .collect()
    }

    /// 获取验证曲线数据
    pub fn get_validation_curve(&self) -> Vec<(usize, f32)> {
        self.val_loss
            .iter()
            .enumerate()
            .map(|(i, &l)| (i + 1, l))
            .collect()
    }
}

impl Default for TrainingHistory {
    fn default() -> Self {
        Self::new()
    }
}

/// 检查点管理器
pub struct CheckpointManager {
    /// 保存目录
    pub save_dir: String,
    /// 保存间隔
    pub save_interval: usize,
    /// 最大保存数量
    pub max_checkpoints: usize,
    /// 已保存的检查点列表
    pub saved_checkpoints: Vec<String>,
}

impl CheckpointManager {
    /// 创建新的检查点管理器
    pub fn new(save_dir: &str, save_interval: usize, max_checkpoints: usize) -> Self {
        // 创建保存目录（如果不存在）
        std::fs::create_dir_all(save_dir).ok();

        Self {
            save_dir: save_dir.to_string(),
            save_interval,
            max_checkpoints,
            saved_checkpoints: Vec::new(),
        }
    }

    /// 检查是否需要保存
    pub fn should_save(&self, step: usize) -> bool {
        step > 0 && step % self.save_interval == 0
    }

    /// 保存检查点
    pub fn save_checkpoint(
        &mut self,
        model: &crate::transformer::TransformerModel,
        step: usize,
        loss: f32,
    ) -> Result<(), std::io::Error> {
        let filename = format!("{}/checkpoint_step_{}_loss_{:.4}.bin", self.save_dir, step, loss);

        model.save(&filename).map_err(|e| {
            std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
        })?;

        self.saved_checkpoints.push(filename.clone());

        // 清理旧检查点
        while self.saved_checkpoints.len() > self.max_checkpoints {
            let old = self.saved_checkpoints.remove(0);
            std::fs::remove_file(old).ok();
        }

        Ok(())
    }

    /// 获取最佳检查点
    pub fn get_best_checkpoint(&self) -> Option<&String> {
        self.saved_checkpoints.last()
    }

    /// 加载最新检查点
    pub fn load_latest(
        &self,
    ) -> Result<crate::transformer::TransformerModel, crate::utils::serialize::SerializeError> {
        if let Some(checkpoint) = self.saved_checkpoints.last() {
            crate::transformer::TransformerModel::load(checkpoint)
        } else {
            Err(crate::utils::serialize::SerializeError::InvalidFormat(
                "No checkpoints available".to_string(),
            ))
        }
    }
}

/// 日志记录器
pub struct TrainingLogger {
    /// 日志文件路径
    pub log_file: Option<String>,
    /// 日志级别
    pub level: LogLevel,
}

impl TrainingLogger {
    /// 创建新的日志记录器
    pub fn new(log_file: Option<&str>) -> Self {
        Self {
            log_file: log_file.map(String::from),
            level: LogLevel::Info,
        }
    }

    /// 设置日志级别
    pub fn with_level(mut self, level: LogLevel) -> Self {
        self.level = level;
        self
    }

    /// 记录日志
    pub fn log(&self, level: LogLevel, message: &str) {
        if level > self.level {
            return;
        }

        let level_str = match level {
            LogLevel::Silent => return,
            LogLevel::Error => "ERROR",
            LogLevel::Warning => "WARN",
            LogLevel::Info => "INFO",
            LogLevel::Debug => "DEBUG",
        };

        let log_line = format!("[{}] {}", level_str, message);

        // 输出到控制台
        println!("{}", log_line);

        // 写入文件
        if let Some(ref path) = self.log_file {
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                writeln!(file, "{}", log_line).ok();
            }
        }
    }

    /// 记录训练进度
    pub fn log_progress(
        &self,
        epoch: usize,
        step: usize,
        total_steps: usize,
        loss: f32,
        lr: f32,
    ) {
        let msg = format!(
            "Epoch [{}/{}], Step [{}/{}], Loss: {:.4}, LR: {:.6}",
            epoch, total_steps, step, total_steps, loss, lr
        );
        self.log(LogLevel::Info, &msg);
    }
}

impl Default for TrainingLogger {
    fn default() -> Self {
        Self::new(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_training_progress() {
        let mut progress = TrainingProgress::new(1000, 10);
        progress.start();

        for i in 0..100 {
            progress.record_step(1.0 - i as f32 / 100.0, 0.5, 0.001);
        }

        assert_eq!(progress.current_step, 100);
        assert_relative_eq!(progress.progress_percent(), 10.0, epsilon = 0.1);
        assert!(progress.steps_per_second() > 0.0);
    }

    #[test]
    fn test_average_loss() {
        let mut progress = TrainingProgress::new(100, 1);

        for i in 0..10 {
            progress.record_step(i as f32, 0.0, 0.0);
        }

        let avg = progress.average_loss(5);
        assert_relative_eq!(avg, 7.0, epsilon = 0.1);
    }

    #[test]
    fn test_training_history() {
        let mut history = TrainingHistory::new();

        history.record_train_loss(1.0);
        history.record_train_loss(0.8);
        history.record_train_loss(0.6);

        let should_stop = history.record_validation(0.5, Some(0.8), 3);
        assert!(!should_stop);
        assert_eq!(history.best_val_loss, Some(0.5));

        let should_stop = history.record_validation(0.6, Some(0.75), 3);
        assert!(!should_stop);

        let should_stop = history.record_validation(0.7, Some(0.7), 3);
        assert!(!should_stop);

        let should_stop = history.record_validation(0.8, Some(0.65), 3);
        assert!(should_stop);
    }

    #[test]
    fn test_checkpoint_manager() {
        let temp_dir = "/tmp/test_checkpoints";
        let mut manager = CheckpointManager::new(temp_dir, 10, 3);

        assert!(manager.should_save(10));
        assert!(!manager.should_save(15));
        assert!(manager.should_save(20));
    }
}
