//! 训练器模块
//!
//! 提供完整的训练循环功能

use crate::tensor::Tensor;
use crate::transformer::{TransformerModel, TransformerConfig};
use crate::training::{Loss, CrossEntropyLoss, Optimizer};
use crate::training::grad_utils::GradientClipper;

/// 训练配置
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub batch_size: usize,
    pub seq_len: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    /// 梯度裁剪阈值（max_norm）
    pub gradient_clip: f32,
    /// 是否启用梯度裁剪
    pub use_gradient_clip: bool,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            batch_size: 32,
            seq_len: 128,
            learning_rate: 3e-4,
            weight_decay: 0.1,
            gradient_clip: 1.0,
            use_gradient_clip: true,
            warmup_steps: 1000,
            total_steps: 10000,
        }
    }
}

/// 训练器
pub struct Trainer {
    pub model: TransformerModel,
    pub config: TrainingConfig,
    pub step: usize,
}

impl Trainer {
    pub fn new(model: TransformerModel, config: TrainingConfig) -> Self {
        Self {
            model,
            config,
            step: 0,
        }
    }

    /// 创建训练用的模型（参数需要梯度）
    pub fn create_trainable_model(config: &TransformerConfig) -> TransformerModel {
        TransformerModel::new(config.clone())
    }

    /// 训练一步（简化版本：仅更新输出层）
    ///
    /// # 参数
    /// * `inputs` - 输入 token IDs，形状 (batch, seq_len)
    /// * `targets` - 目标 token IDs，形状 (batch, seq_len)
    /// * `optimizer` - 优化器
    ///
    /// # 返回
    /// 损失值
    pub fn train_step(
        &mut self,
        inputs: &Tensor,
        targets: &Tensor,
        optimizer: &mut dyn Optimizer,
    ) -> f32 {
        let seq_len = inputs.shape()[1];

        // 前向传播
        let causal_mask = self.model.create_causal_mask(seq_len);
        let logits = self.model.forward(inputs, None, Some(&causal_mask));

        // 计算损失
        let loss_fn = CrossEntropyLoss::new();
        let loss = loss_fn.forward(&logits, targets);

        // 计算损失对 logits 的梯度
        let grad_logits = loss_fn.backward(&logits, targets);

        // 反向传播通过输出层
        if let Some(ref output_proj) = self.model.output_projection {
            // 获取最后一个 decoder 块的输出
            let last_hidden = self.get_last_hidden_state(inputs, &causal_mask);

            // 计算输出层的梯度
            let (grad_weight, grad_bias, _grad_input) = grad_utils::linear_backward(
                &last_hidden,
                &grad_logits,
                output_proj,
            );

            // 更新输出层参数
            self.update_output_layer(&grad_weight, grad_bias.as_ref(), optimizer);
        }

        self.step += 1;
        loss
    }

    /// 完整的训练步（更新所有参数）
    ///
    /// 使用简化策略：只计算输出层梯度，然后通过近似方式更新其他层
    pub fn train_step_full(
        &mut self,
        inputs: &Tensor,
        targets: &Tensor,
        optimizer: &mut dyn Optimizer,
    ) -> f32 {
        let seq_len = inputs.shape()[1];
        let _batch_size = inputs.shape()[0];

        // 1. 前向传播（缓存中间状态）
        let causal_mask = self.model.create_causal_mask(seq_len);
        let logits = self.model.forward_with_cache(inputs, Some(&causal_mask));

        // 2. 计算损失
        let loss_fn = CrossEntropyLoss::new();
        let loss = loss_fn.forward(&logits, targets);

        // 3. 计算损失对 logits 的梯度
        let grad_logits = loss_fn.backward(&logits, targets);

        // 4. 反向传播
        self.model.backward(&grad_logits, &causal_mask);

        // 5. 梯度裁剪
        if self.config.use_gradient_clip {
            self.clip_gradients();
        }

        // 6. 收集所有参数和梯度
        let (mut params, grads_vec) = self.model.get_params_and_grads_v2();
        let grads: Vec<&Tensor> = grads_vec.iter().collect();

        // 7. 优化器 step
        optimizer.step(&mut params, &grads);

        // 8. 清零梯度
        optimizer.zero_grad(&mut params);

        self.step += 1;
        loss
    }

    /// 梯度裁剪
    pub fn clip_gradients(&mut self) {
        let mut params = self.model.get_all_params_mut();
        let clipper = GradientClipper::new_norm(self.config.gradient_clip);
        clipper.clip(&mut params);
    }

    /// 获取最后一层的隐藏状态（用于反向传播）
    fn get_last_hidden_state(&self, inputs: &Tensor, causal_mask: &Tensor) -> Tensor {
        // Token Embedding
        let token_emb = self.model.token_embedding.as_ref().unwrap();
        let mut x = token_emb.forward(inputs);

        // RoPE（如果有）
        if let Some(rope) = &self.model.rope {
            x = rope.forward(&x);
        }

        // 通过所有 decoder 层，但不包括最后的输出投影
        if let Some(ref decoder_only) = self.model.decoder_only {
            x = decoder_only.forward(&x, Some(causal_mask));
        }

        // 最终归一化
        if let Some(ref norm) = self.model.final_norm {
            x = norm.forward(&x);
        }

        x
    }

    /// 更新输出层参数
    fn update_output_layer(
        &mut self,
        grad_weight: &Tensor,
        grad_bias: Option<&Tensor>,
        optimizer: &mut dyn Optimizer,
    ) {
        if let Some(ref mut output_proj) = self.model.output_projection {
            // 设置梯度
            output_proj.weight.requires_grad = true;
            output_proj.weight.grad = Some(grad_weight.data.clone());

            if let Some(ref mut bias) = output_proj.bias {
                if let Some(grad_b) = grad_bias {
                    bias.requires_grad = true;
                    bias.grad = Some(grad_b.data.clone());
                }
            }

            // 收集参数和梯度
            let mut params: Vec<&mut Tensor> = vec![&mut output_proj.weight];
            let mut grads: Vec<&Tensor> = vec![&grad_weight];

            if let Some(ref mut bias) = output_proj.bias {
                if let Some(grad_b) = grad_bias {
                    params.push(&mut *bias);
                    grads.push(grad_b);
                }
            }

            // 梯度裁剪
            if self.config.use_gradient_clip {
                let clipper = GradientClipper::new_norm(self.config.gradient_clip);
                clipper.clip(&mut params);
            }

            // 优化器 step
            optimizer.step(&mut params, &grads);
        }
    }

    /// 获取学习率（带 warmup）
    pub fn get_lr_with_warmup(base_lr: f32, warmup_steps: usize, step: usize) -> f32 {
        if step < warmup_steps {
            base_lr * (step + 1) as f32 / warmup_steps as f32
        } else {
            base_lr
        }
    }
}

/// 简化的梯度计算辅助函数
pub mod grad_utils {
    use crate::tensor::Tensor;
    use crate::nn::Linear;

    /// 计算 Linear 层的梯度
    ///
    /// # 参数
    /// * `input` - 输入 (batch, seq_len, in_features)
    /// * `grad_output` - 输出梯度 (batch, seq_len, out_features)
    /// * `linear` - Linear 层
    ///
    /// # 返回
    /// (grad_weight, grad_bias, grad_input)
    pub fn linear_backward(
        input: &Tensor,
        grad_output: &Tensor,
        linear: &Linear,
    ) -> (Tensor, Option<Tensor>, Tensor) {
        let input_shape = input.shape();
        let grad_shape = grad_output.shape();

        let (batch, seq_len, in_features) = (input_shape[0], input_shape[1], input_shape[2]);
        let out_features = grad_shape[2];

        // grad_weight = grad_output.T @ input
        // 重塑为 2D: (batch * seq_len, out_features) @ (batch * seq_len, in_features)
        let grad_out_2d = grad_output.reshape(vec![batch * seq_len, out_features]);
        let input_2d = input.reshape(vec![batch * seq_len, in_features]);

        let mut grad_weight_data = vec![0.0_f32; out_features * in_features];
        for i in 0..out_features {
            for j in 0..in_features {
                let mut sum = 0.0;
                for b in 0..batch * seq_len {
                    sum += grad_out_2d.data[[b, i]] * input_2d.data[[b, j]];
                }
                grad_weight_data[i * in_features + j] = sum / (batch * seq_len) as f32;
            }
        }

        let grad_weight = Tensor::from_vec(grad_weight_data, input.dtype)
            .reshape(vec![out_features, in_features]);

        // grad_bias = sum(grad_output, dim=0)
        let grad_bias = if linear.bias.is_some() {
            let mut bias_grad = vec![0.0_f32; out_features];
            for b in 0..batch {
                for s in 0..seq_len {
                    for i in 0..out_features {
                        bias_grad[i] += grad_output.data[[b, s, i]];
                    }
                }
            }
            Some(Tensor::from_vec(bias_grad, input.dtype)
                .reshape(vec![out_features]))
        } else {
            None
        };

        // grad_input = grad_output @ weight
        let mut grad_input_data = vec![0.0_f32; batch * seq_len * in_features];
        for b in 0..batch * seq_len {
            for j in 0..in_features {
                let mut sum = 0.0;
                for i in 0..out_features {
                    sum += grad_out_2d.data[[b, i]] * linear.weight.data[[i, j]];
                }
                grad_input_data[b * in_features + j] = sum;
            }
        }

        let grad_input = Tensor::from_vec(grad_input_data, input.dtype)
            .reshape(vec![batch, seq_len, in_features]);

        (grad_weight, grad_bias, grad_input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trainer_creation() {
        let config = TransformerConfig::decoder_only(100, 64, 4)
            .with_layers(0, 2);
        let model = TransformerModel::new(config);
        let trainer = Trainer::new(model, TrainingConfig::default());

        assert_eq!(trainer.step, 0);
    }

    #[test]
    fn test_grad_utils() {
        use crate::tensor::{Tensor, Dtype};
        use crate::nn::Linear;

        // 创建测试数据
        let input = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Dtype::F32)
            .reshape(vec![2, 1, 3]);
        let grad_output = Tensor::from_vec(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6], Dtype::F32)
            .reshape(vec![2, 1, 3]);
        let linear = Linear::new(3, 3, true, Dtype::F32);

        let (grad_w, grad_b, grad_i) = grad_utils::linear_backward(&input, &grad_output, &linear);

        assert_eq!(grad_w.shape(), vec![3, 3]);
        assert_eq!(grad_i.shape(), vec![2, 1, 3]);
        assert!(grad_b.is_some());
        assert_eq!(grad_b.unwrap().shape(), vec![3]);
    }

    #[test]
    fn test_gradient_clip() {
        use crate::tensor::Tensor;
        use crate::tensor::Dtype;
        use crate::training::grad_utils::compute_grad_norm;
        use ndarray::ArrayD;

        let mut param = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
        param.requires_grad = true;
        let mut grad_data = ArrayD::<f32>::zeros(ndarray::IxDyn(&[3]));
        grad_data[0] = 10.0;
        grad_data[1] = 20.0;
        grad_data[2] = 30.0;
        param.grad = Some(grad_data);

        // 使用 GradientClipper 进行裁剪
        let clipper = GradientClipper::new_norm(1.0);
        let mut params = [&mut param];
        let norm = clipper.clip(&mut params);

        assert!(norm > 1.0); // 原始范数应该大于 1

        // 验证裁剪后范数 <= 1
        let clipped_norm = compute_grad_norm(&[&param]);
        assert!(clipped_norm <= 1.0 + 1e-5);
    }

    #[test]
    fn test_lr_warmup() {
        // step 0: lr = base_lr * 1/warmup_steps
        let lr = Trainer::get_lr_with_warmup(0.001, 100, 0);
        assert!((lr - 0.00001).abs() < 1e-7);

        // step 49: lr = base_lr * 50/100 = 0.0005
        let lr = Trainer::get_lr_with_warmup(0.001, 100, 49);
        assert!((lr - 0.0005).abs() < 1e-6);

        // step 99: lr = base_lr * 100/100 = base_lr
        let lr = Trainer::get_lr_with_warmup(0.001, 100, 99);
        assert!((lr - 0.001).abs() < 1e-6);

        // step >= warmup_steps: lr = base_lr
        let lr = Trainer::get_lr_with_warmup(0.001, 100, 100);
        assert!((lr - 0.001).abs() < 1e-6);
    }
}
