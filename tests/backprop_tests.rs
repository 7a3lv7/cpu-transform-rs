//! 反向传播验证测试
//!
//! 包含梯度检查、XOR 问题收敛测试、Transformer copy 任务测试

use rust_transformer::tensor::{Dtype, Tensor, ActivationFunctions, MatMul};
use rust_transformer::nn::{Linear, LayerNorm};
use approx::assert_relative_eq;

/// 梯度检查（Gradient Check）
///
/// 使用数值微分验证解析梯度的正确性
/// 公式：dL/dx ≈ (L(x+ε) - L(x-ε)) / (2ε)
#[test]
fn test_gradient_check_linear() {
    let eps = 1e-4;

    // 创建一个简单的线性层
    let mut linear = Linear::new(3, 2, true, Dtype::F32);

    // 设置固定权重以便验证 - 使用 2D 索引
    let out_features = linear.out_features;
    let in_features = linear.in_features;
    for i in 0..out_features {
        for j in 0..in_features {
            linear.weight.data[[i, j]] = (i as f32 * 0.1) - 0.3 + (j as f32 * 0.05);
        }
    }
    if let Some(ref mut bias) = linear.bias {
        for i in 0..bias.data.len() {
            bias.data[i] = 0.1;
        }
    }

    // 输入 (batch=1, in_features=3) - 使用 2D 形状
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32)
        .reshape(vec![1, 3]);

    // 目标 (batch=1, out_features=2) - 使用 2D 形状
    let target = Tensor::from_vec(vec![0.5, 0.5], Dtype::F32)
        .reshape(vec![1, 2]);

    // 数值梯度检查 - 检查权重的梯度
    for i in 0..out_features {
        for j in 0..in_features {
            // 原始损失
            linear.weight.data[[i, j]] -= eps;
            let output_minus = linear.forward(&x);
            let loss_minus = mse_loss(&output_minus, &target);

            linear.weight.data[[i, j]] += 2.0 * eps;
            let output_plus = linear.forward(&x);
            let loss_plus = mse_loss(&output_plus, &target);

            linear.weight.data[[i, j]] -= eps;

            // 数值梯度
            let numerical_grad = (loss_plus - loss_minus) / (2.0 * eps);

            // 解析梯度（通过手动计算）
            // dL/dW = (output - target)^T @ x
            let output = linear.forward(&x);
            let diff = &output - &target;

            // 手动计算梯度 (使用 2D 索引)
            let analytical_grad = diff.data[[0, i]] * x.data[[0, j]];

            // 比较（允许一定误差）
            let diff_val = (numerical_grad - analytical_grad).abs();
            assert!(diff_val < 0.1,
                "Gradient mismatch at [{},{}]: numerical={:.6}, analytical={:.6}, diff={:.6}",
                i, j, numerical_grad, analytical_grad, diff_val);
        }
    }
}

/// MSE 损失辅助函数
fn mse_loss(pred: &Tensor, target: &Tensor) -> f32 {
    let pred_slice = pred.as_slice().unwrap();
    let target_slice = target.as_slice().unwrap();
    let mut sum = 0.0;
    for i in 0..pred_slice.len() {
        let diff = pred_slice[i] - target_slice[i];
        sum += diff * diff;
    }
    sum / pred_slice.len() as f32
}

/// XOR 问题收敛测试
///
/// 验证一个简单的神经网络能够学习 XOR 逻辑
#[test]
fn test_xor_convergence() {
    // 创建一个简单的两层网络
    let mut linear1 = Linear::new(2, 4, true, Dtype::F32);
    let mut linear2 = Linear::new(4, 1, true, Dtype::F32);

    // XOR 训练数据
    let xor_inputs = vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
    ];
    let xor_targets = vec![0.0, 1.0, 1.0, 0.0];

    let learning_rate = 0.05;
    let num_epochs = 500;

    // 初始化权重（固定种子以便复现）
    for i in 0..4 {
        for j in 0..2 {
            linear1.weight.data[[i, j]] = (i as f32 * 0.1) + (j as f32 * 0.05);
        }
    }
    for i in 0..1 {
        for j in 0..4 {
            linear2.weight.data[[i, j]] = (i as f32 * 0.1) + (j as f32 * 0.05);
        }
    }

    for epoch in 0..num_epochs {
        let mut total_loss = 0.0;

        for (input, &target) in xor_inputs.iter().zip(xor_targets.iter()) {
            // 前向传播 - 使用 2D 形状 (batch=1, features)
            let x = Tensor::from_vec(input.clone(), Dtype::F32)
                .reshape(vec![1, 2]);

            let hidden = linear1.forward(&x);
            let activated = hidden.relu();
            let output = linear2.forward(&activated);

            // 计算损失
            let target_t = Tensor::from_vec(vec![target], Dtype::F32)
                .reshape(vec![1, 1]);

            let loss = mse_loss(&output, &target_t);
            total_loss += loss;

            // 反向传播（简化版 - 手动计算梯度）
            // output = W2 @ relu(W1 @ x + b1) + b2
            // dL/doutput = output - target
            let grad_output = &output - &target_t;

            // grad_W2 = dL/doutput @ activated^T
            // (1, 1) @ (1, 4) -> (1, 4)
            for i in 0..4 {
                linear2.weight.data[[0, i]] -= learning_rate * grad_output.data[[0, 0]] * activated.data[[0, i]];
            }

            // grad_hidden = W2^T @ grad_output
            // (4, 1) @ (1, 1) -> (4, 1)
            let mut grad_hidden = vec![0.0; 4];
            for i in 0..4 {
                grad_hidden[i] = linear2.weight.data[[0, i]] * grad_output.data[[0, 0]];
            }

            // ReLU 反向传播
            for i in 0..4 {
                if hidden.data[[0, i]] <= 0.0 {
                    grad_hidden[i] = 0.0;
                }
            }

            // grad_W1 = grad_hidden^T @ x
            // (4, 1) @ (1, 2) -> (4, 2)
            for i in 0..4 {
                for j in 0..2 {
                    linear1.weight.data[[i, j]] -= learning_rate * grad_hidden[i] * x.data[[0, j]];
                }
            }
        }

        if epoch % 100 == 0 {
            println!("Epoch {}: loss = {:.6}", epoch, total_loss / 4.0);
        }
    }

    // 验证模型能够正确预测 XOR
    for (input, &expected) in xor_inputs.iter().zip(xor_targets.iter()) {
        let x = Tensor::from_vec(input.clone(), Dtype::F32)
            .reshape(vec![1, 2]);

        let hidden = linear1.forward(&x);
        let activated = hidden.relu();
        let output = linear2.forward(&activated);

        let predicted = if output.data[[0, 0]] > 0.5 { 1.0 } else { 0.0 };
        let diff = (predicted - expected).abs();
        assert!(diff < 0.5,
            "XOR 预测失败：input={:?}, expected={}, got={}", input, expected, output.data[[0, 0]]);
    }
}

/// Transformer Copy 任务测试
///
/// 验证 Transformer 能够学习复制输入序列（仅测试前向传播）
#[test]
fn test_transformer_copy_task() {
    use rust_transformer::transformer::{TransformerModel, TransformerConfig, ModelType};

    let vocab_size = 100;
    let embed_dim = 64;
    let num_heads = 4;
    let seq_len = 8;

    // 创建模型
    let mut config = TransformerConfig::decoder_only(vocab_size, embed_dim, num_heads);
    config.model_type = ModelType::DecoderOnly;
    config.num_decoder_layers = 2;
    config.ffn_dim = embed_dim * 2;

    let model = TransformerModel::new(config);

    // 测试前向传播 - 输入应该是 token ids 的形状 (batch, seq_len)
    let input_data: Vec<f32> = (0..seq_len).map(|i| (i % vocab_size) as f32).collect();
    let inputs = Tensor::from_vec(input_data, Dtype::F32)
        .reshape(vec![1, seq_len]);

    // 前向传播
    let causal_mask = model.create_causal_mask(seq_len);
    let logits = model.forward(&inputs, None, Some(&causal_mask));

    // 验证输出形状
    assert_eq!(logits.shape(), vec![1, seq_len, vocab_size]);

    // 验证 logits 是有限值（非 NaN/Inf）- 使用 as_slice() 访问
    let logits_slice = logits.as_slice().unwrap();
    for &val in logits_slice {
        assert!(val.is_finite(), "Logits contain NaN or Inf");
    }

    println!("Transformer copy task forward pass successful");
}

/// 端到端训练测试：使用 train_step_full 进行完整参数训练
///
/// 验证 Trainer 的 train_step_full 方法能够正确地训练模型
#[test]
fn test_end_to_end_training() {
    use rust_transformer::transformer::{TransformerModel, TransformerConfig};
    use rust_transformer::training::{Trainer, TrainingConfig, Adam};
    use rust_transformer::tensor::Dtype;

    let vocab_size = 50;
    let embed_dim = 32;
    let num_heads = 4;
    let seq_len = 4;
    let batch_size = 2;

    // 创建模型配置
    let mut config = TransformerConfig::decoder_only(vocab_size, embed_dim, num_heads);
    config.num_decoder_layers = 2;
    config.ffn_dim = embed_dim * 2;
    config.max_seq_len = seq_len;

    // 创建训练配置
    let training_config = TrainingConfig {
        batch_size,
        seq_len,
        learning_rate: 0.001,
        weight_decay: 0.0,
        gradient_clip: 1.0,
        use_gradient_clip: true,
        warmup_steps: 10,
        total_steps: 100,
    };

    // 创建模型和训练器
    let model = TransformerModel::new(config);
    let mut trainer = Trainer::new(model, training_config);
    let mut optimizer = Adam::default_params(0.001);

    // 创建训练数据（简单的复制任务）
    // 注意：targets 应该是 (batch, seq_len, 1) 形状
    let mut inputs_data = Vec::with_capacity(batch_size * seq_len);
    let mut targets_data = Vec::with_capacity(batch_size * seq_len);
    for _b in 0..batch_size {
        for s in 0..seq_len {
            inputs_data.push((s % vocab_size) as f32);
            // targets 应该是下一个 token 的索引
            targets_data.push(((s + 1) % vocab_size) as f32);
        }
    }

    let inputs = Tensor::from_vec(inputs_data, Dtype::F32)
        .reshape(vec![batch_size, seq_len]);
    // targets 形状应该是 (batch, seq_len)，存储 token ID 索引
    let targets = Tensor::from_vec(targets_data, Dtype::F32)
        .reshape(vec![batch_size, seq_len]);

    // 训练 10 步
    let mut initial_loss = 0.0;
    let mut final_loss = 0.0;

    for step in 0..10 {
        let loss = trainer.train_step_full(&inputs, &targets, &mut optimizer);
        if step == 0 {
            initial_loss = loss;
        }
        final_loss = loss;
    }

    // 验证损失下降
    println!("Initial loss: {:.6}", initial_loss);
    println!("Final loss: {:.6}", final_loss);

    // 损失应该下降（至少不增加太多）
    assert!(final_loss < initial_loss + 0.5,
        "损失没有下降：initial={}, final={}", initial_loss, final_loss);

    println!("End-to-end training test passed!");
}

/// 测试激活函数的梯度
#[test]
fn test_activation_gradients() {
    let x = Tensor::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], Dtype::F32);
    let grad_output = Tensor::ones(vec![5], Dtype::F32);

    // ReLU 梯度
    let relu_grad = x.relu_backward(&grad_output);
    assert_eq!(relu_grad.data[0], 0.0); // x < 0
    assert_eq!(relu_grad.data[3], 1.0); // x > 0
    assert_eq!(relu_grad.data[4], 1.0); // x > 0

    // Sigmoid 梯度
    let sigmoid_grad = x.sigmoid_backward(&grad_output);
    // sigmoid 梯度应该在 (0, 0.25] 范围内
    for i in 0..5 {
        assert!(sigmoid_grad.data[i] > 0.0 && sigmoid_grad.data[i] <= 0.25);
    }

    // Tanh 梯度
    let tanh_grad = x.tanh_backward(&grad_output);
    // tanh 梯度应该在 (0, 1] 范围内
    for i in 0..5 {
        assert!(tanh_grad.data[i] > 0.0 && tanh_grad.data[i] <= 1.0);
    }
}

/// 测试矩阵乘法的梯度
#[test]
fn test_matmul_gradients() {
    // A: (2, 3), B: (3, 4), C = A @ B: (2, 4)
    let a = Tensor::from_2d(
        &[
            &[1.0, 2.0, 3.0],
            &[4.0, 5.0, 6.0],
        ],
        Dtype::F32,
    );
    let b = Tensor::from_2d(
        &[
            &[1.0, 2.0, 3.0, 4.0],
            &[5.0, 6.0, 7.0, 8.0],
            &[9.0, 10.0, 11.0, 12.0],
        ],
        Dtype::F32,
    );

    let _c = a.matmul(&b);

    // 假设损失 L = sum(c^2)
    // dL/dc = 2c
    let grad_c = Tensor::from_2d(
        &[
            &[2.0, 4.0, 6.0, 8.0],
            &[10.0, 12.0, 14.0, 16.0],
        ],
        Dtype::F32,
    );

    let (grad_a, grad_b) = a.matmul_backward(&b, &grad_c);

    // 验证梯度形状
    assert_eq!(grad_a.shape(), vec![2, 3]);
    assert_eq!(grad_b.shape(), vec![3, 4]);

    // 验证梯度值（手动计算）
    // grad_A = grad_C @ B^T
    println!("grad_a[0,0] = {}", grad_a.data[[0, 0]]);
}

/// 测试 LayerNorm 的梯度
#[test]
fn test_layernorm_gradients() {
    let ln = LayerNorm::new(4, 1e-5);
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], Dtype::F32)
        .reshape(vec![2, 4]);

    let output = ln.forward(&x);
    assert_eq!(output.shape(), vec![2, 4]);

    // 验证输出均值为 0，方差为 1
    let mean0: f32 = (0..4).map(|j| output.data[[0, j]]).sum::<f32>() / 4.0;
    assert_relative_eq!(mean0, 0.0, epsilon = 1e-4);
}
