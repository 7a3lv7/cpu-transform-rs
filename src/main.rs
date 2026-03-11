//! Rust Transformer - 主程序
//!
//! 演示如何使用 Rust Transformer 库

use rust_transformer::transformer::{TransformerModel, TransformerConfig};
use rust_transformer::tensor::{Tensor, Dtype};
use rust_transformer::training::{CrossEntropyLoss, Loss, AdamW};

fn main() {
    println!("🦀 Rust Transformer - 纯 CPU 实现");
    println!("================================\n");

    // 演示 1：创建 Decoder-Only 模型（GPT 风格）
    demo_decoder_only();

    // 演示 2：创建 Encoder-Only 模型（BERT 风格）
    demo_encoder_only();

    // 演示 3：简单训练循环
    demo_training();
}

/// 演示 Decoder-Only 模型
fn demo_decoder_only() {
    println!("=== 演示 1: Decoder-Only 模型 ===\n");

    // 创建配置
    let config = TransformerConfig::decoder_only(
        1000,  // vocab_size
        128,   // embed_dim
        4,     // num_heads
    )
    .with_max_seq_len(64)
    .with_layers(0, 4)  // 4 层 decoder
    .with_rmsnorm(true)
    .with_rope(true);

    // 创建模型
    let model = TransformerModel::new(config.clone());

    // 打印模型信息
    model.print_summary();

    // 创建测试输入
    let batch_size = 2;
    let seq_len = 10;
    let input_ids = Tensor::from_vec(
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
             9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
        Dtype::F32,
    ).reshape(vec![batch_size, seq_len]);

    // 创建 causal mask
    let causal_mask = model.create_causal_mask(seq_len);

    // 前向传播
    println!("\n运行前向传播...");
    let output = model.forward(&input_ids, None, Some(&causal_mask));

    println!("输入形状：{:?}", input_ids.shape());
    println!("输出形状：{:?}", output.shape());
    println!("输出 (logits) 范围：[{:.4}, {:.4}]", output.min(), output.max());

    println!();
}

/// 演示 Encoder-Only 模型
fn demo_encoder_only() {
    println!("=== 演示 2: Encoder-Only 模型 ===\n");

    // 创建配置
    let config = TransformerConfig::encoder_only(
        1000,  // vocab_size
        256,   // embed_dim
        8,     // num_heads
    )
    .with_max_seq_len(128)
    .with_layers(6, 0)  // 6 层 encoder
    .with_rmsnorm(true);

    // 创建模型
    let model = TransformerModel::new(config.clone());
    model.print_summary();

    // 创建测试输入
    let input_ids = Tensor::from_vec(
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        Dtype::F32,
    ).reshape(vec![1, 10]);

    // 前向传播
    println!("\n运行前向传播...");
    let output = model.forward(&input_ids, None, None);

    println!("输入形状：{:?}", input_ids.shape());
    println!("输出形状：{:?}", output.shape());
    println!();
}

/// 演示简单训练
fn demo_training() {
    println!("=== 演示 3: 简单训练循环 ===\n");

    // 创建小型模型
    let config = TransformerConfig::decoder_only(
        100,   // 小词汇表
        64,    // 小 embed_dim
        4,     // 少头数
    )
    .with_layers(0, 2)  // 仅 2 层
    .with_rmsnorm(true)
    .with_rope(false);

    let model = TransformerModel::new(config);
    println!("创建模型完成，参数量：{}", model.num_parameters());

    // 创建虚拟训练数据
    let batch_size = 4;
    let seq_len = 8;

    // 输入：随机 token IDs
    let mut input_ids_data = Vec::with_capacity(batch_size * seq_len);
    let mut target_ids_data = Vec::with_capacity(batch_size * seq_len);

    use rand::Rng;
    let mut rng = rand::thread_rng();

    for _ in 0..batch_size {
        for _ in 0..seq_len {
            input_ids_data.push(rng.gen_range(0..100) as f32);
            target_ids_data.push(rng.gen_range(0..100) as f32);
        }
    }

    let input_ids = Tensor {
        data: ndarray::ArrayD::from_shape_vec(vec![batch_size, seq_len], input_ids_data).unwrap(),
        dtype: Dtype::F32,
        requires_grad: false,
        grad: None,
    };

    let targets = Tensor {
        data: ndarray::ArrayD::from_shape_vec(vec![batch_size, seq_len], target_ids_data).unwrap(),
        dtype: Dtype::F32,
        requires_grad: false,
        grad: None,
    };

    // 创建 causal mask
    let causal_mask = model.create_causal_mask(seq_len);

    // 损失函数和优化器
    let loss_fn = CrossEntropyLoss::new();
    let optimizer = AdamW::default_params(0.001, 0.01);
    let _ = optimizer; // 仅演示，不使用

    println!("\n开始训练演示（5 步）...\n");

    // 简化训练循环（仅演示）
    for step in 0..5 {
        // 前向传播
        let logits = model.forward(&input_ids, None, Some(&causal_mask));

        // 计算损失
        let loss = loss_fn.forward(&logits, &targets);

        // 打印进度
        println!("Step {}: Loss = {:.4}", step + 1, loss);

        // 注意：由于我们没有实现完整的反向传播，这里仅演示前向
        // 实际训练需要实现 autodiff 或手动反向传播
    }

    println!("\n训练演示完成！");
    println!("注意：完整训练需要实现反向传播系统。\n");
}

/// 其他演示功能（注释掉）
#[allow(dead_code)]
fn demo_attention() {
    use rust_transformer::transformer::{MultiHeadAttention, SelfAttention};

    println!("=== 注意力机制演示 ===\n");

    // Self-Attention
    let attn = SelfAttention::new(64, true);
    let q = Tensor::ones(vec![2, 10, 64], Dtype::F32);
    let k = Tensor::ones(vec![2, 10, 64], Dtype::F32);
    let v = Tensor::ones(vec![2, 10, 64], Dtype::F32);

    let output = attn.forward(&q, &k, &v, None);
    println!("Self-Attention 输出形状：{:?}", output.shape());

    // Multi-Head Attention
    let mha = MultiHeadAttention::new(128, 8);
    let x = Tensor::ones(vec![2, 10, 128], Dtype::F32);
    let output = mha.forward(&x, None);
    println!("Multi-Head Attention 输出形状：{:?}", output.shape());
}

#[allow(dead_code)]
fn demo_gqa() {
    use rust_transformer::transformer::MultiHeadAttention;

    println!("=== GQA 注意力演示 ===\n");

    // GQA: 8 个 query heads, 2 个 kv heads
    let mha = MultiHeadAttention::new_gqa(256, 8, 2);
    let x = Tensor::ones(vec![1, 16, 256], Dtype::F32);
    let output = mha.forward(&x, None);

    println!("GQA 输出形状：{:?}", output.shape());
    println!("GQA 参数量更少，适合长序列");
}
