//! 示例 3: 模型训练
//!
//! 这个示例展示如何使用 Trainer 训练一个 Transformer 模型。
//!
//! 运行方式：
//! ```bash
//! cargo run --example 03_training
//! ```

use rust_transformer::*;
use rust_transformer::tensor::Dtype;
use rust_transformer::training::{Trainer, TrainingConfig, AdamW};
use rand::Rng;

fn main() {
    println!("=== Rust Transformer 训练示例 ===\n");

    // ==================== 1. 创建模型配置 ====================
    let model_config = TransformerConfig::decoder_only(
        100,    // vocab_size: 小词表用于演示
        64,     // embed_dim
        4,      // num_heads
    )
    .with_layers(0, 2)
    .with_rmsnorm(true)
    .with_rope(false);

    // ==================== 2. 创建训练配置 ====================
    let train_config = TrainingConfig {
        batch_size: 4,
        seq_len: 8,
        learning_rate: 0.001,
        weight_decay: 0.01,
        gradient_clip: 1.0,
        use_gradient_clip: true,
        warmup_steps: 10,
        total_steps: 50,
    };

    // ==================== 3. 创建训练器 ====================
    let mut trainer = Trainer::new(
        TransformerModel::new(model_config),
        train_config,
    );

    let params = trainer.model.num_parameters();
    println!("模型参数量：{:.2}K", params as f32 / 1000.0);
    println!("训练配置：batch_size={}, lr={}",
             trainer.config.batch_size, trainer.config.learning_rate);
    println!();

    // ==================== 4. 生成训练数据 ====================
    let mut rng = rand::thread_rng();
    let num_samples = 20;
    let mut inputs_list: Vec<Tensor> = Vec::new();
    let mut targets_list: Vec<Tensor> = Vec::new();

    for _ in 0..num_samples {
        let mut input_data = Vec::with_capacity(
            trainer.config.batch_size * trainer.config.seq_len
        );
        let mut target_data = Vec::with_capacity(
            trainer.config.batch_size * trainer.config.seq_len
        );
        for _ in 0..trainer.config.batch_size * trainer.config.seq_len {
            input_data.push(rng.gen_range(0..100) as f32);
            target_data.push(rng.gen_range(0..100) as f32);
        }
        inputs_list.push(Tensor::from_vec(input_data, Dtype::F32)
            .reshape(vec![trainer.config.batch_size, trainer.config.seq_len]));
        targets_list.push(Tensor::from_vec(target_data, Dtype::F32)
            .reshape(vec![trainer.config.batch_size, trainer.config.seq_len]));
    }

    // ==================== 5. 训练循环 ====================
    let mut optimizer = AdamW::default_params(0.001, 0.01);

    println!("开始训练...\n");
    println!("{:<10} {:<12}", "Step", "Loss");
    println!("{}", "-".repeat(30));

    for step in 0..trainer.config.total_steps {
        // 获取当前批次的数据
        let sample_idx = step % num_samples;
        let input = &inputs_list[sample_idx];
        let target = &targets_list[sample_idx];

        // 使用 Trainer 的 train_step 进行训练
        let loss = trainer.train_step(input, target, &mut optimizer);

        if step % 5 == 0 || step == trainer.config.total_steps - 1 {
            println!("{:<10} {:<12.4}", step + 1, loss);
        }
    }

    println!("\n=== 训练完成 ===");

    // ==================== 6. 测试生成 ====================
    println!("\n测试生成:");

    let mut generated = vec![10u32, 20, 30];
    let causal_mask = trainer.model.create_causal_mask(16);

    for _ in 0..5 {
        let input_ids = Tensor::from_vec(
            generated.iter().map(|&x| x as f32).collect(),
            Dtype::F32,
        ).reshape(vec![1, generated.len()]);

        let logits = trainer.model.forward(&input_ids, None, Some(&causal_mask));
        let last_logits = logits.slice(&[0..1, (generated.len() - 1)..generated.len(), 0..100]);
        let probs = last_logits.softmax(2);

        // 贪婪采样
        let mut max_prob = 0.0;
        let mut next_token = 0;
        for j in 0..100usize {
            let prob = probs.data[[0, 0, j]];
            if prob > max_prob {
                max_prob = prob;
                next_token = j;
            }
        }

        generated.push(next_token as u32);
    }

    println!("  Prompt: {:?}", vec![10, 20, 30]);
    println!("  生成：{:?}", generated);
}
