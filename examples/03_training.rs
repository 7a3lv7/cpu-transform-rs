//! 示例 3: 模型训练
//!
//! 这个示例展示如何训练一个 Transformer 模型并保存。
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

    // ==================== 1. 定义词表和训练数据 ====================
    // 简单的中文词表
    let vocab: &[&str] = &[
        "[PAD]", "[UNK]", "[BOS]", "[EOS]",
        "你", "好", "世", "界", "学", "习", "深", "度",
        "模", "型", "训", "练", "代", "码", "程", "序",
        "运", "行", "输", "出", "结", "果", "很", "棒",
        "喜", "欢", "使", "用", "这", "个", "功", "能",
        "Rust", "编", " ", "。",
    ];

    let vocab_size = vocab.len();

    // 创建词到ID的映射
    let word_to_id: std::collections::HashMap<&str, u32> = vocab
        .iter()
        .enumerate()
        .map(|(i, &w)| (w, i as u32))
        .collect();

    let id_to_word: std::collections::HashMap<u32, &str> = word_to_id
        .iter()
        .map(|(&w, &id)| (id, w))
        .collect();

    println!("词表大小：{}", vocab_size);

    // 训练句子（学习这些模式）
    let training_sentences = vec![
        "你好世界",
        "学习Rust编程",
        "深度学习模型",
        "代码程序运行",
        "输出结果很棒",
        "喜欢这个功能",
        "训练深度模型",
        "你好程序代码",
        "学习深度学习",
        "模型输出结果",
        "运行代码程序",
        "这个模型很棒",
        "使用Rust编程",
        "深度模型训练",
        "结果很棒",
    ];

    // 转换为 token IDs
    let mut training_sequences: Vec<Vec<u32>> = Vec::new();
    for sentence in &training_sentences {
        let tokens: Vec<u32> = sentence
            .chars()
            .filter_map(|c| {
                let s = c.to_string();
                word_to_id.get(s.as_str()).copied()
            })
            .collect();
        if tokens.len() >= 3 {
            training_sequences.push(tokens);
        }
    }

    println!("训练句子数：{}", training_sequences.len());
    for (i, seq) in training_sequences.iter().take(5).enumerate() {
        let text: String = seq.iter()
            .filter_map(|&id| id_to_word.get(&id).copied())
            .collect();
        println!("  样本 {}: {}", i + 1, text);
    }
    println!();

    // ==================== 2. 创建模型配置 ====================
    let model_config = TransformerConfig::decoder_only(
        vocab_size,
        64,     // embed_dim
        4,      // num_heads
    )
    .with_layers(0, 2)  // 2 层 decoder
    .with_ffn_dim(128)
    .with_rmsnorm(true)
    .with_max_seq_len(32);

    let train_config = TrainingConfig {
        batch_size: 1,
        seq_len: 16,
        learning_rate: 0.02,  // 提高学习率
        weight_decay: 0.01,
        gradient_clip: 1.0,
        use_gradient_clip: true,
        warmup_steps: 100,
        total_steps: 3000,  // 增加训练步数
    };
    let total_steps = train_config.total_steps;

    // ==================== 3. 创建训练器 ====================
    let mut trainer = Trainer::new(
        TransformerModel::new(model_config),
        train_config,
    );

    let params = trainer.model.num_parameters();
    println!("模型参数量：{:.2}K", params as f32 / 1000.0);
    println!("训练步数：{}", total_steps);
    println!();

    // ==================== 4. 训练循环 ====================
    let mut optimizer = AdamW::default_params(0.01, 0.01);
    let mut rng = rand::thread_rng();

    println!("开始训练...\n");
    println!("{:<10} {:<12} {:<25}", "Step", "Loss", "生成样本");
    println!("{}", "-".repeat(55));

    for step in 0..total_steps {
        // 随机选择一个训练样本
        let seq_idx = rng.gen_range(0..training_sequences.len());
        let seq = &training_sequences[seq_idx];

        // 创建输入和目标（下一个词预测）
        let seq_len = seq.len().min(15);
        let input_data: Vec<f32> = seq[..seq_len - 1].iter().map(|&x| x as f32).collect();
        let target_data: Vec<f32> = seq[1..seq_len].iter().map(|&x| x as f32).collect();

        let input = Tensor::from_vec(input_data, Dtype::F32).reshape(vec![1, seq_len - 1]);
        let target = Tensor::from_vec(target_data, Dtype::F32).reshape(vec![1, seq_len - 1]);

        // 训练一步
        let loss = trainer.train_step(&input, &target, &mut optimizer);

        // 每 200 步打印一次
        if step % 200 == 0 || step == total_steps - 1 {
            // 生成测试
            let generated = generate_text(
                &trainer.model,
                &id_to_word,
                vocab_size,
                word_to_id.get("你").copied().unwrap_or(4),
                8,
            );
            println!("{:<10} {:<12.4} {:<25}", step + 1, loss, generated);
        }
    }

    println!("\n=== 训练完成 ===");

    // ==================== 5. 测试生成（直接使用训练好的模型）====================
    println!("\n--- 测试生成（使用训练好的模型）---");

    let test_words = vec!["你", "学", "模", "代", "深"];
    for &prompt in &test_words {
        if let Some(&start_id) = word_to_id.get(prompt) {
            let generated = generate_text(
                &trainer.model,
                &id_to_word,
                vocab_size,
                start_id,
                10,
            );
            println!("  提示 '{}' -> {}", prompt, generated);
        }
    }

    // ==================== 6. 保存模型（注意：当前实现有局限性）====================
    println!("\n--- 保存模型 ---");
    println!("注意：当前序列化实现有局限性，decoder 层权重未完整保存。");
    println!("建议：在训练后立即使用模型，而不是保存后加载。");

    let model_path = "trained_model.bin";
    match trainer.model.save(model_path) {
        Ok(_) => {
            println!("模型配置已保存到：{}", model_path);
        }
        Err(e) => {
            println!("保存失败：{}", e);
        }
    }
}

/// 生成文本辅助函数
fn generate_text(
    model: &TransformerModel,
    id_to_word: &std::collections::HashMap<u32, &str>,
    vocab_size: usize,
    start_token: u32,
    max_len: usize,
) -> String {
    let mut generated = vec![start_token];
    let causal_mask = model.create_causal_mask(max_len + 1);

    for _ in 0..max_len {
        let input_ids = Tensor::from_vec(
            generated.iter().map(|&x| x as f32).collect(),
            Dtype::F32,
        ).reshape(vec![1, generated.len()]);

        let logits = model.forward(&input_ids, None, Some(&causal_mask));
        let last_logits = logits.slice(&[0..1, (generated.len() - 1)..generated.len(), 0..vocab_size]);
        let probs = last_logits.softmax(2);

        // 贪婪采样
        let mut max_prob = 0.0;
        let mut next_token = 0;
        for j in 0..vocab_size {
            let prob = probs.data[[0, 0, j]];
            if prob > max_prob {
                max_prob = prob;
                next_token = j;
            }
        }

        generated.push(next_token as u32);
    }

    generated.iter()
        .filter_map(|&id| id_to_word.get(&id).copied())
        .collect()
}