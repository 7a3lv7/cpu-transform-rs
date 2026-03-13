//! 示例 2: 文本生成（自回归）
//!
//! 这个示例展示如何使用自回归方式进行文本生成。
//! 优先加载训练好的模型，如果不存在则使用随机初始化的模型。
//!
//! 运行方式：
//! ```bash
//! cargo run --example 02_text_generation
//! ```

use rust_transformer::*;
use rust_transformer::tensor::Dtype;
use std::path::Path;

fn main() {
    println!("=== Rust Transformer 文本生成示例 ===\n");

    // ==================== 1. 词表定义（需要与训练时一致）====================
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

    // ==================== 2. 创建或加载模型 ====================
    let model_path = "trained_model.bin";
    let model = if Path::new(model_path).exists() {
        println!("加载训练好的模型：{}", model_path);
        match TransformerModel::load(model_path) {
            Ok(m) => {
                println!("模型加载成功！\n");
                m
            }
            Err(e) => {
                println!("加载失败：{}，使用随机初始化模型\n", e);
                create_random_model(vocab_size)
            }
        }
    } else {
        println!("未找到训练模型，使用随机初始化模型");
        println!("提示：先运行 cargo run --example 03_training 训练模型\n");
        create_random_model(vocab_size)
    };

    let params = model.num_parameters();
    println!("模型参数量：{:.2}K\n", params as f32 / 1000.0);

    // ==================== 3. 设置生成参数 ====================
    let prompts = vec![
        ("你", 4u32),
        ("学", 8u32),
        ("深", 10u32),
        ("模", 12u32),
    ];

    let max_gen_len = 10;

    // ==================== 4. 生成文本 ====================
    println!("开始生成...\n");

    for (prompt_text, prompt_id) in &prompts {
        let mut generated = vec![*prompt_id];
        let causal_mask = model.create_causal_mask(max_gen_len + 1);

        for _ in 0..max_gen_len {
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
                if prob > max_prob && j > 3 { // 跳过特殊 token
                    max_prob = prob;
                    next_token = j;
                }
            }

            generated.push(next_token as u32);
        }

        let generated_text: String = generated.iter()
            .filter_map(|&id| id_to_word.get(&id).copied())
            .collect();

        println!("  提示 '{}' -> {}", prompt_text, generated_text);
    }

    println!("\n=== 生成完成 ===");
}

/// 创建随机初始化的模型
fn create_random_model(vocab_size: usize) -> TransformerModel {
    let config = TransformerConfig::decoder_only(
        vocab_size,
        64,
        4,
    )
    .with_layers(0, 2)
    .with_ffn_dim(128)
    .with_rmsnorm(true)
    .with_max_seq_len(32);

    TransformerModel::new(config)
}