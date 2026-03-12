//! 示例 1: 基本推理使用
//!
//! 这个示例展示如何使用 rust_transformer 进行基本的文本生成推理。
//!
//! 运行方式：
//! ```bash
//! cargo run --example 01_basic_inference
//! ```

use rust_transformer::*;
use rust_transformer::tensor::Dtype;

fn main() {
    println!("=== Rust Transformer 基本推理示例 ===\n");

    // ==================== 1. 创建模型配置 ====================
    // 创建一个小型的 Decoder-Only 模型（类似 GPT）
    let config = TransformerConfig::decoder_only(
        1000,   // vocab_size: 词表大小
        128,    // embed_dim: 嵌入维度
        4,      // num_heads: 注意力头数
    )
    .with_layers(2, 0)  // 2 层 decoder, 0 层 encoder
    .with_ffn_dim(512);     // FFN 中间层维度

    println!("模型配置:");
    println!("  - 模型类型：Decoder-Only (GPT 风格)");
    println!("  - 词表大小：{}", config.vocab_size);
    println!("  - 嵌入维度：{}", config.embed_dim);
    println!("  - 注意力头数：{}", config.num_heads);
    println!("  - Decoder 层数：{}", config.num_decoder_layers);
    println!("  - FFN 维度：{}", config.ffn_dim);
    println!();

    // ==================== 2. 初始化模型 ====================
    let mut model = TransformerModel::new(config);

    // 获取参数量
    let params = model.num_parameters();
    println!("模型参数量：{:.2}K\n", params as f32 / 1000.0);

    // ==================== 3. 准备输入数据 ====================
    // 模拟输入 token IDs: [1, 5, 10, 20] (假设是 "Hello" 的分词结果)
    let batch_size = 1;
    let seq_len = 4;
    let input_ids = Tensor::from_vec(
        vec![1.0, 5.0, 10.0, 20.0],
        Dtype::F32,
    ).reshape(vec![batch_size, seq_len]);

    println!("输入 token IDs: {:?}", vec![1, 5, 10, 20]);
    println!("输入形状：{:?}\n", input_ids.shape());

    // ==================== 4. 执行前向传播 ====================
    // 创建 causal mask（防止看到未来位置）
    let causal_mask = model.create_causal_mask(seq_len);

    println!("执行前向传播...");
    let logits = model.forward(&input_ids, None, Some(&causal_mask));
    println!("输出 logits 形状：{:?}", logits.shape());

    // ==================== 5. 获取预测结果 ====================
    // 获取最后一个位置的预测
    let last_token_logits = logits.slice(&[0..1, (seq_len - 1)..seq_len, 0..1000]);

    // Simple softmax 获取概率
    let probs = last_token_logits.softmax(2);

    // 找到概率最高的 token
    let mut max_prob = 0.0;
    let mut predicted_token = 0;
    for i in 0..100 {
        let prob = probs.data[[0, 0, i]];
        if prob > max_prob {
            max_prob = prob;
            predicted_token = i;
        }
    }

    println!("\n预测结果:");
    println!("  - 下一个 token 预测值：{}", predicted_token);
    println!("  - 对应概率：{:.4}", max_prob);

    println!("\n=== 推理完成 ===");
}
