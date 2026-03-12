//! 示例 2: 文本生成（自回归）
//!
//! 这个示例展示如何使用自回归方式进行文本生成。
//!
//! 运行方式：
//! ```bash
//! cargo run --example 02_text_generation
//! ```

use rust_transformer::*;
use rust_transformer::tensor::Dtype;

fn main() {
    println!("=== Rust Transformer 文本生成示例 ===\n");

    // ==================== 1. 创建模型 ====================
    let config = TransformerConfig::decoder_only(
        1000,   // vocab_size
        256,    // embed_dim
        8,      // num_heads
    )
    .with_layers(4, 0)
    .with_ffn_dim(512)
    .with_max_seq_len(100);

    let model = TransformerModel::new(config);

    let params = model.num_parameters();
    println!("模型参数量：{:.2}K\n", params as f32 / 1000.0);

    // ==================== 2. 模拟词表映射 ====================
    // 实际使用时，这里应该是真实的 tokenizer
    // 这里用简单映射演示：token_id -> "字"
    let vocab_map: std::collections::HashMap<u32, &str> = [
        (0, "[PAD]"), (1, "[UNK]"), (2, "[BOS]"), (3, "[EOS]"),
        (10, "你"), (11, "好"), (12, "世"), (13, "界"),
        (14, "的"), (15, "是"), (16, "我"), (17, "们"),
        (18, "在"), (19, " Rust"), (20, "学习"), (21, "机器"),
        (22, "学习"), (23, "深度"), (24, "模型"), (25, "训练"),
        (26, "数据"), (27, "代码"), (28, "程序"), (29, "运行"),
        (30, "输出"), (31, "结果"), (32, "非常"), (33, "好"),
        (34, "喜欢"), (35, "使用"), (36, "这个"), (37, "功能"),
    ].iter().cloned().collect();

    // ==================== 3. 设置生成参数 ====================
    let prompt = vec![10, 11]; // "你好"
    let max_gen_len = 20;
    let temperature = 0.8;

    println!("提示词 tokens: {:?}", prompt);
    println!("最大生成长度：{}", max_gen_len);
    println!("温度参数：{}\n", temperature);

    // ==================== 4. 使用 KV Cache 进行自回归生成 ====================
    println!("开始生成...\n");

    let mut generated = prompt.clone();
    let causal_mask = model.create_causal_mask(max_gen_len + prompt.len());

    for i in 0..max_gen_len {
        // 当前序列
        let current_len = prompt.len() + i;

        // 准备输入（只使用最后一个 token 进行推理）
        let input_ids = Tensor::from_vec(
            generated.iter().map(|&x| x as f32).collect(),
            Dtype::F32,
        ).reshape(vec![1, current_len]);

        // 前向传播
        let logits = model.forward(&input_ids, None, Some(&causal_mask));

        // 获取最后一个位置的 logits
        let last_logits = logits.slice(&[0..1, (current_len - 1)..current_len, 0..1000]);

        // 应用温度采样
        let scaled_logits = &(&last_logits / temperature);
        let probs = scaled_logits.softmax(2);

        // 贪婪采样：选择概率最高的 token
        let mut max_prob = 0.0;
        let mut next_token = 0;
        for j in 0..100 {
            let prob = probs.data[[0, 0, j]];
            if prob > max_prob && j as u32 > 3 { // 跳过特殊 token
                max_prob = prob;
                next_token = j;
            }
        }

        // 检查是否生成结束符
        if next_token == 3 {
            println!("生成结束符，提前终止");
            break;
        }

        generated.push(next_token as u32);

        // 打印当前生成的文本
        let text: String = generated.iter()
            .filter_map(|&t| vocab_map.get(&t).map(|s| *s))
            .collect();
        println!("  [{}] 生成 token: {} -> {}", i + 1, next_token, text);
    }

    // ==================== 5. 输出最终结果 ====================
    println!("\n=== 生成完成 ===");
    println!("\n最终文本：{}",
        generated.iter()
            .filter_map(|&t| vocab_map.get(&t).map(|s| *s))
            .collect::<String>()
    );
}
