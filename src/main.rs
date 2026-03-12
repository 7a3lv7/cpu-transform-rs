//! Rust Transformer - 主程序
//!
//! 演示如何使用 Rust Transformer 库

use rust_transformer::transformer::{TransformerModel, TransformerConfig};
use rust_transformer::tensor::{Tensor, Dtype};
use rust_transformer::training::{AdamW, Trainer, TrainingConfig};
use rust_transformer::utils::{TextGenerator, GenerationConfig};

fn main() {
    println!("🦀 Rust Transformer - 纯 CPU 实现");
    println!("================================\n");

    // 演示 1：创建 Decoder-Only 模型（GPT 风格）
    demo_decoder_only();

    // 演示 2：创建 Encoder-Only 模型（BERT 风格）
    demo_encoder_only();

    // 演示 3：简单训练循环
    demo_training();

    // 演示 4：文本生成/推理
    demo_inference();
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

/// 演示训练循环
fn demo_training() {
    println!("=== 演示 3: 简单训练循环 ===\n");

    // 创建小型模型
    let model_config = TransformerConfig::decoder_only(
        100,   // 小词汇表
        64,    // 小 embed_dim
        4,     // 少头数
    )
    .with_layers(0, 2)  // 仅 2 层
    .with_rmsnorm(true)
    .with_rope(false);

    // 训练配置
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

    // 创建训练器
    let mut trainer = Trainer::new(
        TransformerModel::new(model_config),
        train_config,
    );

    println!("创建模型完成，参数量：{}", trainer.model.num_parameters());
    println!("训练配置：batch_size={}, lr={}, gradient_clip={}",
             trainer.config.batch_size, trainer.config.learning_rate, trainer.config.gradient_clip);

    // 创建虚拟训练数据
    let batch_size = trainer.config.batch_size;
    let seq_len = trainer.config.seq_len;

    use rand::Rng;
    let mut rng = rand::thread_rng();

    // 生成多组训练数据
    let num_samples = 10;
    let mut inputs_list: Vec<Tensor> = Vec::new();
    let mut targets_list: Vec<Tensor> = Vec::new();

    for _ in 0..num_samples {
        let mut input_data = Vec::with_capacity(batch_size * seq_len);
        let mut target_data = Vec::with_capacity(batch_size * seq_len);
        for _ in 0..batch_size * seq_len {
            input_data.push(rng.gen_range(0..100) as f32);
            target_data.push(rng.gen_range(0..100) as f32);
        }
        inputs_list.push(Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_size, seq_len], input_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        });
        targets_list.push(Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_size, seq_len], target_data).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        });
    }

    // 创建优化器
    let mut optimizer = AdamW::default_params(0.001, 0.01);

    println!("\n开始训练演示（使用完整 train_step）...\n");
    println!("{:<10} {:<12} {:<12}", "Step", "Loss", "Grad Norm");
    println!("{}", "-".repeat(40));

    // 训练循环 - 使用完整的 train_step
    for step in 0..10 {
        // 选择一个样本
        let sample_idx = step % num_samples;
        let inputs = &inputs_list[sample_idx];
        let targets = &targets_list[sample_idx];

        // 使用完整的 train_step（包含反向传播）
        let loss = trainer.train_step(inputs, targets, &mut optimizer);

        println!("{:<10} {:<12.4} {:<12}", step + 1, loss, "-");
    }

    println!("{}", "-".repeat(40));
    println!("\n训练演示完成！");
    println!("注：当前实现支持输出层（output_projection）的梯度更新。");
    println!("    完整的反向传播需要实现所有层的梯度计算和参数更新。\n");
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

/// 演示文本生成/推理
fn demo_inference() {
    println!("=== 演示 4: 文本生成/推理 ===\n");

    // 创建小型模型用于推理演示
    let config = TransformerConfig::decoder_only(
        100,   // 小词汇表
        64,    // 小 embed_dim
        4,     // 少头数
    )
    .with_layers(0, 2)
    .with_rmsnorm(true)
    .with_rope(false);

    let model = TransformerModel::new(config);
    println!("创建推理模型，参数量：{}", model.num_parameters());

    // 创建文本生成器
    let _generator = TextGenerator::from_model(model.clone());
    println!("文本生成器创建完成\n");

    // 创建测试输入（prompt）
    let batch_size = 1;
    let prompt_len = 5;
    let prompt_ids = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0],  // 简化的 token IDs
        Dtype::F32,
    ).reshape(vec![batch_size, prompt_len]);

    println!("输入 prompt (token IDs): [1, 2, 3, 4, 5]");
    println!("prompt 长度：{}", prompt_len);

    // 贪婪解码
    println!("\n--- 贪婪解码 (temperature=0) ---");
    let greedy_config = GenerationConfig::greedy()
        .with_max_length(10);
    let greedy_generator = TextGenerator::new(model.clone(), greedy_config);
    let greedy_output = greedy_generator.generate(&prompt_ids);
    println!("贪婪解码输出形状：{:?}", greedy_output.shape());

    // 随机采样
    println!("\n--- 随机采样 (temperature=0.8) ---");
    let sampling_config = GenerationConfig::sampling(0.8)
        .with_max_length(10);
    let sampling_generator = TextGenerator::new(model.clone(), sampling_config);
    let sampling_output = sampling_generator.generate(&prompt_ids);
    println!("随机采样输出形状：{:?}", sampling_output.shape());

    // Top-k 采样
    println!("\n--- Top-k 采样 (k=10, temperature=1.0) ---");
    let topk_config = GenerationConfig::top_k(10, 1.0)
        .with_max_length(10);
    let topk_generator = TextGenerator::new(model, topk_config);
    let topk_output = topk_generator.generate(&prompt_ids);
    println!("Top-k 采样输出形状：{:?}", topk_output.shape());

    println!("\n推理演示完成！");
    println!("注：实际文本生成需要配合 tokenizer 将 token IDs 转换为文本。");
    println!("    当前演示使用简化的 token ID 序列。");
}
