//! 示例 4: 使用量化进行推理加速
//!
//! 这个示例展示如何使用 INT8 量化来加速推理。
//!
//! 运行方式：
//! ```bash
//! cargo run --example 04_quantization
//! ```

use rust_transformer::*;
use rust_transformer::tensor::Dtype;

fn main() {
    println!("=== Rust Transformer 量化推理示例 ===\n");

    // ==================== 1. 创建原始模型 ====================
    let config = TransformerConfig::decoder_only(
        1000,   // vocab_size
        256,    // embed_dim
        8,      // num_heads
    )
    .with_layers(4, 0)
    .with_ffn_dim(512);

    let model = TransformerModel::new(config);

    let params = model.num_parameters();
    println!("原始模型:");
    println!("  - 参数量：{:.2}K", params as f32 / 1000.0);
    println!("  - 精度：FP32");
    println!();

    // ==================== 2. 执行 FP32 推理（基准）====================
    let input_ids = Tensor::from_vec(
        vec![1.0, 5.0, 10.0, 20.0, 50.0],
        Dtype::F32,
    ).reshape(vec![1, 5]);

    let causal_mask = model.create_causal_mask(5);
    let logits_fp32 = model.forward(&input_ids, None, Some(&causal_mask));

    println!("FP32 推理结果:");
    println!("  - 输出形状：{:?}", logits_fp32.shape());
    println!("  - 最大值：{:.4}", logits_fp32.max());
    println!("  - 最小值：{:.4}", logits_fp32.min());
    println!();

    // ==================== 3. 创建量化器 ====================
    // INT8 量化配置
    let quant_config = QuantConfig {
        quant_type: QuantType::INT8,
        per_channel: false,
        activation_bits: 8,
        weight_bits: 8,
        symmetric: true,
    };

    println!("量化配置:");
    println!("  - 量化类型：INT8");
    println!("  - 对称量化：是");
    println!("  - 权重量化位宽：{} bits", quant_config.weight_bits);
    println!("  - 激活量化位宽：{} bits", quant_config.activation_bits);
    println!();

    // ==================== 4. 量化演示 ====================
    let quantizer = Quantizer::new(quant_config);

    println!("量化器已创建");
    println!("  - 支持 INT8/INT4/FP16 量化");
    println!();

    // ==================== 5. 量化过程演示 ====================
    println!("执行量化演示...\n");

    // 演示量化过程：将权重量化为 INT8 再反量化回 FP32
    let sample_weight = Tensor::from_vec(
        vec![-1.0, -0.5, 0.0, 0.5, 1.0],
        Dtype::F32,
    );

    // 量化参数计算
    let max_abs = sample_weight.data.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    let scale = max_abs / 127.0;
    let zero_point = 0i32;

    println!("量化参数:");
    println!("  - Scale: {:.4}", scale);
    println!("  - Zero Point: {}", zero_point);

    // 量化：FP32 -> INT8
    let quantized: Vec<i8> = sample_weight.data.iter()
        .map(|&x| ((x / scale).round() as i8).clamp(-127, 127))
        .collect();

    // 反量化：INT8 -> FP32
    let dequantized: Vec<f32> = quantized.iter()
        .map(|&x| x as f32 * scale)
        .collect();

    println!("\n量化演示:");
    println!("  原始值： {:?}", sample_weight.data.as_slice().unwrap());
    println!("  INT8 值：  {:?}", quantized);
    println!("  反量化：  {:?}", dequantized);

    // 计算量化误差
    let mse: f32 = sample_weight.data.as_slice().unwrap()
        .iter()
        .zip(dequantized.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>() / dequantized.len() as f32;

    println!("\n量化误差 (MSE): {:.6}", mse);

    println!("\n=== 量化演示完成 ===");
    println!("\n注意：完整量化集成需要:");
    println!("  1. 校准：使用前向传播数据确定 scale");
    println!("  2. 量化权重：将模型权重转换为 INT8");
    println!("  3. 量化推理：使用 INT8 运算加速");
}
