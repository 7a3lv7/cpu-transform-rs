//! Transformer 集成测试

use rust_transformer::tensor::{Tensor, Dtype, ActivationFunctions, MatMul};
use rust_transformer::transformer::{
    TransformerModel, TransformerConfig,
    MultiHeadAttention, SelfAttention,
};
use rust_transformer::nn::{Linear, Embedding, LayerNorm, RMSNorm};
use rust_transformer::training::{CrossEntropyLoss, Loss};

/// 测试完整 Decoder-Only 模型
#[test]
fn test_decoder_only_model() {
    let config = TransformerConfig::decoder_only(1000, 128, 4)
        .with_layers(0, 2);

    let model = TransformerModel::new(config);
    let input = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], Dtype::F32)
        .reshape(vec![2, 5]);
    let causal_mask = model.create_causal_mask(5);

    let output = model.forward(&input, None, Some(&causal_mask));

    assert_eq!(output.shape(), vec![2, 5, 1000]);
}

/// 测试 Encoder-Only 模型
#[test]
fn test_encoder_only_model() {
    let config = TransformerConfig::encoder_only(1000, 128, 4)
        .with_layers(2, 0);

    let model = TransformerModel::new(config);
    let input = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0], Dtype::F32)
        .reshape(vec![1, 5]);

    let output = model.forward(&input, None, None);

    assert_eq!(output.shape(), vec![1, 5, 128]);
}

/// 测试 Multi-Head Attention
#[test]
fn test_multi_head_attention() {
    let mha = MultiHeadAttention::new(256, 8);
    let x = Tensor::ones(vec![2, 10, 256], Dtype::F32);

    let output = mha.forward(&x, None);

    assert_eq!(output.shape(), vec![2, 10, 256]);
}

/// 测试 GQA Attention
#[test]
fn test_gqa_attention() {
    let mha = MultiHeadAttention::new_gqa(256, 8, 2);
    let x = Tensor::ones(vec![1, 16, 256], Dtype::F32);

    let output = mha.forward(&x, None);

    assert_eq!(output.shape(), vec![1, 16, 256]);
}

/// 测试 MQA Attention
#[test]
fn test_mqa_attention() {
    let mha = MultiHeadAttention::new_mqa(256, 8);
    let x = Tensor::ones(vec![1, 16, 256], Dtype::F32);

    let output = mha.forward(&x, None);

    assert_eq!(output.shape(), vec![1, 16, 256]);
}

/// 测试 Self-Attention
#[test]
fn test_self_attention() {
    let attn = SelfAttention::new(64, false);
    let q = Tensor::ones(vec![2, 10, 64], Dtype::F32);
    let k = Tensor::ones(vec![2, 10, 64], Dtype::F32);
    let v = Tensor::ones(vec![2, 10, 64], Dtype::F32);

    let output = attn.forward(&q, &k, &v, None);

    assert_eq!(output.shape(), vec![2, 10, 64]);
}

/// 测试 Causal Attention
#[test]
fn test_causal_attention() {
    let attn = SelfAttention::new(64, true);
    let q = Tensor::ones(vec![1, 8, 64], Dtype::F32);
    let k = Tensor::ones(vec![1, 8, 64], Dtype::F32);
    let v = Tensor::ones(vec![1, 8, 64], Dtype::F32);

    let output = attn.forward(&q, &k, &v, None);

    assert_eq!(output.shape(), vec![1, 8, 64]);
}

/// 测试 Linear 层
#[test]
fn test_linear() {
    let linear = Linear::new(128, 256, true, Dtype::F32);
    let x = Tensor::ones(vec![2, 10, 128], Dtype::F32);

    let output = linear.forward(&x);

    assert_eq!(output.shape(), vec![2, 10, 256]);
}

/// 测试 Embedding 层
#[test]
fn test_embedding() {
    let emb = Embedding::new(1000, 128, Dtype::F32);
    let indices = Tensor::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], Dtype::F32)
        .reshape(vec![2, 3]);

    let output = emb.forward(&indices);

    assert_eq!(output.shape(), vec![2, 3, 128]);
}

/// 测试 LayerNorm
#[test]
fn test_layernorm() {
    let ln = LayerNorm::new(64, 1e-6);
    let x = Tensor::ones(vec![2, 10, 64], Dtype::F32);

    let output = ln.forward(&x);

    assert_eq!(output.shape(), vec![2, 10, 64]);
}

/// 测试 RMSNorm
#[test]
fn test_rmsnorm() {
    let rms = RMSNorm::new(64, 1e-6);
    let x = Tensor::ones(vec![2, 10, 64], Dtype::F32);

    let output = rms.forward(&x);

    assert_eq!(output.shape(), vec![2, 10, 64]);
}

/// 测试 Cross-Entropy Loss
#[test]
fn test_cross_entropy_loss() {
    let loss_fn = CrossEntropyLoss::new();

    // 创建 logits 和 targets
    // 3D 输入：(batch=2, seq_len=1, vocab_size=3)
    // 完美预测：logits 在 target 位置远大于其他位置
    let logits = Tensor::from_vec(vec![10.0, 0.0, 0.0, 0.0, 10.0, 0.0], Dtype::F32)
        .reshape(vec![2, 1, 3]);
    let targets = Tensor::from_vec(vec![0.0, 1.0], Dtype::F32)
        .reshape(vec![2, 1]);

    let loss = loss_fn.forward(&logits, &targets);

    // 完美预测应该损失很小
    assert!(loss < 0.2);
}

/// 测试 Cross-Entropy Loss backward
#[test]
fn test_cross_entropy_backward() {
    let loss_fn = CrossEntropyLoss::new();

    // 3D 输入：(batch=2, seq_len=1, vocab_size=3)
    let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0], Dtype::F32)
        .reshape(vec![2, 1, 3]);
    let targets = Tensor::from_vec(vec![2.0, 0.0], Dtype::F32)
        .reshape(vec![2, 1]);

    let grad = loss_fn.backward(&logits, &targets);

    assert_eq!(grad.shape(), vec![2, 1, 3]);
}

/// 测试模型参数量计算
#[test]
fn test_num_parameters() {
    let config = TransformerConfig::decoder_only(100, 64, 4)
        .with_layers(0, 2);

    let model = TransformerModel::new(config);
    let num_params = model.num_parameters();

    assert!(num_params > 0);
}

/// 测试 RoPE
#[test]
fn test_rope() {
    let rope = rust_transformer::tensor::RotaryEmbedding::new(64, 128);
    let x = Tensor::ones(vec![2, 10, 64], Dtype::F32);

    let output = rope.forward(&x);

    assert_eq!(output.shape(), vec![2, 10, 64]);

    // 验证旋转后范数不变
    for b in 0..2 {
        for pos in 0..10 {
            let orig_norm: f32 = (0..32)
                .map(|i| x.data[[b, pos, i * 2]].powi(2) + x.data[[b, pos, i * 2 + 1]].powi(2))
                .sum::<f32>()
                .sqrt();
            let rot_norm: f32 = (0..32)
                .map(|i| output.data[[b, pos, i * 2]].powi(2) + output.data[[b, pos, i * 2 + 1]].powi(2))
                .sum::<f32>()
                .sqrt();

            assert!((orig_norm - rot_norm).abs() < 1e-5);
        }
    }
}

/// 测试 Tensor 基础运算
#[test]
fn test_tensor_ops() {
    // ReLU
    let t = Tensor::from_vec(vec![-1.0, 0.0, 1.0, 2.0], Dtype::F32);
    let relu = t.relu();
    assert_eq!(relu.data[0], 0.0);
    assert_eq!(relu.data[3], 2.0);

    // GELU
    let gelu = t.gelu();
    assert!(gelu.data[0] < 0.1);

    // Softmax
    let t2 = Tensor::from_vec(vec![1.0, 2.0, 3.0], Dtype::F32);
    let sm = t2.softmax(0);
    let sum: f32 = sm.data.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);

    // 矩阵乘法
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Dtype::F32)
        .reshape(vec![2, 2]);
    let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], Dtype::F32)
        .reshape(vec![2, 2]);
    let c = a.matmul(&b);

    assert_eq!(c.shape(), vec![2, 2]);
    assert_eq!(c.data[[0, 0]], 19.0);
    assert_eq!(c.data[[1, 1]], 50.0);
}

/// 测试长序列处理
#[test]
fn test_long_sequence() {
    let config = TransformerConfig::decoder_only(1000, 128, 4)
        .with_max_seq_len(2048)
        .with_layers(0, 4);

    let model = TransformerModel::new(config);

    // 创建较长序列
    let seq_len = 512;
    let input_data: Vec<f32> = (0..seq_len).map(|i| (i % 1000) as f32).collect();
    let input = Tensor {
        data: ndarray::ArrayD::from_shape_vec(vec![1, seq_len], input_data).unwrap(),
        dtype: Dtype::F32,
        requires_grad: false,
        grad: None,
        parents: vec![],
        is_leaf: false,
    };

    let causal_mask = model.create_causal_mask(seq_len);
    let output = model.forward(&input, None, Some(&causal_mask));

    assert_eq!(output.shape(), vec![1, seq_len, 1000]);
}

/// 测试批量处理
#[test]
fn test_batch_processing() {
    let config = TransformerConfig::decoder_only(100, 64, 4)
        .with_layers(0, 2);

    let model = TransformerModel::new(config);

    // 大批次
    let batch_size = 16;
    let seq_len = 32;
    let input = Tensor::ones(vec![batch_size, seq_len], Dtype::F32);
    let causal_mask = model.create_causal_mask(seq_len);

    let output = model.forward(&input, None, Some(&causal_mask));

    assert_eq!(output.shape(), vec![batch_size, seq_len, 100]);
}
