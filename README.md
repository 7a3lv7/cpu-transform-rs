# Rust Transformer

用 Rust 从零实现的 Transformer 架构，支持完整训练和推理优化。

## 🎯 项目目标

- **深入理解 Transformer**：通过从零实现，理解每个组件的工作原理
- **掌握 Rust 系统编程**：学习所有权、泛型、SIMD 等 Rust 特性
- **纯 CPU 实现**：不依赖 GPU/CUDA，专注于算法理解
- **完整训练支持**：支持全参数微调、混合精度训练、梯度检查点
- **推理优化**：KV Cache 加速、INT8/INT4 量化支持

## 📁 项目结构

```
rust-transformer/
├── Cargo.toml
├── README.md
├── src/
│   ├── lib.rs                 # 库入口
│   ├── main.rs                # 演示程序
│   ├── tensor/                # 张量核心
│   │   ├── mod.rs
│   │   ├── tensor.rs          # Tensor 结构体（含反向传播）
│   │   ├── ops.rs             # 激活函数和运算（含 backward）
│   │   └── linalg.rs          # 线性代数（RoPE 实现）
│   ├── nn/                    # 神经网络层
│   │   ├── mod.rs
│   │   ├── linear.rs          # 线性层（含 backward）
│   │   ├── embedding.rs       # Embedding + RoPE
│   │   ├── layernorm.rs       # LayerNorm/RMSNorm
│   │   └── activation.rs      # 激活函数
│   ├── transformer/           # Transformer 组件
│   │   ├── mod.rs
│   │   ├── attention.rs       # Self-Attention
│   │   ├── multihead.rs       # Multi-Head (支持 GQA/MQA)
│   │   ├── encoder.rs         # Encoder 层
│   │   ├── decoder.rs         # Decoder 层 (含 Decoder-Only)
│   │   ├── model.rs           # 完整模型
│   │   └── variants.rs        # LLaMA/Mistral 变体
│   ├── training/              # 训练系统
│   │   ├── mod.rs
│   │   ├── loss.rs            # 损失函数 (CrossEntropy)
│   │   ├── optimizer.rs       # 优化器 (SGD/Adam/AdamW)
│   │   ├── scheduler.rs       # 学习率调度 (Warmup/Cosine)
│   │   ├── trainer.rs         # 训练器
│   │   ├── grad_utils.rs      # 梯度工具（裁剪/诊断）
│   │   ├── amp.rs             # 混合精度训练
│   │   └── checkpoint.rs      # 梯度检查点
│   ├── tokenizer/             # Tokenizer 系统
│   │   ├── mod.rs
│   │   ├── vocab.rs           # 词表管理
│   │   ├── bpe.rs             # BPE 分词器
│   │   └── wordpiece.rs       # WordPiece 分词器
│   ├── inference/             # 推理优化
│   │   ├── mod.rs
│   │   ├── kv_cache.rs        # KV Cache 加速
│   │   └── quantization.rs    # 模型量化（INT8/INT4/FP16）
│   └── utils/                 # 工具函数
│       ├── mod.rs
│       ├── data.rs            # 数据加载
│       ├── debug.rs           # 调试工具
│       ├── serialize.rs       # 模型保存/加载
│       └── evaluations.rs     # 评估指标
├── tests/                     # 集成测试
└── examples/                  # 示例代码
```

## 🚀 快速开始

### 安装 Rust

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### 构建项目

```bash
cd rust-transformer
cargo build --release
```

### 运行演示

```bash
cargo run --release
```

### 运行测试

```bash
cargo test
```

## 📦 核心功能

### Tensor 核心

- **n 维张量支持**：动态维度，支持任意形状
- **数据类型**：f32/f16 支持
- **基础运算**：加减乘除、矩阵乘法、广播
- **激活函数**：ReLU, GELU, Sigmoid, Tanh, Swish, SiLU
- **归一化**：Softmax, LayerNorm, RMSNorm
- **反向传播**：动态计算图，自动微分
- **位置编码**：RoPE（旋转位置编码）

### Transformer 组件

- **Self-Attention**: Scaled Dot-Product Attention
- **Multi-Head Attention**: 标准多头注意力
- **GQA/MQA**: Grouped-Query / Multi-Query Attention（长序列优化）
- **RoPE**: 旋转位置编码（长序列更稳定）
- **RMSNorm**: 更稳定的归一化（LLaMA 风格）
- **SwiGLU**: Swish Gated Linear Unit（可选 FFN 变体）
- **Flash Attention**: 基础实现（长序列优化）
- **Sliding Window Attention**: 滑动窗口注意力

### 模型架构

- **Decoder-Only**: GPT 风格（推荐）
- **Encoder-Only**: BERT 风格
- **Encoder-Decoder**: 原始 Transformer
- **LLaMA/Mistral 变体**: 预定义配置

### 训练系统

- **损失函数**: Cross-Entropy (支持 label smoothing)
- **优化器**: SGD, Adam, AdamW
- **学习率调度**: Warmup, Cosine Decay, Inverse Square Root, WarmupDecay
- **梯度裁剪**: 按范数/按值裁剪
- **混合精度训练 (AMP)**: FP16/FP32 混合精度
- **梯度检查点**: 内存优化训练
- **完整反向传播**: 所有层支持梯度更新

### Tokenizer 系统

- **BPE 分词器**: 字节对编码，支持训练词表
- **WordPiece 分词器**: BERT 风格分词
- **词表管理**: 支持 HuggingFace tokenizers.json 格式

### 推理优化

- **KV Cache**: 自回归生成加速（O(n²) → O(n)）
- **模型量化**: INT8/INT4/FP16 量化支持
- **逐通道量化**: per-channel 量化
- **增量解码器**: 支持流式生成

## 📖 使用示例

### 创建 Decoder-Only 模型

```rust
use rust_transformer::transformer::{TransformerModel, TransformerConfig};

// 创建配置
let config = TransformerConfig::decoder_only(
    32000,  // vocab_size
    768,    // embed_dim
    12,     // num_heads
)
.with_layers(0, 12)  // 12 层 decoder
.with_rmsnorm(true)  // 使用 RMSNorm
.with_rope(true);    // 使用 RoPE

// 创建模型
let model = TransformerModel::new(config);

// 打印模型信息
model.print_summary();
```

### 前向传播

```rust
use rust_transformer::tensor::Tensor;

// 创建输入 (batch_size=2, seq_len=10)
let input_ids = Tensor::from_2d(
    &[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]],
    Dtype::F32,
);

// 创建 causal mask
let causal_mask = model.create_causal_mask(10);

// 前向传播
let output = model.forward(&input_ids, None, Some(&causal_mask));
```

### 训练循环

```rust
use rust_transformer::training::{Trainer, TrainingConfig, CrossEntropyLoss, AdamW};
use rust_transformer::tensor::{Tensor, Dtype};

// 创建训练器
let trainer_config = TrainingConfig {
    batch_size: 32,
    seq_len: 128,
    learning_rate: 3e-4,
    weight_decay: 0.01,
    gradient_clip: 1.0,
    use_gradient_clip: true,
    warmup_steps: 1000,
    total_steps: 10000,
};
let mut trainer = Trainer::new(model, trainer_config);
let mut optimizer = AdamW::default_params(0.001, 0.01);

// 训练循环
for step in 0..num_steps {
    // 准备输入和目标
    let inputs = Tensor::from_vec(input_data, Dtype::F32);
    let targets = Tensor::from_vec(target_data, Dtype::F32);

    // 训练一步
    let loss = trainer.train_step(&inputs, &targets, &mut optimizer);

    // 打印进度
    if step % 100 == 0 {
        let lr = Trainer::get_lr_with_warmup(0.001, 1000, step);
        println!("Step {}: loss={:.4}, lr={:.6}", step, loss, lr);
    }
}
```

### 使用 KV Cache 推理

```rust
use rust_transformer::inference::kv_cache::{KvCache, KvCacheConfig, IncrementalDecoder};

// 创建 KV Cache 配置
let kv_config = KvCacheConfig {
    max_seq_len: 2048,
    batch_size: 1,
    num_heads: 12,
    head_dim: 64,
    enabled: true,
};

// 创建增量解码器
let mut decoder = IncrementalDecoder::new(kv_config);
decoder.begin_generation();

// 自回归生成
for step in 0..max_tokens {
    // 使用 KV Cache 加速注意力计算
    // ...
}
```

### 模型量化

```rust
use rust_transformer::inference::quantization::{Quantizer, QuantConfig, QuantType};

// 创建量化配置
let quant_config = QuantConfig {
    quant_type: QuantType::INT8,
    per_channel: true,
    activation_bits: 8,
    weight_bits: 8,
    symmetric: true,
};

// 创建量化器
let mut quantizer = Quantizer::new(quant_config);

// 量化权重
let quantized_weight = quantizer.quantize(&weight_tensor, "layer1.weight");

// 反量化
let dequantized = quantizer.dequantize(&quantized_weight, "layer1.weight");

// 获取压缩率
let ratio = quantizer.get_compression_ratio(); // INT8: 0.25 (75% 压缩)
```

## 🎓 学习目标

### 阶段 1：基础（1-2 周）
- [x] Tensor 结构体设计
- [x] 基础运算实现
- [x] 激活函数
- [x] 矩阵乘法
- [x] 反向传播核心（计算图、梯度追踪）

### 阶段 2：Transformer 组件（2-3 周）
- [x] Embedding 层
- [x] Self-Attention
- [x] Multi-Head Attention（含 GQA/MQA）
- [x] LayerNorm/RMSNorm
- [x] Feed-Forward 网络
- [x] RoPE 位置编码

### 阶段 3：完整模型（2-3 周）
- [x] Encoder-Decoder 架构
- [x] Decoder-Only 架构
- [x] 前向传播验证
- [x] LLaMA/Mistral 变体

### 阶段 4：训练系统（3-4 周）
- [x] 损失函数
- [x] 优化器
- [x] 学习率调度
- [x] 梯度裁剪
- [x] 混合精度训练 (AMP)
- [x] 梯度检查点
- [x] 完整反向传播

### 阶段 5：Tokenizer 系统
- [x] BPE 分词器
- [x] WordPiece 分词器
- [x] 词表管理
- [x] HuggingFace 格式兼容

### 阶段 6：推理优化
- [x] KV Cache 加速
- [x] 模型量化（INT8/INT4/FP16）
- [x] 增量解码器
- [x] 逐通道量化

### 阶段 7：性能优化（进阶）
- [ ] SIMD 向量化
- [ ] 多线程并行
- [ ] 内存池优化
- [ ] Flash Attention 2
- [ ] Paged Attention

## ⚠️ 注意事项

1. **性能预期**：纯 CPU 实现比 PyTorch+GPU 慢 10-100 倍，适合学习和小规模实验
2. **内存使用**：大模型训练需要大量内存，建议使用梯度检查点优化
3. **量化支持**：INT8/INT4 量化已实现，完整模型集成进行中
4. **长序列生成**：使用 KV Cache 可显著提升生成速度（2-4 倍加速）

## 📊 测试状态

当前项目包含 **159+ 个测试**，涵盖：

- **单元测试**：134 个（Tensor、NN 层、Transformer 组件）
- **反向传播测试**：6 个（梯度检查、XOR 收敛）
- **集成测试**：18 个（完整模型前向传播）
- **文档测试**：1 个

所有测试均通过 ✅

## 🔧 依赖

- `ndarray` - n 维数组
- `rand` - 随机数生成
- `serde` / `serde_json` - 序列化
- `openblas-src` - BLAS 加速（可选）

### 核心论文
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)

### 参考实现
- [The Annotated Transformer](https://nlp.seas.harvard.edu/2018/04/03/attention.html)
- [PyTorch Transformer Tutorial](https://pytorch.org/tutorials/beginner/transformer_tutorial.html)

## 🔧 依赖

- `ndarray` - n 维数组
- `rand` - 随机数生成
- `serde` - 序列化

## 📝 License

MIT License
