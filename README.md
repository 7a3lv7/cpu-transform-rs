# Rust Transformer

用 Rust 从零实现的 Transformer 架构，用于学习目的。

## 🎯 项目目标

- **深入理解 Transformer**：通过从零实现，理解每个组件的工作原理
- **掌握 Rust 系统编程**：学习所有权、泛型、SIMD 等 Rust 特性
- **纯 CPU 实现**：不依赖 GPU/CUDA，专注于算法理解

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
│   │   ├── tensor.rs          # Tensor 结构体
│   │   ├── ops.rs             # 激活函数和运算
│   │   └── linalg.rs          # 线性代数
│   ├── nn/                    # 神经网络层
│   │   ├── mod.rs
│   │   ├── linear.rs          # 线性层
│   │   ├── embedding.rs       # Embedding + RoPE
│   │   ├── layernorm.rs       # LayerNorm/RMSNorm
│   │   └── activation.rs      # 激活函数
│   ├── transformer/           # Transformer 组件
│   │   ├── mod.rs
│   │   ├── attention.rs       # Self-Attention
│   │   ├── multihead.rs       # Multi-Head (支持 GQA/MQA)
│   │   ├── encoder.rs         # Encoder 层
│   │   ├── decoder.rs         # Decoder 层 (含 Decoder-Only)
│   │   └── model.rs           # 完整模型
│   ├── training/              # 训练系统
│   │   ├── mod.rs
│   │   ├── loss.rs            # 损失函数
│   │   ├── optimizer.rs       # 优化器 (SGD/Adam/AdamW)
│   │   └── scheduler.rs       # 学习率调度
│   └── utils/                 # 工具函数
│       ├── mod.rs
│       ├── data.rs            # 数据加载
│       └── debug.rs           # 调试工具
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

- n 维张量支持
- f32/f16 数据类型
- 基础运算：加减乘除、矩阵乘法
- 激活函数：ReLU, GELU, Sigmoid, Tanh, Swish
- 归一化：Softmax, LayerNorm, RMSNorm

### Transformer 组件

- **Self-Attention**: Scaled Dot-Product Attention
- **Multi-Head Attention**: 标准多头注意力
- **GQA/MQA**: Grouped-Query / Multi-Query Attention（长序列优化）
- **RoPE**: 旋转位置编码（长序列更稳定）
- **RMSNorm**: 更稳定的归一化（LLaMA 风格）
- **SwiGLU**: Swish Gated Linear Unit（可选 FFN 变体）

### 模型架构

- **Decoder-Only**: GPT 风格（推荐）
- **Encoder-Only**: BERT 风格
- **Encoder-Decoder**: 原始 Transformer

### 训练系统

- **损失函数**: Cross-Entropy (支持 label smoothing)
- **优化器**: SGD, Adam, AdamW
- **学习率调度**: Warmup, Cosine Decay, Inverse Square Root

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
use rust_transformer::training::{CrossEntropyLoss, AdamW, Optimizer, Loss};

let loss_fn = CrossEntropyLoss::new();
let mut optimizer = AdamW::default_params(0.001, 0.01);

for step in 0..num_steps {
    // 前向传播
    let logits = model.forward(&input_ids, None, Some(&causal_mask));

    // 计算损失
    let loss = loss_fn.forward(&logits, &targets);

    // 反向传播（需要实现）
    // let grads = loss_fn.backward(&logits, &targets);

    // 优化器 step（需要实现参数更新）
    // optimizer.step(&mut params, &grads);
}
```

## 🎓 学习目标

### 阶段 1：基础（1-2 周）
- [x] Tensor 结构体设计
- [x] 基础运算实现
- [x] 激活函数
- [x] 矩阵乘法

### 阶段 2：Transformer 组件（2-3 周）
- [x] Embedding 层
- [x] Self-Attention
- [x] Multi-Head Attention（含 GQA/MQA）
- [x] LayerNorm/RMSNorm
- [x] Feed-Forward 网络

### 阶段 3：完整模型（2-3 周）
- [x] Encoder-Decoder 架构
- [x] Decoder-Only 架构
- [x] 前向传播验证

### 阶段 4：训练系统（3-4 周）
- [x] 损失函数
- [x] 优化器
- [x] 学习率调度
- [ ] 完整反向传播（待实现）

### 阶段 5：性能优化（进阶）
- [ ] SIMD 向量化
- [ ] 多线程并行
- [ ] 内存池优化
- [ ] Flash Attention 思想

## ⚠️ 注意事项

1. **性能预期**：纯 CPU 实现比 PyTorch+GPU 慢 10-100 倍
2. **训练功能**：目前仅实现前向传播，完整训练需要实现反向传播
3. **调试难度**：数值 bug 难以定位，需要耐心

## 📚 学习资源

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
