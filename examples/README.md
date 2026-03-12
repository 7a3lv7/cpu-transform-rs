# Rust Transformer 示例

本目录包含多个使用 `rust_transformer` 库的示例程序，帮助你快速上手。

## 运行示例

### 示例 1: 基本推理

展示如何创建模型并执行基本的前向传播推理。

```bash
cargo run --example 01_basic 推理
```

**学习要点：**
- 创建 `TransformerConfig` 配置
- 初始化 `TransformerModel` 模型
- 执行前向传播获取 logits
- 解析预测结果

---

### 示例 2: 文本生成

展示如何使用自回归方式生成文本序列。

```bash
cargo run --example 02_文本生成
```

**学习要点：**
- 构建简单的词表映射
- 实现自回归生成循环
- 使用 temperature 控制采样
- 贪婪采样策略

---

### 示例 3: 模型训练

展示如何训练一个 Transformer 模型。

```bash
cargo run --example 03_模型训练
```

**学习要点：**
- 创建优化器（Adam）
- 准备训练数据
- 实现训练循环
- 计算损失和反向传播
- 评估训练效果（Perplexity）

---

### 示例 4: 量化推理

展示如何使用量化技术加速推理。

```bash
cargo run --example 04_量化推理
```

**学习要点：**
- INT8 量化原理
- 量化参数计算（scale, zero_point）
- 量化/反量化过程
- 量化误差分析

---

## 示例代码结构

```
examples/
├── 01_basic 推理.rs      # 基本推理
├── 02_文本生成.rs        # 自回归文本生成
├── 03_模型训练.rs        # 完整训练循环
└── 04_量化推理.rs        # 量化推理演示
```

---

## 常见问题

### Q: 如何修改模型大小？

在示例中修改 `TransformerConfig` 的参数：

```rust
let config = TransformerConfig::decoder_only(
    vocab_size,   // 词表大小
    embed_dim,    // 嵌入维度
    num_heads,    // 注意力头数
)
.with_layers(num_decoder_layers, 0, 0)
.with_ffn_dim(ffn_dim);
```

### Q: 如何使用自己的数据训练？

参考示例 3，你需要：
1. 准备 token IDs 格式的数据
2. 创建合适的 `DataLoader`
3. 实现训练循环

### Q: 如何保存和加载模型？

使用 `utils::serialize` 模块：

```rust
use rust_transformer::utils::serialize;

// 保存模型
serialize::save_model(&model, "path/to/model.bin")?;

// 加载模型
let model: TransformerModel = serialize::load_model("path/to/model.bin")?;
```

---

## 下一步

学习完这些示例后，你可以：
- 阅读 `src/` 源码了解实现细节
- 修改示例参数进行实验
- 创建自己的项目使用 `rust_transformer`
