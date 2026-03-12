//! 文本生成工具
//!
//! 提供多种解码策略和生成配置

use crate::tensor::{Dtype, Tensor};
use crate::transformer::TransformerModel;

/// 生成配置
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// 最大生成长度
    pub max_length: usize,
    /// 温度参数（>1 更随机，<1 更确定）
    pub temperature: f32,
    /// Top-k 采样（0 表示禁用）
    pub top_k: usize,
    /// Top-p 采样（核采样，0 表示禁用）
    pub top_p: f32,
    /// 重复惩罚系数（1.0 表示无惩罚）
    pub repetition_penalty: f32,
    /// EOS token ID
    pub eos_token_id: Option<usize>,
    /// Pad token ID
    pub pad_token_id: Option<usize>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_length: 100,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.0,
            repetition_penalty: 1.0,
            eos_token_id: None,
            pad_token_id: None,
        }
    }
}

impl GenerationConfig {
    /// 创建贪婪解码配置
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,  // 温度=0 表示贪婪
            ..Default::default()
        }
    }

    /// 创建随机采样配置
    pub fn sampling(temperature: f32) -> Self {
        Self {
            temperature,
            ..Default::default()
        }
    }

    /// 创建 top-k 采样配置
    pub fn top_k(k: usize, temperature: f32) -> Self {
        Self {
            temperature,
            top_k: k,
            ..Default::default()
        }
    }

    /// 创建 top-p 采样配置（核采样）
    pub fn top_p(p: f32, temperature: f32) -> Self {
        Self {
            temperature,
            top_p: p,
            ..Default::default()
        }
    }

    /// 设置最大长度
    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    /// 设置 EOS token
    pub fn with_eos_token(mut self, eos_id: usize) -> Self {
        self.eos_token_id = Some(eos_id);
        self
    }
}

/// 文本生成器
pub struct TextGenerator {
    model: TransformerModel,
    config: GenerationConfig,
}

impl TextGenerator {
    /// 创建新的生成器
    pub fn new(model: TransformerModel, config: GenerationConfig) -> Self {
        Self { model, config }
    }

    /// 从模型创建生成器（使用默认配置）
    pub fn from_model(model: TransformerModel) -> Self {
        Self {
            model,
            config: GenerationConfig::default(),
        }
    }

    /// 生成文本
    ///
    /// # 参数
    /// * `input_ids` - 输入 prompt 的 token IDs，形状 (1, seq_len) 或 (batch, seq_len)
    ///
    /// # 返回
    /// 生成的完整 token IDs（包括输入）
    pub fn generate(&self, input_ids: &Tensor) -> Tensor {
        let mut current_ids = input_ids.clone();
        let mut generated_length = 0;

        while generated_length < self.config.max_length {
            // 生成下一个 token
            let next_token = if self.config.temperature == 0.0 {
                self.model.generate_greedy(&current_ids)
            } else {
                self.model.generate_next_token(&current_ids, self.config.temperature)
            };

            // 检查 EOS
            if let Some(eos_id) = self.config.eos_token_id {
                let token_val = next_token.data[[0, 0]] as usize;
                if token_val == eos_id {
                    break;
                }
            }

            // 将新 token 拼接到序列
            current_ids = self.concat_tokens(&current_ids, &next_token);
            generated_length += 1;
        }

        current_ids
    }

    /// 连接 token
    fn concat_tokens(&self, ids: &Tensor, new_token: &Tensor) -> Tensor {
        let shape = ids.shape();

        // 处理两种情况：
        // 1. ids 是 token IDs 形状 (batch, seq_len)
        // 2. ids 是 one-hot 形状 (batch, seq_len, vocab_size)

        if shape.len() == 2 {
            // token IDs 形状
            let batch_size = shape[0];
            let seq_len = shape[1];

            let mut new_data = Vec::with_capacity(batch_size * (seq_len + 1));

            // 复制原始数据
            for b in 0..batch_size {
                for s in 0..seq_len {
                    new_data.push(ids.data[[b, s]]);
                }
                // 添加新 token
                new_data.push(new_token.data[[b, 0]]);
            }

            Tensor {
                data: ndarray::ArrayD::from_shape_vec(vec![batch_size, seq_len + 1], new_data).unwrap(),
                dtype: Dtype::F32,
                requires_grad: false,
                grad: None,
                parents: vec![],
                is_leaf: false,
            }
        } else {
            // one-hot 形状 (简化处理，实际使用时应该用 token IDs)
            let batch_size = shape[0];
            let seq_len = shape[1];
            let vocab_size = self.model.config.vocab_size;

            let mut new_data = Vec::with_capacity(batch_size * (seq_len + 1) * vocab_size);

            // 复制原始数据
            for b in 0..batch_size {
                for s in 0..seq_len {
                    for v in 0..vocab_size {
                        new_data.push(ids.data[[b, s, v]]);
                    }
                }
                // 添加新 token（one-hot 编码）
                let token_id = new_token.data[[b, 0]] as usize;
                for v in 0..vocab_size {
                    if v == token_id {
                        new_data.push(1.0);
                    } else {
                        new_data.push(0.0);
                    }
                }
            }

            Tensor {
                data: ndarray::ArrayD::from_shape_vec(vec![batch_size, seq_len + 1, vocab_size], new_data).unwrap(),
                dtype: Dtype::F32,
                requires_grad: false,
                grad: None,
                parents: vec![],
                is_leaf: false,
            }
        }
    }
}

/// 批量生成结果
pub struct GenerationResult {
    /// 生成的 token IDs
    pub tokens: Vec<Vec<usize>>,
    /// 生成的文本（如果有 tokenizer）
    pub texts: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::TransformerConfig;

    #[test]
    fn test_generation_config() {
        let config = GenerationConfig::greedy();
        assert_eq!(config.temperature, 0.0);

        let config = GenerationConfig::sampling(0.8);
        assert_eq!(config.temperature, 0.8);

        let config = GenerationConfig::top_k(50, 0.9);
        assert_eq!(config.top_k, 50);
        assert_eq!(config.temperature, 0.9);

        let config = GenerationConfig::top_p(0.95, 0.8);
        assert_eq!(config.top_p, 0.95);
    }

    #[test]
    fn test_generator_creation() {
        let config = TransformerConfig::decoder_only(100, 64, 4)
            .with_layers(0, 2);
        let model = TransformerModel::new(config);
        let generator = TextGenerator::from_model(model);

        // 验证生成器创建成功
        assert_eq!(generator.config.max_length, 100);
    }
}
