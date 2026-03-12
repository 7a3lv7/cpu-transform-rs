//! 数据处理工具

use crate::tensor::{Dtype, Tensor};

/// 数据加载器
#[derive(Debug, Clone)]
pub struct DataLoader {
    /// 输入数据
    pub inputs: Tensor,
    /// 目标数据
    pub targets: Tensor,
    /// batch 大小
    pub batch_size: usize,
    /// 是否打乱
    pub shuffle: bool,
}

impl DataLoader {
    /// 创建数据加载器
    pub fn new(inputs: Tensor, targets: Tensor, batch_size: usize, shuffle: bool) -> Self {
        let input_shape = inputs.shape();
        let target_shape = targets.shape();

        assert_eq!(input_shape[0], target_shape[0], "inputs and targets must have same batch size");

        Self {
            inputs,
            targets,
            batch_size,
            shuffle,
        }
    }

    /// 创建简单数据加载器（从 vec 创建）
    pub fn from_vec(
        inputs: Vec<Vec<f32>>,
        targets: Vec<Vec<f32>>,
        batch_size: usize,
        shuffle: bool,
    ) -> Self {
        let batch_dim = inputs.len();
        assert_eq!(batch_dim, targets.len());

        let input_dim = inputs[0].len();
        let target_dim = targets[0].len();

        let inputs_flat: Vec<f32> = inputs.into_iter().flatten().collect();
        let targets_flat: Vec<f32> = targets.into_iter().flatten().collect();

        let inputs_tensor = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_dim, input_dim], inputs_flat).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        let targets_tensor = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_dim, target_dim], targets_flat).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        Self::new(inputs_tensor, targets_tensor, batch_size, shuffle)
    }

    /// 获取 batch 数量
    pub fn num_batches(&self) -> usize {
        let input_shape = self.inputs.shape();
        (input_shape[0] + self.batch_size - 1) / self.batch_size
    }

    /// 获取第 i 个 batch
    pub fn get_batch(&self, i: usize) -> (Tensor, Tensor) {
        let input_shape = self.inputs.shape();
        let target_shape = self.targets.shape();

        let start = i * self.batch_size;
        let end = ((i + 1) * self.batch_size).min(input_shape[0]);

        let batch_inputs = self.inputs.slice(&[start..end, 0..input_shape[1]]);
        let batch_targets = self.targets.slice(&[start..end, 0..target_shape[1]]);

        (batch_inputs, batch_targets)
    }

    /// 获取迭代器
    pub fn iter(&self) -> BatchIterator<'_> {
        BatchIterator::new(&self.inputs, &self.targets, self.batch_size, self.shuffle)
    }
}

/// Batch 迭代器
pub struct BatchIterator<'a> {
    inputs: &'a Tensor,
    targets: &'a Tensor,
    batch_size: usize,
    current_batch: usize,
    num_batches: usize,
    indices: Vec<usize>,
}

impl<'a> BatchIterator<'a> {
    pub fn new(inputs: &'a Tensor, targets: &'a Tensor, batch_size: usize, shuffle: bool) -> Self {
        let input_shape = inputs.shape();
        let num_samples = input_shape[0];
        let num_batches = (num_samples + batch_size - 1) / batch_size;

        let mut indices: Vec<usize> = (0..num_samples).collect();
        if shuffle {
            use rand::seq::SliceRandom;
            let mut rng = rand::thread_rng();
            indices.shuffle(&mut rng);
        }

        Self {
            inputs,
            targets,
            batch_size,
            current_batch: 0,
            num_batches,
            indices,
        }
    }

    pub fn next(&mut self) -> Option<(Tensor, Tensor)> {
        if self.current_batch >= self.num_batches {
            return None;
        }

        let input_shape = self.inputs.shape();
        let target_shape = self.targets.shape();

        let start = self.current_batch * self.batch_size;
        let end = ((self.current_batch + 1) * self.batch_size).min(input_shape[0]);

        // 获取当前 batch 的索引
        let batch_indices: Vec<usize> = self.indices[start..end].to_vec();

        // 收集 batch 数据
        let mut batch_inputs = Vec::with_capacity(batch_indices.len() * input_shape[1]);
        let mut batch_targets = Vec::with_capacity(batch_indices.len() * target_shape[1]);

        for &idx in &batch_indices {
            for j in 0..input_shape[1] {
                batch_inputs.push(self.inputs.data[[idx, j]]);
            }
            for j in 0..target_shape[1] {
                batch_targets.push(self.targets.data[[idx, j]]);
            }
        }

        let inputs_tensor = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_indices.len(), input_shape[1]], batch_inputs).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        let targets_tensor = Tensor {
            data: ndarray::ArrayD::from_shape_vec(vec![batch_indices.len(), target_shape[1]], batch_targets).unwrap(),
            dtype: Dtype::F32,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        };

        self.current_batch += 1;
        Some((inputs_tensor, targets_tensor))
    }
}

/// Tokenizer 接口（简化版）
pub trait Tokenizer {
    /// 编码文本为 token IDs
    fn encode(&self, text: &str) -> Vec<usize>;

    /// 解码 token IDs 为文本
    fn decode(&self, tokens: &[usize]) -> String;

    /// 获取词汇表大小
    fn vocab_size(&self) -> usize;

    /// 获取特殊 token ID
    fn pad_token_id(&self) -> Option<usize>;
    fn eos_token_id(&self) -> Option<usize>;
    fn bos_token_id(&self) -> Option<usize>;
}

/// 简单字符级 Tokenizer
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct CharTokenizer {
    pub char_to_idx: std::collections::HashMap<char, usize>,
    pub idx_to_char: Vec<char>,
}

#[allow(dead_code)]
impl CharTokenizer {
    pub fn new(texts: &[&str]) -> Self {
        let mut chars: std::collections::HashSet<char> = std::collections::HashSet::new();
        for text in texts {
            for c in text.chars() {
                chars.insert(c);
            }
        }

        let mut idx_to_char: Vec<char> = chars.into_iter().collect();
        idx_to_char.sort();

        let char_to_idx: std::collections::HashMap<char, usize> = idx_to_char
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i))
            .collect();

        Self {
            char_to_idx,
            idx_to_char,
        }
    }

    pub fn encode_char(&self, c: char) -> usize {
        *self.char_to_idx.get(&c).unwrap_or(&0)
    }

    pub fn decode_char(&self, idx: usize) -> char {
        if idx < self.idx_to_char.len() {
            self.idx_to_char[idx]
        } else {
            self.idx_to_char[0]
        }
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        text.chars().map(|c| self.encode_char(c)).collect()
    }

    fn decode(&self, tokens: &[usize]) -> String {
        tokens.iter().map(|&t| self.decode_char(t)).collect()
    }

    fn vocab_size(&self) -> usize {
        self.idx_to_char.len()
    }

    fn pad_token_id(&self) -> Option<usize> {
        Some(0)
    }

    fn eos_token_id(&self) -> Option<usize> {
        Some(1)
    }

    fn bos_token_id(&self) -> Option<usize> {
        Some(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dataloader() {
        let inputs = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
            vec![10.0, 11.0, 12.0],
        ];
        let targets = vec![
            vec![0.0],
            vec![1.0],
            vec![0.0],
            vec![1.0],
        ];

        let loader = DataLoader::from_vec(inputs, targets, 2, false);
        assert_eq!(loader.num_batches(), 2);

        let (batch_inputs, batch_targets) = loader.get_batch(0);
        assert_eq!(batch_inputs.shape(), vec![2, 3]);
        assert_eq!(batch_targets.shape(), vec![2, 1]);
    }

    #[test]
    fn test_batch_iterator() {
        let inputs = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Dtype::F32)
            .reshape(vec![3, 2]);
        let targets = Tensor::from_vec(vec![0.0, 1.0, 0.0], Dtype::F32)
            .reshape(vec![3, 1]);

        let mut iter = BatchIterator::new(&inputs, &targets, 2, false);

        let (batch1, _) = iter.next().unwrap();
        assert_eq!(batch1.shape(), vec![2, 2]);

        let (batch2, _) = iter.next().unwrap();
        assert_eq!(batch2.shape(), vec![1, 2]);

        assert!(iter.next().is_none());
    }

    #[test]
    fn test_char_tokenizer() {
        let texts = ["hello", "world"];
        let tokenizer = CharTokenizer::new(&texts);

        let tokens = tokenizer.encode("hello");
        let decoded = tokenizer.decode(&tokens);
        assert_eq!(decoded, "hello");

        assert!(tokenizer.vocab_size() >= 7); // h, e, l, o, w, r, d
    }
}
