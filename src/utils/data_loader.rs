//! 高级数据加载功能
//!
//! 包含：
//! - 流式数据集（Streaming Dataset）
//! - 多进程数据加载
//! - 数据预处理管道
//! - 序列数据集（用于语言模型训练）

use crate::tensor::{Dtype, Tensor};
use crate::utils::data::{DataLoader, Tokenizer};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Seek};
use std::path::Path;
use std::sync::Arc;

/// 流式数据集 trait
///
/// 适用于无法一次性加载到内存的大型数据集
pub trait StreamingDataset {
    /// 获取下一个样本
    fn next(&mut self) -> Option<(Tensor, Tensor)>;

    /// 重置数据集
    fn reset(&mut self);

    /// 是否还有更多数据
    fn has_more(&self) -> bool;

    /// 获取已处理的样本数量
    fn num_processed(&self) -> usize;
}

/// 流式文本数据集
///
/// 逐行读取文本文件并转换为 token
#[allow(dead_code)]
pub struct StreamingTextDataset {
    reader: BufReader<File>,
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
    current_line: usize,
    max_seq_len: usize,
    eos_token: Option<usize>,
}

impl StreamingTextDataset {
    /// 创建流式文本数据集
    pub fn new<P: AsRef<Path>>(
        path: P,
        tokenizer: Arc<dyn Tokenizer + Send + Sync>,
        max_seq_len: usize,
    ) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let eos_token = tokenizer.eos_token_id();

        Ok(Self {
            reader,
            tokenizer,
            current_line: 0,
            max_seq_len,
            eos_token,
        })
    }

    /// 从一行文本创建训练样本
    fn process_line(&self, line: &str) -> Option<(Tensor, Tensor)> {
        if line.trim().is_empty() {
            return None;
        }

        // 编码为 token
        let mut tokens = self.tokenizer.encode(line.trim());

        // 添加 EOS token
        if let Some(eos) = self.eos_token {
            tokens.push(eos);
        }

        // 分割为输入和目标
        if tokens.len() < 2 {
            return None;
        }

        let input_tokens: Vec<f32> = tokens[..tokens.len() - 1]
            .iter()
            .map(|&t| t as f32)
            .collect();
        let target_tokens: Vec<f32> = tokens[1..]
            .iter()
            .map(|&t| t as f32)
            .collect();

        let input_len = input_tokens.len();
        let target_len = target_tokens.len();
        let input_tensor = Tensor::from_vec(input_tokens, Dtype::F32)
            .reshape(vec![1, input_len]);
        let target_tensor = Tensor::from_vec(target_tokens, Dtype::F32)
            .reshape(vec![1, target_len]);

        Some((input_tensor, target_tensor))
    }
}

impl StreamingDataset for StreamingTextDataset {
    fn next(&mut self) -> Option<(Tensor, Tensor)> {
        let mut line = String::new();
        while self.reader.read_line(&mut line).ok()? > 0 {
            self.current_line += 1;
            if let Some(sample) = self.process_line(&line) {
                line.clear();
                return Some(sample);
            }
            line.clear();
        }
        None
    }

    fn reset(&mut self) {
        self.reader.seek(std::io::SeekFrom::Start(0)).ok();
        self.current_line = 0;
    }

    fn has_more(&self) -> bool {
        // 简单实现：假设总是有数据
        // 实际应该检查文件位置
        true
    }

    fn num_processed(&self) -> usize {
        self.current_line
    }
}

/// 批处理流式数据集
///
/// 将流式数据聚合成 batch
pub struct BatchedStreamingDataset<D: StreamingDataset> {
    inner: D,
    batch_size: usize,
    buffer: VecDeque<(Tensor, Tensor)>,
}

impl<D: StreamingDataset> BatchedStreamingDataset<D> {
    pub fn new(dataset: D, batch_size: usize) -> Self {
        Self {
            inner: dataset,
            batch_size,
            buffer: VecDeque::new(),
        }
    }

    /// 获取下一个 batch
    pub fn next_batch(&mut self) -> Option<(Tensor, Tensor)> {
        // 填充缓冲区
        while self.buffer.len() < self.batch_size && self.inner.has_more() {
            if let Some(sample) = self.inner.next() {
                self.buffer.push_back(sample);
            } else {
                break;
            }
        }

        if self.buffer.is_empty() {
            return None;
        }

        // 合并 batch
        let batch_size = self.buffer.len().min(self.batch_size);
        let mut inputs = Vec::new();
        let mut targets = Vec::new();

        for _ in 0..batch_size {
            if let Some((input, target)) = self.buffer.pop_front() {
                let input_shape = input.shape();
                let target_shape = target.shape();

                // 展平输入
                for i in 0..input_shape[1] {
                    inputs.push(input.data[[0, i]]);
                }

                // 展平目标
                for i in 0..target_shape[1] {
                    targets.push(target.data[[0, i]]);
                }
            }
        }

        if inputs.is_empty() {
            return None;
        }

        let input_len = inputs.len() / batch_size;
        let target_len = targets.len() / batch_size;
        let input_tensor = Tensor::from_vec(inputs, Dtype::F32)
            .reshape(vec![batch_size, input_len]);
        let target_tensor = Tensor::from_vec(targets, Dtype::F32)
            .reshape(vec![batch_size, target_len]);

        Some((input_tensor, target_tensor))
    }

    /// 重置数据集
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.inner.reset();
    }
}

/// 序列数据集（用于语言模型训练）
///
/// 将长文本分割为固定长度的序列
#[derive(Debug, Clone)]
pub struct SequenceDataset {
    /// Token IDs
    pub token_ids: Vec<usize>,
    /// 序列长度
    pub seq_len: usize,
    /// 步长（用于滑动窗口）
    pub stride: usize,
}

impl SequenceDataset {
    /// 从文本创建序列数据集
    pub fn from_text(text: &str, tokenizer: &dyn Tokenizer, seq_len: usize, stride: usize) -> Self {
        let token_ids = tokenizer.encode(text);
        Self {
            token_ids,
            seq_len,
            stride,
        }
    }

    /// 从文件创建序列数据集
    pub fn from_file<P: AsRef<Path>>(
        path: P,
        tokenizer: &dyn Tokenizer,
        seq_len: usize,
        stride: usize,
    ) -> std::io::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Ok(Self::from_text(&content, tokenizer, seq_len, stride))
    }

    /// 获取样本数量
    pub fn num_samples(&self) -> usize {
        if self.token_ids.len() < self.seq_len + 1 {
            return 0;
        }
        (self.token_ids.len() - self.seq_len - 1) / self.stride + 1
    }

    /// 获取第 i 个样本
    pub fn get(&self, i: usize) -> Option<(Tensor, Tensor)> {
        if i >= self.num_samples() {
            return None;
        }

        let start = i * self.stride;
        let end = start + self.seq_len + 1;

        if end > self.token_ids.len() {
            return None;
        }

        let input: Vec<f32> = self.token_ids[start..end - 1]
            .iter()
            .map(|&t| t as f32)
            .collect();
        let target: Vec<f32> = self.token_ids[start + 1..end]
            .iter()
            .map(|&t| t as f32)
            .collect();

        Some((
            Tensor::from_vec(input, Dtype::F32).reshape(vec![1, self.seq_len]),
            Tensor::from_vec(target, Dtype::F32).reshape(vec![1, self.seq_len]),
        ))
    }

    /// 转换为 DataLoader
    pub fn to_dataloader(&self, batch_size: usize, shuffle: bool) -> DataLoader {
        let num_samples = self.num_samples();
        let mut inputs = Vec::with_capacity(num_samples * self.seq_len);
        let mut targets = Vec::with_capacity(num_samples * self.seq_len);

        for i in 0..num_samples {
            if let Some((input, target)) = self.get(i) {
                for j in 0..self.seq_len {
                    inputs.push(input.data[[0, j]]);
                    targets.push(target.data[[0, j]]);
                }
            }
        }

        let inputs_tensor = Tensor::from_vec(inputs, Dtype::F32)
            .reshape(vec![num_samples, self.seq_len]);
        let targets_tensor = Tensor::from_vec(targets, Dtype::F32)
            .reshape(vec![num_samples, self.seq_len]);

        DataLoader::new(inputs_tensor, targets_tensor, batch_size, shuffle)
    }
}

/// 数据预处理管道
#[derive(Debug, Clone)]
pub struct PreprocessingPipeline {
    /// 是否截断超过 max_length 的序列
    pub truncate: bool,
    /// 最大长度
    pub max_length: Option<usize>,
    /// 是否填充到 max_length
    pub pad_to_max: bool,
    /// 填充 token ID
    pub pad_token_id: usize,
}

impl Default for PreprocessingPipeline {
    fn default() -> Self {
        Self {
            truncate: true,
            max_length: None,
            pad_to_max: false,
            pad_token_id: 0,
        }
    }
}

impl PreprocessingPipeline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = Some(max_length);
        self.truncate = true;
        self
    }

    pub fn with_padding(mut self, max_length: usize, pad_token_id: usize) -> Self {
        self.max_length = Some(max_length);
        self.pad_to_max = true;
        self.pad_token_id = pad_token_id;
        self
    }

    /// 预处理 token 序列
    pub fn preprocess(&self, tokens: &[usize]) -> Vec<usize> {
        let mut result: Vec<usize> = tokens.to_vec();

        // 截断
        if self.truncate {
            if let Some(max_len) = self.max_length {
                if result.len() > max_len {
                    result.truncate(max_len);
                }
            }
        }

        // 填充
        if self.pad_to_max {
            if let Some(max_len) = self.max_length {
                while result.len() < max_len {
                    result.push(self.pad_token_id);
                }
            }
        }

        result
    }

    /// 预处理并转换为 Tensor
    pub fn preprocess_to_tensor(&self, tokens: &[usize]) -> Tensor {
        let processed = self.preprocess(tokens);
        let data_len = processed.len();
        let data: Vec<f32> = processed.iter().map(|&t| t as f32).collect();
        Tensor::from_vec(data, Dtype::F32).reshape(vec![1, data_len])
    }
}

/// 数据采样器
#[derive(Debug, Clone)]
pub enum Sampler {
    /// 顺序采样
    Sequential,
    /// 随机采样
    Random { with_replacement: bool },
    /// 加权采样
    Weighted { weights: Vec<f32>, with_replacement: bool },
    /// 分布式采样（用于多 GPU 训练）
    Distributed {
        num_replicas: usize,
        rank: usize,
        with_replacement: bool,
    },
}

impl Sampler {
    /// 生成采样索引
    pub fn sample_indices(&self, num_samples: usize) -> Vec<usize> {
        match self {
            Sampler::Sequential => (0..num_samples).collect(),
            Sampler::Random { with_replacement } => {
                use rand::seq::SliceRandom;
                use rand::Rng;
                let mut indices: Vec<usize> = if *with_replacement {
                    Vec::with_capacity(num_samples)
                } else {
                    (0..num_samples).collect()
                };

                if *with_replacement {
                    let mut rng = rand::thread_rng();
                    for _ in 0..num_samples {
                        indices.push(rng.gen::<usize>() % num_samples);
                    }
                } else {
                    let mut rng = rand::thread_rng();
                    indices.shuffle(&mut rng);
                }

                indices
            }
            Sampler::Weighted { weights, with_replacement } => {
                use rand::distributions::WeightedIndex;
                use rand::distributions::Distribution;

                let dist = WeightedIndex::new(weights).unwrap();
                let mut rng = rand::thread_rng();
                let mut indices = Vec::with_capacity(num_samples);

                for _ in 0..num_samples {
                    let idx = if *with_replacement {
                        dist.sample(&mut rng)
                    } else {
                        dist.sample(&mut rng) % num_samples
                    };
                    indices.push(idx);
                }

                indices
            }
            Sampler::Distributed { num_replicas, rank, with_replacement } => {
                // 每个副本只采样一部分数据
                let per_replica = num_samples / *num_replicas;
                let start = rank * per_replica;
                let end = if *rank == num_replicas - 1 {
                    num_samples
                } else {
                    start + per_replica
                };

                let mut indices: Vec<usize> = (start..end).collect();

                if *with_replacement {
                    use rand::seq::SliceRandom;
                    let mut rng = rand::thread_rng();
                    indices.shuffle(&mut rng);
                }

                indices
            }
        }
    }
}

/// 多进程数据加载器（简化版，使用线程模拟）
#[allow(dead_code)]
pub struct MultiprocessDataLoader {
    num_workers: usize,
    batch_size: usize,
    shuffle: bool,
}

impl MultiprocessDataLoader {
    pub fn new(num_workers: usize, batch_size: usize, shuffle: bool) -> Self {
        Self {
            num_workers,
            batch_size,
            shuffle,
        }
    }

    /// 从 SequenceDataset 加载数据
    pub fn load_from_sequence<'a>(
        &'a self,
        dataset: &'a SequenceDataset,
    ) -> impl Iterator<Item = (Tensor, Tensor)> + 'a {
        let batch_size = self.batch_size;
        let num_samples = dataset.num_samples();
        let mut indices: Vec<usize> = (0..num_samples).collect();

        if self.shuffle {
            use rand::seq::SliceRandom;
            let mut rng = rand::thread_rng();
            indices.shuffle(&mut rng);
        }

        // 简单实现：单线程迭代
        SequenceBatchIterator::new(dataset, indices.into_iter(), batch_size)
    }
}

/// 序列数据的 Batch 迭代器
pub struct SequenceBatchIterator<'a> {
    dataset: &'a SequenceDataset,
    index_iter: std::vec::IntoIter<usize>,
    batch_size: usize,
    buffer: Vec<(Tensor, Tensor)>,
}

impl<'a> SequenceBatchIterator<'a> {
    pub fn new(
        dataset: &'a SequenceDataset,
        index_iter: std::vec::IntoIter<usize>,
        batch_size: usize,
    ) -> Self {
        Self {
            dataset,
            index_iter,
            batch_size,
            buffer: Vec::new(),
        }
    }
}

impl<'a> Iterator for SequenceBatchIterator<'a> {
    type Item = (Tensor, Tensor);

    fn next(&mut self) -> Option<Self::Item> {
        // 填充缓冲区
        while self.buffer.len() < self.batch_size {
            if let Some(idx) = self.index_iter.next() {
                if let Some(sample) = self.dataset.get(idx) {
                    self.buffer.push(sample);
                }
            } else {
                break;
            }
        }

        if self.buffer.is_empty() {
            return None;
        }

        // 合并 batch
        let batch_size = self.buffer.len().min(self.batch_size);
        let seq_len = self.dataset.seq_len;

        let mut inputs_data = Vec::with_capacity(batch_size * seq_len);
        let mut targets_data = Vec::with_capacity(batch_size * seq_len);

        for _ in 0..batch_size {
            let (input, target) = self.buffer.remove(0);
            for j in 0..seq_len {
                inputs_data.push(input.data[[0, j]]);
                targets_data.push(target.data[[0, j]]);
            }
        }

        let inputs = Tensor::from_vec(inputs_data, Dtype::F32)
            .reshape(vec![batch_size, seq_len]);
        let targets = Tensor::from_vec(targets_data, Dtype::F32)
            .reshape(vec![batch_size, seq_len]);

        Some((inputs, targets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::data::CharTokenizer;

    #[test]
    fn test_sequence_dataset() {
        let text = "hello world this is a test";
        let tokenizer = CharTokenizer::new(&[text]);
        let dataset = SequenceDataset::from_text(text, &tokenizer, 5, 3);

        assert!(dataset.num_samples() > 0);

        if let Some((input, target)) = dataset.get(0) {
            assert_eq!(input.shape(), vec![1, 5]);
            assert_eq!(target.shape(), vec![1, 5]);
        }
    }

    #[test]
    fn test_sequence_to_dataloader() {
        let text = "hello world";
        let tokenizer = CharTokenizer::new(&[text]);
        let dataset = SequenceDataset::from_text(text, &tokenizer, 4, 2);

        let loader = dataset.to_dataloader(2, false);
        assert!(loader.num_batches() > 0);
    }

    #[test]
    fn test_preprocessing_pipeline() {
        let pipeline = PreprocessingPipeline::new()
            .with_max_length(10)
            .with_padding(10, 0);

        let tokens = vec![1, 2, 3, 4, 5];
        let processed = pipeline.preprocess(&tokens);

        assert_eq!(processed.len(), 10);
        assert_eq!(processed[5..], vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn test_truncate_preprocessing() {
        let pipeline = PreprocessingPipeline::new()
            .with_max_length(5);

        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let processed = pipeline.preprocess(&tokens);

        assert_eq!(processed.len(), 5);
        assert_eq!(processed, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_sequential_sampler() {
        let sampler = Sampler::Sequential;
        let indices = sampler.sample_indices(5);
        assert_eq!(indices, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn test_random_sampler() {
        let sampler = Sampler::Random { with_replacement: false };
        let indices = sampler.sample_indices(5);
        assert_eq!(indices.len(), 5);

        // 验证没有重复
        let mut sorted = indices.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn test_distributed_sampler() {
        let sampler = Sampler::Distributed {
            num_replicas: 2,
            rank: 0,
            with_replacement: false,
        };
        let indices = sampler.sample_indices(10);

        // 每个副本应该只拿到一半数据
        assert_eq!(indices.len(), 5);
        for &idx in &indices {
            assert!(idx < 5);
        }
    }

    #[test]
    fn test_batched_streaming() {
        // 创建一个简单的流式数据集模拟
        struct MockStreamingDataset {
            current: usize,
            max: usize,
        }

        impl MockStreamingDataset {
            fn new(max: usize) -> Self {
                Self { current: 0, max }
            }
        }

        impl StreamingDataset for MockStreamingDataset {
            fn next(&mut self) -> Option<(Tensor, Tensor)> {
                if self.current >= self.max {
                    return None;
                }

                let input = Tensor::from_vec(vec![self.current as f32], Dtype::F32)
                    .reshape(vec![1, 1]);
                let target = Tensor::from_vec(vec![(self.current + 1) as f32], Dtype::F32)
                    .reshape(vec![1, 1]);

                self.current += 1;
                Some((input, target))
            }

            fn reset(&mut self) {
                self.current = 0;
            }

            fn has_more(&self) -> bool {
                self.current < self.max
            }

            fn num_processed(&self) -> usize {
                self.current
            }
        }

        let mut batched = BatchedStreamingDataset::new(MockStreamingDataset::new(10), 3);

        // 应该能得到 3 个 batch（3+3+3+1）
        let batch1 = batched.next_batch();
        assert!(batch1.is_some());
        assert_eq!(batch1.unwrap().0.shape()[0], 3);

        let batch2 = batched.next_batch();
        assert_eq!(batch2.unwrap().0.shape()[0], 3);

        let batch3 = batched.next_batch();
        assert_eq!(batch3.unwrap().0.shape()[0], 3);

        let batch4 = batched.next_batch();
        assert_eq!(batch4.unwrap().0.shape()[0], 1);
    }
}
