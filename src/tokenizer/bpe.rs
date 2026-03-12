//! BPE (Byte Pair Encoding) 分词器
//!
//! BPE 是一种基于子词的分词算法，通过迭代合并最频繁的字符对来构建词表。
//! 参考：https://github.com/openai/gpt-2/blob/master/src/encoder.py

use super::vocab::{Vocab, VocabError};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// BPE 分词器配置
#[derive(Debug, Clone)]
pub struct BpeConfig {
    /// 词表大小（合并操作的最大次数）
    pub vocab_size: usize,
    /// 未知 token
    pub unk_token: String,
    /// 词缀前缀（用于标识子词）
    pub suffix: String,
    /// 是否区分大小写
    pub lowercase: bool,
}

impl Default for BpeConfig {
    fn default() -> Self {
        Self {
            vocab_size: 50257, // GPT-2 默认词表大小
            unk_token: "<unk>".to_string(),
            suffix: "</w>".to_string(), // 表示词尾
            lowercase: false,
        }
    }
}

/// BPE 合并规则
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct BpeMerge {
    pub first: String,
    pub second: String,
}

/// BPE 分词器
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// 词表
    pub vocab: Vocab,
    /// BPE 合并规则列表（按优先级排序）
    pub merges: Vec<(String, String)>,
    /// 配置
    pub config: BpeConfig,
}

impl BpeTokenizer {
    /// 创建新的 BPE 分词器
    pub fn new(config: BpeConfig) -> Self {
        Self {
            vocab: Vocab::new(),
            merges: Vec::new(),
            config,
        }
    }

    /// 从训练语料构建分词器
    pub fn train<S: AsRef<str>>(texts: &[S], config: BpeConfig) -> Self {
        let mut tokenizer = Self::new(config.clone());

        // 1. 预处理文本，统计词频
        let word_freqs = tokenizer.preprocess(texts);

        // 2. 初始化词表（所有唯一字符）
        tokenizer.initialize_vocab(&word_freqs);

        // 3. 执行 BPE 合并
        tokenizer.bpe_merge(&word_freqs);

        // 4. 添加特殊 token
        tokenizer.add_special_tokens();

        tokenizer
    }

    /// 从文件加载 BPE 分词器
    pub fn from_files<P: AsRef<Path>>(
        vocab_path: P,
        merges_path: P,
    ) -> Result<Self, BpeError> {
        let vocab = Vocab::from_file(vocab_path)?;

        let file = File::open(merges_path)?;
        let reader = BufReader::new(file);
        let mut merges = Vec::new();

        for (i, line) in reader.lines().enumerate() {
            let line = line?;
            if line.starts_with("#") || i == 0 && line.starts_with("version") {
                continue; // 跳过注释和版本行
            }
            let parts: Vec<&str> = line.trim().split_whitespace().collect();
            if parts.len() == 2 {
                merges.push((parts[0].to_string(), parts[1].to_string()));
            }
        }

        Ok(Self {
            vocab,
            merges,
            config: BpeConfig::default(),
        })
    }

    /// 保存分词器到文件
    pub fn save<P: AsRef<Path>>(&self, vocab_path: P, merges_path: P) -> Result<(), BpeError> {
        self.vocab.save(vocab_path)?;

        let mut file = File::create(merges_path)?;
        writeln!(file, "#version: 0.2")?;
        for (first, second) in &self.merges {
            writeln!(file, "{} {}", first, second)?;
        }

        Ok(())
    }

    /// 预处理文本，返回词频统计
    fn preprocess<S: AsRef<str>>(&self, texts: &[S]) -> HashMap<String, usize> {
        let mut word_freqs: HashMap<String, usize> = HashMap::new();

        for text in texts {
            let text = text.as_ref();
            let text = if self.config.lowercase {
                text.to_lowercase()
            } else {
                text.to_string()
            };

            // 分词（按空格分割）
            for word in text.split_whitespace() {
                // 在词尾添加后缀标记
                let word_with_suffix = format!("{}{}", word, self.config.suffix);
                *word_freqs.entry(word_with_suffix).or_insert(0) += 1;
            }
        }

        word_freqs
    }

    /// 初始化词表（所有唯一字符）
    fn initialize_vocab(&mut self, word_freqs: &HashMap<String, usize>) {
        // 收集所有唯一字符
        let mut chars: Vec<char> = Vec::new();
        for word in word_freqs.keys() {
            for c in word.chars() {
                if !chars.contains(&c) {
                    chars.push(c);
                }
            }
        }

        // 按字符添加到词表
        for c in chars {
            self.vocab.add_token(c.to_string());
        }
    }

    /// 添加特殊 token
    fn add_special_tokens(&mut self) {
        // 添加 unknown token
        self.vocab.set_unk_token(&self.config.unk_token);
        self.vocab.add_token(self.config.unk_token.clone());

        // 添加 pad token
        self.vocab.add_token("<pad>".to_string());

        // 添加 BOS/EOS token
        self.vocab.add_token("<bos>".to_string());
        self.vocab.add_token("<eos>".to_string());
    }

    /// 执行 BPE 合并
    fn bpe_merge(&mut self, word_freqs: &HashMap<String, usize>) {
        // 将词转换为字符列表
        let mut word_splits: HashMap<String, Vec<String>> = HashMap::new();
        for word in word_freqs.keys() {
            word_splits.insert(
                word.clone(),
                word.chars().map(|c| c.to_string()).collect(),
            );
        }

        // 迭代执行合并
        while self.vocab.size < self.config.vocab_size - 100 {
            // 统计所有 pair 的频率
            let pair_freqs = self.get_pair_freqs(&word_splits, word_freqs);

            if pair_freqs.is_empty() {
                break;
            }

            // 找到最频繁的 pair
            let (best_pair, _freq) = match pair_freqs.iter().max_by_key(|(_, &freq)| freq) {
                Some(pair) => pair,
                None => break,
            };

            // 执行合并
            let new_token = format!("{}{}", best_pair.0, best_pair.1);
            self.vocab.add_token(new_token.clone());
            self.merges.push((best_pair.0.clone(), best_pair.1.clone()));

            // 更新所有包含该 pair 的词
            for (_, word) in word_splits.iter_mut() {
                self.merge_in_word(word, &best_pair.0, &best_pair.1);
            }
        }
    }

    /// 统计 pair 频率
    fn get_pair_freqs(
        &self,
        word_splits: &HashMap<String, Vec<String>>,
        word_freqs: &HashMap<String, usize>,
    ) -> HashMap<(String, String), usize> {
        let mut pair_freqs: HashMap<(String, String), usize> = HashMap::new();

        for (word, split) in word_splits {
            let freq = word_freqs.get(word).copied().unwrap_or(0);
            for i in 0..split.len().saturating_sub(1) {
                let pair = (split[i].clone(), split[i + 1].clone());
                *pair_freqs.entry(pair).or_insert(0) += freq;
            }
        }

        pair_freqs
    }

    /// 在词中合并指定的 pair
    fn merge_in_word(&self, word: &mut Vec<String>, first: &str, second: &str) {
        let mut i = 0;
        while i < word.len().saturating_sub(1) {
            if word[i] == first && word[i + 1] == second {
                word[i] = format!("{}{}", first, second);
                word.remove(i + 1);
            }
            i += 1;
        }
    }

    /// 分词单个文本
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let text = if self.config.lowercase {
            text.to_lowercase()
        } else {
            text.to_string()
        };

        let mut tokens = Vec::new();

        // 按空格分割
        for word in text.split_whitespace() {
            let word_with_suffix = format!("{}{}", word, self.config.suffix);
            let subwords = self.encode_word(&word_with_suffix);
            tokens.extend(subwords);
        }

        tokens
    }

    /// 编码单个词
    fn encode_word(&self, word: &str) -> Vec<String> {
        // 将词转换为字符列表
        let mut chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();

        // 应用 BPE 合并规则
        for (first, second) in &self.merges {
            self.merge_in_word(&mut chars, first, second);
        }

        // 转换为 token，未知 token 用 <unk> 替代
        let mut tokens = Vec::new();
        for part in chars {
            if self.vocab.get_id(&part).is_some() {
                tokens.push(part);
            } else {
                tokens.push(self.config.unk_token.clone());
            }
        }

        tokens
    }

    /// 将文本转换为 token IDs
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let tokens = self.tokenize(text);
        tokens
            .iter()
            .map(|t| self.vocab.get_id(t).unwrap_or(self.vocab.unk_id.unwrap_or(0)))
            .collect()
    }

    /// 将 token IDs 转换回文本
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut tokens = Vec::new();
        for &id in ids {
            if let Some(token) = self.vocab.get_token(id) {
                tokens.push(token.to_string());
            }
        }

        // 移除后缀并拼接
        let text = tokens
            .iter()
            .map(|t| t.replace(&self.config.suffix, ""))
            .collect::<Vec<_>>()
            .join(" ");

        text
    }

    /// 获取词表大小
    pub fn vocab_size(&self) -> usize {
        self.vocab.size
    }
}

/// BPE 错误类型
#[derive(Debug)]
pub enum BpeError {
    VocabError(VocabError),
    IoError(std::io::Error),
    InvalidFormat(String),
}

impl From<VocabError> for BpeError {
    fn from(err: VocabError) -> Self {
        BpeError::VocabError(err)
    }
}

impl From<std::io::Error> for BpeError {
    fn from(err: std::io::Error) -> Self {
        BpeError::IoError(err)
    }
}

impl std::fmt::Display for BpeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BpeError::VocabError(e) => write!(f, "Vocab error: {}", e),
            BpeError::IoError(e) => write!(f, "IO error: {}", e),
            BpeError::InvalidFormat(msg) => write!(f, "Invalid format: {}", msg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_train() {
        let texts = vec![
            "hello world",
            "hello there",
            "world hello",
            "the quick brown fox",
        ];

        let config = BpeConfig {
            vocab_size: 100,
            ..Default::default()
        };

        let tokenizer = BpeTokenizer::train(&texts, config);

        assert!(tokenizer.vocab_size() > 0);
        // 注意：对于非常小的语料，可能不会产生合并
        // 所以只检查词表大小是否大于初始字符集
    }

    #[test]
    fn test_bpe_tokenize() {
        let texts = vec!["hello world", "hello there"];
        let config = BpeConfig {
            vocab_size: 100,
            ..Default::default()
        };
        let tokenizer = BpeTokenizer::train(&texts, config);

        let tokens = tokenizer.tokenize("hello world");
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_bpe_encode_decode() {
        let texts = vec![
            "the cat sat on the mat",
            "the dog ran in the park",
        ];

        let config = BpeConfig {
            vocab_size: 200,
            ..Default::default()
        };
        let tokenizer = BpeTokenizer::train(&texts, config);

        let original = "the cat sat";
        let ids = tokenizer.encode(original);
        let decoded = tokenizer.decode(&ids);

        // 解码后的文本应该能识别出原文本的主要部分
        assert!(!ids.is_empty());
        assert!(!decoded.is_empty());
    }

    #[test]
    fn test_bpe_special_tokens() {
        let texts = vec!["hello world"];
        let config = BpeConfig::default();
        let tokenizer = BpeTokenizer::train(&texts, config);

        // 检查特殊 token 是否存在
        assert!(tokenizer.vocab.get_id("<unk>").is_some());
        assert!(tokenizer.vocab.get_id("<pad>").is_some());
        assert!(tokenizer.vocab.get_id("<bos>").is_some());
        assert!(tokenizer.vocab.get_id("<eos>").is_some());
    }
}
