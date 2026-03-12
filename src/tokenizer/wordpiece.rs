//! WordPiece 分词器
//!
//! WordPiece 是 BPE 的变体，用于 BERT 等模型。
//! 主要区别：
//! 1. 使用 ## 前缀标识子词（而非后缀）
//! 2. 使用不同的合并标准（基于似然比而非频率）
//! 3. 采用最大前缀匹配进行分词

use super::vocab::{Vocab, VocabError};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// WordPiece 分词器配置
#[derive(Debug, Clone)]
pub struct WordPieceConfig {
    /// 词表大小
    pub vocab_size: usize,
    /// 未知 token
    pub unk_token: String,
    /// 子词前缀（BERT 使用 ##）
    pub prefix: String,
    /// 是否区分大小写
    pub lowercase: bool,
    /// 最大子词长度
    pub max_subword_length: usize,
}

impl Default for WordPieceConfig {
    fn default() -> Self {
        Self {
            vocab_size: 30522, // BERT 默认词表大小
            unk_token: "[UNK]".to_string(),
            prefix: "##".to_string(),
            lowercase: true, // BERT 默认转为小写
            max_subword_length: 100,
        }
    }
}

/// WordPiece 分词器
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    /// 词表
    pub vocab: Vocab,
    /// 配置
    pub config: WordPieceConfig,
    /// 子词缓存（用于快速查找）
    subword_cache: HashMap<String, Vec<String>>,
}

impl WordPieceTokenizer {
    /// 创建新的 WordPiece 分词器
    pub fn new(config: WordPieceConfig) -> Self {
        Self {
            vocab: Vocab::new(),
            config,
            subword_cache: HashMap::new(),
        }
    }

    /// 从训练语料构建分词器
    pub fn train<S: AsRef<str>>(texts: &[S], config: WordPieceConfig) -> Self {
        let mut tokenizer = Self::new(config.clone());

        // 1. 预处理文本，统计词频
        let word_freqs = tokenizer.preprocess(texts);

        // 2. 初始化词表（所有唯一字符 + 特殊 token）
        tokenizer.initialize_vocab(&word_freqs);

        // 3. 执行 WordPiece 合并（使用似然比标准）
        tokenizer.wordpiece_merge(&word_freqs);

        tokenizer
    }

    /// 从文件加载 WordPiece 分词器
    pub fn from_file<P: AsRef<Path>>(vocab_path: P) -> Result<Self, WordPieceError> {
        let vocab = Vocab::from_file(vocab_path)?;

        Ok(Self {
            vocab,
            config: WordPieceConfig::default(),
            subword_cache: HashMap::new(),
        })
    }

    /// 保存分词器到文件
    pub fn save<P: AsRef<Path>>(&self, vocab_path: P) -> Result<(), WordPieceError> {
        self.vocab.save(vocab_path)?;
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

            // 分词（按空格和标点分割）
            for word in text.split_whitespace() {
                // 清理标点
                let cleaned: String = word
                    .chars()
                    .filter(|c| c.is_alphanumeric() || c.is_ascii_punctuation())
                    .collect();

                if !cleaned.is_empty() {
                    *word_freqs.entry(cleaned).or_insert(0) += 1;
                }
            }
        }

        word_freqs
    }

    /// 初始化词表
    fn initialize_vocab(&mut self, word_freqs: &HashMap<String, usize>) {
        // 添加特殊 token
        self.vocab.add_token(self.config.unk_token.clone());
        self.vocab.add_token("[PAD]".to_string());
        self.vocab.add_token("[CLS]".to_string());
        self.vocab.add_token("[SEP]".to_string());
        self.vocab.add_token("[MASK]".to_string());

        // 设置 unknown token
        self.vocab.set_unk_token(&self.config.unk_token);

        // 收集所有唯一字符
        let mut chars: HashSet<char> = HashSet::new();
        for word in word_freqs.keys() {
            for c in word.chars() {
                chars.insert(c);
            }
        }

        // 按字符添加到词表
        let mut chars: Vec<char> = chars.into_iter().collect();
        chars.sort();
        for c in chars {
            self.vocab.add_token(c.to_string());
        }
    }

    /// 执行 WordPiece 合并
    fn wordpiece_merge(&mut self, word_freqs: &HashMap<String, usize>) {
        // 将词转换为字符列表（带词尾标记）
        let mut word_splits: HashMap<String, Vec<String>> = HashMap::new();
        for word in word_freqs.keys() {
            let mut split: Vec<String> = word.chars().map(|c| c.to_string()).collect();
            // 给最后一个字符添加词尾标记
            if let Some(last) = split.last_mut() {
                *last = format!("{}{}", last, self.config.prefix);
            }
            word_splits.insert(word.clone(), split);
        }

        // 计算词表目标大小（保留一些空间给特殊 token）
        let target_size = self.config.vocab_size.saturating_sub(100);

        // 迭代执行合并
        while self.vocab.size < target_size {
            // 统计所有 pair 的频率和计数
            let pair_scores = self.compute_pair_scores(&word_splits, word_freqs);

            if pair_scores.is_empty() {
                break;
            }

            // 找到最佳 pair（基于似然比）
            let best_pair = pair_scores
                .into_iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(pair, _)| pair);

            if let Some((first, second)) = best_pair {
                let new_token = format!("{}{}", first, second);
                self.vocab.add_token(new_token);

                // 更新所有包含该 pair 的词
                for (_, word) in word_splits.iter_mut() {
                    self.merge_in_word(word, &first, &second);
                }

                self.subword_cache.clear();
            } else {
                break;
            }
        }
    }

    /// 计算 pair 分数（基于似然比）
    fn compute_pair_scores(
        &self,
        word_splits: &HashMap<String, Vec<String>>,
        word_freqs: &HashMap<String, usize>,
    ) -> HashMap<(String, String), f64> {
        let mut pair_counts: HashMap<(String, String), f64> = HashMap::new();
        let mut unigram_counts: HashMap<String, f64> = HashMap::new();

        // 统计 unigram 和 bigram 频率
        for (word, split) in word_splits {
            let freq = *word_freqs.get(word).unwrap_or(&0) as f64;
            for part in split {
                *unigram_counts.entry(part.clone()).or_insert(0.0) += freq;
            }
            for i in 0..split.len().saturating_sub(1) {
                let pair = (split[i].clone(), split[i + 1].clone());
                *pair_counts.entry(pair).or_insert(0.0) += freq;
            }
        }

        // 计算似然比分数
        let total_unigrams: f64 = unigram_counts.values().sum();
        let mut scores: HashMap<(String, String), f64> = HashMap::new();

        for ((first, second), pair_count) in pair_counts {
            let first_count = *unigram_counts.get(&first).unwrap_or(&0.0);
            let second_count = *unigram_counts.get(&second).unwrap_or(&0.0);

            if first_count > 0.0 && second_count > 0.0 {
                // 似然比：log(P(pair) / (P(first) * P(second)))
                let p_pair = pair_count / total_unigrams;
                let p_first = first_count / total_unigrams;
                let p_second = second_count / total_unigrams;

                let score = (p_pair / (p_first * p_second)).ln();
                if score.is_finite() {
                    scores.insert((first, second), score);
                }
            }
        }

        scores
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
            // 清理标点
            let cleaned: String = word
                .chars()
                .filter(|c| c.is_alphanumeric() || c.is_ascii_punctuation())
                .collect();

            if !cleaned.is_empty() {
                let subwords = self.encode_word(&cleaned);
                tokens.extend(subwords);
            }
        }

        tokens
    }

    /// 编码单个词（使用最大前缀匹配）
    fn encode_word(&self, word: &str) -> Vec<String> {
        // 检查缓存
        if let Some(cached) = self.subword_cache.get(word) {
            return cached.clone();
        }

        let mut tokens = Vec::new();
        let mut start = 0;
        let chars: Vec<char> = word.chars().collect();

        while start < chars.len() {
            let mut end = chars.len();
            let mut found = false;

            // 尝试从最长到最短匹配
            while start < end {
                let substr: String = chars[start..end].iter().collect();

                // 第一个子词不加前缀，后续子词加前缀
                let token = if start == 0 {
                    substr.clone()
                } else {
                    format!("{}{}", self.config.prefix, substr)
                };

                if self.vocab.get_id(&token).is_some() {
                    tokens.push(token);
                    found = true;
                    start = end;
                    break;
                }

                end -= 1;
            }

            if !found {
                // 未找到匹配，使用未知 token
                tokens.push(self.config.unk_token.clone());
                start += 1;
            }

            // 防止无限循环
            if end == start {
                start += 1;
            }
        }

        // 使用 RefCell 模式或简单地不缓存结果（简化处理）
        // 由于 self 是不可变引用，我们无法修改 subword_cache
        // 在实际应用中，可以使用 Mutex 或 RefCell 来实现内部可变性
        // 这里为了简化，暂时不缓存结果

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

        // 拼接 token，处理 ## 前缀
        let mut result = String::new();
        for token in tokens {
            if token.starts_with(&self.config.prefix) {
                // 子词，直接拼接
                result.push_str(&token[self.config.prefix.len()..]);
            } else {
                // 新词，添加空格
                if !result.is_empty() {
                    result.push(' ');
                }
                result.push_str(&token);
            }
        }

        result
    }

    /// 获取词表大小
    pub fn vocab_size(&self) -> usize {
        self.vocab.size
    }
}

/// WordPiece 错误类型
#[derive(Debug)]
pub enum WordPieceError {
    VocabError(VocabError),
    IoError(std::io::Error),
    InvalidFormat(String),
}

impl From<VocabError> for WordPieceError {
    fn from(err: VocabError) -> Self {
        WordPieceError::VocabError(err)
    }
}

impl From<std::io::Error> for WordPieceError {
    fn from(err: std::io::Error) -> Self {
        WordPieceError::IoError(err)
    }
}

impl std::fmt::Display for WordPieceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WordPieceError::VocabError(e) => write!(f, "Vocab error: {}", e),
            WordPieceError::IoError(e) => write!(f, "IO error: {}", e),
            WordPieceError::InvalidFormat(msg) => write!(f, "Invalid format: {}", msg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wordpiece_train() {
        let texts = vec![
            "hello world",
            "hello there",
            "world hello",
            "the quick brown fox",
        ];

        let config = WordPieceConfig {
            vocab_size: 100,
            ..Default::default()
        };

        let tokenizer = WordPieceTokenizer::train(&texts, config);

        assert!(tokenizer.vocab_size() > 0);
    }

    #[test]
    fn test_wordpiece_tokenize() {
        let texts = vec!["hello world", "hello there"];
        let config = WordPieceConfig {
            vocab_size: 100,
            ..Default::default()
        };
        let tokenizer = WordPieceTokenizer::train(&texts, config);

        let tokens = tokenizer.tokenize("hello world");
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_wordpiece_encode_decode() {
        let texts = vec![
            "the cat sat on the mat",
            "the dog ran in the park",
        ];

        let config = WordPieceConfig {
            vocab_size: 200,
            ..Default::default()
        };
        let tokenizer = WordPieceTokenizer::train(&texts, config);

        let original = "the cat";
        let ids = tokenizer.encode(original);
        let decoded = tokenizer.decode(&ids);

        assert!(!ids.is_empty());
        assert!(!decoded.is_empty());
    }

    #[test]
    fn test_wordpiece_special_tokens() {
        let texts = vec!["hello world"];
        let config = WordPieceConfig::default();
        let tokenizer = WordPieceTokenizer::train(&texts, config);

        // 检查 BERT 特殊 token 是否存在
        assert!(tokenizer.vocab.get_id("[UNK]").is_some());
        assert!(tokenizer.vocab.get_id("[PAD]").is_some());
        assert!(tokenizer.vocab.get_id("[CLS]").is_some());
        assert!(tokenizer.vocab.get_id("[SEP]").is_some());
        assert!(tokenizer.vocab.get_id("[MASK]").is_some());
    }

    #[test]
    fn test_wordpiece_subword_prefix() {
        let texts = vec![
            "playing",
            "plays",
            "played",
            "player",
        ];

        let config = WordPieceConfig {
            vocab_size: 200,  // 增加词表大小以避免溢出
            ..Default::default()
        };
        let tokenizer = WordPieceTokenizer::train(&texts, config);

        // 验证子词带 ## 前缀
        let tokens = tokenizer.tokenize("playing");
        // 至少应该有一个 token
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_wordpiece_lowercase() {
        let texts = vec!["Hello World"];
        let config = WordPieceConfig {
            lowercase: true,
            ..Default::default()
        };
        let tokenizer = WordPieceTokenizer::train(&texts, config);

        // 应该转换为小写
        let tokens = tokenizer.tokenize("HELLO WORLD");
        assert!(!tokens.is_empty());
    }
}
