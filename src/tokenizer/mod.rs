//! Tokenizer 统一接口模块
//!
//! 提供统一的 Tokenizer trait 和工厂方法，支持 BPE 和 WordPiece

pub mod vocab;
pub mod bpe;
pub mod wordpiece;

use vocab::{Vocab, VocabError};
use bpe::{BpeTokenizer, BpeConfig, BpeError};
use wordpiece::{WordPieceTokenizer, WordPieceConfig, WordPieceError};

/// Tokenizer trait
pub trait Tokenizer: Send + Sync {
    /// 分词，返回 token 字符串
    fn tokenize(&self, text: &str) -> Vec<String>;

    /// 编码，返回 token IDs
    fn encode(&self, text: &str) -> Vec<usize>;

    /// 解码，将 token IDs 转换回文本
    fn decode(&self, ids: &[usize]) -> String;

    /// 获取词表
    fn vocab(&self) -> &Vocab;

    /// 获取词表大小
    fn vocab_size(&self) -> usize;

    /// 获取未知 token ID
    fn unk_id(&self) -> Option<usize> {
        self.vocab().unk_id
    }

    /// 添加特殊 token 到序列开头
    fn add_special_tokens_start(&self, _ids: &mut Vec<usize>) {
        // 默认不添加，由具体实现决定
    }

    /// 添加特殊 token 到序列末尾
    fn add_special_tokens_end(&self, _ids: &mut Vec<usize>) {
        // 默认不添加，由具体实现决定
    }

    /// 编码并添加特殊 token
    fn encode_with_special_tokens(&self, text: &str) -> Vec<usize> {
        let mut ids = self.encode(text);
        self.add_special_tokens_start(&mut ids);
        self.add_special_tokens_end(&mut ids);
        ids
    }

    /// 获取注意力掩码（1 表示真实 token，0 表示 padding）
    fn get_attention_mask(&self, ids: &[usize], pad_id: usize) -> Vec<usize> {
        ids.iter()
            .map(|&id| if id == pad_id { 0 } else { 1 })
            .collect()
    }
}

impl Tokenizer for BpeTokenizer {
    fn tokenize(&self, text: &str) -> Vec<String> {
        self.tokenize(text)
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        self.encode(text)
    }

    fn decode(&self, ids: &[usize]) -> String {
        self.decode(ids)
    }

    fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }
}

impl Tokenizer for WordPieceTokenizer {
    fn tokenize(&self, text: &str) -> Vec<String> {
        self.tokenize(text)
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        self.encode(text)
    }

    fn decode(&self, ids: &[usize]) -> String {
        self.decode(ids)
    }

    fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }

    fn add_special_tokens_start(&self, ids: &mut Vec<usize>) {
        // BERT 风格：添加 [CLS]
        if let Some(cls_id) = self.vocab.get_id("[CLS]") {
            ids.insert(0, cls_id);
        }
    }

    fn add_special_tokens_end(&self, ids: &mut Vec<usize>) {
        // BERT 风格：添加 [SEP]
        if let Some(sep_id) = self.vocab.get_id("[SEP]") {
            ids.push(sep_id);
        }
    }
}

/// Tokenizer 类型枚举
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerType {
    Bpe,
    WordPiece,
}

/// Tokenizer 工厂
pub struct TokenizerFactory;

impl TokenizerFactory {
    /// 创建 BPE 分词器
    pub fn create_bpe(config: BpeConfig) -> BpeTokenizer {
        BpeTokenizer::new(config)
    }

    /// 从语料训练 BPE 分词器
    pub fn train_bpe<S: AsRef<str>>(texts: &[S], config: BpeConfig) -> BpeTokenizer {
        BpeTokenizer::train(texts, config)
    }

    /// 创建 WordPiece 分词器
    pub fn create_wordpiece(config: WordPieceConfig) -> WordPieceTokenizer {
        WordPieceTokenizer::new(config)
    }

    /// 从语料训练 WordPiece 分词器
    pub fn train_wordpiece<S: AsRef<str>>(texts: &[S], config: WordPieceConfig) -> WordPieceTokenizer {
        WordPieceTokenizer::train(texts, config)
    }

    /// 从文件加载分词器
    pub fn from_files<P: AsRef<std::path::Path>>(
        tokenizer_type: TokenizerType,
        vocab_path: P,
        merges_path: Option<P>,
    ) -> Result<Box<dyn Tokenizer>, TokenizerFactoryError> {
        match tokenizer_type {
            TokenizerType::Bpe => {
                let merges_path = merges_path.ok_or(TokenizerFactoryError::MissingMergesFile)?;
                let tokenizer = BpeTokenizer::from_files(&vocab_path, &merges_path)?;
                Ok(Box::new(tokenizer))
            }
            TokenizerType::WordPiece => {
                let tokenizer = WordPieceTokenizer::from_file(&vocab_path)?;
                Ok(Box::new(tokenizer))
            }
        }
    }
}

/// Tokenizer 工厂错误类型
#[derive(Debug)]
pub enum TokenizerFactoryError {
    BpeError(BpeError),
    WordPieceError(WordPieceError),
    VocabError(VocabError),
    MissingMergesFile,
    IoError(std::io::Error),
}

impl From<BpeError> for TokenizerFactoryError {
    fn from(err: BpeError) -> Self {
        TokenizerFactoryError::BpeError(err)
    }
}

impl From<WordPieceError> for TokenizerFactoryError {
    fn from(err: WordPieceError) -> Self {
        TokenizerFactoryError::WordPieceError(err)
    }
}

impl From<VocabError> for TokenizerFactoryError {
    fn from(err: VocabError) -> Self {
        TokenizerFactoryError::VocabError(err)
    }
}

impl From<std::io::Error> for TokenizerFactoryError {
    fn from(err: std::io::Error) -> Self {
        TokenizerFactoryError::IoError(err)
    }
}

impl std::fmt::Display for TokenizerFactoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TokenizerFactoryError::BpeError(e) => write!(f, "BPE error: {}", e),
            TokenizerFactoryError::WordPieceError(e) => write!(f, "WordPiece error: {}", e),
            TokenizerFactoryError::VocabError(e) => write!(f, "Vocab error: {}", e),
            TokenizerFactoryError::MissingMergesFile => write!(f, "Missing merges file for BPE tokenizer"),
            TokenizerFactoryError::IoError(e) => write!(f, "IO error: {}", e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_tokenizer_trait() {
        let texts = vec!["hello world", "hello there"];
        let config = BpeConfig {
            vocab_size: 100,
            ..Default::default()
        };
        let tokenizer = TokenizerFactory::train_bpe(&texts, config);

        let tokens = tokenizer.tokenize("hello world");
        assert!(!tokens.is_empty());

        let ids = tokenizer.encode("hello world");
        assert!(!ids.is_empty());

        let decoded = tokenizer.decode(&ids);
        assert!(!decoded.is_empty());
    }

    #[test]
    fn test_wordpiece_tokenizer_trait() {
        let texts = vec!["hello world", "hello there"];
        let config = WordPieceConfig {
            vocab_size: 100,
            ..Default::default()
        };
        let tokenizer = TokenizerFactory::train_wordpiece(&texts, config);

        let tokens = tokenizer.tokenize("hello world");
        assert!(!tokens.is_empty());

        let ids = tokenizer.encode("hello world");
        assert!(!ids.is_empty());

        let decoded = tokenizer.decode(&ids);
        assert!(!decoded.is_empty());
    }

    #[test]
    fn test_wordpiece_special_tokens() {
        let texts = vec!["hello world"];
        let config = WordPieceConfig::default();
        let tokenizer = TokenizerFactory::train_wordpiece(&texts, config);

        let mut ids = tokenizer.encode("hello world");
        tokenizer.add_special_tokens_start(&mut ids);
        tokenizer.add_special_tokens_end(&mut ids);

        // 应该有 [CLS] 和 [SEP]
        assert!(ids.len() > 2);
    }

    #[test]
    fn test_attention_mask() {
        let texts = vec!["hello world"];
        let config = BpeConfig {
            vocab_size: 100,
            ..Default::default()
        };
        let tokenizer = TokenizerFactory::train_bpe(&texts, config);

        let ids = vec![1, 2, 3, 0, 0]; // 假设 0 是 padding
        let mask = tokenizer.get_attention_mask(&ids, 0);

        assert_eq!(mask, vec![1, 1, 1, 0, 0]);
    }
}
