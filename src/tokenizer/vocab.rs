//! 词表管理模块
//!
//! 支持词表的序列化/反序列化，兼容 HuggingFace tokenizers.json 格式

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// 词表结构
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Vocab {
    /// token 到 ID 的映射
    pub token_to_id: HashMap<String, usize>,
    /// ID 到 token 的映射（缓存，用于快速查找）
    #[serde(skip)]
    pub id_to_token: Vec<String>,
    /// 未知 token 的 ID
    pub unk_id: Option<usize>,
    /// 词表大小
    pub size: usize,
}

impl Vocab {
    /// 创建空词表
    pub fn new() -> Self {
        Self {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
            unk_id: None,
            size: 0,
        }
    }

    /// 从词表文件创建
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, VocabError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut content = String::new();
        reader.read_to_string(&mut content)?;
        Self::from_json(&content)
    }

    /// 从 JSON 字符串创建词表
    pub fn from_json(json: &str) -> Result<Self, VocabError> {
        // 尝试 HuggingFace tokenizers.json 格式
        if let Ok(hf_vocab) = serde_json::from_str::<HuggingFaceVocab>(json) {
            let mut vocab = Self::new();
            vocab.token_to_id = hf_vocab.model.vocab;
            vocab.id_to_token = vec![String::new(); vocab.token_to_id.len()];
            for (token, &id) in &vocab.token_to_id {
                vocab.id_to_token[id] = token.clone();
            }
            vocab.size = vocab.token_to_id.len();
            vocab.unk_id = vocab.token_to_id.get("<unk>").copied()
                .or_else(|| vocab.token_to_id.get("[UNK]").copied());
            return Ok(vocab);
        }

        // 尝试简单词表格式（每行一个 token）
        let mut vocab = Self::new();
        for (id, line) in json.lines().enumerate() {
            let token = line.trim().to_string();
            if !token.is_empty() {
                vocab.token_to_id.insert(token.clone(), id);
                vocab.id_to_token.push(token);
            }
        }
        vocab.size = vocab.token_to_id.len();
        Ok(vocab)
    }

    /// 保存到文件
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), VocabError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        let json = self.to_json()?;
        writer.write_all(json.as_bytes())?;
        Ok(())
    }

    /// 转换为 JSON 字符串（HuggingFace 格式）
    pub fn to_json(&self) -> Result<String, VocabError> {
        let hf_vocab = HuggingFaceVocab {
            model: HuggingFaceModel {
                vocab: self.token_to_id.clone(),
            },
        };
        let json = serde_json::to_string_pretty(&hf_vocab)?;
        Ok(json)
    }

    /// 添加 token
    pub fn add_token(&mut self, token: String) -> usize {
        if let Some(&id) = self.token_to_id.get(&token) {
            return id;
        }
        let id = self.size;
        self.token_to_id.insert(token.clone(), id);
        self.id_to_token.push(token);
        self.size += 1;
        id
    }

    /// 获取 token 的 ID
    pub fn get_id(&self, token: &str) -> Option<usize> {
        self.token_to_id.get(token).copied()
    }

    /// 获取 ID 对应的 token
    pub fn get_token(&self, id: usize) -> Option<&str> {
        self.id_to_token.get(id).map(|s| s.as_str())
    }

    /// 编码单个 token
    pub fn encode_token(&self, token: &str) -> Option<usize> {
        self.get_id(token)
    }

    /// 解码单个 ID
    pub fn decode_token(&self, id: usize) -> Option<&str> {
        self.get_token(id)
    }

    /// 批量编码
    pub fn encode_tokens(&self, tokens: &[String]) -> Vec<Option<usize>> {
        tokens.iter().map(|t| self.encode_token(t)).collect()
    }

    /// 批量解码
    pub fn decode_tokens(&self, ids: &[usize]) -> Vec<Option<&str>> {
        ids.iter().map(|&id| self.decode_token(id)).collect()
    }

    /// 设置 unknown token
    pub fn set_unk_token(&mut self, token: &str) {
        self.unk_id = self.get_id(token);
    }

    /// 获取或插入 token
    pub fn get_or_insert(&mut self, token: String) -> usize {
        self.get_id(&token).unwrap_or_else(|| self.add_token(token))
    }
}

impl Default for Vocab {
    fn default() -> Self {
        Self::new()
    }
}

/// HuggingFace tokenizers.json 格式
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HuggingFaceVocab {
    model: HuggingFaceModel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HuggingFaceModel {
    vocab: HashMap<String, usize>,
}

/// 词表错误类型
#[derive(Debug)]
pub enum VocabError {
    IoError(std::io::Error),
    JsonError(serde_json::Error),
    InvalidFormat(String),
}

impl From<std::io::Error> for VocabError {
    fn from(err: std::io::Error) -> Self {
        VocabError::IoError(err)
    }
}

impl From<serde_json::Error> for VocabError {
    fn from(err: serde_json::Error) -> Self {
        VocabError::JsonError(err)
    }
}

impl std::fmt::Display for VocabError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VocabError::IoError(e) => write!(f, "IO error: {}", e),
            VocabError::JsonError(e) => write!(f, "JSON error: {}", e),
            VocabError::InvalidFormat(msg) => write!(f, "Invalid format: {}", msg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vocab_basic() {
        let mut vocab = Vocab::new();

        let id1 = vocab.add_token("hello".to_string());
        let id2 = vocab.add_token("world".to_string());
        let id3 = vocab.add_token("hello".to_string()); // 重复添加

        assert_eq!(id1, 0);
        assert_eq!(id2, 1);
        assert_eq!(id3, 0); // 应该返回已存在的 ID
        assert_eq!(vocab.size, 2);

        assert_eq!(vocab.get_id("hello"), Some(0));
        assert_eq!(vocab.get_id("world"), Some(1));
        assert_eq!(vocab.get_id("unknown"), None);

        assert_eq!(vocab.get_token(0), Some("hello"));
        assert_eq!(vocab.get_token(1), Some("world"));
        assert_eq!(vocab.get_token(2), None);
    }

    #[test]
    fn test_vocab_encode_decode() {
        let mut vocab = Vocab::new();
        vocab.add_token("the".to_string());
        vocab.add_token("cat".to_string());
        vocab.add_token("sat".to_string());

        let tokens = vec!["the".to_string(), "cat".to_string(), "sat".to_string()];
        let ids = vocab.encode_tokens(&tokens);

        assert_eq!(ids, vec![Some(0), Some(1), Some(2)]);

        let decoded = vocab.decode_tokens(&[0, 1, 2]);
        assert_eq!(decoded, vec![Some("the"), Some("cat"), Some("sat")]);
    }

    #[test]
    fn test_vocab_json_serialization() {
        let mut vocab = Vocab::new();
        vocab.add_token("hello".to_string());
        vocab.add_token("world".to_string());

        let json = vocab.to_json().unwrap();
        let loaded = Vocab::from_json(&json).unwrap();

        assert_eq!(loaded.size, vocab.size);
        assert_eq!(loaded.get_id("hello"), vocab.get_id("hello"));
        assert_eq!(loaded.get_id("world"), vocab.get_id("world"));
    }

    #[test]
    fn test_vocab_save_load() {
        let mut vocab = Vocab::new();
        vocab.add_token("test1".to_string());
        vocab.add_token("test2".to_string());

        let temp_path = "/tmp/test_vocab.json";
        vocab.save(temp_path).unwrap();

        let loaded = Vocab::from_file(temp_path).unwrap();

        assert_eq!(loaded.size, vocab.size);
        assert_eq!(loaded.get_id("test1"), vocab.get_id("test1"));
        assert_eq!(loaded.get_id("test2"), vocab.get_id("test2"));

        std::fs::remove_file(temp_path).ok();
    }
}
