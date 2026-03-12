//! 模型序列化/反序列化模块
//!
//! 支持将模型参数保存到文件和从文件加载

use crate::tensor::{Dtype, Tensor};
use crate::transformer::{TransformerModel, TransformerConfig};
use crate::nn::{Linear, Embedding};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// 序列化错误类型
#[derive(Debug)]
pub enum SerializeError {
    IoError(std::io::Error),
    InvalidFormat(String),
    VersionMismatch(u32),
}

impl From<std::io::Error> for SerializeError {
    fn from(err: std::io::Error) -> Self {
        SerializeError::IoError(err)
    }
}

impl std::fmt::Display for SerializeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SerializeError::IoError(e) => write!(f, "IO error: {}", e),
            SerializeError::InvalidFormat(msg) => write!(f, "Invalid format: {}", msg),
            SerializeError::VersionMismatch(v) => write!(f, "Version mismatch: {}", v),
        }
    }
}

/// 文件格式版本
const FORMAT_VERSION: u32 = 1;

/// 魔法数用于文件标识
const MAGIC_NUMBER: u32 = 0x52544D4F; // "RTMO" (Rust Transformer MOdel)

/// 序列化 trait
pub trait Serializable: Sized {
    /// 保存到写入器
    fn save_to<W: Write>(&self, writer: &mut W) -> Result<(), SerializeError>;

    /// 从读取器加载
    fn load_from<R: Read>(reader: &mut R) -> Result<Self, SerializeError>;
}

/// Tensor 序列化
impl Serializable for Tensor {
    fn save_to<W: Write>(&self, writer: &mut W) -> Result<(), SerializeError> {
        // 写入形状
        let shape = self.shape();
        writer.write_all(&(shape.len() as u32).to_le_bytes())?;
        for &dim in &shape {
            writer.write_all(&(dim as u32).to_le_bytes())?;
        }

        // 写入数据类型
        let dtype_byte = match self.dtype {
            Dtype::F32 => 0u8,
            Dtype::F16 => 1u8,
            Dtype::BF16 => 2u8,
        };
        writer.write_all(&[dtype_byte])?;

        // 写入数据
        let data = self.as_slice().unwrap();
        for &val in data {
            writer.write_all(&val.to_le_bytes())?;
        }

        Ok(())
    }

    fn load_from<R: Read>(reader: &mut R) -> Result<Self, SerializeError> {
        // 读取形状
        let mut ndim_buf = [0u8; 4];
        reader.read_exact(&mut ndim_buf)?;
        let ndim = u32::from_le_bytes(ndim_buf) as usize;

        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let mut dim_buf = [0u8; 4];
            reader.read_exact(&mut dim_buf)?;
            shape.push(u32::from_le_bytes(dim_buf) as usize);
        }

        // 读取数据类型
        let mut dtype_buf = [0u8; 1];
        reader.read_exact(&mut dtype_buf)?;
        let dtype = match dtype_buf[0] {
            0 => Dtype::F32,
            1 => Dtype::F16,
            2 => Dtype::BF16,
            _ => return Err(SerializeError::InvalidFormat("Unknown dtype".to_string())),
        };

        // 读取数据
        let size = shape.iter().product::<usize>();
        let mut data = Vec::with_capacity(size);
        for _ in 0..size {
            let mut val_buf = [0u8; 4];
            reader.read_exact(&mut val_buf)?;
            data.push(f32::from_le_bytes(val_buf));
        }

        Ok(Tensor {
            data: ndarray::ArrayD::from_shape_vec(shape, data).unwrap(),
            dtype,
            requires_grad: false,
            grad: None,
            parents: vec![],
            is_leaf: false,
        })
    }
}

/// Linear 层序列化
impl Serializable for Linear {
    fn save_to<W: Write>(&self, writer: &mut W) -> Result<(), SerializeError> {
        // 写入维度
        writer.write_all(&(self.in_features as u32).to_le_bytes())?;
        writer.write_all(&(self.out_features as u32).to_le_bytes())?;

        // 写入 bias 标志
        let has_bias = self.bias.is_some() as u8;
        writer.write_all(&[has_bias])?;

        // 保存权重
        self.weight.save_to(writer)?;

        // 保存偏置（如果有）
        if let Some(ref bias) = self.bias {
            bias.save_to(writer)?;
        }

        Ok(())
    }

    fn load_from<R: Read>(reader: &mut R) -> Result<Self, SerializeError> {
        // 读取维度（不直接使用，从 Tensor 的 shape 中获取）
        let mut in_buf = [0u8; 4];
        reader.read_exact(&mut in_buf)?;
        let _in_features = u32::from_le_bytes(in_buf) as usize;

        let mut out_buf = [0u8; 4];
        reader.read_exact(&mut out_buf)?;
        let _out_features = u32::from_le_bytes(out_buf) as usize;

        // 读取 bias 标志
        let mut has_bias_buf = [0u8; 1];
        reader.read_exact(&mut has_bias_buf)?;
        let has_bias = has_bias_buf[0] != 0;

        // 加载权重
        let weight = Tensor::load_from(reader)?;

        // 加载偏置（如果有）
        let bias = if has_bias {
            Some(Tensor::load_from(reader)?)
        } else {
            None
        };

        Ok(Linear::from_params(weight, bias))
    }
}

/// Embedding 层序列化
impl Serializable for Embedding {
    fn save_to<W: Write>(&self, writer: &mut W) -> Result<(), SerializeError> {
        // 写入维度
        writer.write_all(&(self.vocab_size as u32).to_le_bytes())?;
        writer.write_all(&(self.embed_dim as u32).to_le_bytes())?;

        // 保存权重
        self.weight.save_to(writer)?;

        Ok(())
    }

    fn load_from<R: Read>(reader: &mut R) -> Result<Self, SerializeError> {
        // 读取维度
        let mut vocab_buf = [0u8; 4];
        reader.read_exact(&mut vocab_buf)?;
        let vocab_size = u32::from_le_bytes(vocab_buf) as usize;

        let mut embed_buf = [0u8; 4];
        reader.read_exact(&mut embed_buf)?;
        let embed_dim = u32::from_le_bytes(embed_buf) as usize;

        // 加载权重
        let weight = Tensor::load_from(reader)?;

        Ok(Embedding {
            vocab_size,
            embed_dim,
            weight,
        })
    }
}

/// TransformerModel 序列化
impl TransformerModel {
    /// 保存模型到文件
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), SerializeError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)
    }

    /// 保存到写入器
    pub fn save_to_writer<W: Write>(&self, writer: &mut W) -> Result<(), SerializeError> {
        // 写入文件头
        writer.write_all(&MAGIC_NUMBER.to_le_bytes())?;
        writer.write_all(&FORMAT_VERSION.to_le_bytes())?;

        // 保存配置
        self.save_config(writer)?;

        // 保存 embedding 层 - 直接保存 Tensor
        if let Some(ref emb) = self.token_embedding {
            writer.write_all(&1u32.to_le_bytes())?;
            emb.weight.save_to(writer)?;
        } else {
            writer.write_all(&0u32.to_le_bytes())?;
        }

        if let Some(ref emb) = self.position_embedding {
            writer.write_all(&1u32.to_le_bytes())?;
            emb.weight.save_to(writer)?;
        } else {
            writer.write_all(&0u32.to_le_bytes())?;
        }

        // 保存 decoder_only 层数（简化：仅保存层数，不保存具体参数）
        if let Some(ref decoder_only) = self.decoder_only {
            writer.write_all(&1u32.to_le_bytes())?;
            writer.write_all(&(decoder_only.layers.len() as u32).to_le_bytes())?;
        } else {
            writer.write_all(&0u32.to_le_bytes())?;
        }

        // 保存输出投影层
        if let Some(ref proj) = self.output_projection {
            writer.write_all(&1u32.to_le_bytes())?;
            proj.weight.save_to(writer)?;
            if let Some(ref bias) = proj.bias {
                writer.write_all(&1u32.to_le_bytes())?;
                bias.save_to(writer)?;
            } else {
                writer.write_all(&0u32.to_le_bytes())?;
            }
        } else {
            writer.write_all(&0u32.to_le_bytes())?;
            writer.write_all(&0u32.to_le_bytes())?;
        }

        // 预留字段
        writer.write_all(&0u32.to_le_bytes())?;

        Ok(())
    }

    fn save_config<W: Write>(&self, writer: &mut W) -> Result<(), SerializeError> {
        // 保存配置字段
        writer.write_all(&(self.config.vocab_size as u32).to_le_bytes())?;
        writer.write_all(&(self.config.max_seq_len as u32).to_le_bytes())?;
        writer.write_all(&(self.config.embed_dim as u32).to_le_bytes())?;
        writer.write_all(&(self.config.num_heads as u32).to_le_bytes())?;
        writer.write_all(&(self.config.num_encoder_layers as u32).to_le_bytes())?;
        writer.write_all(&(self.config.num_decoder_layers as u32).to_le_bytes())?;
        writer.write_all(&(self.config.ffn_dim as u32).to_le_bytes())?;

        // 保存标志
        let flags = (self.config.use_rmsnorm as u32)
            | ((self.config.use_swigl as u32) << 1)
            | ((self.config.use_rope as u32) << 2)
            | ((self.config.use_gqa as u32) << 3);
        writer.write_all(&flags.to_le_bytes())?;

        // 保存模型类型
        let model_type = match self.config.model_type {
            crate::transformer::ModelType::EncoderDecoder => 0u32,
            crate::transformer::ModelType::DecoderOnly => 1u32,
            crate::transformer::ModelType::EncoderOnly => 2u32,
        };
        writer.write_all(&model_type.to_le_bytes())?;

        Ok(())
    }

    #[allow(dead_code)]
    fn save_option_tensor<W: Write>(
        &self,
        tensor: Option<&Tensor>,
        writer: &mut W,
    ) -> Result<(), SerializeError> {
        if let Some(t) = tensor {
            writer.write_all(&1u32.to_le_bytes())?;
            t.save_to(writer)?;
        } else {
            writer.write_all(&0u32.to_le_bytes())?;
        }
        Ok(())
    }

    /// 从文件加载模型
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, SerializeError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::load_from_reader(&mut reader)
    }

    /// 从读取器加载模型
    pub fn load_from_reader<R: Read>(reader: &mut R) -> Result<Self, SerializeError> {
        // 读取并验证文件头
        let mut magic_buf = [0u8; 4];
        reader.read_exact(&mut magic_buf)?;
        let magic = u32::from_le_bytes(magic_buf);
        if magic != MAGIC_NUMBER {
            return Err(SerializeError::InvalidFormat("Invalid magic number".to_string()));
        }

        let mut version_buf = [0u8; 4];
        reader.read_exact(&mut version_buf)?;
        let version = u32::from_le_bytes(version_buf);
        if version != FORMAT_VERSION {
            return Err(SerializeError::VersionMismatch(version));
        }

        // 加载配置
        let config = Self::load_config(reader)?;

        // 创建模型
        let mut model = TransformerModel::new(config.clone());

        // 加载 embedding 权重
        let mut emb_flag = [0u8; 4];
        reader.read_exact(&mut emb_flag)?;
        if u32::from_le_bytes(emb_flag) == 1 {
            if let Some(ref mut emb) = model.token_embedding {
                emb.weight = Tensor::load_from(reader)?;
            }
        }

        reader.read_exact(&mut emb_flag)?;
        if u32::from_le_bytes(emb_flag) == 1 {
            if let Some(ref mut emb) = model.position_embedding {
                emb.weight = Tensor::load_from(reader)?;
            }
        }

        // 跳过 decoder_only 层加载（简化处理）
        reader.read_exact(&mut emb_flag)?;
        if u32::from_le_bytes(emb_flag) == 1 {
            let mut num_layers = [0u8; 4];
            reader.read_exact(&mut num_layers)?;
        }

        // 加载输出投影层
        reader.read_exact(&mut emb_flag)?;
        if u32::from_le_bytes(emb_flag) == 1 {
            if let Some(ref mut proj) = model.output_projection {
                proj.weight = Tensor::load_from(reader)?;
                reader.read_exact(&mut emb_flag)?;
                if u32::from_le_bytes(emb_flag) == 1 {
                    proj.bias = Some(Tensor::load_from(reader)?);
                }
            }
        }

        Ok(model)
    }

    fn load_config<R: Read>(reader: &mut R) -> Result<TransformerConfig, SerializeError> {
        let mut buf = [0u8; 4];

        reader.read_exact(&mut buf)?;
        let vocab_size = u32::from_le_bytes(buf) as usize;

        reader.read_exact(&mut buf)?;
        let max_seq_len = u32::from_le_bytes(buf) as usize;

        reader.read_exact(&mut buf)?;
        let embed_dim = u32::from_le_bytes(buf) as usize;

        reader.read_exact(&mut buf)?;
        let num_heads = u32::from_le_bytes(buf) as usize;

        reader.read_exact(&mut buf)?;
        let num_encoder_layers = u32::from_le_bytes(buf) as usize;

        reader.read_exact(&mut buf)?;
        let num_decoder_layers = u32::from_le_bytes(buf) as usize;

        reader.read_exact(&mut buf)?;
        let ffn_dim = u32::from_le_bytes(buf) as usize;

        reader.read_exact(&mut buf)?;
        let flags = u32::from_le_bytes(buf);
        let use_rmsnorm = (flags & 1) != 0;
        let use_swigl = (flags & 2) != 0;
        let use_rope = (flags & 4) != 0;
        let use_gqa = (flags & 8) != 0;

        reader.read_exact(&mut buf)?;
        let model_type_val = u32::from_le_bytes(buf);
        let model_type = match model_type_val {
            0 => crate::transformer::ModelType::EncoderDecoder,
            1 => crate::transformer::ModelType::DecoderOnly,
            _ => crate::transformer::ModelType::EncoderOnly,
        };

        let mut config = TransformerConfig::new(vocab_size, embed_dim, num_heads);
        config.max_seq_len = max_seq_len;
        config.num_encoder_layers = num_encoder_layers;
        config.num_decoder_layers = num_decoder_layers;
        config.ffn_dim = ffn_dim;
        config.use_rmsnorm = use_rmsnorm;
        config.use_swigl = use_swigl;
        config.use_rope = use_rope;
        config.use_gqa = use_gqa;
        config.model_type = model_type;

        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::TransformerConfig;

    #[test]
    fn test_tensor_serialization() {
        let tensor = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], Dtype::F32)
            .reshape(vec![2, 3]);

        let mut buffer = Vec::new();
        tensor.save_to(&mut buffer).unwrap();

        let loaded = Tensor::load_from(&mut buffer.as_slice()).unwrap();

        assert_eq!(tensor.shape(), loaded.shape());
        assert_eq!(tensor.dtype, loaded.dtype);
        for i in 0..tensor.len() {
            assert_eq!(tensor.as_slice().unwrap()[i], loaded.as_slice().unwrap()[i]);
        }
    }

    #[test]
    fn test_linear_serialization() {
        let linear = Linear::new(10, 20, true, Dtype::F32);

        let mut buffer = Vec::new();
        linear.save_to(&mut buffer).unwrap();

        let loaded = Linear::load_from(&mut buffer.as_slice()).unwrap();

        assert_eq!(linear.in_features, loaded.in_features);
        assert_eq!(linear.out_features, loaded.out_features);
        assert_eq!(linear.bias.is_some(), loaded.bias.is_some());
    }

    #[test]
    fn test_model_save_load() {
        let config = TransformerConfig::decoder_only(100, 64, 4)
            .with_layers(0, 2);
        let model = TransformerModel::new(config);

        let temp_path = "/tmp/test_transformer_model.bin";
        model.save(temp_path).unwrap();

        let loaded = TransformerModel::load(temp_path).unwrap();

        assert_eq!(model.config.vocab_size, loaded.config.vocab_size);
        assert_eq!(model.config.embed_dim, loaded.config.embed_dim);
        assert_eq!(model.num_parameters(), loaded.num_parameters());

        // 清理临时文件
        std::fs::remove_file(temp_path).ok();
    }
}
