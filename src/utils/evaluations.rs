//! 评估和验证指标模块
//!
//! 提供多种模型评估指标：准确率、困惑度、BLEU、ROUGE 等

use crate::tensor::Tensor;
use std::collections::HashMap;

/// 评估结果
#[derive(Debug, Clone)]
pub struct EvaluationResult {
    /// 样本数量
    pub num_samples: usize,
    /// 损失值
    pub loss: f32,
    /// 准确率
    pub accuracy: f32,
    /// 困惑度
    pub perplexity: f32,
    /// 精确匹配率
    pub exact_match: f32,
    /// 其他指标
    pub additional_metrics: HashMap<String, f32>,
}

impl EvaluationResult {
    /// 创建新的评估结果
    pub fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            loss: 0.0,
            accuracy: 0.0,
            perplexity: 0.0,
            exact_match: 0.0,
            additional_metrics: HashMap::new(),
        }
    }

    /// 打印评估结果
    pub fn print(&self) {
        println!("=== Evaluation Results ===");
        println!("Samples: {}", self.num_samples);
        println!("Loss: {:.4}", self.loss);
        println!("Accuracy: {:.2}%", self.accuracy * 100.0);
        println!("Perplexity: {:.2}", self.perplexity);
        println!("Exact Match: {:.2}%", self.exact_match * 100.0);

        if !self.additional_metrics.is_empty() {
            println!("Additional Metrics:");
            for (name, value) in &self.additional_metrics {
                println!("  - {}: {:.4}", name, value);
            }
        }
        println!("========================");
    }
}

/// 评估器 trait
pub trait Evaluator {
    /// 评估模型
    fn evaluate(&self, predictions: &[Vec<usize>], targets: &[Vec<usize>]) -> EvaluationResult;
}

/// 准确率评估器
pub struct AccuracyEvaluator;

impl Evaluator for AccuracyEvaluator {
    fn evaluate(&self, predictions: &[Vec<usize>], targets: &[Vec<usize>]) -> EvaluationResult {
        let mut result = EvaluationResult::new(predictions.len());
        let mut correct = 0;
        let mut total = 0;
        let mut exact_matches = 0;

        for (pred, target) in predictions.iter().zip(targets.iter()) {
            let mut seq_correct = true;
            for (p, t) in pred.iter().zip(target.iter()) {
                if p == t {
                    correct += 1;
                } else {
                    seq_correct = false;
                }
                total += 1;
            }
            if seq_correct && pred.len() == target.len() {
                exact_matches += 1;
            }
        }

        result.accuracy = if total > 0 { correct as f32 / total as f32 } else { 0.0 };
        result.exact_match = if predictions.is_empty() {
            0.0
        } else {
            exact_matches as f32 / predictions.len() as f32
        };

        result
    }
}

/// 困惑度计算器
pub struct PerplexityCalculator;

impl PerplexityCalculator {
    /// 从损失计算困惑度
    pub fn from_loss(loss: f32) -> f32 {
        loss.exp()
    }

    /// 从概率计算困惑度
    pub fn from_probabilities(probs: &[f32], targets: &[usize]) -> f32 {
        if probs.len() != targets.len() {
            return f32::INFINITY;
        }

        let mut log_prob_sum = 0.0;
        for (i, &target) in targets.iter().enumerate() {
            let prob = probs[i * probs.len() / targets.len() + target].max(1e-10);
            log_prob_sum += prob.ln();
        }

        let avg_log_prob = log_prob_sum / targets.len() as f32;
        (-avg_log_prob).exp()
    }
}

/// BLEU 分数计算器
pub struct BleuCalculator {
    /// 最大 n-gram 阶数
    pub max_n: usize,
}

impl Default for BleuCalculator {
    fn default() -> Self {
        Self { max_n: 4 }
    }
}

impl BleuCalculator {
    /// 创建新的 BLEU 计算器
    pub fn new(max_n: usize) -> Self {
        Self { max_n }
    }

    /// 计算 BLEU 分数
    pub fn calculate(&self, predictions: &[Vec<usize>], references: &[Vec<Vec<usize>>]) -> f32 {
        let mut precisions = Vec::with_capacity(self.max_n);

        for n in 1..=self.max_n {
            let mut matches = 0;
            let mut total = 0;

            for (pred, refs) in predictions.iter().zip(references.iter()) {
                let pred_ngrams = self.get_ngrams(pred, n);

                for ref_seq in refs {
                    let ref_ngrams = self.get_ngrams(ref_seq, n);
                    let clipped = pred_ngrams.iter().filter_map(|(ng, count)| {
                        ref_ngrams.get(ng).map(|&c| (*count).min(c))
                    }).sum::<usize>();
                    matches += clipped;
                }

                total += pred_ngrams.values().sum::<usize>();
            }

            let precision = if total > 0 {
                matches as f32 / total as f32
            } else {
                0.0
            };
            precisions.push(precision);
        }

        // 几何平均
        let log_precision_sum: f32 = precisions.iter().map(|&p| p.max(1e-10).ln()).sum();
        let geo_mean = (log_precision_sum / self.max_n as f32).exp();

        // 简洁惩罚
        let pred_len: usize = predictions.iter().map(|p| p.len()).sum();
        let ref_len: usize = references.iter()
            .map(|refs| refs.iter().map(|r| r.len()).min().unwrap_or(0))
            .sum();

        let bp = if pred_len > ref_len {
            1.0
        } else if pred_len == 0 {
            0.0
        } else {
            (1.0 - ref_len as f32 / pred_len as f32).exp()
        };

        bp * geo_mean
    }

    fn get_ngrams(&self, sequence: &[usize], n: usize) -> HashMap<Vec<usize>, usize> {
        let mut ngrams = HashMap::new();
        if sequence.len() < n {
            return ngrams;
        }

        for i in 0..=sequence.len() - n {
            let ngram: Vec<usize> = sequence[i..i + n].to_vec();
            *ngrams.entry(ngram).or_insert(0) += 1;
        }
        ngrams
    }

    /// 计算 sacreBLEU（简化版）
    pub fn sacre_bleu(&self, prediction: &[usize], references: &[Vec<usize>]) -> f32 {
        self.calculate(&[prediction.to_vec()], &[references.to_vec()])
    }
}

/// ROUGE 分数计算器
pub struct RougeCalculator;

impl RougeCalculator {
    /// 计算 ROUGE-N
    pub fn rouge_n(prediction: &[usize], reference: &[usize], n: usize) -> (f32, f32, f32) {
        if prediction.is_empty() || reference.is_empty() || n == 0 {
            return (0.0, 0.0, 0.0);
        }

        let pred_ngrams = Self::get_ngrams_single(prediction, n);
        let ref_ngrams = Self::get_ngrams_single(reference, n);

        let mut overlap = 0;
        for (ngram, &count) in &pred_ngrams {
            if let Some(&ref_count) = ref_ngrams.get(ngram) {
                overlap += count.min(ref_count);
            }
        }

        let pred_total: usize = pred_ngrams.values().sum();
        let ref_total: usize = ref_ngrams.values().sum();

        let precision = if pred_total > 0 {
            overlap as f32 / pred_total as f32
        } else {
            0.0
        };

        let recall = if ref_total > 0 {
            overlap as f32 / ref_total as f32
        } else {
            0.0
        };

        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };

        (precision, recall, f1)
    }

    /// 计算 ROUGE-L（基于 LCS）
    pub fn rouge_l(prediction: &[usize], reference: &[usize]) -> (f32, f32, f32) {
        let lcs_len = Self::lcs_length(prediction, reference);

        let pred_len = prediction.len();
        let ref_len = reference.len();

        let precision = if pred_len > 0 {
            lcs_len as f32 / pred_len as f32
        } else {
            0.0
        };

        let recall = if ref_len > 0 {
            lcs_len as f32 / ref_len as f32
        } else {
            0.0
        };

        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };

        (precision, recall, f1)
    }

    fn get_ngrams_single(sequence: &[usize], n: usize) -> HashMap<Vec<usize>, usize> {
        let mut ngrams = HashMap::new();
        if sequence.len() < n {
            return ngrams;
        }

        for i in 0..=sequence.len() - n {
            let ngram: Vec<usize> = sequence[i..i + n].to_vec();
            *ngrams.entry(ngram).or_insert(0) += 1;
        }
        ngrams
    }

    fn lcs_length(x: &[usize], y: &[usize]) -> usize {
        let m = x.len();
        let n = y.len();

        if m == 0 || n == 0 {
            return 0;
        }

        // 使用滚动数组优化空间
        let mut prev = vec![0; n + 1];
        let mut curr = vec![0; n + 1];

        for i in 1..=m {
            for j in 1..=n {
                if x[i - 1] == y[j - 1] {
                    curr[j] = prev[j - 1] + 1;
                } else {
                    curr[j] = prev[j].max(curr[j - 1]);
                }
            }
            std::mem::swap(&mut prev, &mut curr);
        }

        prev[n]
    }
}

/// Top-k 准确率评估器
pub struct TopKAccuracy {
    pub k: usize,
}

impl TopKAccuracy {
    pub fn new(k: usize) -> Self {
        Self { k }
    }

    /// 计算 top-k 准确率
    pub fn calculate(&self, logits: &Tensor, targets: &Tensor) -> f32 {
        let shape = logits.shape();
        let (batch, seq_len, vocab_size) = (shape[0], shape[1], shape[2]);

        let mut correct = 0;
        let total = batch * seq_len;

        for b in 0..batch {
            for s in 0..seq_len {
                let target = targets.data[[b, s]] as usize;

                // 找到 top-k 的索引
                let mut indices: Vec<(usize, f32)> = (0..vocab_size)
                    .map(|i| (i, logits.data[[b, s, i]]))
                    .collect();
                indices.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

                // 检查 target 是否在 top-k 中
                if indices.iter().take(self.k).any(|&(idx, _)| idx == target) {
                    correct += 1;
                }
            }
        }

        if total > 0 {
            correct as f32 / total as f32
        } else {
            0.0
        }
    }
}

/// 序列评估器
pub struct SequenceEvaluator {
    /// 忽略的 token ID
    pub ignore_id: Option<usize>,
}

impl SequenceEvaluator {
    pub fn new(ignore_id: Option<usize>) -> Self {
        Self { ignore_id }
    }

    /// 评估序列生成质量
    pub fn evaluate_generation(
        &self,
        predictions: &[Vec<usize>],
        references: &[Vec<Vec<usize>>],
    ) -> EvaluationResult {
        let mut result = EvaluationResult::new(predictions.len());

        // 计算 token 级准确率
        let accuracy_eval = AccuracyEvaluator;
        let flat_refs: Vec<Vec<usize>> = references.iter().map(|r| r[0].clone()).collect();
        let acc_result = accuracy_eval.evaluate(predictions, &flat_refs);
        result.accuracy = acc_result.accuracy;
        result.exact_match = acc_result.exact_match;

        // 计算 BLEU
        let bleu_calc = BleuCalculator::default();
        let bleu = bleu_calc.calculate(predictions, references);
        result.additional_metrics.insert("BLEU".to_string(), bleu);

        // 计算 ROUGE-L
        let mut rouge_l_scores = Vec::new();
        for (pred, refs) in predictions.iter().zip(references.iter()) {
            let rouge_l = RougeCalculator::rouge_l(pred, &refs[0]);
            rouge_l_scores.push(rouge_l.2); // F1
        }
        let avg_rouge_l = rouge_l_scores.iter().sum::<f32>() / rouge_l_scores.len() as f32;
        result.additional_metrics.insert("ROUGE-L".to_string(), avg_rouge_l);

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_accuracy_evaluator() {
        let evaluator = AccuracyEvaluator;
        let predictions = vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
            vec![1, 2, 3, 4],
        ];
        let targets = vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 9],
            vec![1, 2, 3, 5],
        ];

        let result = evaluator.evaluate(&predictions, &targets);

        // 10/12 正确
        assert_relative_eq!(result.accuracy, 10.0 / 12.0, epsilon = 1e-5);
        // 1/3 完全匹配
        assert_relative_eq!(result.exact_match, 1.0 / 3.0, epsilon = 1e-5);
    }

    #[test]
    fn test_perplexity() {
        let perplexity = PerplexityCalculator::from_loss(2.0);
        assert_relative_eq!(perplexity, 2.0_f32.exp(), epsilon = 1e-5);
    }

    #[test]
    fn test_bleu() {
        let calc = BleuCalculator::new(4);

        // 完美匹配
        let pred = vec![1, 2, 3, 4, 5];
        let refs = vec![vec![1, 2, 3, 4, 5]];
        let bleu = calc.calculate(&[pred.clone()], &[refs.clone()]);
        assert!(bleu > 0.9);

        // 完全不匹配
        let pred2 = vec![6, 7, 8, 9, 10];
        let bleu2 = calc.calculate(&[pred2], &[refs]);
        assert!(bleu2 < 0.1);
    }

    #[test]
    fn test_rouge_n() {
        let pred = vec![1, 2, 3, 4, 5];
        let ref_seq = vec![1, 2, 4, 5, 6];

        let (p, r, f1) = RougeCalculator::rouge_n(&pred, &ref_seq, 1);
        assert!(p > 0.5 && r > 0.5 && f1 > 0.5);

        let (_p2, _r2, f1_2) = RougeCalculator::rouge_n(&pred, &ref_seq, 2);
        assert!(f1_2 > 0.0);
    }

    #[test]
    fn test_rouge_l() {
        let pred = vec![1, 2, 3, 4, 5];
        let ref_seq = vec![1, 3, 5, 7, 9];

        let (p, r, f1) = RougeCalculator::rouge_l(&pred, &ref_seq);
        // LCS 是 [1, 3, 5]，长度为 3
        assert_relative_eq!(p, 3.0 / 5.0, epsilon = 1e-5);
        assert_relative_eq!(r, 3.0 / 5.0, epsilon = 1e-5);
        assert_relative_eq!(f1, 0.6, epsilon = 1e-5);
    }

    #[test]
    fn test_top_k_accuracy() {
        use crate::tensor::Dtype;

        let evaluator = TopKAccuracy::new(3);

        // 创建简单 logits (batch=1, seq_len=1, vocab_size=5)
        let logits = Tensor::from_vec(vec![0.1, 0.2, 0.9, 0.3, 0.5], Dtype::F32)
            .reshape(vec![1, 1, 5]);
        let targets = Tensor::from_vec(vec![2.0], Dtype::F32)
            .reshape(vec![1, 1]);

        let acc = evaluator.calculate(&logits, &targets);
        assert_eq!(acc, 1.0); // target=2 应该在 top-3 中
    }
}
