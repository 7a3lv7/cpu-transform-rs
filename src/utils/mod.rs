//! 工具函数模块

mod data;
mod debug;
mod evaluations;
mod generation;
mod serialize;
mod training_tools;
mod data_loader;

pub use data::{DataLoader, BatchIterator};
pub use debug::{print_tensor, debug_shape, check_nan};
pub use evaluations::{
    EvaluationResult, Evaluator, AccuracyEvaluator, PerplexityCalculator,
    BleuCalculator, RougeCalculator, TopKAccuracy, SequenceEvaluator,
};
pub use generation::{TextGenerator, GenerationConfig, GenerationResult};
pub use serialize::Serializable;
pub use training_tools::{
    TrainingProgress, TrainingHistory, CheckpointManager, TrainingLogger,
    MetricRecord, ValidationMetrics, LogLevel,
};
pub use data_loader::{
    StreamingDataset, StreamingTextDataset, BatchedStreamingDataset,
    SequenceDataset, PreprocessingPipeline, Sampler,
    MultiprocessDataLoader, SequenceBatchIterator,
};
