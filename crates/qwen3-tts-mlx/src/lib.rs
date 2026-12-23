//! Checkpoint loading, prompt preparation and codec generation for Qwen3-TTS CustomVoice,
//! and word timings from Qwen3-ForcedAligner.

pub mod aligner;
pub mod code_predictor;
pub mod config;
pub mod decoder;
pub mod sampler;
pub mod synth;
pub mod talker;
pub mod text;
pub mod weights;

pub use aligner::{AlignError, Aligner, WordTime};
pub use synth::{PcmChunk, SynthesisError, SynthesisRequest, Synthesizer};
pub use talker::{GenerateOptions, GenerationError, Talker};
