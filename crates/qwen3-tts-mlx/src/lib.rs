//! Checkpoint loading, prompt preparation and codec generation for Qwen3-TTS CustomVoice.

pub mod code_predictor;
pub mod config;
pub mod decoder;
pub mod sampler;
pub mod synth;
pub mod talker;
pub mod text;
pub mod weights;

pub use synth::{PcmChunk, SynthesisError, SynthesisRequest, Synthesizer};
pub use talker::{GenerateOptions, GenerationError, Talker};
