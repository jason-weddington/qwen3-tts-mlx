//! Word timings from Qwen3-ForcedAligner, following the `qwen-asr` package.

mod audio;
mod encoder;

use std::{path::Path, time::Duration};

use mlx_rs::{
    Array, Dtype,
    error::Exception,
    ops::{concatenate, indexing::argmax_axis},
};
use regex::Regex;

use self::{audio::LogMel, encoder::AudioEncoder};
use crate::{
    config::{AlignerConfig, ConfigError},
    talker::{GenerationError, ModelWeights, Transformer, embed},
    text::{QwenTokenizer, TextError},
    weights::{Linear, WeightError, Weights},
};

/// The split pattern the reference uses. `transformers` patches it over the
/// checkpoint's own (`fix_mistral_regex`), so `iPhone` becomes `i` and `Phone`.
const SPLIT: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, thiserror::Error)]
pub enum AlignError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Weights(#[from] WeightError),
    #[error(transparent)]
    Tokenizer(#[from] TextError),
    #[error(transparent)]
    Decoder(#[from] GenerationError),
    #[error("MLX alignment operation failed: {0}")]
    Mlx(#[from] Exception),
    #[error("unsupported aligner checkpoint: {0}")]
    InvalidModel(String),
    #[error("the audio is empty")]
    EmptyAudio,
    #[error("the audio is too short: {samples} samples at 16 kHz, more than 200 are needed")]
    AudioTooShort { samples: usize },
    #[error("unsupported sample rate {0} Hz")]
    SampleRate(u32),
    #[error("word {index} has no letters or numbers")]
    EmptyWord { index: usize },
}

/// When one word starts and ends, from the beginning of the audio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WordTime {
    pub start: Duration,
    pub end: Duration,
}

/// Keeps letters, numbers and `'`, as the reference's `clean_token` does.
fn clean_words<S: AsRef<str>>(words: &[S]) -> Result<Vec<String>, AlignError> {
    let dropped = Regex::new(r"[^\p{L}\p{N}']+").expect("valid pattern");
    words
        .iter()
        .enumerate()
        .map(|(index, word)| {
            let word = dropped.replace_all(word.as_ref(), "").into_owned();
            // A lone apostrophe is kept by the reference but names no word.
            if word.chars().all(|c| c == '\'') {
                return Err(AlignError::EmptyWord { index });
            }
            Ok(word)
        })
        .collect()
}

/// The `fix_timestamp` step of the reference: times outside the longest
/// non-decreasing run are replaced from their neighbours in it.
fn fix_timestamps(times: &[u32]) -> Vec<u32> {
    let n = times.len();
    if n == 0 {
        return Vec::new();
    }
    let mut length = vec![1; n];
    let mut parent = vec![None; n];
    for i in 1..n {
        for j in 0..i {
            if times[j] <= times[i] && length[j] + 1 > length[i] {
                length[i] = length[j] + 1;
                parent[i] = Some(j);
            }
        }
    }
    let mut normal = vec![false; n];
    let longest = length.iter().max().copied().unwrap_or_default();
    let mut index = length.iter().position(|&l| l == longest);
    while let Some(i) = index {
        normal[i] = true;
        index = parent[i];
    }

    let mut result = times.to_vec();
    let mut i = 0;
    while i < n {
        if normal[i] {
            i += 1;
            continue;
        }
        let j = (i..n).find(|&k| normal[k]).unwrap_or(n);
        let left = i.checked_sub(1).map(|k| result[k]);
        let right = result.get(j).copied();
        let count = j - i;
        for (k, value) in result.iter_mut().enumerate().take(j).skip(i) {
            *value = match (left, right) {
                (Some(left), Some(right)) if count <= 2 => {
                    if k - i < j - k {
                        left
                    } else {
                        right
                    }
                }
                (Some(left), Some(right)) => {
                    let step = (f64::from(right) - f64::from(left)) / (count + 1) as f64;
                    (f64::from(left) + step * (k - i + 1) as f64) as u32
                }
                (left, right) => left.or(right).unwrap_or(*value),
            };
        }
        i = j;
    }
    result
}

fn linear(weights: &Weights, prefix: &str) -> Result<Linear, AlignError> {
    Ok(Linear::from_weights(weights, prefix, None)?)
}

/// A loaded Qwen3-ForcedAligner checkpoint. Calls keep no state.
pub struct Aligner {
    tokenizer: QwenTokenizer,
    mel: LogMel,
    encoder: AudioEncoder,
    decoder: Transformer,
    embedding: Array,
    head: Linear,
    audio_start: u32,
    audio_end: u32,
    timestamp: u32,
    segment_millis: u32,
}

impl Aligner {
    /// Load an unquantized checkpoint folder. Weights are held as float32.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, AlignError> {
        let directory = directory.as_ref();
        let config = AlignerConfig::load(directory)?;
        let thinker = &config.thinker_config;
        let text = &thinker.text_config;
        if thinker.audio_config.num_mel_bins <= 0
            || thinker.audio_config.output_dim != text.hidden_size
        {
            return Err(AlignError::InvalidModel(
                "audio and text sizes do not fit together".into(),
            ));
        }
        let mut weights = Weights::load_raw(directory)?;
        weights.transform(|name, weight| {
            let weight = weight.as_dtype(Dtype::Float32)?;
            // PyTorch convolutions are [out, in, height, width]; MLX wants channels last.
            if name.contains("conv2d") && weight.ndim() == 4 {
                weight.transpose_axes(&[0, 2, 3, 1])
            } else {
                Ok(weight)
            }
        })?;
        let model = ModelWeights {
            weights: &weights,
            quantization: None,
        };
        Ok(Self {
            encoder: AudioEncoder::load(&weights, &thinker.audio_config)?,
            decoder: Transformer::load(&model, "thinker.model", text.into())?,
            embedding: model.embedding(
                "thinker.model.embed_tokens",
                text.vocab_size,
                text.hidden_size,
            )?,
            head: linear(&weights, "thinker.lm_head")?,
            tokenizer: QwenTokenizer::load_with_split(directory, SPLIT)?,
            mel: LogMel::new(thinker.audio_config.num_mel_bins),
            audio_start: thinker.audio_start_token_id,
            audio_end: thinker.audio_end_token_id,
            timestamp: config.timestamp_token_id,
            segment_millis: config.timestamp_segment_time,
        })
    }

    /// Returns one time span for each of `words`, in order.
    ///
    /// `samples` is mono PCM in the range -1 to 1. It may hold only the
    /// beginning of the text: words not spoken yet get whatever times the model
    /// gives them.
    pub fn align<S: AsRef<str>>(
        &self,
        samples: &[f32],
        sample_rate: u32,
        words: &[S],
    ) -> Result<Vec<WordTime>, AlignError> {
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let words = clean_words(words)?;
        let audio = audio::prepare(samples, sample_rate)?;
        let features = self.encoder.forward(&self.mel.compute(&audio)?)?;

        // The prompt is the audio, then each word followed by two timestamp tokens.
        // The audio's embeddings are spliced in between its start and end tokens.
        let mut ids = vec![self.audio_end];
        let mut slots = Vec::with_capacity(words.len() * 2);
        let offset = 1 + features.shape()[1];
        for word in &words {
            ids.extend(self.tokenizer.encode(word)?);
            for _ in 0..2 {
                slots.push(offset + ids.len() as i32);
                ids.push(self.timestamp);
            }
        }
        let input = concatenate(
            &[
                embed(&self.embedding, &[self.audio_start])?,
                features,
                embed(&self.embedding, &ids)?,
            ],
            1,
        )?;
        let hidden = self.decoder.forward(&input, &mut self.decoder.cache())?;
        let hidden = hidden.take_axis(Array::from_slice(&slots, &[slots.len() as i32]), 1)?;
        let bins = argmax_axis(self.head.forward(&hidden)?, -1, None)?;
        bins.eval()?;
        let millis: Vec<u32> = bins
            .as_slice::<u32>()
            .iter()
            .map(|&bin| bin.saturating_mul(self.segment_millis))
            .collect();
        Ok(fix_timestamps(&millis)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[start, end]| WordTime {
                start: Duration::from_millis(start.into()),
                end: Duration::from_millis(end.into()),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests;
