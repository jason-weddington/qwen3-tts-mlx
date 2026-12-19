//! Incremental Qwen3 speech-tokenizer decoder.
mod conv;
mod quantizer;
mod transformer;

use crate::{
    config::{ModelConfig, SpeechTokenizerConfig},
    weights::Weights,
};
use mlx_rs::{
    Array,
    ops::{clip, indexing::IndexOp},
};
use std::path::Path;

type Result<T> = std::result::Result<T, DecoderError>;

#[derive(Debug, thiserror::Error)]
pub enum DecoderError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Config(#[from] crate::config::ConfigError),
    #[error(transparent)]
    Weights(#[from] crate::weights::WeightError),
    #[error("codec frames {position}..{end}, {layer}: {source}")]
    Chunk {
        position: i32,
        end: i32,
        layer: &'static str,
        source: Box<Self>,
    },
    #[error(transparent)]
    Operation(#[from] mlx_rs::error::Exception),
}

#[derive(Default)]
pub struct DecoderState {
    position: i32,
    attention: Vec<Option<(Array, Array)>>,
    convolution: Vec<Option<Array>>,
}

pub struct SpeechDecoder {
    quantizer: quantizer::Quantizer,
    pre_conv: conv::Causal,
    transformer: transformer::Transformer,
    waveform: conv::Waveform,
    bins: u32,
    samples_per_frame: usize,
}

impl SpeechDecoder {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let config = ModelConfig::load(model_dir)?;
        let weights = Weights::load_raw(model_dir.join("speech_tokenizer"))?;
        Self::from_weights(&config.speech_tokenizer, &weights)
    }

    fn from_weights(config: &SpeechTokenizerConfig, weights: &Weights) -> Result<Self> {
        let c = &config.decoder_config;
        let stride_product = c
            .upsampling_ratios
            .iter()
            .chain(&c.upsample_rates)
            .try_fold(1usize, |product, &rate| {
                product.checked_mul(usize::try_from(rate).ok()?)
            });
        if c.num_quantizers != 16
            || !(1..16).contains(&c.num_semantic_quantizers)
            || config.output_sample_rate != 24000
            || config.decode_upsample_rate == 0
            || stride_product != Some(config.decode_upsample_rate)
            || c.codebook_size <= 0
            || c.sliding_window == 0
        {
            return Err(DecoderError::Invalid(
                "invalid speech-tokenizer decoder configuration".into(),
            ));
        }
        Ok(Self {
            quantizer: quantizer::Quantizer::load(weights, c)?,
            pre_conv: conv::Causal::load(
                weights,
                "decoder.pre_conv.conv",
                3,
                c.codebook_dim,
                c.latent_dim,
                1,
                1,
            )?,
            transformer: transformer::Transformer::load(weights, c)?,
            waveform: conv::Waveform::load(weights, c)?,
            bins: c.codebook_size as u32,
            samples_per_frame: config.decode_upsample_rate,
        })
    }

    /// Decode a complete utterance.
    pub fn decode(&self, codes: &[[u32; 16]]) -> Result<Vec<f32>> {
        self.decode_step(&mut DecoderState::default(), codes)
    }

    /// Decode newly arrived frames. Use a fresh state for each utterance.
    pub fn decode_step(&self, state: &mut DecoderState, frames: &[[u32; 16]]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let count = i32::try_from(frames.len())
            .map_err(|_| DecoderError::Invalid("too many codec frames".into()))?;
        let end = state
            .position
            .checked_add(count)
            .ok_or_else(|| DecoderError::Invalid("codec position overflow".into()))?;
        if frames.as_flattened().iter().any(|&id| id >= self.bins) {
            return Err(DecoderError::Invalid("codec index out of range".into()));
        }
        let samples = frames
            .len()
            .checked_mul(self.samples_per_frame)
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| DecoderError::Invalid("too many decoded samples".into()))?;
        // Publish caches only after successful evaluation of the chunk.
        let mut attention = state.attention.clone();
        let mut convolution = state.convolution.clone();
        attention.resize_with(self.transformer.layers(), || None);
        convolution.resize_with(self.waveform.cache_slots() + 1, || None);
        let position = state.position;
        let context = |layer| {
            move |error| DecoderError::Chunk {
                position,
                end,
                layer,
                source: Box::new(error),
            }
        };
        let codes = Array::from_slice(frames.as_flattened(), &[count, 16]);
        let x = self
            .quantizer
            .decode(&codes)
            .map_err(context("quantizer"))?;
        let x = self
            .pre_conv
            .step(&x, &mut convolution[0])
            .map_err(context("pre-convolution"))?;
        let x = self
            .transformer
            .step(&x, state.position, &mut attention)
            .map_err(context("transformer"))?;
        let x = self
            .waveform
            .step(x, &mut convolution[1..])
            .map_err(context("waveform upsampler"))?;
        let x = clip(x, (&Array::from_f32(-1.0), &Array::from_f32(1.0)))?
            .reshape(&[samples])?
            .as_type::<f32>()?;
        mlx_rs::transforms::eval(
            std::iter::once(&x)
                .chain(convolution.iter().flatten())
                .chain(attention.iter().flatten().flat_map(|(k, v)| [k, v])),
        )?;
        let output = x.as_slice::<f32>().to_vec();
        *state = DecoderState {
            position: end,
            attention,
            convolution,
        };
        Ok(output)
    }
}

fn tensor(weights: &Weights, name: &str, shape: &[i32]) -> Result<Array> {
    let value = required(weights, name)?;
    check_shape(name, &value, shape)?;
    Ok(value)
}

fn required(weights: &Weights, name: &str) -> Result<Array> {
    weights
        .get(name)
        .cloned()
        .ok_or_else(|| DecoderError::Invalid(format!("{name}: missing tensor")))
}

fn check_shape(name: &str, value: &Array, shape: &[i32]) -> Result<()> {
    if value.shape() != shape {
        return Err(DecoderError::Invalid(format!(
            "{name}: expected {shape:?}, got {:?}",
            value.shape()
        )));
    }
    Ok(())
}

struct Linear {
    transposed: Array,
    bias: Option<Array>,
}

impl Linear {
    fn forward(&self, input: &Array) -> Result<Array> {
        Ok(match &self.bias {
            Some(bias) => mlx_rs::ops::addmm(bias, input, &self.transposed, None, None)?,
            None => input.matmul(&self.transposed)?,
        })
    }
}

fn linear(weights: &Weights, name: &str, input: i32, output: i32, bias: bool) -> Result<Linear> {
    Ok(Linear {
        transposed: tensor(weights, &format!("{name}.weight"), &[output, input])?.transpose()?,
        bias: bias
            .then(|| tensor(weights, &format!("{name}.bias"), &[output]))
            .transpose()?,
    })
}

fn time_slice(x: &Array, start: i32, end: i32) -> Array {
    x.index((.., start..end, ..))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::config::DecoderConfig;

    use super::*;

    struct TinyWeights {
        seed: u32,
        arrays: HashMap<String, Array>,
    }

    impl TinyWeights {
        fn random(&mut self, name: &str, shape: &[i32], center: f32) {
            let values: Vec<_> = (0..shape.iter().product::<i32>())
                .map(|_| {
                    self.seed = self
                        .seed
                        .wrapping_mul(1_664_525)
                        .wrapping_add(1_013_904_223);
                    center + ((self.seed >> 16) as f32 / 65_536.0 - 0.5) * 0.4
                })
                .collect();
            self.arrays
                .insert(name.into(), Array::from_slice(&values, shape));
        }

        fn affine(&mut self, name: &str, shape: &[i32], bias: bool) {
            self.random(&format!("{name}.weight"), shape, 0.0);
            if bias {
                self.random(&format!("{name}.bias"), &[shape[0]], 0.0);
            }
        }

        fn snake(&mut self, name: &str, dim: i32) {
            self.random(&format!("{name}.alpha"), &[dim], 0.0);
            self.random(&format!("{name}.beta"), &[dim], 0.0);
        }
    }

    #[test]
    fn tiny_streaming() {
        let config = SpeechTokenizerConfig {
            decode_upsample_rate: 4,
            output_sample_rate: 24000,
            decoder_config: DecoderConfig {
                codebook_dim: 8,
                codebook_size: 7,
                decoder_dim: 8,
                latent_dim: 8,
                hidden_size: 8,
                intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 4,
                num_quantizers: 16,
                num_semantic_quantizers: 1,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                sliding_window: 5,
                upsample_rates: vec![2],
                upsampling_ratios: vec![2],
                ..DecoderConfig::default()
            },
        };
        let mut w = TinyWeights {
            seed: 42,
            arrays: HashMap::new(),
        };
        for (group, count) in [("rvq_first", 1), ("rvq_rest", 15)] {
            let name = format!("decoder.quantizer.{group}");
            w.affine(&format!("{name}.output_proj"), &[8, 1, 4], false);
            for i in 0..count {
                let layer = format!("{name}.vq.layers.{i}._codebook");
                w.random(&format!("{layer}.embedding_sum"), &[7, 4], 0.0);
                w.random(&format!("{layer}.cluster_usage"), &[7], 1.0);
            }
        }
        w.affine("decoder.pre_conv.conv", &[8, 3, 8], true);
        let prefix = "decoder.pre_transformer";
        for projection in ["input_proj", "output_proj"] {
            w.affine(&format!("{prefix}.{projection}"), &[8, 8], true);
        }
        w.random(&format!("{prefix}.norm.weight"), &[8], 1.0);
        let layer = format!("{prefix}.layers.0");
        for (key, shape) in [
            ("self_attn.q_proj", [8, 8]),
            ("self_attn.k_proj", [4, 8]),
            ("self_attn.v_proj", [4, 8]),
            ("self_attn.o_proj", [8, 8]),
            ("mlp.gate_proj", [16, 8]),
            ("mlp.up_proj", [16, 8]),
            ("mlp.down_proj", [8, 16]),
        ] {
            w.affine(&format!("{layer}.{key}"), &shape, false);
        }
        for key in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            w.random(&format!("{layer}.{key}"), &[8], 1.0);
        }
        for key in ["self_attn_layer_scale.scale", "mlp_layer_scale.scale"] {
            w.random(&format!("{layer}.{key}"), &[8], 0.5);
        }
        w.affine("decoder.upsample.0.0.conv", &[8, 2, 8], true);
        let next = "decoder.upsample.0.1";
        w.affine(&format!("{next}.dwconv.conv"), &[8, 7, 1], true);
        w.affine(&format!("{next}.norm"), &[8], true);
        w.affine(&format!("{next}.pwconv1"), &[32, 8], true);
        w.affine(&format!("{next}.pwconv2"), &[8, 32], true);
        w.random(&format!("{next}.gamma"), &[8], 0.5);
        w.affine("decoder.decoder.0.conv", &[8, 7, 8], true);
        w.snake("decoder.decoder.1.block.0", 8);
        w.affine("decoder.decoder.1.block.1.conv", &[4, 4, 8], true);
        for i in 2..=4 {
            let unit = format!("decoder.decoder.1.block.{i}");
            w.snake(&format!("{unit}.act1"), 4);
            w.snake(&format!("{unit}.act2"), 4);
            w.affine(&format!("{unit}.conv1.conv"), &[4, 7, 4], true);
            w.affine(&format!("{unit}.conv2.conv"), &[4, 1, 4], true);
        }
        w.snake("decoder.decoder.2", 4);
        w.affine("decoder.decoder.3.conv", &[1, 7, 4], true);
        let dir = tempfile::tempdir().unwrap();
        Array::save_safetensors(w.arrays, None, dir.path().join("model.safetensors")).unwrap();
        let weights = Weights::load_raw(dir.path()).unwrap();
        let decoder = SpeechDecoder::from_weights(&config, &weights).unwrap();
        let frames: Vec<[u32; 16]> = (0..11)
            .map(|i| std::array::from_fn(|j| (i * i + j as u32 * (i + 1)) % 7))
            .collect();
        let whole = decoder.decode(&frames).expect("tiny whole decoding");
        assert_eq!(whole.len(), frames.len() * config.decode_upsample_rate);
        assert!(whole.iter().all(|x| x.abs() < 1.0));
        assert!(whole.windows(2).any(|p| (p[0] - p[1]).abs() > 1e-3));

        for size in [1, 3, 4] {
            let mut state = DecoderState::default();
            let mut sample = 0;
            for (index, chunk) in frames.chunks(size).enumerate() {
                let decoded = decoder
                    .decode_step(&mut state, chunk)
                    .unwrap_or_else(|error| panic!("tiny size {size}, chunk {index}: {error}"));
                assert_eq!(
                    decoded.len(),
                    chunk.len() * config.decode_upsample_rate,
                    "size {size}, chunk {index}"
                );
                for actual in decoded {
                    assert!(
                        (actual - whole[sample]).abs() <= 1e-4,
                        "size {size}, chunk {index}, sample {sample}: {actual} vs {}",
                        whole[sample]
                    );
                    sample += 1;
                }
            }
            assert_eq!(sample, whole.len(), "size {size}");
        }
    }
}
