//! The audio encoder: three strided convolutions over 100-frame chunks, then
//! self-attention over the whole clip.

use mlx_rs::{
    Array,
    error::Exception,
    fast::{layer_norm, scaled_dot_product_attention},
    nn::gelu,
    ops::{concatenate, conv2d, indexing::TryIndexOp, pad},
};

use super::{AlignError, linear};
use crate::{
    config::AlignerAudioConfig,
    weights::{Linear, Weights},
};

const NORM_EPS: f32 = 1e-5;

fn tensor(weights: &Weights, name: String) -> Result<Array, AlignError> {
    weights
        .get(&name)
        .cloned()
        .ok_or_else(|| AlignError::InvalidModel(format!("missing tensor {name}")))
}

struct Norm {
    weight: Array,
    bias: Array,
}

impl Norm {
    fn load(weights: &Weights, prefix: &str) -> Result<Self, AlignError> {
        Ok(Self {
            weight: tensor(weights, format!("{prefix}.weight"))?,
            bias: tensor(weights, format!("{prefix}.bias"))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        layer_norm(x, Some(&self.weight), Some(&self.bias), NORM_EPS)
    }
}

struct Layer {
    attention_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    mlp_norm: Norm,
    fc1: Linear,
    fc2: Linear,
}

impl Layer {
    fn load(weights: &Weights, path: &str) -> Result<Self, AlignError> {
        let load = |name: &str| linear(weights, &format!("{path}.{name}"));
        Ok(Self {
            attention_norm: Norm::load(weights, &format!("{path}.self_attn_layer_norm"))?,
            q: load("self_attn.q_proj")?,
            k: load("self_attn.k_proj")?,
            v: load("self_attn.v_proj")?,
            out: load("self_attn.out_proj")?,
            mlp_norm: Norm::load(weights, &format!("{path}.final_layer_norm"))?,
            fc1: load("fc1")?,
            fc2: load("fc2")?,
        })
    }

    /// `x` is `[1, tokens, width]`.
    fn forward(&self, x: &Array, heads: i32) -> Result<Array, AlignError> {
        let [_, tokens, width] = [x.shape()[0], x.shape()[1], x.shape()[2]];
        let normed = self.attention_norm.forward(x)?;
        let project = |linear: &Linear| -> Result<Array, AlignError> {
            Ok(linear
                .forward(&normed)?
                .reshape(&[1, tokens, heads, width / heads])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let attention = scaled_dot_product_attention(
            project(&self.q)?,
            project(&self.k)?,
            project(&self.v)?,
            ((width / heads) as f32).sqrt().recip(),
            None,
            None,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[1, tokens, width])?;
        let x = x.add(self.out.forward(&attention)?)?;
        let hidden = gelu(self.fc1.forward(&self.mlp_norm.forward(&x)?)?)?;
        Ok(x.add(self.fc2.forward(&hidden)?)?)
    }
}

pub(super) struct AudioEncoder {
    convolutions: [(Array, Array); 3],
    conv_out: Linear,
    positions: Array,
    layers: Vec<Layer>,
    norm: Norm,
    proj1: Linear,
    proj2: Linear,
    heads: i32,
    chunk: i32,
}

/// Tokens left of `frames` mel frames after the three stride-two convolutions.
fn halved_three_times(frames: i32) -> i32 {
    (0..3).fold(frames, |n, _| (n + 1) / 2)
}

impl AudioEncoder {
    /// Expects the convolution weights already in MLX's channels-last layout.
    pub fn load(weights: &Weights, config: &AlignerAudioConfig) -> Result<Self, AlignError> {
        let (width, heads, chunk) = (
            config.d_model,
            config.encoder_attention_heads,
            config.n_window.saturating_mul(2),
        );
        if width < 4 || width % 2 != 0 || heads <= 0 || width % heads != 0 || chunk <= 0 {
            return Err(AlignError::InvalidModel(
                "unsupported audio encoder geometry".into(),
            ));
        }
        let path = "thinker.audio_tower";
        let convolution = |i: i32| -> Result<(Array, Array), AlignError> {
            Ok((
                tensor(weights, format!("{path}.conv2d{i}.weight"))?,
                tensor(weights, format!("{path}.conv2d{i}.bias"))?,
            ))
        };
        // Sinusoids for one convolution chunk; every chunk starts at position zero.
        let tokens = halved_three_times(chunk);
        let half = width / 2;
        let increment = 10_000.0_f32.ln() / (half - 1) as f32;
        let mut positions = Vec::with_capacity((tokens * width) as usize);
        for position in 0..tokens {
            let angle = |i: i32| position as f32 * (-increment * i as f32).exp();
            positions.extend((0..half).map(|i| angle(i).sin()));
            positions.extend((0..half).map(|i| angle(i).cos()));
        }
        Ok(Self {
            convolutions: [convolution(1)?, convolution(2)?, convolution(3)?],
            conv_out: linear(weights, &format!("{path}.conv_out"))?,
            positions: Array::from_slice(&positions, &[tokens, width]),
            layers: (0..config.encoder_layers)
                .map(|i| Layer::load(weights, &format!("{path}.layers.{i}")))
                .collect::<Result<_, _>>()?,
            norm: Norm::load(weights, &format!("{path}.ln_post"))?,
            proj1: linear(weights, &format!("{path}.proj1"))?,
            proj2: linear(weights, &format!("{path}.proj2"))?,
            heads,
            chunk,
        })
    }

    /// `[mel bins, frames]` to `[1, tokens, output width]`.
    pub fn forward(&self, mel: &Array) -> Result<Array, AlignError> {
        let (bins, frames) = (mel.shape()[0], mel.shape()[1]);
        let chunks = (frames + self.chunk - 1) / self.chunk;
        // A lone chunk keeps its length. Among several, the last is padded with
        // zeros, which the reference's later convolutions see.
        let length = if chunks == 1 { frames } else { self.chunk };
        let padding = chunks * length - frames;
        let mel = if padding > 0 {
            pad(mel, &[(0, 0), (0, padding)], None, None)?
        } else {
            mel.clone()
        };
        // [chunks, bins, length, 1]
        let mut x = mel
            .reshape(&[bins, chunks, length])?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[chunks, bins, length, 1])?;
        for (weight, bias) in &self.convolutions {
            x = gelu(conv2d(&x, weight, (2, 2), (1, 1), None, None)?.add(bias)?)?;
        }
        let tokens = x.shape()[2];
        let features = x.shape()[1] * x.shape()[3];
        let x = x
            .transpose_axes(&[0, 2, 3, 1])?
            .reshape(&[chunks, tokens, features])?;
        let x = self
            .conv_out
            .forward(&x)?
            .add(self.positions.try_index((..tokens, ..))?)?;

        let mut pieces = Vec::with_capacity(chunks as usize);
        for i in 0..chunks {
            let valid = halved_three_times(length.min(frames - i * length));
            pieces.push(x.try_index((i..i + 1, ..valid, ..))?);
        }
        let mut x = concatenate(&pieces, 1)?;
        for layer in &self.layers {
            x = layer.forward(&x, self.heads)?;
        }
        let x = gelu(self.proj1.forward(&self.norm.forward(&x)?)?)?;
        Ok(self.proj2.forward(&x)?)
    }
}
