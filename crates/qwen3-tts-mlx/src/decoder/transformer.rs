use super::{DecoderError, Linear, Result, linear, tensor};
use crate::{config::DecoderConfig, weights::Weights};
use mlx_rs::{
    Array, fast, nn,
    ops::{concatenate, indexing::IndexOp},
};

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    input_norm: Array,
    post_norm: Array,
    attention_scale: Array,
    mlp_scale: Array,
}

impl Layer {
    fn load(w: &Weights, c: &DecoderConfig, index: usize) -> Result<Self> {
        let name = format!("decoder.pre_transformer.layers.{index}");
        let h = c.hidden_size;
        let m = c.intermediate_size;
        let q = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        Ok(Self {
            q: linear(
                w,
                &format!("{name}.self_attn.q_proj"),
                h,
                q,
                c.attention_bias,
            )?,
            k: linear(
                w,
                &format!("{name}.self_attn.k_proj"),
                h,
                kv,
                c.attention_bias,
            )?,
            v: linear(
                w,
                &format!("{name}.self_attn.v_proj"),
                h,
                kv,
                c.attention_bias,
            )?,
            out: linear(
                w,
                &format!("{name}.self_attn.o_proj"),
                q,
                h,
                c.attention_bias,
            )?,
            gate: linear(w, &format!("{name}.mlp.gate_proj"), h, m, false)?,
            up: linear(w, &format!("{name}.mlp.up_proj"), h, m, false)?,
            down: linear(w, &format!("{name}.mlp.down_proj"), m, h, false)?,
            input_norm: tensor(w, &format!("{name}.input_layernorm.weight"), &[h])?,
            post_norm: tensor(w, &format!("{name}.post_attention_layernorm.weight"), &[h])?,
            attention_scale: tensor(w, &format!("{name}.self_attn_layer_scale.scale"), &[h])?,
            mlp_scale: tensor(w, &format!("{name}.mlp_layer_scale.scale"), &[h])?,
        })
    }
}

pub(super) struct Transformer {
    input: Linear,
    output: Linear,
    norm: Array,
    layers: Vec<Layer>,
    frequencies: Array,
    head_dim: i32,
    window: i32,
    eps: f32,
    attention_scale: f32,
}

impl Transformer {
    pub(super) fn load(w: &Weights, c: &DecoderConfig) -> Result<Self> {
        let name = "decoder.pre_transformer";
        let h = c.hidden_size;
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load(w, c, i))
            .collect::<Result<_>>()?;
        let dim = c.head_dim;
        if dim <= 0 || dim % 2 != 0 {
            return Err(DecoderError::Invalid(
                "decoder attention requires a positive even head dimension".into(),
            ));
        }
        let frequencies: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / c.rope_theta.powf(i as f32 / dim as f32))
            .collect();
        Ok(Self {
            input: linear(w, &format!("{name}.input_proj"), c.latent_dim, h, true)?,
            output: linear(w, &format!("{name}.output_proj"), h, c.latent_dim, true)?,
            norm: tensor(w, &format!("{name}.norm.weight"), &[h])?,
            layers,
            frequencies: Array::from_slice(&frequencies, &[1, dim / 2]),
            head_dim: dim,
            window: i32::try_from(c.sliding_window).map_err(|_| {
                DecoderError::Invalid("decoder attention window is too large".into())
            })?,
            eps: c.rms_norm_eps,
            attention_scale: (dim as f32).sqrt().recip(),
        })
    }

    pub(super) fn layers(&self) -> usize {
        self.layers.len()
    }

    pub(super) fn step(
        &self,
        x: &Array,
        position: i32,
        state: &mut [Option<(Array, Array)>],
    ) -> Result<Array> {
        let mut x = self.input.forward(x)?;
        let count = x.shape()[1];
        let end = position + count;
        let positions: Vec<_> = (position..end).map(|i| i as f32).collect();
        let phase = Array::from_slice(&positions, &[count, 1]).multiply(&self.frequencies)?;
        let phase = concatenate(&[&phase, &phase], -1)?;
        let cos = phase.cos()?.as_dtype(x.dtype())?;
        let sin = phase.sin()?.as_dtype(x.dtype())?;
        let history = position.min(self.window - 1);
        let width = history + count;
        let mask: Vec<_> = (position..end)
            .flat_map(|query| {
                (position - history..end).map(move |key| key <= query && query - key < self.window)
            })
            .collect();
        let mask = Array::from_slice(&mask, &[count, width]);
        let project = |linear: &Linear, x: &Array| -> Result<Array> {
            Ok(linear
                .forward(x)?
                .reshape(&[1, count, -1, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let rotate = |value: Array| -> Result<Array> {
            let half = self.head_dim / 2;
            let a = value.index((.., .., .., ..half));
            let b = value.index((.., .., .., half..)).negative()?;
            let rotated = concatenate(&[b, a], -1)?;
            Ok(value.multiply(&cos)?.add(rotated.multiply(&sin)?)?)
        };

        for (layer, cache) in self.layers.iter().zip(state) {
            let norm = rms_norm(&x, &layer.input_norm, self.eps)?;
            let q = rotate(project(&layer.q, &norm)?)?;
            let mut k = rotate(project(&layer.k, &norm)?)?;
            let mut v = project(&layer.v, &norm)?;
            if let Some((old_k, old_v)) = cache {
                k = concatenate(&[old_k, &k], 2)?;
                v = concatenate(&[old_v, &v], 2)?;
            }
            let attention =
                fast::scaled_dot_product_attention(q, &k, &v, self.attention_scale, &mask, None)?;
            let attention = attention
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[1, count, -1])?;
            x = x.add(
                layer
                    .out
                    .forward(&attention)?
                    .multiply(&layer.attention_scale)?,
            )?;

            let norm = rms_norm(&x, &layer.post_norm, self.eps)?;
            let gated = nn::silu(layer.gate.forward(&norm)?)?.multiply(layer.up.forward(&norm)?)?;
            x = x.add(layer.down.forward(&gated)?.multiply(&layer.mlp_scale)?)?;

            let start = (width - (self.window - 1)).max(0);
            *cache = Some((
                k.index((.., .., start.., ..)),
                v.index((.., .., start.., ..)),
            ));
        }
        self.output.forward(&rms_norm(&x, &self.norm, self.eps)?)
    }
}

fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let float = x.as_type::<f32>()?;
    let inv_rms = float
        .square()?
        .mean_axes(&[-1], true)?
        .add(Array::from_f32(eps))?
        .rsqrt()?;
    Ok(weight
        .multiply(float.multiply(inv_rms)?)?
        .as_dtype(x.dtype())?)
}
