//! Single-request CustomVoice talker and codec generation.

use mlx_rs::{
    Array, Dtype,
    error::Exception,
    fast::{ScaledDotProductAttentionMask, rms_norm, scaled_dot_product_attention},
    nn::silu,
    ops::{
        arange, broadcast_to, concatenate,
        indexing::{TryIndexMutOp, TryIndexOp},
        select,
    },
    transforms::compile::compile,
};

use crate::{
    code_predictor::CodePredictor,
    config::{
        AlignerTextConfig, CodePredictorConfig, GenerationConfig, ModelConfig, QuantizationConfig,
        TalkerConfig,
    },
    sampler::{Sampler, check_valid},
    text::CustomVoicePrompt,
    weights::{Linear, WeightError, Weights},
};

#[derive(Debug, thiserror::Error)]
pub enum GenerationError {
    #[error(transparent)]
    Weights(#[from] WeightError),
    #[error("MLX generation operation failed: {0}")]
    Mlx(#[from] Exception),
    #[error("missing or invalid generation tensor {0}")]
    Tensor(String),
    #[error("{0}")]
    Invalid(&'static str),
}

type Result<T> = std::result::Result<T, GenerationError>;

/// Uses checkpoint sampling settings by default.
#[derive(Clone, Copy, Debug, Default)]
pub struct GenerateOptions {
    pub generation: Option<GenerationConfig>,
    pub seed: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    layers: usize,
    eps: f32,
    theta: f32,
    multimodal: bool,
}

macro_rules! geometry {
    ($config:ty, $multimodal:literal) => {
        impl From<&$config> for Geometry {
            fn from(c: &$config) -> Self {
                Self {
                    heads: c.num_attention_heads,
                    kv_heads: c.num_key_value_heads,
                    head_dim: c.head_dim,
                    layers: c.num_hidden_layers,
                    eps: c.rms_norm_eps,
                    theta: c.rope_theta,
                    multimodal: $multimodal,
                }
            }
        }
    };
}
geometry!(TalkerConfig, true);
geometry!(CodePredictorConfig, false);
// The aligner's decoder interleaves three RoPE axes that hold identical positions.
geometry!(AlignerTextConfig, true);

pub(crate) struct ModelWeights<'a> {
    pub weights: &'a Weights,
    pub quantization: Option<&'a QuantizationConfig>,
}

impl ModelWeights<'_> {
    pub fn linear(&self, prefix: &str) -> Result<Linear> {
        Ok(Linear::from_weights(
            self.weights,
            prefix,
            self.quantization,
        )?)
    }

    pub fn tensor(&self, name: &str) -> Result<Array> {
        self.weights
            .get(name)
            .cloned()
            .ok_or_else(|| GenerationError::Tensor(name.into()))
    }

    pub fn embedding(&self, prefix: &str, vocab: i32, width: i32) -> Result<Array> {
        let name = format!("{prefix}.weight");
        let weights = self.tensor(&name)?;
        if weights.shape() != [vocab, width]
            || !matches!(
                weights.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        {
            return Err(GenerationError::Tensor(name));
        }
        Ok(weights)
    }
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Array,
    k_norm: Array,
    input_norm: Array,
    post_norm: Array,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn load(weights: &ModelWeights<'_>, path: &str) -> Result<Self> {
        let linear = |name| weights.linear(&format!("{path}.{name}"));
        let norm = |name| weights.tensor(&format!("{path}.{name}.weight"));
        Ok(Self {
            q: linear("self_attn.q_proj")?,
            k: linear("self_attn.k_proj")?,
            v: linear("self_attn.v_proj")?,
            o: linear("self_attn.o_proj")?,
            q_norm: norm("self_attn.q_norm")?,
            k_norm: norm("self_attn.k_norm")?,
            input_norm: norm("input_layernorm")?,
            post_norm: norm("post_attention_layernorm")?,
            gate: linear("mlp.gate_proj")?,
            up: linear("mlp.up_proj")?,
            down: linear("mlp.down_proj")?,
        })
    }

    fn forward(
        &self,
        x: &Array,
        cache: &mut Option<(Array, Array)>,
        step: &AttentionStep<'_>,
    ) -> Result<Array> {
        let g = step.geometry;
        let seq = x.shape()[1];
        let normed = rms_norm(x, Some(&self.input_norm), g.eps)?;
        let project = |linear: &Linear, heads, norm: Option<&Array>| -> Result<Array> {
            let projected = linear
                .forward(&normed)?
                .reshape(&[1, seq, heads, g.head_dim])?;
            let projected = match norm {
                Some(weight) => rms_norm(projected, Some(weight), g.eps)?,
                None => projected,
            };
            Ok(projected.transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = project(&self.q, g.heads, Some(&self.q_norm))?;
        let k = project(&self.k, g.kv_heads, Some(&self.k_norm))?;
        let q = ROTATE.with_borrow_mut(|rotate| rotate((&q, step.cos, step.sin)))?;
        let k = ROTATE.with_borrow_mut(|rotate| rotate((&k, step.cos, step.sin)))?;
        let v = project(&self.v, g.kv_heads, None)?;
        let previous = cache.take();
        let (old_k, old_v) = match &previous {
            Some((key, value)) => (Some(key), Some(value)),
            None => (None, None),
        };
        let key_cache = update_cache(old_k, &k, step.offset)?;
        let value_cache = update_cache(old_v, &v, step.offset)?;
        let end = step.offset + seq;
        let k = key_cache.try_index((.., .., ..end, ..))?;
        let v = value_cache.try_index((.., .., ..end, ..))?;
        let attention = scaled_dot_product_attention(
            q,
            &k,
            &v,
            (g.head_dim as f32).sqrt().recip(),
            step.mask.map(ScaledDotProductAttentionMask::Array),
            None,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[1, seq, g.heads * g.head_dim])?;
        *cache = Some((key_cache, value_cache));
        let x = x.add(self.o.forward(&attention)?)?;
        let normed = rms_norm(&x, Some(&self.post_norm), g.eps)?;
        let gate = self.gate.forward(&normed)?;
        let up = self.up.forward(&normed)?;
        let mlp = SWIGLU.with_borrow_mut(|swiglu| swiglu((&gate, &up)))?;
        Ok(x.add(self.down.forward(&mlp)?)?)
    }
}

type RotaryKernel =
    Box<dyn for<'a> FnMut((&'a Array, &'a Array, &'a Array)) -> mlx_rs::error::Result<Array>>;
type SwiGluKernel = Box<dyn for<'a> FnMut((&'a Array, &'a Array)) -> mlx_rs::error::Result<Array>>;

thread_local! {
    // Dropping an MLX compiled callable erases its cached graphs. Keep the
    // callables alive across the talker and predictor steps on this thread.
    static ROTATE: std::cell::RefCell<RotaryKernel> = std::cell::RefCell::new(Box::new(compile(
        |(tokens, cos, sin): (&Array, &Array, &Array)| {
            let half = tokens.shape()[3] / 2;
            let low = tokens.try_index((.., .., .., ..half))?;
            let high = tokens.try_index((.., .., .., half..))?;
            let rotated = concatenate(&[high.negative()?, low], -1)?;
            tokens.multiply(cos)?.add(rotated.multiply(sin)?)
        },
        false,
    )));
    static SWIGLU: std::cell::RefCell<SwiGluKernel> = std::cell::RefCell::new(Box::new(compile(
        |(gate, up): (&Array, &Array)| silu(gate)?.multiply(up),
        true,
    )));
}

// Match the reference cache layout, including the stride of each KV head.
fn update_cache(storage: Option<&Array>, update: &Array, offset: i32) -> Result<Array> {
    const BLOCK: i32 = 256;
    let seq = update.shape()[2];
    let end = offset + seq;
    let mut output = match storage {
        Some(array) if end <= array.shape()[2] => array.clone(),
        _ => {
            let mut shape = update.shape().to_vec();
            shape[2] = ((seq + BLOCK - 1) / BLOCK) * BLOCK;
            let new = Array::zeros::<f32>(&shape)?.as_dtype(update.dtype())?;
            match storage {
                Some(array) => concatenate(&[array.try_index((.., .., ..offset, ..))?, new], 2)?,
                None => new,
            }
        }
    };
    output.try_index_mut((.., .., offset..end, ..), update)?;
    Ok(output)
}

struct AttentionStep<'a> {
    geometry: Geometry,
    cos: &'a Array,
    sin: &'a Array,
    mask: Option<&'a Array>,
    offset: i32,
}

pub(crate) struct Transformer {
    geometry: Geometry,
    layers: Vec<Layer>,
    norm: Array,
    inv_freq: Array,
}

pub(crate) struct Cache {
    layers: Vec<Option<(Array, Array)>>,
    offset: i32,
}

impl Transformer {
    pub fn load(weights: &ModelWeights<'_>, path: &str, geometry: Geometry) -> Result<Self> {
        if geometry.heads <= 0
            || geometry.kv_heads <= 0
            || geometry.heads % geometry.kv_heads != 0
            || geometry.head_dim <= 0
            || geometry.head_dim % 2 != 0
        {
            return Err(GenerationError::Invalid("invalid attention geometry"));
        }
        let powers = arange::<_, f32>(Some(0), geometry.head_dim, Some(2))?
            .divide(Array::from_f32(geometry.head_dim as f32))?;
        let norm = weights.tensor(&format!("{path}.norm.weight"))?;
        let inv_freq =
            Array::from_f32(1.0).divide(Array::from_f32(geometry.theta).power(powers)?)?;
        inv_freq.eval()?;
        Ok(Self {
            geometry,
            layers: (0..geometry.layers)
                .map(|i| Layer::load(weights, &format!("{path}.layers.{i}")))
                .collect::<Result<_>>()?,
            norm,
            inv_freq,
        })
    }

    pub fn cache(&self) -> Cache {
        Cache {
            layers: vec![None; self.layers.len()],
            offset: 0,
        }
    }

    pub fn forward(&self, input: &Array, cache: &mut Cache) -> Result<Array> {
        let seq = input.shape()[1];
        let positions = arange::<_, f32>(Some(cache.offset), cache.offset + seq, Some(1))?;

        let half = self.geometry.head_dim / 2;
        let freq = if self.geometry.multimodal {
            // CustomVoice uses identical positions on all three MRoPE axes.
            // Preserve the reference's batched outer product, then take one
            // row of the identical modalities that interleaving would select.
            let inverse = broadcast_to(self.inv_freq.reshape(&[1, 1, half, 1])?, &[3, 1, half, 1])?;
            let positions = broadcast_to(positions.reshape(&[1, 1, 1, seq])?, &[3, 1, 1, seq])?;
            inverse
                .matmul(positions)?
                .try_index((0, 0, .., ..))?
                .transpose()?
        } else {
            self.inv_freq
                .reshape(&[1, half, 1])?
                .multiply(positions.reshape(&[1, 1, seq])?)?
                .transpose_axes(&[0, 2, 1])?
        };
        let freq = concatenate(&[&freq, &freq], -1)?;
        let cos = freq.cos()?.as_dtype(input.dtype())?;
        let sin = freq.sin()?.as_dtype(input.dtype())?;
        let mask = if seq > 1 {
            let keys = arange::<_, f32>(Some(0), cache.offset + seq, Some(1))?;
            let future = positions.reshape(&[seq, 1])?.lt(keys)?;
            Some(
                mlx_rs::ops::select(future, Array::from_f32(f32::MIN), Array::from_f32(0.0))?
                    .as_dtype(input.dtype())?,
            )
        } else {
            None
        };
        let step = AttentionStep {
            geometry: self.geometry,
            cos: &cos,
            sin: &sin,
            mask: mask.as_ref(),
            offset: cache.offset,
        };
        let mut x = input.clone();
        for (layer, cache) in self.layers.iter().zip(&mut cache.layers) {
            x = layer.forward(&x, cache, &step)?;
        }
        cache.offset += seq;
        Ok(rms_norm(x, Some(&self.norm), self.geometry.eps)?)
    }
}

pub(crate) fn embed(table: &Array, ids: &[u32]) -> Result<Array> {
    if ids.iter().any(|&id| id >= table.shape()[0] as u32) {
        return Err(GenerationError::Invalid("embedding ID outside vocabulary"));
    }
    Ok(table.take_axis(Array::from_slice(ids, &[1, ids.len() as i32]), 0)?)
}

pub(crate) fn last(x: &Array) -> Result<Array> {
    Ok(x.try_index((.., x.shape()[1] - 1.., ..))?)
}

/// Loaded talker and code predictor weights. Each generation starts with empty caches.
pub struct Talker {
    transformer: Transformer,
    predictor: CodePredictor,
    text_embedding: Array,
    codec_embedding: Array,
    text_projection_in: Linear,
    text_projection_out: Linear,
    codec_head: Linear,
    text_special: [u32; 3],
    codec_eos: u32,
    codec_vocab: u32,
    first_reserved: u32,
    generation: GenerationConfig,
}

impl Talker {
    pub fn load(config: &ModelConfig, weights: &Weights) -> Result<Self> {
        let c = &config.talker_config;
        let predictor = &c.code_predictor_config;
        if c.num_code_groups != 16
            || predictor.num_code_groups != 16
            || c.hidden_act != "silu"
            || predictor.hidden_act != "silu"
            || c.vocab_size <= 0
            || c.codec_eos_token_id >= c.vocab_size as u32
        {
            return Err(GenerationError::Invalid(
                "unsupported CustomVoice generation configuration",
            ));
        }
        let weights = ModelWeights {
            weights,
            quantization: config.quantization.as_ref(),
        };
        Ok(Self {
            transformer: Transformer::load(&weights, "talker.model", c.into())?,
            predictor: CodePredictor::load(&weights, predictor, c.hidden_size)?,
            text_embedding: weights.embedding(
                "talker.model.text_embedding",
                c.text_vocab_size,
                c.text_hidden_size,
            )?,
            codec_embedding: weights.embedding(
                "talker.model.codec_embedding",
                c.vocab_size,
                c.hidden_size,
            )?,
            text_projection_in: weights.linear("talker.text_projection.linear_fc1")?,
            text_projection_out: weights.linear("talker.text_projection.linear_fc2")?,
            codec_head: weights.linear("talker.codec_head")?,
            text_special: [
                config.tts_bos_token_id,
                config.tts_eos_token_id,
                config.tts_pad_token_id,
            ],
            codec_eos: c.codec_eos_token_id,
            codec_vocab: c.vocab_size as u32,
            first_reserved: (c.vocab_size as u32).saturating_sub(1024),
            generation: config.generation,
        })
    }

    fn project_text(&self, ids: &[u32]) -> Result<Array> {
        let x = self
            .text_projection_in
            .forward(&embed(&self.text_embedding, ids)?)?;
        Ok(self.text_projection_out.forward(&silu(x)?)?)
    }

    fn prompt_embeddings(&self, prompt: &CustomVoicePrompt) -> Result<(Array, Array)> {
        let len = prompt.text_ids.len();
        let prefix = prompt.codec_prefix.len();
        if len < 8 || prefix < 3 {
            return Err(GenerationError::Invalid(
                "invalid CustomVoice prompt layout",
            ));
        }
        let text = self.project_text(&prompt.text_ids)?;
        let special = self.project_text(&self.text_special)?;
        let bos = special.try_index((.., 0..1, ..))?;
        let eos = special.try_index((.., 1..2, ..))?;
        let pad = special.try_index((.., 2..3, ..))?;
        let codec = embed(&self.codec_embedding, &prompt.codec_prefix)?;
        let mut pieces = Vec::new();
        if let Some(ids) = &prompt.instruct_ids {
            pieces.push(self.project_text(ids)?);
        }
        pieces.push(text.try_index((.., ..3, ..))?);
        let repeated_pad = broadcast_to(&pad, &[1, prefix as i32 - 2, pad.shape()[2]])?;
        let prefix_text = concatenate(&[repeated_pad, bos], 1)?;
        pieces.push(prefix_text.add(codec.try_index((.., ..prefix as i32 - 1, ..))?)?);
        let full_text = concatenate(&[text.try_index((.., 3..len as i32 - 5, ..))?, eos], 1)?;
        pieces.push(full_text.add(codec.try_index((
            ..,
            prefix as i32 - 2..prefix as i32 - 1,
            ..,
        ))?)?);
        pieces.push(pad.add(last(&codec)?)?);
        Ok((concatenate(&pieces, 1)?, pad))
    }

    fn step(&self, input: &Array, cache: &mut Cache) -> Result<(Array, Array)> {
        let hidden = self.transformer.forward(input, cache)?;
        Ok((last(&self.codec_head.forward(&hidden)?)?, last(&hidden)?))
    }

    /// Generate up to `max_frames` complete codec frames, excluding codec EOS.
    pub fn generate_codes(
        &self,
        prompt: &CustomVoicePrompt,
        max_frames: usize,
        options: GenerateOptions,
    ) -> Result<Vec<[u32; 16]>> {
        if max_frames == 0 {
            return Ok(Vec::new());
        }
        let mut generator = self.generator(prompt, options)?;
        let mut frames = Vec::new();
        for _ in 0..max_frames {
            let Some(frame) = generator.next_frame()? else {
                break;
            };
            frames.push(frame);
        }
        Ok(frames)
    }

    pub(crate) fn generator(
        &self,
        prompt: &CustomVoicePrompt,
        options: GenerateOptions,
    ) -> Result<FrameGenerator<'_>> {
        let sampler = Sampler::new(options.generation.unwrap_or(self.generation), options.seed)?;
        let (prefix, pad) = self.prompt_embeddings(prompt)?;
        let allowed: Vec<_> = (0..self.codec_vocab)
            .map(|id| id < self.first_reserved || id == self.codec_eos)
            .collect();
        Ok(FrameGenerator {
            allowed: Array::from_slice(&allowed, &[self.codec_vocab as i32]),
            talker: self,
            sampler,
            prefix: Some(prefix),
            pad,
            next_input: None,
            cache: self.transformer.cache(),
            history: Vec::new(),
        })
    }
}

pub(crate) struct FrameGenerator<'a> {
    talker: &'a Talker,
    sampler: Sampler,
    prefix: Option<Array>,
    pad: Array,
    next_input: Option<Array>,
    allowed: Array,
    cache: Cache,
    history: Vec<u32>,
}

impl FrameGenerator<'_> {
    pub(crate) fn next_frame(&mut self) -> Result<Option<[u32; 16]>> {
        let input = match self.prefix.take() {
            Some(prefix) => prefix,
            None => self.next_input.take().expect("previous frame input"),
        };
        let (logits, hidden) = self.talker.step(&input, &mut self.cache)?;
        let logits = logits.reshape(&[-1])?;
        let masked = select(
            &self.allowed,
            &logits,
            Array::from_f32(f32::NEG_INFINITY).as_dtype(logits.dtype())?,
        )?;
        let scores = self.sampler.penalize_device(&masked, &self.history)?;
        let (first, valid) = self.sampler.select(&scores)?;
        let eos = first.eq(Array::from_slice(&[self.talker.codec_eos], &[]))?;
        let first_embed = self
            .talker
            .codec_embedding
            .take_axis(first.reshape(&[1, 1])?, 0)?;
        let (codes, feedback, predictor_valid) =
            self.talker
                .predictor
                .predict_lazy(&hidden, first, first_embed, &mut self.sampler)?;
        let next_input = self.pad.add(feedback)?;
        mlx_rs::transforms::eval([&next_input, &codes, &eos, &valid, &predictor_valid])?;
        check_valid(valid.item_exact())?;
        if eos.item_exact() {
            return Ok(None);
        }
        check_valid(predictor_valid.item_exact())?;
        let frame: [u32; 16] = codes.as_slice::<u32>().try_into().unwrap();
        self.history.push(frame[0]);
        self.next_input = Some(next_input);
        Ok(Some(frame))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn fixture(forced_first: Option<usize>) -> (Talker, CustomVoicePrompt) {
        let directory =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model-bf16");
        let mut config = ModelConfig::load(directory).unwrap();
        let c = &mut config.talker_config;
        c.hidden_size = 8;
        c.text_hidden_size = 8;
        c.text_vocab_size = 32;
        c.vocab_size = 1040;
        c.codec_eos_token_id = 17;
        c.num_hidden_layers = 2;
        c.head_dim = 4;
        c.num_attention_heads = 2;
        c.num_key_value_heads = 1;
        let p = &mut c.code_predictor_config;
        p.hidden_size = 4;
        p.vocab_size = 8;
        p.num_hidden_layers = 1;
        p.head_dim = 4;
        p.num_attention_heads = 1;
        p.num_key_value_heads = 1;
        config.tts_bos_token_id = 20;
        config.tts_eos_token_id = 21;
        config.tts_pad_token_id = 22;

        let mut tensors = Vec::new();
        let mut rng = fastrand::Rng::with_seed(39);
        let mut random = |key: String, shape: &[i32]| {
            let values = (0..shape.iter().product::<i32>())
                .map(|_| (rng.f32() - 0.5) * 0.4)
                .collect::<Vec<_>>();
            tensors.push((format!("{key}.weight"), Array::from_slice(&values, shape)));
        };
        let talker = "talker.model";
        let predictor = "talker.code_predictor";
        let predictor_model = format!("{predictor}.model");
        for (prefix, width, heads, layers) in [(talker, 8, 2, 2), (&predictor_model, 4, 1, 1)] {
            random(format!("{prefix}.norm"), &[width]);
            for i in 0..layers {
                let layer = format!("{prefix}.layers.{i}");
                for (name, shape) in [
                    ("input_layernorm", vec![width]),
                    ("post_attention_layernorm", vec![width]),
                    ("self_attn.q_norm", vec![4]),
                    ("self_attn.k_norm", vec![4]),
                    ("self_attn.q_proj", vec![heads * 4, width]),
                    ("self_attn.k_proj", vec![4, width]),
                    ("self_attn.v_proj", vec![4, width]),
                    ("self_attn.o_proj", vec![width, heads * 4]),
                    ("mlp.gate_proj", vec![12, width]),
                    ("mlp.up_proj", vec![12, width]),
                    ("mlp.down_proj", vec![width, 12]),
                ] {
                    random(format!("{layer}.{name}"), &shape);
                }
            }
        }
        random(format!("{talker}.text_embedding"), &[32, 8]);
        random(format!("{talker}.codec_embedding"), &[1040, 8]);
        random("talker.text_projection.linear_fc1".into(), &[8, 8]);
        random("talker.text_projection.linear_fc2".into(), &[8, 8]);
        random(format!("{predictor}.small_to_mtp_projection"), &[4, 8]);
        for i in 0..15 {
            random(format!("{predictor_model}.codec_embedding.{i}"), &[8, 8]);
            random(format!("{predictor}.lm_head.{i}"), &[8, 4]);
        }
        random("talker.codec_head".into(), &[1040, 8]);
        if let Some(id) = forced_first {
            let mut bias = vec![0.0_f32; 1040];
            bias[id] = 100.0;
            tensors.push((
                "talker.codec_head.bias".into(),
                Array::from_slice(&bias, &[1040]),
            ));
        }
        let dir = tempfile::tempdir().unwrap();
        Array::save_safetensors(tensors, None, dir.path().join("model.safetensors")).unwrap();
        let weights = Weights::load(dir.path()).unwrap();
        (
            Talker::load(&config, &weights).unwrap(),
            CustomVoicePrompt {
                text_ids: (0..10).collect(),
                instruct_ids: Some(vec![1, 2, 3]),
                codec_prefix: vec![0, 1, 2, 3, 4, 5],
            },
        )
    }

    #[test]
    fn cached_continuation_matches_full_prefix() {
        let (talker, prompt) = fixture(None);
        let (mut prefix, pad) = talker.prompt_embeddings(&prompt).unwrap();
        let mut cache = talker.transformer.cache();
        talker.step(&prefix, &mut cache).unwrap();
        for id in [4, 7, 3] {
            let input = pad
                .add(embed(&talker.codec_embedding, &[id]).unwrap())
                .unwrap();
            let (incremental, _) = talker.step(&input, &mut cache).unwrap();
            prefix = concatenate(&[prefix, input], 1).unwrap();
            let (fresh, _) = talker
                .step(&prefix, &mut talker.transformer.cache())
                .unwrap();
            incremental.eval().unwrap();
            fresh.eval().unwrap();
            let mut max_error = 0.0_f32;
            for (&a, &b) in incremental
                .as_slice::<f32>()
                .iter()
                .zip(fresh.as_slice::<f32>())
            {
                let error = (a - b).abs();
                assert!(error.is_finite());
                max_error = max_error.max(error);
            }
            // Different attention kernels can round differently for single-token queries.
            assert!(max_error <= 2e-4, "max absolute logit error: {max_error}");
        }
    }

    #[test]
    fn forced_eos_produces_no_frames() {
        let (talker, prompt) = fixture(Some(17));
        assert!(
            talker
                .generate_codes(&prompt, 2, greedy(&talker))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn forced_non_eos_honors_frame_limits() {
        let (talker, prompt) = fixture(Some(4));
        for limit in [0, 2] {
            let frames = talker
                .generate_codes(&prompt, limit, greedy(&talker))
                .unwrap();
            assert_eq!(frames.len(), limit);
            assert!(
                frames
                    .iter()
                    .all(|frame| frame[0] == 4 && frame[1..].iter().all(|&id| id < 8))
            );
        }
    }

    #[test]
    fn sampled_requests_repeat_with_same_seed() {
        let (talker, prompt) = fixture(Some(4));
        let generate = || {
            talker
                .generate_codes(
                    &prompt,
                    4,
                    GenerateOptions {
                        seed: 17,
                        generation: Some(GenerationConfig {
                            temperature: 0.7,
                            ..talker.generation
                        }),
                    },
                )
                .unwrap()
        };
        let first = generate();
        assert!(!first.is_empty());
        assert_eq!(first, generate());
    }

    fn greedy(talker: &Talker) -> GenerateOptions {
        GenerateOptions {
            generation: Some(GenerationConfig {
                temperature: 0.0,
                ..talker.generation
            }),
            ..Default::default()
        }
    }
}
