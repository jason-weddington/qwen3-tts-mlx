//! Autoregressive prediction of codec groups 1 through 15.

use mlx_rs::{Array, Dtype, ops::concatenate};

use crate::{
    config::CodePredictorConfig,
    sampler::Sampler,
    talker::{GenerationError, ModelWeights, Transformer, embed, last},
    weights::Linear,
};

pub struct CodePredictor {
    transformer: Transformer,
    projection: Option<Linear>,
    heads: Vec<Linear>,
    embeddings: Vec<Array>,
}

impl CodePredictor {
    pub(crate) fn load(
        weights: &ModelWeights<'_>,
        config: &CodePredictorConfig,
        talker_width: i32,
    ) -> Result<Self, GenerationError> {
        let prefix = "talker.code_predictor";
        let model = format!("{prefix}.model");
        Ok(Self {
            transformer: Transformer::load(weights, &model, config.into())?,
            projection: (config.hidden_size != talker_width)
                .then(|| weights.linear(&format!("{prefix}.small_to_mtp_projection")))
                .transpose()?,
            heads: (0..15)
                .map(|i| weights.linear(&format!("{prefix}.lm_head.{i}")))
                .collect::<Result<_, _>>()?,
            embeddings: (0..15)
                .map(|i| {
                    weights.embedding(
                        &format!("{model}.codec_embedding.{i}"),
                        config.vocab_size,
                        talker_width,
                    )
                })
                .collect::<Result<_, _>>()?,
        })
    }

    /// Predict one complete frame and return its summed codec embeddings in talker width.
    pub fn predict_frame(
        &self,
        hidden: &Array,
        first: u32,
        first_embedding: Array,
        sampler: &mut Sampler,
    ) -> Result<([u32; 16], Array), GenerationError> {
        let mut cache = self.transformer.cache();
        let mut frame = [0; 16];
        frame[0] = first;
        let mut input = concatenate(&[hidden, &first_embedding], 1)?;
        let mut feedback = first_embedding;
        for ((code, head), table) in frame[1..].iter_mut().zip(&self.heads).zip(&self.embeddings) {
            let projected = match &self.projection {
                Some(projection) => projection.forward(&input)?,
                None => input,
            };
            let hidden = self.transformer.forward(&projected, &mut cache)?;
            let logits = last(&head.forward(&hidden)?)?.as_dtype(Dtype::Float32)?;
            logits.eval()?;
            *code = sampler.draw(logits.as_slice::<f32>())?;
            input = embed(table, &[*code])?;
            feedback = feedback.add(&input)?;
        }
        Ok((frame, feedback))
    }
}
