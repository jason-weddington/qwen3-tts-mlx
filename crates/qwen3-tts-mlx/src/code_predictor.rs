//! Autoregressive prediction of codec groups 1 through 15.

use mlx_rs::{
    Array,
    ops::{concatenate, stack},
    transforms::eval,
};

use crate::{
    config::CodePredictorConfig,
    sampler::{Sampler, check_valid},
    talker::{GenerationError, ModelWeights, Transformer, last},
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
        let first = Array::from_slice(&[first], &[]);
        let (codes, feedback, valid) =
            self.predict_lazy(hidden, first, first_embedding, sampler)?;
        eval([&codes, &feedback, &valid])?;
        check_valid(valid.item_exact())?;
        Ok((codes.as_slice::<u32>().try_into().unwrap(), feedback))
    }

    pub(crate) fn predict_lazy(
        &self,
        hidden: &Array,
        first: Array,
        first_embedding: Array,
        sampler: &mut Sampler,
    ) -> Result<(Array, Array, Array), GenerationError> {
        let mut cache = self.transformer.cache();
        let mut codes = Vec::with_capacity(16);
        codes.push(first);
        let mut validity = Vec::with_capacity(15);
        let mut input = concatenate(&[hidden, &first_embedding], 1)?;
        let mut feedback = first_embedding;
        for (head, table) in self.heads.iter().zip(&self.embeddings) {
            let projected = match &self.projection {
                Some(projection) => projection.forward(&input)?,
                None => input,
            };
            let hidden = self.transformer.forward(&projected, &mut cache)?;
            let (id, valid) = sampler.select(&last(&head.forward(&hidden)?)?)?;
            input = table.take_axis(id.reshape(&[1, 1])?, 0)?;
            feedback = feedback.add(&input)?;
            codes.push(id);
            validity.push(valid);
        }
        Ok((
            stack(&codes, 0)?,
            feedback,
            stack(&validity, 0)?.all(false)?,
        ))
    }
}
