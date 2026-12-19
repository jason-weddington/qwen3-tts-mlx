//! Sampling of a single codec vocabulary.

use mlx_rs::{
    Array, Dtype,
    ops::{
        argsort,
        indexing::{TryIndexOp, argmax},
        select,
    },
    random,
};

use crate::{config::GenerationConfig, talker::GenerationError};

/// Per-request random state and sampling settings.
pub struct Sampler {
    config: GenerationConfig,
    rng: fastrand::Rng,
}

impl Sampler {
    pub fn new(config: GenerationConfig, seed: u64) -> Result<Self, GenerationError> {
        if !config.temperature.is_finite()
            || config.temperature < 0.0
            || !(0.0..=1.0).contains(&config.top_p)
            || !config.repetition_penalty.is_finite()
            || config.repetition_penalty <= 0.0
        {
            return Err(GenerationError::Invalid("invalid sampling settings"));
        }
        Ok(Self {
            config,
            rng: fastrand::Rng::with_seed(seed),
        })
    }

    /// Draw from logits after applying repetition penalty once per recent ID.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> Result<u32, GenerationError> {
        if logits.is_empty() {
            return Err(GenerationError::Invalid("no finite codec logits"));
        }
        let logits = Array::from_slice(logits, &[logits.len() as i32]);
        let (id, valid) = self.select(&self.penalize_device(&logits, history)?)?;
        mlx_rs::transforms::eval([&id, &valid])?;
        check_valid(valid.item_exact())?;
        Ok(id.item_exact())
    }

    pub(crate) fn penalize_device(
        &self,
        logits: &Array,
        history: &[u32],
    ) -> Result<Array, GenerationError> {
        let penalty = self.config.repetition_penalty;
        if penalty == 1.0 || history.is_empty() {
            return Ok(logits.clone());
        }
        let mut recent = std::collections::HashSet::new();
        let ids: Vec<_> = history
            .iter()
            .rev()
            .take(64)
            .copied()
            .filter(|&id| id < logits.shape()[0] as u32 && recent.insert(id))
            .collect();
        if ids.is_empty() {
            return Ok(logits.clone());
        }
        let ids = Array::from_slice(&ids, &[ids.len() as i32]);
        let scores = logits.take_axis(&ids, 0)?.as_dtype(Dtype::Float32)?;
        let penalty = Array::from_f32(penalty);
        let updated = select(
            scores.lt(Array::from_f32(0.0))?,
            scores.multiply(&penalty)?,
            scores.divide(&penalty)?,
        )?;
        Ok(logits.put_along_axis(&ids, updated.as_dtype(logits.dtype())?, 0)?)
    }

    pub(crate) fn select(&mut self, logits: &Array) -> Result<(Array, Array), GenerationError> {
        let scores = logits.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
        let finite = scores.is_finite()?;
        let scores = select(&finite, &scores, Array::from_f32(f32::NEG_INFINITY))?;
        if self.config.temperature == 0.0 {
            let id = argmax(&scores, false)?;
            let valid = finite.take_axis(&id, 0)?;
            return Ok((id, valid));
        }
        let (scores, ids) = self.filtered(&scores)?;
        let valid = scores.is_finite()?.any(false)?;
        let safe_scores = select(&valid, &scores, Array::from_f32(0.0))?;
        let key = random::key(self.rng.u64(..))?;
        let index = random::categorical(&safe_scores, 0, None, &key)?;
        let id = match ids {
            Some(ids) => ids.take_axis(index, 0)?,
            None => index,
        };
        Ok((select(&valid, id, Array::from_slice(&[0_u32], &[]))?, valid))
    }

    fn filtered(&self, scores: &Array) -> Result<(Array, Option<Array>), GenerationError> {
        let len = scores.shape()[0];
        let top_k = self.config.top_k;
        let nucleus = self.config.top_p > 0.0 && self.config.top_p < 1.0;
        let count = if top_k == 0 {
            len
        } else {
            top_k.min(len as usize) as i32
        };
        let ids = if count < len || nucleus {
            // Stable ascending sort of negated scores keeps lower IDs first on ties.
            Some(argsort(scores.negative()?)?.try_index(..count)?)
        } else {
            None
        };
        let scores = match &ids {
            Some(ids) => scores.take_axis(ids, 0)?,
            None => scores.clone(),
        };
        let max = scores.max(false)?;
        let max = select(max.is_finite()?, &max, Array::from_f32(0.0))?;
        let scaled = scores
            .subtract(max)?
            .divide(Array::from_f32(self.config.temperature))?;
        let scaled = if nucleus {
            let weights = scaled.exp()?;
            let cutoff = weights
                .sum(false)?
                .multiply(Array::from_f32(self.config.top_p))?;
            // Keep the token whose weight first reaches the cutoff.
            let retain = weights.cumsum(0, false, false)?.lt(cutoff)?;
            select(retain, scaled, Array::from_f32(f32::NEG_INFINITY))?
        } else {
            scaled
        };
        Ok((scaled, ids))
    }
}

pub(crate) fn check_valid(valid: bool) -> Result<(), GenerationError> {
    if valid {
        Ok(())
    } else {
        Err(GenerationError::Invalid("no finite codec logits"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(temperature: f32, top_k: usize, top_p: f32) -> Sampler {
        Sampler::new(
            GenerationConfig {
                temperature,
                top_k,
                top_p,
                repetition_penalty: 2.0,
                max_new_tokens: 32,
            },
            17,
        )
        .unwrap()
    }

    #[test]
    fn greedy_applies_repetition_penalty() {
        let mut sampler = sampler(0.0, 0, 1.0);
        assert_eq!(sampler.sample(&[3.0, 2.0], &[]).unwrap(), 0);
        assert_eq!(sampler.sample(&[3.0, 2.0], &[0]).unwrap(), 1);
    }

    #[test]
    fn penalty_uses_distinct_recent_first_stream_ids() {
        let mut sampler = sampler(0.0, 0, 1.0);
        let mut history = vec![2];
        history.extend([0, 1].into_iter().cycle().take(64));
        let logits = Array::from_slice(&[6.0_f32, -3.0, 4.0, -2.0], &[4]);
        let penalized = sampler.penalize_device(&logits, &history).unwrap();
        penalized.eval().unwrap();
        assert_eq!(penalized.as_slice::<f32>(), [3.0, -6.0, 4.0, -2.0]);
        let (id, valid) = sampler.select(&logits).unwrap();
        mlx_rs::transforms::eval([&id, &valid]).unwrap();
        assert!(valid.item_exact::<bool>());
        assert_eq!(id.item_exact::<u32>(), 0);
    }

    #[test]
    fn greedy_ties_prefer_lowest_finite_id() {
        assert_eq!(
            sampler(0.0, 1, 0.01)
                .sample(&[f32::INFINITY, 4.0, f32::NAN, 4.0], &[])
                .unwrap(),
            1
        );
    }

    #[test]
    fn invalid_logits_return_safe_placeholder_and_error() {
        let logits = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for temperature in [0.0, 1.0] {
            let mut sampler = sampler(temperature, 2, 0.9);
            let (id, valid) = sampler.select(&Array::from_slice(&logits, &[3])).unwrap();
            mlx_rs::transforms::eval([&id, &valid]).unwrap();
            assert!((id.item_exact::<u32>() as usize) < logits.len());
            assert!(matches!(
                check_valid(valid.item_exact()),
                Err(GenerationError::Invalid(_))
            ));
            assert!(matches!(
                sampler.sample(&logits, &[]),
                Err(GenerationError::Invalid(_))
            ));
        }
    }

    #[test]
    fn filters_follow_temperature() {
        let logits = [0.6_f32, 0.25, 0.1, 0.05].map(f32::ln);
        let retained = |sampler: Sampler| {
            let logits = Array::from_slice(&logits, &[4]);
            let (scores, ids) = sampler.filtered(&logits).unwrap();
            let ids = ids.unwrap_or_else(|| Array::from_slice(&[0_u32, 1, 2, 3], &[4]));
            mlx_rs::transforms::eval([&scores, &ids]).unwrap();
            ids.as_slice::<u32>()
                .iter()
                .copied()
                .zip(scores.as_slice::<f32>())
                .filter_map(|(id, score)| score.is_finite().then_some(id))
                .collect::<Vec<_>>()
        };
        assert_eq!(retained(sampler(1.0, 2, 1.0)), [0, 1]);
        assert_eq!(retained(sampler(1.0, 0, 0.65)), [0, 1]);
        assert_eq!(retained(sampler(0.5, 0, 0.65)), [0]);
        assert_eq!(retained(sampler(1.0, 0, 0.0)), [0, 1, 2, 3]);
        assert_eq!(retained(sampler(1.0, 0, 1.0)), [0, 1, 2, 3]);
        assert_eq!(retained(sampler(1.0, 2, 0.65)), [0]);
    }

    #[test]
    fn seeded_draws_repeat() {
        let draws = || {
            let mut sampler = sampler(1.0, 0, 1.0);
            (0..24)
                .map(|_| sampler.sample(&[1.0, 1.0, 1.0], &[]).unwrap())
                .collect::<Vec<_>>()
        };
        let first = draws();
        assert!(first.iter().any(|id| *id != first[0]));
        assert_eq!(first, draws());
    }
}
