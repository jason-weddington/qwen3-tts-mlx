//! Sampling of a single codec vocabulary.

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
        let mut logits = logits.to_vec();
        self.penalize(&mut logits, history);
        self.draw(&logits)
    }

    pub(crate) fn penalize(&self, logits: &mut [f32], history: &[u32]) {
        let penalty = self.config.repetition_penalty;
        if penalty == 1.0 {
            return;
        }
        let mut recent = std::collections::HashSet::new();
        for &id in history.iter().rev().take(64) {
            if recent.insert(id)
                && let Some(logit) = logits.get_mut(id as usize)
            {
                *logit = if *logit < 0.0 {
                    *logit * penalty
                } else {
                    *logit / penalty
                };
            }
        }
    }

    pub(crate) fn draw(&mut self, logits: &[f32]) -> Result<u32, GenerationError> {
        if self.config.temperature == 0.0 {
            return logits
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, value)| value.is_finite())
                .max_by(|(a, x), (b, y)| x.partial_cmp(y).unwrap().then_with(|| b.cmp(a)))
                .map(|(id, _)| id as u32)
                .ok_or(GenerationError::Invalid("no finite codec logits"));
        }
        let candidates = self.candidates(logits);
        if candidates.is_empty() {
            return Err(GenerationError::Invalid("no finite codec logits"));
        }
        let total: f64 = candidates.iter().map(|(_, weight)| weight).sum();
        let mut draw = self.rng.f64() * total;
        for &(id, weight) in &candidates {
            draw -= weight;
            if draw < 0.0 {
                return Ok(id as u32);
            }
        }
        Ok(candidates.last().unwrap().0 as u32)
    }

    fn candidates(&self, logits: &[f32]) -> Vec<(usize, f64)> {
        let mut sorted: Vec<_> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .collect();
        // Break ties by token ID to match the previous stable sort, including at the cutoff.
        let by_score = |(a, x): &(usize, f32), (b, y): &(usize, f32)| {
            y.partial_cmp(x).unwrap().then_with(|| a.cmp(b))
        };
        let top_k = self.config.top_k;
        if top_k > 0 && top_k < sorted.len() {
            sorted.select_nth_unstable_by(top_k, by_score);
            sorted.truncate(top_k);
        }
        sorted.sort_unstable_by(by_score);
        if sorted.is_empty() {
            return Vec::new();
        }
        let max = f64::from(sorted[0].1);
        let mut weights: Vec<_> = sorted
            .into_iter()
            .map(|(id, value)| {
                (
                    id,
                    ((f64::from(value) - max) / f64::from(self.config.temperature)).exp(),
                )
            })
            .collect();
        if self.config.top_p > 0.0 && self.config.top_p < 1.0 {
            let cutoff = weights.iter().map(|(_, weight)| weight).sum::<f64>()
                * f64::from(self.config.top_p);
            let mut cumulative = 0.0;
            let last = weights.iter().position(|(_, weight)| {
                cumulative += weight;
                cumulative >= cutoff
            });
            if let Some(last) = last {
                weights.truncate(last + 1);
            }
        }
        weights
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
    fn filters_follow_temperature() {
        let logits = [0.6_f32, 0.25, 0.1, 0.05].map(f32::ln);
        let retained = |sampler: Sampler| {
            sampler
                .candidates(&logits)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>()
        };
        assert_eq!(retained(sampler(1.0, 2, 1.0)), [0, 1]);
        assert_eq!(retained(sampler(1.0, 0, 0.65)), [0, 1]);
        assert_eq!(retained(sampler(0.5, 0, 0.65)), [0]);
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
