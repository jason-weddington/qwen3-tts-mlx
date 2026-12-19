//! Pull-based CustomVoice synthesis with request-local generation and decoder state.

use std::{
    iter::from_fn,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    config::{ConfigError, GenerationConfig, ModelConfig},
    decoder::{DecoderError, DecoderState, SpeechDecoder},
    talker::{GenerateOptions, GenerationError, Talker},
    text::{CustomVoicePrompt, QwenTokenizer, TextError},
    weights::{WeightError, Weights},
};

const SAMPLE_RATE: u32 = 24_000;
const CHUNK_FRAMES: usize = 4;
type Frame = [u32; 16];
type Result<T> = std::result::Result<T, SynthesisError>;

#[derive(Debug, thiserror::Error)]
pub enum SynthesisError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Text(#[from] TextError),
    #[error(transparent)]
    Weights(#[from] WeightError),
    #[error(transparent)]
    Generation(#[from] GenerationError),
    #[error(transparent)]
    Decoder(#[from] DecoderError),
    #[error("expected a 24 kHz speech tokenizer, got {0} Hz")]
    SampleRate(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct SynthesisRequest<'a> {
    pub text: &'a str,
    pub speaker: &'a str,
    pub language: &'a str,
    pub instruct: Option<&'a str>,
    /// Uses a random seed when absent.
    pub seed: Option<u64>,
    /// Replaces checkpoint generation settings, including the frame cap.
    pub generation: Option<GenerationConfig>,
}

#[derive(Debug)]
pub struct PcmChunk {
    /// Mono PCM at 24 kHz.
    pub samples: Vec<f32>,
}

pub struct Synthesizer {
    config: ModelConfig,
    tokenizer: QwenTokenizer,
    talker: Talker,
    decoder: SpeechDecoder,
}

impl Synthesizer {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = ModelConfig::load(dir)?;
        let sample_rate = config.speech_tokenizer.output_sample_rate;
        if sample_rate != SAMPLE_RATE {
            return Err(SynthesisError::SampleRate(sample_rate));
        }
        let tokenizer = QwenTokenizer::load(dir)?;
        let talker = Talker::load(&config, &Weights::load(dir)?)?;
        let decoder = SpeechDecoder::from_weights(
            &config.speech_tokenizer,
            &Weights::load_raw(dir.join("speech_tokenizer"))?,
        )?;
        Ok(Self {
            config,
            tokenizer,
            talker,
            decoder,
        })
    }

    /// Generates up to four frames per poll. Cancellation discards any pending audio
    /// and permanently exhausts this iterator.
    pub fn stream<'a>(
        &'a self,
        request: SynthesisRequest<'a>,
        cancel: Arc<AtomicBool>,
    ) -> impl Iterator<Item = Result<PcmChunk>> + 'a {
        let generation = request.generation.unwrap_or(self.config.generation);
        let mut generator = None;
        chunks(
            &self.decoder,
            generation.max_new_tokens,
            cancel,
            move || {
                if generator.is_none() {
                    let prompt = CustomVoicePrompt::build(
                        &self.tokenizer,
                        &self.config,
                        request.text,
                        request.speaker,
                        request.language,
                        request.instruct,
                    )?;
                    generator = Some(self.talker.generator(
                        &prompt,
                        GenerateOptions {
                            generation: Some(generation),
                            seed: request.seed.unwrap_or_else(|| fastrand::u64(..)),
                        },
                    )?);
                }
                Ok(generator
                    .as_mut()
                    .expect("initialized generator")
                    .next_frame()?)
            },
        )
    }
}

fn chunks(
    decoder: &SpeechDecoder,
    mut remaining: usize,
    cancel: Arc<AtomicBool>,
    mut next_frame: impl FnMut() -> Result<Option<Frame>>,
) -> impl Iterator<Item = Result<PcmChunk>> {
    let mut state = DecoderState::default();
    from_fn(move || {
        let mut frames = [[0; 16]; CHUNK_FRAMES];
        let mut count = 0;
        while count < CHUNK_FRAMES && remaining > 0 && !cancel.load(Ordering::Acquire) {
            match next_frame() {
                Ok(Some(frame)) => {
                    frames[count] = frame;
                    count += 1;
                    remaining -= 1;
                }
                Ok(None) => remaining = 0,
                Err(error) => {
                    remaining = 0;
                    return (!cancel.load(Ordering::Acquire)).then_some(Err(error));
                }
            }
        }
        if cancel.load(Ordering::Acquire) {
            remaining = 0;
            return None;
        }
        if count == 0 {
            return None;
        }
        let decoded = decoder.decode_step(&mut state, &frames[..count]);
        let cancelled = cancel.load(Ordering::Acquire);
        if decoded.is_err() || cancelled {
            remaining = 0;
        }
        (!cancelled).then(|| {
            decoded
                .map(|samples| PcmChunk { samples })
                .map_err(Into::into)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decoder::tests::tiny_decoder, talker::tests::fixture};
    use std::cell::Cell;

    #[test]
    fn frame_cap_and_eos_flush() {
        let (talker, prompt) = fixture(Some(4));
        let (eos_talker, eos_prompt) = fixture(Some(17));
        let decoder = tiny_decoder();
        for (cap, eos, lengths, polls) in [
            (6, None, &[16, 8][..], 6),
            (12, Some(2), &[8][..], 3),
            (12, Some(6), &[16, 8][..], 7),
            (12, Some(0), &[][..], 1),
        ] {
            let mut generator = talker
                .generator(&prompt, GenerateOptions::default())
                .unwrap();
            let mut eos_generator = eos_talker
                .generator(&eos_prompt, GenerateOptions::default())
                .unwrap();
            let calls = Cell::new(0);
            let mut stream = chunks(&decoder, cap, Arc::default(), || {
                let index = calls.get();
                calls.set(index + 1);
                Ok(if eos == Some(index) {
                    eos_generator.next_frame()?
                } else {
                    generator.next_frame()?
                })
            });
            let mut emitted = 0;
            for &length in lengths {
                assert_eq!(stream.next().unwrap().unwrap().samples.len(), length);
                emitted += length / 4;
                assert_eq!(calls.get(), if length == 16 { emitted } else { polls });
            }
            assert!(stream.next().is_none());
            assert!(stream.next().is_none());
            assert_eq!(calls.get(), polls);
        }
    }

    #[test]
    fn cancellation_discards_partial_group() {
        let (talker, prompt) = fixture(Some(4));
        let decoder = tiny_decoder();
        for before_first in [true, false] {
            let mut generator = talker
                .generator(&prompt, GenerateOptions::default())
                .unwrap();
            let cancel = Arc::new(AtomicBool::new(before_first));
            let calls = Cell::new(0);
            let mut stream = chunks(&decoder, 6, cancel.clone(), || {
                let frame = generator.next_frame()?;
                calls.set(calls.get() + 1);
                cancel.store(true, Ordering::Release);
                Ok(frame)
            });
            assert!(stream.next().is_none());
            assert!(stream.next().is_none());
            assert_eq!(calls.get(), usize::from(!before_first));
        }
    }
}
