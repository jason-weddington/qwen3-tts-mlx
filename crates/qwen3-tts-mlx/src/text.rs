//! Qwen byte-level BPE and CustomVoice prompt token layout.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use serde_json::{Value, json};
use tokenizers::{EncodeOptions, Tokenizer};

use crate::config::{Dialect, ModelConfig};

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, thiserror::Error)]
pub enum TextError {
    #[error("{path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: {source}")]
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("{path}: invalid BPE merge on line {line}")]
    Merge { path: PathBuf, line: usize },
    #[error("invalid tokenizer: {0}")]
    Tokenizer(String),
    #[error("tokenization failed: {0}")]
    Encode(String),
    #[error("unknown CustomVoice speaker {0:?}")]
    Speaker(String),
}

pub struct QwenTokenizer(Tokenizer);

impl QwenTokenizer {
    /// Builds the BPE pipeline from the checkpoint's tokenizer files.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, TextError> {
        Self::load_with_split(directory, QWEN_SPLIT)
    }

    /// As [`Self::load`], with another pre-tokenizer split pattern.
    pub(crate) fn load_with_split(
        directory: impl AsRef<Path>,
        split: &str,
    ) -> Result<Self, TextError> {
        let directory = directory.as_ref();
        let read = |path: &Path| {
            fs::read_to_string(path).map_err(|source| TextError::Read {
                path: path.into(),
                source,
            })
        };
        let vocab_path = directory.join("vocab.json");
        let vocab: Value =
            serde_json::from_str(&read(&vocab_path)?).map_err(|source| TextError::Parse {
                path: vocab_path,
                source,
            })?;
        let merges_path = directory.join("merges.txt");
        let merge_text = read(&merges_path)?;
        let merges = merge_text
            .lines()
            .enumerate()
            .filter(|(line, text)| {
                !text.is_empty() && !(*line == 0 && text.starts_with("#version:"))
            })
            .map(|(line, text)| {
                text.split_once(' ')
                    .filter(|(a, b)| !a.is_empty() && !b.is_empty() && !b.contains(' '))
                    .ok_or_else(|| TextError::Merge {
                        path: merges_path.clone(),
                        line: line + 1,
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let config_path = directory.join("tokenizer_config.json");
        #[derive(serde::Deserialize)]
        struct AddedTokens {
            added_tokens_decoder: BTreeMap<u32, Value>,
        }
        let config: AddedTokens =
            serde_json::from_str(&read(&config_path)?).map_err(|source| TextError::Parse {
                path: config_path,
                source,
            })?;
        let added_tokens = config
            .added_tokens_decoder
            .iter()
            .map(|(id, token)| {
                let mut token = token.clone();
                let fields = token.as_object_mut().ok_or_else(|| {
                    TextError::Tokenizer(format!("added token {id} must be an object"))
                })?;
                fields.insert("id".into(), json!(id));
                fields.insert("control".into(), json!(false));
                Ok(token)
            })
            .collect::<Result<Vec<_>, TextError>>()?;

        // Tokenizers 1.0 folds byte-to-symbol conversion into the BPE model.
        let pipeline = json!({
            "version": "2.0",
            "model": {"type": "BPE", "vocab": vocab, "merges": merges, "byte_level": true},
            "added_tokens": added_tokens,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": {"pattern": split, "syntax": "fancy_regex"}},
                "behavior": "Isolated",
                "invert": false,
            },
        });
        let tokenizer = tokenizers::from_str(&pipeline.to_string())
            .map_err(|error| TextError::Tokenizer(error.to_string()))?;
        for (id, token) in config.added_tokens_decoder {
            let content = token["content"].as_str().unwrap_or_default();
            if tokenizer.token_to_id(content) != Some(id) {
                return Err(TextError::Tokenizer(format!(
                    "expected ID {id} for {content:?}"
                )));
            }
        }
        Ok(Self(tokenizer))
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TextError> {
        let options = EncodeOptions::default();
        let output = self
            .0
            .encode(text, &options)
            .wait()
            .map_err(|error| TextError::Encode(error.to_string()))?;
        Ok(output[0].ids().to_vec())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct CustomVoicePrompt {
    /// Full assistant chat template, including its trailing assistant role.
    pub text_ids: Vec<u32>,
    /// User chat template for the optional style instruction.
    pub instruct_ids: Option<Vec<u32>>,
    /// Codec prefill followed by the speaker, pad and BOS.
    pub codec_prefix: Vec<u32>,
}

impl CustomVoicePrompt {
    pub fn build(
        tokenizer: &QwenTokenizer,
        config: &ModelConfig,
        text: &str,
        speaker: &str,
        language: &str,
        instruct: Option<&str>,
    ) -> Result<Self, TextError> {
        let talker = &config.talker_config;
        let speaker_key = speaker.to_lowercase();
        let speaker_id = talker
            .spk_id
            .get(&speaker_key)
            .copied()
            .ok_or_else(|| TextError::Speaker(speaker.into()))?;
        let language = language.to_lowercase();
        let mut language_id = (language != "auto")
            .then(|| talker.codec_language_id.get(&language))
            .flatten();
        if matches!(language.as_str(), "auto" | "chinese")
            && let Some(Dialect::Name(dialect)) = talker.spk_is_dialect.get(&speaker_key)
            && let Some(id) = talker.codec_language_id.get(dialect)
        {
            language_id = Some(id);
        }
        let mut codec_prefix = vec![
            if language_id.is_some() {
                talker.codec_think_id
            } else {
                talker.codec_nothink_id
            },
            talker.codec_think_bos_id,
        ];
        codec_prefix.extend(language_id.copied());
        codec_prefix.extend([
            talker.codec_think_eos_id,
            speaker_id,
            talker.codec_pad_id,
            talker.codec_bos_id,
        ]);

        let text_ids = tokenizer.encode(&format!(
            "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ))?;
        let instruct_ids = instruct
            .filter(|value| !value.is_empty() && config.tts_model_size != "0b6")
            .map(|value| tokenizer.encode(&format!("<|im_start|>user\n{value}<|im_end|>\n")))
            .transpose()?;
        Ok(Self {
            text_ids,
            instruct_ids,
            codec_prefix,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_voice_language_and_speaker_rules() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut config = ModelConfig::load(root.join("model-bf16")).unwrap();
        let tokenizer = QwenTokenizer::load(root.join("tokenizer")).unwrap();
        let build = |config: &ModelConfig, speaker, language, instruct| {
            CustomVoicePrompt::build(&tokenizer, config, "Hello", speaker, language, instruct)
        };
        assert_eq!(
            build(&config, "Ryan", "English", Some(""))
                .unwrap()
                .codec_prefix,
            [2154, 2156, 2050, 2157, 3061, 2148, 2149]
        );
        for language in ["auto", "klingon"] {
            let prompt = build(&config, "ryan", language, Some("")).unwrap();
            assert_eq!(prompt.codec_prefix, [2155, 2156, 2157, 3061, 2148, 2149]);
            assert!(prompt.instruct_ids.is_none());
        }
        assert_eq!(
            build(&config, "ERIC", "auto", None).unwrap().codec_prefix[2],
            2062
        );
        assert!(matches!(
            build(&config, "unknown", "auto", None),
            Err(TextError::Speaker(_))
        ));
        config.tts_model_size = "0b6".into();
        assert!(
            build(&config, "ryan", "auto", Some("Gently."))
                .unwrap()
                .instruct_ids
                .is_none()
        );
    }
}
