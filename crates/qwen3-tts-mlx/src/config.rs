//! Typed configuration read from a CustomVoice checkpoint.

use std::{
    collections::HashMap,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
};

use serde::{Deserialize, de::DeserializeOwned};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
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
}

#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    pub talker_config: TalkerConfig,
    pub tts_model_size: String,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    pub tts_pad_token_id: u32,
    pub quantization: Option<QuantizationConfig>,
    #[serde(skip)]
    pub speech_tokenizer: SpeechTokenizerConfig,
    #[serde(skip)]
    pub generation: GenerationConfig,
}

impl ModelConfig {
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let directory = directory.as_ref();
        let path = directory.join("config.json");
        let mut json: serde_json::Value = read_json(&path)?;
        if let Some(object) = json.as_object_mut()
            && object
                .get("quantization")
                .is_none_or(serde_json::Value::is_null)
            && let Some(legacy) = object.remove("quantization_config")
        {
            object.insert("quantization".to_owned(), legacy);
        }
        let mut config: Self =
            serde_json::from_value(json).map_err(|source| ConfigError::Parse { path, source })?;
        config.speech_tokenizer = read_json(&directory.join("speech_tokenizer/config.json"))?;
        config.generation = read_json(&directory.join("generation_config.json"))?;
        Ok(config)
    }
}

/// Configuration of a Qwen3-ForcedAligner checkpoint, read from `config.json`.
#[derive(Debug, Deserialize)]
pub struct AlignerConfig {
    pub thinker_config: AlignerThinkerConfig,
    pub timestamp_token_id: u32,
    /// Width of one time bin in milliseconds.
    pub timestamp_segment_time: u32,
}

impl AlignerConfig {
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, ConfigError> {
        read_json(&directory.as_ref().join("config.json"))
    }
}

#[derive(Debug, Deserialize)]
pub struct AlignerThinkerConfig {
    pub audio_config: AlignerAudioConfig,
    pub text_config: AlignerTextConfig,
    pub classify_num: i32,
    pub audio_token_id: u32,
    pub audio_start_token_id: u32,
    pub audio_end_token_id: u32,
}

#[derive(Debug, Deserialize)]
pub struct AlignerAudioConfig {
    pub num_mel_bins: i32,
    pub d_model: i32,
    pub encoder_layers: usize,
    pub encoder_attention_heads: i32,
    pub encoder_ffn_dim: i32,
    pub downsample_hidden_size: i32,
    pub output_dim: i32,
    /// Half the number of mel frames in one convolution chunk.
    pub n_window: i32,
}

#[derive(Debug, Deserialize)]
pub struct AlignerTextConfig {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, ConfigError> {
    let file = File::open(path).map_err(|source| ConfigError::Read {
        path: path.into(),
        source,
    })?;
    serde_json::from_reader(BufReader::new(file)).map_err(|source| ConfigError::Parse {
        path: path.into(),
        source,
    })
}

#[derive(Debug, Deserialize)]
pub struct TalkerConfig {
    pub code_predictor_config: CodePredictorConfig,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub text_vocab_size: i32,
    pub text_hidden_size: i32,
    pub num_code_groups: usize,
    pub max_position_embeddings: i32,
    pub hidden_act: String,
    pub attention_bias: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeScaling>,
    pub spk_id: HashMap<String, u32>,
    #[serde(default)]
    pub spk_is_dialect: HashMap<String, Dialect>,
    #[serde(default)]
    pub codec_language_id: HashMap<String, u32>,
    pub codec_bos_id: u32,
    pub codec_eos_token_id: u32,
    pub codec_pad_id: u32,
    pub codec_think_id: u32,
    pub codec_nothink_id: u32,
    pub codec_think_bos_id: u32,
    pub codec_think_eos_id: u32,
}

#[derive(Debug, Deserialize)]
pub struct RopeScaling {
    #[serde(default)]
    pub interleaved: bool,
    pub mrope_section: Vec<usize>,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Dialect {
    Name(String),
    Flag(bool),
}

#[derive(Debug, Deserialize)]
pub struct CodePredictorConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub num_code_groups: usize,
    pub max_position_embeddings: i32,
    pub hidden_act: String,
    pub attention_bias: bool,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

#[derive(Debug, Default, Deserialize)]
pub struct SpeechTokenizerConfig {
    pub decode_upsample_rate: usize,
    pub output_sample_rate: u32,
    pub decoder_config: DecoderConfig,
}

#[derive(Debug, Default, Deserialize)]
pub struct DecoderConfig {
    pub codebook_dim: i32,
    pub codebook_size: i32,
    pub decoder_dim: i32,
    pub latent_dim: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub num_quantizers: usize,
    pub num_semantic_quantizers: usize,
    pub layer_scale_initial_scale: f32,
    pub attention_bias: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub upsample_rates: Vec<i32>,
    pub upsampling_ratios: Vec<i32>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(from = "GenerationOptions")]
pub struct GenerationConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub max_new_tokens: usize,
}

#[derive(Default, Deserialize)]
struct GenerationOptions {
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    max_new_tokens: Option<usize>,
}

impl From<GenerationOptions> for GenerationConfig {
    fn from(options: GenerationOptions) -> Self {
        Self {
            temperature: options.temperature.unwrap_or(0.9),
            top_k: options.top_k.unwrap_or(50),
            top_p: options.top_p.unwrap_or(1.0),
            repetition_penalty: options.repetition_penalty.unwrap_or(1.05),
            max_new_tokens: options.max_new_tokens.unwrap_or(2048),
        }
    }
}

impl Default for GenerationConfig {
    fn default() -> Self {
        GenerationOptions::default().into()
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum QuantizationMode {
    #[default]
    Affine,
}

#[derive(Debug, Deserialize)]
pub struct QuantizationConfig {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default)]
    pub mode: QuantizationMode,
    #[serde(flatten)]
    pub overrides: HashMap<String, QuantizationOverride>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum QuantizationOverride {
    Module(ModuleQuantization),
    Enabled(bool),
}

#[derive(Debug, Deserialize)]
pub struct ModuleQuantization {
    pub group_size: Option<i32>,
    pub bits: Option<i32>,
    pub mode: Option<QuantizationMode>,
}

impl QuantizationConfig {
    /// Returns the effective group size and bit width, or `None` for an excluded module.
    pub fn for_module(&self, path: &str) -> Option<(i32, i32)> {
        match self.overrides.get(path) {
            Some(QuantizationOverride::Module(module)) => Some((
                module.group_size.unwrap_or(self.group_size),
                module.bits.unwrap_or(self.bits),
            )),
            Some(QuantizationOverride::Enabled(false)) => None,
            _ => Some((self.group_size, self.bits)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    const BF16: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/model-bf16");
    const MODEL: &str = include_str!("../tests/fixtures/model-bf16/config.json");

    fn copy_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("speech_tokenizer")).unwrap();
        for name in [
            "config.json",
            "generation_config.json",
            "speech_tokenizer/config.json",
        ] {
            std::fs::copy(Path::new(BF16).join(name), dir.path().join(name)).unwrap();
        }
        dir
    }

    #[test]
    fn stock_bf16_configuration() {
        let config = ModelConfig::load(BF16).unwrap();
        let talker = config.talker_config;
        let predictor = talker.code_predictor_config;
        assert_eq!((talker.hidden_size, talker.num_hidden_layers), (2048, 28));
        assert_eq!(
            (
                predictor.hidden_size,
                predictor.num_hidden_layers,
                predictor.num_code_groups
            ),
            (1024, 5, 16)
        );
        assert_eq!(talker.spk_id["ryan"], 3061);
        assert_eq!(talker.codec_language_id["english"], 2050);
        assert_eq!(
            talker.spk_is_dialect["eric"],
            Dialect::Name("sichuan_dialect".into())
        );
        assert_eq!(talker.rope_theta, 1_000_000.0);
        assert_eq!(talker.rms_norm_eps, 1e-6);
        assert_eq!(
            (
                talker.num_key_value_heads,
                talker.head_dim,
                talker.vocab_size
            ),
            (8, 128, 3072)
        );
        assert_eq!(config.tts_pad_token_id, 151671);
        assert_eq!(config.speech_tokenizer.decode_upsample_rate, 1920);
        assert_eq!(config.speech_tokenizer.decoder_config.codebook_size, 2048);
        assert!(config.quantization.is_none());
        assert_generation(config.generation, 8192);
    }

    fn assert_generation(config: GenerationConfig, tokens: usize) {
        assert_eq!(config.temperature, 0.9);
        assert_eq!(config.top_k, 50);
        assert_eq!(config.top_p, 1.0);
        assert_eq!(config.repetition_penalty, 1.05);
        assert_eq!(config.max_new_tokens, tokens);
    }

    #[test]
    fn missing_or_null_generation_keys_use_reference_defaults() {
        let dir = copy_fixture();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"top_k": null}"#,
        )
        .unwrap();
        assert_generation(ModelConfig::load(dir.path()).unwrap().generation, 2048);
    }

    #[test]
    fn quantization_metadata_and_overrides() {
        let dir = copy_fixture();
        let path = dir.path().join("config.json");
        let mut stock: Value =
            serde_json::from_str(include_str!("../tests/fixtures/model-8bit/config.json")).unwrap();
        for metadata in ["quantization", "quantization_config"] {
            let mut config: Value = serde_json::from_str(MODEL).unwrap();
            config[metadata] = stock[metadata].clone();
            config[metadata]["override"] = json!({"group_size": 32, "bits": 4, "mode": "affine"});
            config[metadata]["excluded"] = json!(false);
            config["unknown_key"] = json!([{"foo": true}]);
            std::fs::write(&path, config.to_string()).unwrap();
            let quant = ModelConfig::load(dir.path()).unwrap().quantization.unwrap();
            assert_eq!(quant.mode, QuantizationMode::Affine);
            assert_eq!(quant.for_module("default"), Some((64, 8)));
            assert_eq!(quant.for_module("override"), Some((32, 4)));
            assert_eq!(quant.for_module("excluded"), None);
        }
        stock["quantization"]["mode"] = json!("mxfp8");
        std::fs::write(&path, stock.to_string()).unwrap();
        let error = ModelConfig::load(dir.path()).unwrap_err().to_string();
        assert!(
            error.contains("config.json") && error.contains("mxfp8"),
            "{error}"
        );
    }

    #[test]
    fn names_missing_and_invalid_files_and_required_speaker_key() {
        for name in [
            "config.json",
            "generation_config.json",
            "speech_tokenizer/config.json",
        ] {
            let dir = copy_fixture();
            let path = dir.path().join(name);
            std::fs::remove_file(&path).unwrap();
            assert!(
                ModelConfig::load(dir.path())
                    .unwrap_err()
                    .to_string()
                    .contains(name)
            );
            std::fs::write(&path, "{").unwrap();
            assert!(
                ModelConfig::load(dir.path())
                    .unwrap_err()
                    .to_string()
                    .contains(name)
            );
        }

        let dir = copy_fixture();
        let mut json: Value = serde_json::from_str(MODEL).unwrap();
        json["talker_config"]
            .as_object_mut()
            .unwrap()
            .remove("spk_id");
        std::fs::write(dir.path().join("config.json"), json.to_string()).unwrap();
        let error = ModelConfig::load(dir.path()).unwrap_err().to_string();
        assert!(
            error.contains("config.json") && error.contains("spk_id"),
            "{error}"
        );
    }
}
