mod common;

use std::path::{Path, PathBuf};

use mlx_rs::{Array, Dtype};
use qwen3_tts_mlx::{
    config::ModelConfig,
    decoder::{DecoderState, SpeechDecoder},
};
use serde::Deserialize;

const MAX_ABSOLUTE_ERROR: f32 = 0.008;
const SAMPLE_COUNT: usize = 61_440;
const MODEL: &str = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16";

#[derive(Deserialize)]
struct Metadata {
    schema_version: u32,
    model_basename: String,
    hf_revision: String,
    sample_rate: u32,
}

#[derive(Deserialize)]
struct Codes {
    schema_version: u32,
    cases: Vec<Vec<[u32; 16]>>,
}

fn snapshot(model: &str, dir: &Path) -> PathBuf {
    let dir = dir.canonicalize().expect("resolve checkpoint snapshot");
    assert_eq!(dir.parent().unwrap().file_name().unwrap(), "snapshots");
    assert_eq!(
        dir.parent().unwrap().parent().unwrap().file_name().unwrap(),
        format!("models--mlx-community--{model}").as_str()
    );
    dir
}

#[test]
fn loads_decoder() {
    for (variable, model, quantized) in [
        ("QWEN3_TTS_MODEL_DIR", MODEL, false),
        (
            "QWEN3_TTS_8BIT_MODEL_DIR",
            "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
            true,
        ),
    ] {
        let Some(dir) = std::env::var_os(variable) else {
            eprintln!("SKIP: {variable} is unset");
            continue;
        };
        let dir = snapshot(model, Path::new(&dir));
        assert_eq!(
            ModelConfig::load(&dir).unwrap().quantization.is_some(),
            quantized
        );
        SpeechDecoder::load(&dir).unwrap_or_else(|error| panic!("{model}: {error}"));
        println!("Loaded speech decoder from stock {model}");
    }
}

#[test]
fn matches_python_waveforms() {
    let Some(dir) = std::env::var_os("QWEN3_TTS_MODEL_DIR") else {
        eprintln!("SKIP: QWEN3_TTS_MODEL_DIR is unset");
        return;
    };
    let dir = snapshot(MODEL, Path::new(&dir));
    let meta: Metadata = common::read("fixtures_meta.json");
    assert_eq!(meta.schema_version, 1);
    assert_eq!(meta.model_basename, MODEL);
    assert_eq!(dir.file_name().unwrap(), meta.hf_revision.as_str());
    let config = ModelConfig::load(&dir).unwrap().speech_tokenizer;
    assert_eq!(meta.sample_rate, config.output_sample_rate);

    let decoder = SpeechDecoder::load(&dir).unwrap();
    let codes: Codes = common::read("codes.json");
    assert_eq!(codes.schema_version, 1);
    assert_eq!(codes.cases.len(), 5);
    let references = Array::load_safetensors(common::fixture("waveforms.safetensors")).unwrap();
    for (index, frames) in codes.cases.iter().enumerate() {
        let name = format!("case{index}");
        assert_eq!(frames.len(), 32, "{name}");
        assert_eq!(
            frames.len() * config.decode_upsample_rate,
            SAMPLE_COUNT,
            "{name}"
        );
        let actual = decoder
            .decode(frames)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        compare(&name, &actual, &references[&name]);
    }

    let stream = std::env::var_os("QWEN3_TTS_STREAM_REFERENCE")
        .expect("set QWEN3_TTS_STREAM_REFERENCE to the temporary Python stream fixture");
    let expected = Array::load_safetensors(Path::new(&stream)).unwrap();
    assert_eq!(expected.len(), 1);
    let mut state = DecoderState::default();
    let mut actual = Vec::new();
    for (index, chunk) in codes.cases[0].chunks(4).enumerate() {
        let pcm = decoder
            .decode_step(&mut state, chunk)
            .unwrap_or_else(|error| panic!("case0 stream chunk {index}: {error}"));
        assert_eq!(
            pcm.len(),
            chunk.len() * config.decode_upsample_rate,
            "chunk {index}"
        );
        actual.extend(pcm);
    }
    assert_eq!(actual.len(), references["case0"].size());
    compare("case0 stream", &actual, &expected["case0"]);
}

fn compare(name: &str, actual: &[f32], expected: &Array) {
    assert_eq!(expected.dtype(), Dtype::Float32, "{name}");
    assert_eq!(expected.shape(), [61_440], "{name}");
    assert_eq!(actual.len(), expected.size(), "{name}");
    let mut max = 0.0f32;
    let mut squared_error = 0.0f64;
    for (&actual, &expected) in actual.iter().zip(expected.as_slice::<f32>()) {
        let error = (actual - expected).abs();
        assert!(error.is_finite(), "{name}: nonfinite sample error");
        max = max.max(error);
        squared_error += f64::from(error).powi(2);
    }
    let rms = (squared_error / 61_440.0).sqrt();
    println!("{name}: max abs {max:.8e}, RMS {rms:.8e}");
    assert!(
        max <= MAX_ABSOLUTE_ERROR,
        "{name}: max abs {max} > {MAX_ABSOLUTE_ERROR}"
    );
}
