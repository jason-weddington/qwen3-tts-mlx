mod common;

use std::path::PathBuf;

use qwen3_tts_mlx::{
    GenerateOptions, Talker,
    config::ModelConfig,
    text::{CustomVoicePrompt, QwenTokenizer},
    weights::Weights,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture<T> {
    schema_version: u32,
    cases: [T; 5],
}

#[derive(Deserialize)]
struct Prompt {
    text: String,
    speaker: String,
    language: String,
    instruct: Option<String>,
    text_ids: Vec<u32>,
    instruct_ids: Option<Vec<u32>>,
    codec_prefix: Vec<u32>,
}

type Codes = Fixture<[[u32; 16]; 32]>;

#[test]
fn greedy_code_parity() {
    let Some(checkpoint) = std::env::var_os("QWEN3_TTS_MODEL_DIR") else {
        eprintln!("SKIP: QWEN3_TTS_MODEL_DIR is unset");
        return;
    };
    let checkpoint = PathBuf::from(checkpoint);
    let config = ModelConfig::load(&checkpoint).unwrap();
    let reference = match &config.quantization {
        None => common::fixture(""),
        Some(quantization) => {
            assert_eq!(quantization.bits, 8);
            PathBuf::from(
                std::env::var_os("QWEN3_TTS_8BIT_REFERENCE_DIR")
                    .expect("set QWEN3_TTS_8BIT_REFERENCE_DIR to the external Python fixtures"),
            )
        }
    };
    let prompts: Fixture<Prompt> = common::read(reference.join("prompts.json"));
    let codes: Codes = common::read(reference.join("codes.json"));
    assert_eq!(prompts.schema_version, 1);
    assert_eq!(codes.schema_version, 1);
    let tokenizer = QwenTokenizer::load(&checkpoint).unwrap();
    let weights = Weights::load(&checkpoint).unwrap();
    let talker = Talker::load(&config, &weights).unwrap();
    let options = GenerateOptions {
        generation: Some(qwen3_tts_mlx::config::GenerationConfig {
            temperature: 0.0,
            ..config.generation
        }),
        ..Default::default()
    };
    let actual: Vec<_> = prompts
        .cases
        .into_iter()
        .enumerate()
        .map(|(i, case)| {
            let prompt = CustomVoicePrompt::build(
                &tokenizer,
                &config,
                &case.text,
                &case.speaker,
                &case.language,
                case.instruct.as_deref(),
            )
            .unwrap();
            assert_eq!(prompt.text_ids, case.text_ids, "case {i}");
            assert_eq!(prompt.instruct_ids, case.instruct_ids, "case {i}");
            assert_eq!(prompt.codec_prefix, case.codec_prefix, "case {i}");
            let generated = talker
                .generate_codes(&prompt, 32, options)
                .unwrap_or_else(|error| panic!("case {i}: {error}"));
            assert_eq!(generated.len(), 32, "case {i} stopped early");
            generated
        })
        .collect();

    if config.quantization.is_none() {
        for (case, (generated, expected)) in actual.iter().zip(&codes.cases).enumerate() {
            for (frame, (generated, expected)) in generated.iter().zip(expected).enumerate() {
                for (group, (generated, expected)) in generated.iter().zip(expected).enumerate() {
                    assert_eq!(
                        generated, expected,
                        "case {case}, frame {frame}, group {group}"
                    );
                }
            }
        }
        println!("bf16: 2,560 of 2,560 codec IDs matched across all five cases");
    } else {
        for (case, (generated, expected)) in actual.iter().zip(&codes.cases).enumerate() {
            let matches = generated
                .iter()
                .zip(expected)
                .filter(|(left, right)| left == right)
                .count();
            println!("8-bit case {case}: {matches}/32 whole frames matched");
        }
    }
}
