mod common;

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use qwen3_tts_mlx::{SynthesisRequest, Synthesizer, config::ModelConfig, decoder::SpeechDecoder};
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
}

#[derive(Deserialize)]
struct Metadata {
    schema_version: u32,
    model_basename: String,
    hf_revision: String,
    sample_rate: u32,
}

#[test]
fn greedy_stream_parity_and_cancel() {
    let Some(dir) = std::env::var_os("QWEN3_TTS_MODEL_DIR") else {
        eprintln!("SKIP: QWEN3_TTS_MODEL_DIR is unset");
        return;
    };
    let dir = Path::new(&dir).canonicalize().unwrap();
    let meta: Metadata = common::read("fixtures_meta.json");
    assert_eq!(meta.schema_version, 1);
    assert_eq!(meta.model_basename, "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16");
    let snapshots = dir.parent().unwrap();
    assert_eq!(snapshots.file_name().unwrap(), "snapshots");
    assert_eq!(
        snapshots.parent().unwrap().file_name().unwrap(),
        format!("models--mlx-community--{}", meta.model_basename).as_str()
    );
    assert_eq!(dir.file_name().unwrap(), meta.hf_revision.as_str());
    let config = ModelConfig::load(&dir).unwrap();
    assert!(config.quantization.is_none());
    assert_eq!(meta.sample_rate, 24_000);
    assert_eq!(config.speech_tokenizer.output_sample_rate, meta.sample_rate);

    let prompts: Fixture<Prompt> = common::read("prompts.json");
    let codes: Fixture<[[u32; 16]; 32]> = common::read("codes.json");
    assert_eq!(prompts.schema_version, 1);
    assert_eq!(codes.schema_version, 1);
    let synth = Synthesizer::load(&dir).unwrap();
    let decoder = SpeechDecoder::load(&dir).unwrap();

    let request = |case: usize| {
        let prompt = &prompts.cases[case];
        let mut generation = config.generation;
        generation.temperature = 0.0;
        generation.max_new_tokens = 32;
        SynthesisRequest {
            text: &prompt.text,
            speaker: &prompt.speaker,
            language: &prompt.language,
            instruct: prompt.instruct.as_deref(),
            seed: Some(0),
            generation: Some(generation),
        }
    };
    for (case, frames) in codes.cases.iter().enumerate() {
        let mut stream = synth.stream(request(case), Arc::default());
        let mut actual = Vec::new();
        for chunk in 0..8 {
            let pcm = stream
                .next()
                .unwrap_or_else(|| panic!("case {case}, missing chunk {chunk}"))
                .unwrap();
            assert_eq!(pcm.samples.len(), 7680, "case {case}, chunk {chunk}");
            actual.extend(pcm.samples);
        }
        assert!(stream.next().is_none(), "case {case}");
        let expected = decoder.decode(frames).unwrap();
        assert_eq!(expected.len(), 61_440);
        assert_eq!(actual.len(), expected.len());
        let mut max_error = 0.0_f32;
        for (&a, &b) in actual.iter().zip(&expected) {
            let error = (a - b).abs();
            assert!(error.is_finite(), "case {case} has nonfinite samples");
            max_error = max_error.max(error);
        }
        println!(
            "case {case}: {} samples, max absolute error {max_error:.8e}",
            actual.len()
        );
        assert!(max_error <= 0.008, "case {case}: {max_error}");
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let mut stream = synth.stream(request(0), cancel.clone());
    assert_eq!(stream.next().unwrap().unwrap().samples.len(), 7680);
    let start = Instant::now();
    cancel.store(true, Ordering::Release);
    assert!(stream.next().is_none());
    let elapsed = start.elapsed();
    println!("cancellation after first chunk: {elapsed:?}");
    assert!(elapsed <= Duration::from_millis(200));
    assert!(stream.next().is_none());
}
