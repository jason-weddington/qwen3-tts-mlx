//! Opt-in parity and latency tests against a real Qwen3-ForcedAligner checkpoint.

mod common;

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use mlx_rs::Array;
use qwen3_tts_mlx::Aligner;
use serde::Deserialize;

const SAMPLE_RATE: u32 = 24_000;

#[derive(Deserialize)]
struct Fixture {
    schema_version: u32,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    clip: String,
    language: String,
    cut_samples: Option<usize>,
    words: Vec<String>,
    times: Vec<[u64; 2]>,
}

fn checkpoint() -> Option<Aligner> {
    let Some(dir) = std::env::var_os("QWEN3_ALIGNER_MODEL_DIR") else {
        eprintln!("SKIP: QWEN3_ALIGNER_MODEL_DIR is unset");
        return None;
    };
    Some(Aligner::load(dir).unwrap())
}

fn cases() -> Vec<Case> {
    let fixture: Fixture = common::read("aligner_cases.json");
    assert_eq!(fixture.schema_version, 1);
    fixture.cases
}

fn clips() -> HashMap<String, Vec<f32>> {
    Array::load_safetensors(common::fixture("aligner_speech.safetensors"))
        .unwrap()
        .into_iter()
        .map(|(key, clip)| {
            clip.eval().unwrap();
            let samples = clip
                .as_slice::<i16>()
                .iter()
                .map(|&x| f32::from(x) / 32768.0)
                .collect();
            (key, samples)
        })
        .collect()
}

/// Every time within one 80 ms bin of the reference, and 95% of them equal.
fn check_parity(cut: bool) {
    let Some(aligner) = checkpoint() else {
        return;
    };
    let clips = clips();
    let (mut total, mut equal, mut largest) = (0_usize, 0_usize, 0_u64);
    let mut languages = HashMap::new();
    for case in cases().iter().filter(|c| c.cut_samples.is_some() == cut) {
        let clip = &clips[&case.clip];
        let seconds = clip.len() as f64 / f64::from(SAMPLE_RATE);
        assert!((2.0..=5.0).contains(&seconds), "{}: {seconds} s", case.clip);
        let samples = &clip[..case.cut_samples.unwrap_or(clip.len())];
        let times = aligner.align(samples, SAMPLE_RATE, &case.words).unwrap();
        assert_eq!(times.len(), case.times.len(), "{}", case.clip);
        for ((time, expected), word) in times.iter().zip(&case.times).zip(&case.words) {
            for (actual, expected) in [time.start, time.end].into_iter().zip(expected) {
                let actual = actual.as_millis() as u64;
                let difference = actual.abs_diff(*expected);
                if difference != 0 {
                    println!("{} {word}: {actual} ms, reference {expected} ms", case.clip);
                }
                total += 1;
                equal += usize::from(difference == 0);
                largest = largest.max(difference);
            }
        }
        *languages.entry(case.language.clone()).or_insert(0) += 1;
    }
    let share = equal as f64 / total as f64;
    println!(
        "{equal}/{total} times equal ({:.1}%), largest difference {largest} ms",
        share * 100.0
    );
    let wanted = if cut { 1 } else { 2 };
    for language in ["japanese", "english"] {
        assert!(
            languages.get(language).is_some_and(|&n| n >= wanted),
            "too few {language} cases"
        );
    }
    assert!(largest <= 80, "largest difference {largest} ms");
    assert!(share >= 0.95, "only {share} of the times are equal");
}

#[test]
fn full_clips_match_the_reference() {
    check_parity(false);
}

#[test]
fn cut_clips_match_the_reference() {
    // The first 1.2 s, with words still to come in the list.
    assert!(
        cases()
            .iter()
            .filter_map(|c| c.cut_samples)
            .all(|n| n == 28_800)
    );
    check_parity(true);
}

#[test]
fn latency() {
    if cfg!(debug_assertions) {
        eprintln!("SKIP: latency is measured in a release build");
        return;
    }
    let Some(aligner) = checkpoint() else {
        return;
    };
    let case = cases().swap_remove(0);
    assert!(case.cut_samples.is_none());
    let clip = &clips()[&case.clip];
    let seconds = clip.len() as f64 / f64::from(SAMPLE_RATE);
    assert!((3.5..=5.0).contains(&seconds), "{seconds} s");

    let align = || aligner.align(clip, SAMPLE_RATE, &case.words).unwrap();
    align();
    let mut runs: Vec<Duration> = (0..10)
        .map(|_| {
            let start = Instant::now();
            align();
            start.elapsed()
        })
        .collect();
    runs.sort();
    let median = (runs[4] + runs[5]) / 2;
    println!(
        "aligned {seconds:.2} s clip {} with {} words 10 times: median {median:?}, min {:?}, max {:?}",
        case.clip,
        case.words.len(),
        runs[0],
        runs[9]
    );
    assert!(median <= Duration::from_millis(100), "median {median:?}");
}
