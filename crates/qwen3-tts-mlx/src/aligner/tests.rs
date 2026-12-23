use std::{path::Path, sync::OnceLock};

use super::*;

const VOCAB: i32 = 151_706;
const WIDTH: i32 = 8;

fn config() -> serde_json::Value {
    serde_json::json!({
        "timestamp_token_id": 151_705,
        "timestamp_segment_time": 80,
        "thinker_config": {
            "classify_num": 50,
            "audio_token_id": 151_676,
            "audio_start_token_id": 151_669,
            "audio_end_token_id": 151_670,
            "audio_config": {
                "num_mel_bins": 128, "d_model": WIDTH, "encoder_layers": 2,
                "encoder_attention_heads": 2, "encoder_ffn_dim": 12,
                "downsample_hidden_size": 4, "output_dim": WIDTH, "n_window": 50,
            },
            "text_config": {
                "vocab_size": VOCAB, "hidden_size": WIDTH, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
                "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0,
            },
        },
    })
}

/// Writes a randomly initialised checkpoint folder in the PyTorch layout.
fn tiny_checkpoint() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), config().to_string()).unwrap();
    let tokenizer = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer");
    for name in ["vocab.json", "merges.txt", "tokenizer_config.json"] {
        std::fs::copy(tokenizer.join(name), dir.path().join(name)).unwrap();
    }
    let mut rng = fastrand::Rng::with_seed(7);
    let mut tensors = Vec::new();
    let mut random = |name: String, shape: &[i32]| {
        let values: Vec<f32> = (0..shape.iter().product::<i32>())
            .map(|_| (rng.f32() - 0.5) * 0.4)
            .collect();
        tensors.push((name, Array::from_slice(&values, shape)));
    };
    let audio = "thinker.audio_tower";
    for (i, inputs) in [(1, 1), (2, 4), (3, 4)] {
        random(format!("{audio}.conv2d{i}.weight"), &[4, inputs, 3, 3]);
        random(format!("{audio}.conv2d{i}.bias"), &[4]);
    }
    random(format!("{audio}.conv_out.weight"), &[WIDTH, 4 * 16]);
    for prefix in ["proj1", "proj2"] {
        random(format!("{audio}.{prefix}.weight"), &[WIDTH, WIDTH]);
        random(format!("{audio}.{prefix}.bias"), &[WIDTH]);
    }
    for part in ["weight", "bias"] {
        random(format!("{audio}.ln_post.{part}"), &[WIDTH]);
    }
    for i in 0..2 {
        let layer = format!("{audio}.layers.{i}");
        for name in ["self_attn_layer_norm", "final_layer_norm"] {
            random(format!("{layer}.{name}.weight"), &[WIDTH]);
            random(format!("{layer}.{name}.bias"), &[WIDTH]);
        }
        for (name, outputs, inputs) in [
            ("self_attn.q_proj", WIDTH, WIDTH),
            ("self_attn.k_proj", WIDTH, WIDTH),
            ("self_attn.v_proj", WIDTH, WIDTH),
            ("self_attn.out_proj", WIDTH, WIDTH),
            ("fc1", 12, WIDTH),
            ("fc2", WIDTH, 12),
        ] {
            random(format!("{layer}.{name}.weight"), &[outputs, inputs]);
            random(format!("{layer}.{name}.bias"), &[outputs]);
        }
        let layer = format!("thinker.model.layers.{i}");
        for (name, shape) in [
            ("input_layernorm", vec![WIDTH]),
            ("post_attention_layernorm", vec![WIDTH]),
            ("self_attn.q_norm", vec![4]),
            ("self_attn.k_norm", vec![4]),
            ("self_attn.q_proj", vec![8, WIDTH]),
            ("self_attn.k_proj", vec![4, WIDTH]),
            ("self_attn.v_proj", vec![4, WIDTH]),
            ("self_attn.o_proj", vec![WIDTH, 8]),
            ("mlp.gate_proj", vec![12, WIDTH]),
            ("mlp.up_proj", vec![12, WIDTH]),
            ("mlp.down_proj", vec![WIDTH, 12]),
        ] {
            random(format!("{layer}.{name}.weight"), &shape);
        }
    }
    random("thinker.model.norm.weight".into(), &[WIDTH]);
    random("thinker.model.embed_tokens.weight".into(), &[VOCAB, WIDTH]);
    random("thinker.lm_head.weight".into(), &[50, WIDTH]);
    Array::save_safetensors(tensors, None, dir.path().join("model.safetensors")).unwrap();
    dir
}

fn checkpoint() -> &'static Path {
    static CHECKPOINT: OnceLock<tempfile::TempDir> = OnceLock::new();
    CHECKPOINT.get_or_init(tiny_checkpoint).path()
}

fn tone(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| (i as f32 * 0.05).sin() * 0.5)
        .collect()
}

#[test]
fn one_time_per_word_within_and_across_chunks() {
    let aligner = Aligner::load(checkpoint()).unwrap();
    let words = ["The", "train", "leaves", "at", "seven,"];
    // Under one 100-frame chunk, exactly one, just over, and several.
    for (samples, rate) in [
        (201, 16_000),
        (8_000, 16_000),
        (16_000, 16_000),
        (16_160, 16_000),
        (40_000, 16_000),
        (60_000, 24_000),
    ] {
        let times = aligner.align(&tone(samples), rate, &words).unwrap();
        assert_eq!(times.len(), words.len(), "{samples} samples at {rate} Hz");
    }
}

#[test]
fn no_words_give_no_times() {
    let aligner = Aligner::load(checkpoint()).unwrap();
    let words: [&str; 0] = [];
    assert_eq!(aligner.align(&tone(16_000), 16_000, &words).unwrap(), []);
    assert_eq!(aligner.align(&[], 16_000, &words).unwrap(), []);
}

#[test]
fn bad_input_has_its_own_error() {
    let aligner = Aligner::load(checkpoint()).unwrap();
    let audio = tone(16_000);
    let align = |audio: &[f32], rate, words: &[&str]| aligner.align(audio, rate, words);
    assert!(matches!(
        align(&[], 16_000, &["a"]),
        Err(AlignError::EmptyAudio)
    ));
    assert!(matches!(
        align(&tone(200), 16_000, &["a"]),
        Err(AlignError::AudioTooShort { samples: 200 })
    ));
    assert!(matches!(
        align(&audio, 0, &["a"]),
        Err(AlignError::SampleRate(0))
    ));
    for word in ["", " \t\u{3000}", "…!、。", "'"] {
        assert!(
            matches!(
                align(&audio, 16_000, &["a", word]),
                Err(AlignError::EmptyWord { index: 1 })
            ),
            "{word:?}"
        );
    }
}

#[test]
fn load_names_the_missing_file() {
    for name in ["config.json", "model.safetensors"] {
        let dir = tiny_checkpoint();
        std::fs::remove_file(dir.path().join(name)).unwrap();
        let error = Aligner::load(dir.path())
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains(name), "{error}");
    }
}

#[test]
fn words_are_cleaned_like_the_reference() {
    assert_eq!(
        clean_words(&["seven,", "I'll", "朝、"]).unwrap(),
        ["seven", "I'll", "朝"]
    );
}

#[test]
fn timestamp_repair_matches_recorded_python_outputs() {
    let cases: [(&[u32], &[u32]); 13] = [
        // Already ordered.
        (&[0, 80, 80, 240, 400, 560], &[0, 80, 80, 240, 400, 560]),
        // One or two bad values.
        (&[0, 80, 4000, 240, 320, 400], &[0, 80, 80, 240, 320, 400]),
        (
            &[0, 80, 4000, 4080, 320, 400, 480],
            &[0, 80, 80, 320, 320, 400, 480],
        ),
        (
            &[400, 480, 0, 80, 560, 640],
            &[400, 480, 480, 560, 560, 640],
        ),
        // Three or more between good ones.
        (
            &[0, 80, 160, 9000, 9040, 9080, 400, 480, 560, 640, 720],
            &[0, 80, 160, 220, 280, 340, 400, 480, 560, 640, 720],
        ),
        (
            &[
                0, 80, 160, 150, 140, 130, 120, 110, 100, 400, 480, 560, 640, 720,
            ],
            &[
                0, 80, 160, 194, 228, 262, 297, 331, 365, 400, 480, 560, 640, 720,
            ],
        ),
        (
            &[0, 80, 9000, 0, 9000, 0, 320, 400, 480],
            &[0, 0, 0, 0, 0, 0, 320, 400, 480],
        ),
        // Bad values at the start and at the end.
        (&[4000, 80, 160, 240], &[80, 80, 160, 240]),
        (
            &[4000, 4080, 4160, 0, 80, 160, 240],
            &[0, 0, 0, 0, 80, 160, 240],
        ),
        (&[0, 80, 160, 240, 0], &[0, 80, 160, 240, 240]),
        (
            &[0, 80, 160, 240, 320, 0, 0, 0],
            &[0, 80, 160, 240, 320, 320, 320, 320],
        ),
        (
            &[0, 80, 4000, 4080, 4160, 480, 560, 640],
            &[0, 80, 4000, 4080, 4160, 4160, 4160, 4160],
        ),
        (&[320, 240, 160, 80, 0], &[320, 320, 320, 320, 320]),
    ];
    for (input, expected) in cases {
        assert_eq!(fix_timestamps(input), expected, "{input:?}");
    }
}
