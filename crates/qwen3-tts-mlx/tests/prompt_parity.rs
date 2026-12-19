mod common;

use qwen3_tts_mlx::{
    config::ModelConfig,
    text::{CustomVoicePrompt, QwenTokenizer},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Prompts {
    schema_version: u32,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    speaker: String,
    language: String,
    instruct: Option<String>,
    text_ids: Vec<u32>,
    instruct_ids: Option<Vec<u32>>,
    codec_prefix: Vec<u32>,
}

#[test]
fn matches_python_prompts() {
    let prompts: Prompts = common::read("prompts.json");
    assert_eq!(prompts.schema_version, 1);
    assert_eq!(prompts.cases.len(), 5);
    assert_eq!(
        prompts
            .cases
            .iter()
            .filter(|case| case.instruct_ids.is_some())
            .count(),
        2
    );
    let config = ModelConfig::load(common::fixture("model-bf16")).unwrap();
    let tokenizer = QwenTokenizer::load(common::fixture("tokenizer")).unwrap();
    for case in prompts.cases {
        assert!(!case.text_ids.is_empty() && !case.codec_prefix.is_empty());
        let prompt = CustomVoicePrompt::build(
            &tokenizer,
            &config,
            &case.text,
            &case.speaker,
            &case.language,
            case.instruct.as_deref(),
        )
        .unwrap();
        assert_eq!(prompt.text_ids, case.text_ids, "{}", case.text);
        assert_eq!(prompt.instruct_ids, case.instruct_ids, "{}", case.text);
        assert_eq!(prompt.codec_prefix, case.codec_prefix, "{}", case.text);
    }
}
