use std::path::PathBuf;

use mlx_rs::Array;
use qwen3_tts_mlx::{
    config::ModelConfig,
    weights::{Linear, Weights},
};

#[test]
fn checkpoint_linears() {
    let Some(directory) = std::env::var_os("QWEN3_TTS_MODEL_DIR") else {
        eprintln!("SKIP: QWEN3_TTS_MODEL_DIR is unset");
        return;
    };
    let directory = PathBuf::from(directory);
    let weights = Weights::load(&directory).unwrap_or_else(|error| panic!("{error}"));
    let config = ModelConfig::load(&directory).unwrap_or_else(|error| panic!("{error}"));
    let talker = &config.talker_config;
    let quantization = config.quantization.as_ref();
    for (prefix, output_width) in [
        (
            "talker.model.layers.0.self_attn.q_proj",
            talker.num_attention_heads * talker.head_dim,
        ),
        ("talker.codec_head", talker.vocab_size),
    ] {
        let layer = Linear::from_weights(&weights, prefix, quantization).unwrap();
        let expected_quantized = quantization
            .and_then(|config| config.for_module(prefix))
            .is_some();
        assert_eq!(layer.is_quantized(), expected_quantized, "{prefix}");
        assert_eq!(layer.in_features(), talker.hidden_size);
        assert_eq!(layer.out_features(), output_width);
        let dtype = weights
            .get(&format!("{prefix}.scales"))
            .or_else(|| weights.get(&format!("{prefix}.weight")))
            .unwrap()
            .dtype();
        let input = Array::zeros::<f32>(&[1, talker.hidden_size])
            .unwrap()
            .as_dtype(dtype)
            .unwrap();
        let output = layer.forward(&input).unwrap();
        output.eval().unwrap();
        assert_eq!(output.shape(), [1, output_width]);
    }
}
