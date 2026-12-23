# Qwen3-TTS on MLX

This crate ports Qwen3-TTS 12 Hz CustomVoice to Rust for local, cancellable PCM streaming on Apple Silicon. It also returns word timings for speech with Qwen3-ForcedAligner. Builds require macOS with Metal and CMake.

- `config` reads checkpoint and generation settings.
- `weights` loads safetensors and implements dense and affine quantized linear layers.
- `text` tokenizes text and assembles the CustomVoice prompt.
- `talker` predicts the first codec stream, and `code_predictor` fills the remaining codebooks.
- `sampler` applies the generation settings to logits.
- `decoder` incrementally converts codec frames to audio.
- `synth` coordinates generation, streaming and cancellation.
- `aligner` returns when each given word starts and ends in a clip of speech.

See [the design](docs/design.md) for build order. Run `lefthook install` once per checkout. Run `bash scripts/gate.sh pre-commit` for formatting, typos and strict Clippy. Run `bash scripts/gate.sh merge` to also run nextest, doctests, cargo-deny and cargo-machete.
