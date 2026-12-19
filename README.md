# qwen3-tts-mlx

A native Rust port of Qwen3-TTS (the 12 Hz CustomVoice model) on [mlx-rs](https://github.com/oxideai/mlx-rs), for streaming, in-process text-to-speech on Apple Silicon. It loads mlx-community MLX checkpoints (bf16 and 8-bit), including fine-tuned CustomVoice checkpoints, and streams PCM audio with clean cancellation.

The Python [mlx-audio](https://github.com/Blaizzy/mlx-audio) Qwen3-TTS implementation is the reference; parity tests check that this crate produces the same audio codes and matching waveforms.

Status: under construction. The design lives in the voice-agent-poc project, which is its first consumer.

Licence: MIT OR Apache-2.0.
