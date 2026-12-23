# qwen3-tts-mlx

A native Rust port of Qwen3-TTS (the 12 Hz CustomVoice model) on [mlx-rs](https://github.com/oxideai/mlx-rs), for streaming, in-process text-to-speech on Apple Silicon. It loads mlx-community MLX checkpoints (bf16 and 8-bit), including fine-tuned CustomVoice checkpoints, and streams PCM audio with clean cancellation.

The Python [mlx-audio](https://github.com/Blaizzy/mlx-audio) Qwen3-TTS implementation is the reference; parity tests check that this crate produces the same audio codes and matching waveforms.

The crate also gives word timings for speech with Qwen3-ForcedAligner; see the [aligner design](docs/design.md#forced-aligner).

The crate currently loads checkpoints and prepares CustomVoice prompts. See the [design](docs/design.md) for the inference roadmap and the [testing guide](docs/testing.md) for parity fixtures and local checks.

Licence: MIT OR Apache-2.0.
