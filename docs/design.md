# Native Qwen3-TTS on mlx-rs: design

## Decision summary

We port Qwen3-TTS CustomVoice inference to Rust on `mlx-rs` (0.34, MIT OR Apache-2.0, has quantized linear, conv and conv-transpose, `fast` attention and RoPE, and safetensors loading) as our own crate in a new open-sourceable repo. It replaces the Python `scripts/tts-worker.py` + `uv` worker behind the existing `TtsEngine` trait, so the desktop app and CLI run TTS in-process with no Python. Python mlx-audio 0.6.12 is the reference implementation, and we prove the port matches it before it replaces the worker.

## What the crate does

One job: given a Qwen3-TTS CustomVoice checkpoint directory, a speaker name, a language and optional instruct text, stream 24 kHz mono PCM for a sentence, and stop promptly when cancelled.

- **In:** a model directory (stock `mlx-community/Qwen3-TTS-12Hz-*-CustomVoice-*` or Jason's fine-tuned export: `config.json`, `generation_config.json`, `model.safetensors`, `vocab.json`/`merges.txt`, `speech_tokenizer/`). Both 8-bit affine (group 64) and bf16 weights load.
- **Out:** `Synthesizer::stream(&self, request, cancel) -> impl Iterator<Item = Result<PcmChunk>>`, with chunks emitted every ~4 codec frames (~0.32 s), matching today's `streaming_interval`.
- **Not in scope:** voice cloning (Base models, speaker encoder), VoiceDesign, training, continuous batching, other TTS models (Qwen3-only per kb-06714), and any non-Apple GPU backend.

## The pieces

| Module | Responsibility | Python reference |
| --- | --- | --- |
| `config` + `weights` | Parse `config.json`/`generation_config.json`; load safetensors into dense or quantized linears; apply the same weight-name sanitising as mlx-audio | `config.py`, `talker.py::sanitize` |
| `text` | Qwen BPE tokenizer from `vocab.json` + `merges.txt` (HF `tokenizers` crate) and the CustomVoice prompt layout (speaker id, language, instruct) | `qwen3_tts.py` prompt building |
| `talker` | 28-layer Qwen3 decoder (hidden 2048) with interleaved multimodal RoPE and a KV cache; predicts the first codebook per 12.5 Hz frame | `talker.py` `Qwen3TTSTalkerModel` |
| `code_predictor` | Small transformer that fills the remaining 15 codebooks for each frame | `talker.py` `Qwen3TTSTalkerCodePredictor` |
| `sampler` | Temperature, top-k, top-p and repetition penalty from `generation_config.json`, with a seedable RNG; temperature 0 means greedy | `qwen3_tts.py` sampling |
| `decoder` | Speech-tokenizer decoder (codes to waveform): codebook lookup, decoder transformer, causal conv / transposed-conv upsampler with SnakeBeta, with per-step state so it decodes incrementally | `speech_tokenizer.py` decoder path only |
| `synth` | The streaming loop: prefill, then per frame talker then code predictor then sampler, decoding every N frames, checking the cancel flag between frames | `qwen3_tts.py` `generate(stream=True)` |

The speech-tokenizer encoder and the speaker encoder are not ported; CustomVoice needs neither.

## How it plugs into voice-agent-poc

`voice-engine` gains a `NativeQwen3Tts` that implements `TtsEngine` on top of `Synthesizer`, chosen whenever `--tts-model` names a Qwen3 preset or checkpoint (which, after the preset cleanup, is always). Barge-in uses the existing cancel token. Once it passes parity and the latency bar, a follow-up deletes `MlxTtsWorker`, `scripts/tts-worker.py`, the `uv` resolution and the `tts_script` bundling. Preset aliases (`qwen3`, `qwen3-1.7b`, `qwen3-0.6b`) resolve to Hugging Face repo IDs as today; the crate takes a local directory, and voice-engine owns downloading (the HF cache, as now).

## Repo, build and test hosts

- **Repo:** a new repo with a generic name (proposal below). It has no homelab paths, loads models by path, and is licensed MIT OR Apache-2.0. It gets its own Vortac project and our standard Rust library gate (fmt, strict clippy, nextest, coverage floor on the pure modules, deny, machete).
- **Hosts:** `mlx-rs` builds MLX from source with CMake and runs on Metal, so the project's builders are the macOS hosts only. The Linux builders can't run it.
- **Tests without weights:** config parsing, tokenizer, prompt layout, sampler and the streaming and cancel loop run against tiny randomly initialised models, so the normal gate needs no checkpoint.
- **Parity tests with weights** are opt-in (`QWEN3_TTS_MODEL_DIR`). They run on mbp16 with the stock `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` and compare against committed fixtures generated once by a small Python script in the repo: prompt token IDs, the first 32 frames of codes under greedy decoding, and the decoder's waveform for those codes. Jason's checkpoint is checked locally and never committed.

## How we prove it matches

1. **Exact:** with temperature 0, prompt tokens and generated codes match Python exactly on 5 fixed sentences (bf16).
2. **Close:** decoder output for identical codes matches within a small max-abs tolerance; the 8-bit model's codes match its Python counterpart on the same sentences.
3. **Ear and ASR:** on Jason's checkpoint with normal sampling, Parakeet transcripts of 10 sentences have a word error rate no worse than the Python worker's, and Jason listens to an A/B set (kb-06638: never judge TTS by timing or exit code alone).
4. **Latency:** time to first audio is at most the Python worker's (~80 ms warm on M5 Max) and real-time factor is at most 0.2, measured by a bench binary on mbp16.

## Build order

1. Repo scaffold, gate, config and weight loading (dense + quantized), tokenizer and prompt layout, plus the fixture-generation script.
2. Talker + code predictor + sampler: greedy code parity (tests 1 and part of 2). Can run in parallel with step 3.
3. Decoder with incremental state: waveform parity for fixture codes.
4. Streaming `Synthesizer` with cancel + the bench binary: tests 3 and 4.
5. voice-engine `NativeQwen3Tts` adapter in voice-agent-poc, then remove the Python worker.

Steps 2 and 3 depend only on step 1, so they build in parallel.

## Decisions

- **Repo and crate name:** `qwen3-tts-mlx` (approved 2026-12-19).
- **Distribution:** not on crates.io until the API settles. voice-agent-poc pins a git tag on GitHub, the same way it pins Scriber and Talos.
