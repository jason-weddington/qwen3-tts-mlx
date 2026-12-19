# Testing

Build on Apple Silicon macOS with CMake, full Xcode and the Metal Toolchain. Verify that `xcrun -sdk macosx metal --version` runs in the builder environment. Install the repository hooks once per checkout with `lefthook install`. Run `bash scripts/gate.sh merge` with `QWEN3_TTS_MODEL_DIR` unset for the regular checks. The gate needs no model checkpoint.

Run the opt-in real-checkpoint smoke test with the local directory of a stock CustomVoice export. It checks the first talker query projection and the codec head.

```sh
QWEN3_TTS_MODEL_DIR=/path/to/checkpoint cargo nextest run --test checkpoint --no-capture
```

## Regenerate parity fixtures

Download the stock `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` snapshot on a Mac. Use its Hugging Face cache snapshot directory so the script can record the revision.

```sh
uv run scripts/make_fixtures.py <model-dir>
```

The script asserts mlx-audio 0.6.12 and captures the reference's prefill calls in order: assistant text, TTS BOS/EOS/pad, speaker, codec prefill, codec pad/BOS, and optional user instruction. It independently encodes each chat template to check the text and instruction IDs. For each case it runs greedy decoding twice, requires exactly 32 frames of 16 codes on each run, and requires equal codes. Greedy parity includes the configured `repetition_penalty`. The reference ignores the `subtalker_*` generation keys.

All JSON fixtures have `schema_version: 1` and share the same case order.

- `prompts.json` contains five `cases` with request input, full assistant-template `text_ids`, nullable `instruct_ids`, and `codec_prefix` in embedding order.
- `codes.json` contains five `cases`, each an array of 32 frames of 16 integer codes.
- `waveforms.safetensors` contains one mono float32 array per case (`case0` through `case4`) at 24 kHz.
- `fixtures_meta.json` records software versions, model basename, Hugging Face revision, SHA-256 hashes of the source config and tokenizer metadata, resolved generation options and sample rate.

Only the fixture data and tokenizer assets belong in the repository. Keep checkpoint weights in the external model directory.
