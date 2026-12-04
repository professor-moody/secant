# Secant: Scan, Diff, and Patch Model Files on Disk

Secant is a standalone Rust CLI (no Python, no GPU) for auditing, diffing, and editing `.safetensors` and `.gguf` checkpoints directly on disk without loading them into PyTorch, `llama.cpp`, or `vLLM`. An optional Python package adds a 10-line PyTorch layer that locks LoRA fine-tuning out of chosen directions.

```sh
cargo install --git https://github.com/professor-moody/secant --locked secant-cli
```

## Three Jobs Secant Does

### 1. Pre-load hygiene and parser safety

Check untrusted model files on CPU before handing them to a native C/C++/CUDA loader. `sanitize` scans tensor values for `NaN`/`Inf` and out-of-range magnitudes, checks quantization scale headers across 24 GGUF block formats (`Q4_0`..`Q8_1`, `Q2_K`..`Q8_K`, `IQ1_S`..`IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`), passes packed integer SafeTensors payloads through so float scales in `W8A8`, `NVFP4`, `EXL3`, `MLX`, and GPTQ/AWQ exports still get checked, and validates token IDs across `config.json` (including nested `text_config`), `generation_config.json`, `tokenizer_config.json`, and `tokenizer.json`.

```sh
secant sanitize --model model.gguf --receipt scan.json --attempt-id pre-load
```

Pass `--sarif scan.sarif` for GitHub Code Scanning, or add `--clamp-nonfinite --out clean.gguf` to publish a repaired copy only after it passes a full rescan. See [Payload Checks](payload-security.md) and [Recipe 2](RECIPES.md#recipe-2-scan-a-downloaded-model).

### 2. Diff-aware weight forensics and token readout

Compare a community fine-tune, merge, or quant against its official base to see every tensor that moved, the shape of each change (`stable_rank`, `nonzero_columns`), and which vocabulary tokens the leading change pushes toward (`centered_cosine` readout, or `--vocab-model` when diffing a partial shard). Use `fetch-tensor` to pull a single tensor from a pinned Hugging Face revision over HTTP range requests without downloading the whole checkpoint.

```sh
secant audit-trojan --model finetune.safetensors --reference base.safetensors \
  --vocab-tensor lm_head.weight
```

See [Recipe 1](RECIPES.md#recipe-1-diff-against-a-base-model) and the [CLI Reference](cli-and-python-reference.md).

### 3. Byte-exact on-disk patching and subspace healing

Apply targeted weight edits directly to `.safetensors` tensors or `Q8_0` GGUF blocks on disk without re-exporting the model. Before publishing, Secant verifies that the header and every untouched tensor are byte-identical to the original and records before/after SHA-256 hashes.

```sh
secant patch --base model.safetensors --plan edit.json --in-place --json > patch-receipt.json
```

To stop later LoRA fine-tuning from writing back into removed directions, wrap target `nn.Linear` layers with `secant.nn.ProjectThenHealLinear` (`pip install -e './python[torch]'`). See [Recipe 4](RECIPES.md#recipe-4-patch-weights-on-disk), [Quantized Surgery](quantized-surgery.md), and the [PyTorch 10-Line Healing Guide](PYTORCH-10-LINE-HEALING-GUIDE.md).

## See It Run

`secant patch` editing two tensors directly inside a 3.4 GB `SmolLM2-1.7B-Instruct` checkpoint while proving every other tensor stays byte-identical:

```{figure} assets/secant-patch.gif
:name: fig-index-vhs-patch
:alt: Terminal recording of secant patch editing two tensors of SmolLM2-1.7B-Instruct and printing the output SHA-256
:width: 100%

`secant patch` on a real 3.4 GB checkpoint: only the planned entries change, and every untouched tensor stays bit-for-bit identical.
```

Try all commands offline in 30 seconds on tiny generated fixtures (`python3 examples/test-drive/test_drive.py`) -- see the [Quickstart](quickstart.md).

## Where to Go Next

- **[Practical Recipes](RECIPES.md):** copy-paste commands for diffing, scanning, repairing, patching, locked LoRA training, and scanner benchmarking.
- **[Quickstart & Live CLI Receipts](quickstart.md):** step-by-step walkthrough from install to a full 1.7B edit with terminal recordings.
- **[PyTorch 10-Line Healing Guide](PYTORCH-10-LINE-HEALING-GUIDE.md):** runnable `ProjectThenHealLinear` example and leakage checks.
- **[CLI, Python & C-ABI Reference](cli-and-python-reference.md):** all 16 subcommands, exit codes (`0`/`1`/`2`), JSON receipts, and `libsecant` C ABI.
- **[Container Geometry & Payload Security](payload-security.md):** exact `sanitize` rules, exemptions, and 24-format GGUF coverage.
- **[Quantized Block Surgery](quantized-surgery.md):** how `Q8_0` block edits work and why `Q4_K` patching is refused.
- **[Offensive Researcher's Guide](OFFENSIVE-RESEARCHERS-GUIDE.md):** boundary-value fixtures (`probe`), sink scanning (`scan-sinks`), and scanner evaluation.
- **[Mathematical Theory & Calibration](theory-and-calibration.md)** and **[Full Scientific Paper](PAPER.md):** derivations, multi-model experimental tables (0.8B--72.7B), controls, and explicit scope limits.
