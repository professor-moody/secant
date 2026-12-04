# Secant: Scan, Diff, and Patch Model Files on Disk

Secant is a standalone Rust CLI (no Python, no GPU) for auditing, diffing, and editing `.safetensors` and `.gguf` checkpoints directly on disk without loading them into PyTorch, `llama.cpp`, or `vLLM`. An optional Python package adds a 10-line PyTorch layer that locks LoRA fine-tuning out of chosen directions.

```sh
cargo install --git https://github.com/professor-moody/secant --locked secant-cli
```

This builds `main`. The latest release is `v0.3.0` (add `--tag v0.3.0` to pin it). Integer SafeTensors passthrough, `tokenizer.json` and nested-config checks, the `rank_profile` and `centered_cosine` diff fields, the top-k `centered_cosine_top_k` readout and `anomaly_score`, and `--vocab-model` for base checkpoints were added on `main` after that tag and are not yet in a release.

## Four Jobs Secant Does

### 1. Scan before loading

Check untrusted model files on CPU before a native C/C++/CUDA loader reads them. `sanitize` scans tensor values for `NaN`/`Inf` and out-of-range magnitudes, and passes integer SafeTensors payloads through unread so the float scales beside them (`W8A8`, `NVFP4`, `EXL3`, `MLX`, GPTQ/AWQ) still get checked.

- **GGUF:** header extents, embedded MoE expert-count metadata, and block-scale headers across 24 GGUF block formats (`Q4_0`..`Q8_1`, `Q2_K`..`Q8_K`, `IQ1_S`..`IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`).
- **SafeTensors only:** token IDs and model sizes in the sibling `config.json` (including nested `text_config`), `generation_config.json`, `tokenizer_config.json`, and `tokenizer.json`. A GGUF scan does not read sibling JSON files.

```sh
secant sanitize --model model.gguf --receipt scan.json --attempt-id pre-load
```

Pass `--sarif scan.sarif` for GitHub Code Scanning, or add `--clamp-nonfinite --out clean.gguf` to publish a repaired copy only after it passes a full rescan. See [Payload Checks](payload-security.md) and [Recipe 2](RECIPES.md#recipe-2-scan-a-downloaded-model).

### 2. Diff against a base or audit a LoRA adapter

For a merged fine-tune, merge, or quant, `--reference` compares each of its tensors with the same-named tensor in the official base. It reports the size and shape of each change (`stable_rank`, `nonzero_columns`) and which vocabulary tokens the leading change pushes toward (`centered_cosine`). With `--top-k-singular k` it reads the first `k` directions of the change (`centered_cosine_top_k`) and adds one `anomaly_score` per tensor. The comparison runs over the candidate's tensor names, so a tensor that exists only in the base is not listed; [Recipe 1](RECIPES.md#recipe-1-diff-against-a-base-model) shows how to check both name sets.

```sh
secant audit-trojan --model finetune.safetensors --reference base.safetensors \
  --vocab-tensor lm_head.weight
```

A raw PEFT adapter (`lora_A`/`lora_B` tensors) is already a difference, so it takes no `--reference`. Read the vocabulary from the base with `--vocab-model`:

```sh
secant audit-trojan --model adapter_model.safetensors \
  --vocab-tensor lm_head.weight --vocab-model base.safetensors
```

Use `fetch-tensor` to pull a single tensor from a pinned Hugging Face revision over HTTP range requests. See the [CLI Reference](cli-and-python-reference.md) for both receipt schemas.

### 3. Patch weights directly on disk

Apply targeted weight edits to `.safetensors` tensors or `Q8_0` GGUF blocks without re-exporting the model. Before publishing, Secant verifies that the header and every untouched tensor are byte-identical to the original and records before/after SHA-256 hashes.

```sh
secant patch --base model.safetensors --plan edit.json --out edited.safetensors --json > patch-receipt.json
```

See [Recipe 4](RECIPES.md#recipe-4-patch-weights-on-disk) and [Quantized Surgery](quantized-surgery.md).

### 4. Lock LoRA fine-tuning out of chosen directions

Wrap a target `nn.Linear` with `secant.nn.ProjectThenHealLinear` (`pip install -e './python[torch]'`) and later LoRA training cannot write into the directions you protect. The merged result exports as an ordinary `nn.Linear`. `secant heal` applies the same lock once to an existing adapter, and `secant verify-subspace` checks stored weights afterwards. See the [PyTorch 10-Line Healing Guide](PYTORCH-10-LINE-HEALING-GUIDE.md) and [Recipe 5](RECIPES.md#recipe-5-fine-tune-and-export-in-ten-lines).

## See It Run

`secant patch` editing two tensors directly inside a 3.4 GB `SmolLM2-1.7B-Instruct` checkpoint while proving every other tensor stays byte-identical:

```{figure} assets/secant-patch.gif
:name: fig-index-vhs-patch
:alt: Terminal recording of secant patch editing two tensors of SmolLM2-1.7B-Instruct and printing the output SHA-256
:width: 100%

`secant patch` on a real 3.4 GB checkpoint: only the planned entries change, and every untouched tensor stays bit-for-bit identical.
```

From a clone of the repository, `python3 examples/test-drive/test_drive.py` runs 9 offline checks on tiny generated fixtures in about 30 seconds. The [Quickstart](quickstart.md) walks through all four jobs on the same files.

## Where to Go Next

- **[Practical Recipes](RECIPES.md):** copy-paste commands for diffing, scanning, repairing, patching, locked LoRA training, and scanner benchmarking.
- **[Quickstart & Live CLI Receipts](quickstart.md):** step-by-step walkthrough from install to a full 1.7B edit with terminal recordings.
- **[PyTorch 10-Line Healing Guide](PYTORCH-10-LINE-HEALING-GUIDE.md):** runnable `ProjectThenHealLinear` example and leakage checks.
- **[CLI, Python & C-ABI Reference](cli-and-python-reference.md):** all 16 subcommands, exit codes (`0`/`1`/`2`), JSON receipts, and `libsecant` C ABI.
- **[Container Geometry & Payload Security](payload-security.md):** exact `sanitize` rules, exemptions, and 24-format GGUF coverage.
- **[Held-Out Detection Benchmark](benchmarks/heldout-4arch-v0.3.md):** how well `--reference` diffs separate 968 planted edits from benign fine-tunes on four small architectures (two held out), with known gaps.
- **[Quantized Block Surgery](quantized-surgery.md):** how `Q8_0` block edits work and why `Q4_K` patching is refused.
- **[Offensive Researcher's Guide](OFFENSIVE-RESEARCHERS-GUIDE.md):** boundary-value fixtures (`probe`), sink scanning (`scan-sinks`), and scanner evaluation.
- **[Mathematical Theory & Calibration](theory-and-calibration.md)** and **[Full Scientific Paper](PAPER.md):** derivations, multi-model experimental tables (0.8B--72.7B), controls, and explicit scope limits.
