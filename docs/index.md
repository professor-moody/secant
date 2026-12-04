# Secant: Scan, Diff, and Patch Model Files on Disk

Secant is a standalone Rust CLI (no Python, no GPU) for auditing, diffing, and editing `.safetensors` and `.gguf` checkpoints directly on disk without loading them into PyTorch, `llama.cpp`, or `vLLM`. An optional Python package adds a 10-line PyTorch layer that locks LoRA fine-tuning out of chosen directions.

## Start in Two Minutes

1. **Install the CLI.**

   ```sh
   cargo install --git https://github.com/professor-moody/secant --locked secant-cli
   ```

   This builds `main`. The latest release is `v0.3.0` (add `--tag v0.3.0` to pin it). Added on `main` after that tag and not yet in a release: integer SafeTensors passthrough, `tokenizer.json` and nested-config checks, the `rank_profile` and `centered_cosine` diff fields, the top-k `centered_cosine_top_k` readout and `anomaly_score`, and `--vocab-model` for base checkpoints.

2. **Run the [60-Second Test Drive](../examples/test-drive/README.md).** From a clone of the repository, `python3 examples/test-drive/test_drive.py` runs 9 offline checks on tiny generated fixtures in about 30 seconds.

3. **Follow the [Quickstart](quickstart.md).** It walks through all four jobs below on the same demo files, then through a full edit of a real checkpoint.

## Pick What You Want to Do

::::{grid} 1 1 2 2

:::{card} Scan a checkpoint
:link: #scan-before-loading
Check an untrusted `.gguf` or `.safetensors` file for values that can break a native loader, before anything loads it. Command: `secant sanitize`.
:::

:::{card} Diff and hunt weight backdoors
:link: #diff-against-a-base-or-audit-a-lora-adapter
Compare a fine-tune, merge, quant, or LoRA adapter with its base and see which tensors changed and which tokens the change promotes. Command: `secant audit-trojan`.
:::

:::{card} Patch and heal quantized or LoRA weights
:link: #patch-weights-directly-on-disk
Edit tensors or `Q8_0` blocks in place with byte-identity proofs, and keep later LoRA training out of protected directions. Commands: `secant patch`, `secant heal`.
:::

:::{card} Run offensive weight-space probes
:link: #run-offensive-weight-space-probes
Generate boundary-value fixtures to test a runtime or a scanner, and find the source lines where a hostile weight value becomes an index. Commands: `secant probe`, `secant scan-sinks`.
:::

::::

(scan-before-loading)=
## 1. Scan Before Loading

Check untrusted model files on CPU before a native C/C++/CUDA loader reads them. `sanitize` scans tensor values for `NaN`/`Inf` and out-of-range magnitudes, and passes integer SafeTensors payloads through unread so the float scales beside them (`W8A8`, `NVFP4`, `EXL3`, `MLX`, GPTQ/AWQ) still get checked.

```sh
secant sanitize --model model.gguf --receipt scan.json --attempt-id pre-load
```

What it checks:

- **GGUF:** header extents, embedded MoE expert-count metadata, and block-scale headers across 24 GGUF block formats (`Q4_0`..`Q8_1`, `Q2_K`..`Q8_K`, `IQ1_S`..`IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`).
- **SafeTensors only:** token IDs and model sizes in the sibling `config.json` (including nested `text_config`), `generation_config.json`, `tokenizer_config.json`, and `tokenizer.json`. A GGUF scan does not read sibling JSON files.

Useful options:

- `--sarif scan.sarif` writes a report for GitHub Code Scanning.
- `--clamp-nonfinite --out clean.gguf` publishes a repaired copy only after it passes a full rescan.

See [Payload Checks](payload-security.md) and [Recipe 2](RECIPES.md#recipe-2-scan-a-downloaded-model).

(diff-against-a-base-or-audit-a-lora-adapter)=
## 2. Diff Against a Base or Audit a LoRA Adapter

For a merged fine-tune, merge, or quant, `--reference` compares each of its tensors with the same-named tensor in the official base.

```sh
secant audit-trojan --model finetune.safetensors --reference base.safetensors \
  --vocab-tensor lm_head.weight
```

What it reports per changed tensor:

- The size and shape of the change (`stable_rank`, `nonzero_columns`).
- Which vocabulary tokens the leading change pushes toward (`centered_cosine`).
- One `anomaly_score` per tensor; `--vocab-top-k k` extends it and the token readout (`centered_cosine_top_k`) from the leading direction to the first `k`.

The comparison runs over the candidate's tensor names, so a tensor that exists only in the base is not listed; [Recipe 1](RECIPES.md#recipe-1-diff-against-a-base-model) shows how to check both name sets.

A raw PEFT adapter (`lora_A`/`lora_B` tensors) is already a difference, so it takes no `--reference`. Read the vocabulary from the base with `--vocab-model`:

```sh
secant audit-trojan --model adapter_model.safetensors \
  --vocab-tensor lm_head.weight --vocab-model base.safetensors
```

Use `fetch-tensor` to pull a single tensor from a pinned Hugging Face revision over HTTP range requests. See the [CLI Reference](cli-and-python-reference.md) for both receipt schemas, and the [Held-Out Detection Benchmark](benchmarks/heldout-4arch-v0.3.md) for how well these diffs separate planted edits from benign fine-tunes.

(patch-weights-directly-on-disk)=
## 3. Patch Weights Directly on Disk

Apply targeted weight edits to `.safetensors` tensors or `Q8_0` GGUF blocks without re-exporting the model. Before publishing, Secant verifies that the header and every untouched tensor are byte-identical to the original and records before/after SHA-256 hashes.

```sh
secant patch --base model.safetensors --plan edit.json --out edited.safetensors --json > patch-receipt.json
```

See [Recipe 4](RECIPES.md#recipe-4-patch-weights-on-disk) and [Quantized Surgery](quantized-surgery.md).

`secant patch` editing two tensors directly inside a 3.4 GB `SmolLM2-1.7B-Instruct` checkpoint while proving every other tensor stays byte-identical:

```{figure} assets/secant-patch.gif
:name: fig-index-vhs-patch
:alt: Terminal recording of secant patch editing two tensors of SmolLM2-1.7B-Instruct and printing the output SHA-256
:width: 100%

`secant patch` on a real 3.4 GB checkpoint: only the planned entries change, and every untouched tensor stays bit-for-bit identical.
```

## 4. Lock LoRA Fine-Tuning Out of Chosen Directions

Wrap a target `nn.Linear` with `secant.nn.ProjectThenHealLinear` (`pip install -e './python[torch]'`) and later LoRA training cannot write into the directions you protect. The merged result exports as an ordinary `nn.Linear`.

- `secant heal` applies the same lock once to an existing adapter.
- `secant verify-subspace` checks stored weights afterwards.

See the [PyTorch 10-Line Healing Guide](PYTORCH-10-LINE-HEALING-GUIDE.md) and [Recipe 5](RECIPES.md#recipe-5-fine-tune-and-export-in-ten-lines).

(run-offensive-weight-space-probes)=
## 5. Run Offensive Weight-Space Probes

Red teams and scanner authors can use the same tools from the attacker's side:

- `secant probe` writes header-valid fixtures with NaN, infinity, out-of-range routing IDs, and poisoned GGUF scale headers, for testing how a runtime or scanner handles them.
- `secant scan-sinks` lists the source lines in C, C++, CUDA, Metal, and Rust code where a weight value becomes an index, a divisor, or an abort.

```sh
secant probe --class all --format both --out-dir fixtures --receipt probe.json --attempt-id red-1
secant scan-sinks --source path/to/inference-engine --json
```

See the [Offensive Researcher's Guide](OFFENSIVE-RESEARCHERS-GUIDE.md) and [Recipe 7](RECIPES.md#recipe-7-test-a-scanner-with-synthetic-fixtures).

## Where to Go Next

| Page | Read it when you want |
|---|---|
| [Practical Recipes](RECIPES.md) | Copy-paste commands for diffing, scanning, repairing, patching, locked LoRA training, and scanner benchmarking |
| [Quickstart & Walkthrough](quickstart.md) | A step-by-step path from install to a full 1.7B edit, with terminal recordings |
| [PyTorch 10-Line Healing Guide](PYTORCH-10-LINE-HEALING-GUIDE.md) | A runnable `ProjectThenHealLinear` example and leakage checks |
| [CLI, Python & C-ABI Reference](cli-and-python-reference.md) | All 16 subcommands, exit codes (`0`/`1`/`2`), JSON receipts, and the `libsecant` C ABI |
| [Container Geometry & Payload Security](payload-security.md) | The exact `sanitize` rules, exemptions, and 24-format GGUF coverage |
| [Held-Out Detection Benchmark](benchmarks/heldout-4arch-v0.3.md) | How well `--reference` diffs separate 968 planted edits from benign fine-tunes on four small architectures (two held out), with known gaps |
| [Quantized Block Surgery](quantized-surgery.md) | How `Q8_0` block edits work and why `Q4_K` patching is refused |
| [Offensive Researcher's Guide](OFFENSIVE-RESEARCHERS-GUIDE.md) | Boundary-value fixtures (`probe`), sink scanning (`scan-sinks`), and scanner evaluation |
| [Mathematical Theory & Calibration](theory-and-calibration.md) and [Full Scientific Paper](PAPER.md) | Derivations, multi-model experimental tables (0.8B--72.7B), controls, and explicit scope limits |
