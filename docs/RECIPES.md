# Practical Secant Recipes

Secant is a single Rust CLI to scan, diff against a base model, and patch `.safetensors` and `.gguf` files directly on disk, with no Python and no GPU. Each recipe below is one job: what it is for, commands you can copy, and what to read in the result. Commands run from the repository root unless stated otherwise.

## Before You Start

Install the CLI once:

```sh
cargo install --path crates/secant-cli
```

To try everything on tiny generated files first, run the test drive below and follow the [quickstart](quickstart.md#try-the-four-jobs-on-demo-files). It needs only Python's standard library, plus Rust if the CLI is not built yet.

```sh
python3 examples/test-drive/test_drive.py --work-dir demo
```

Keep an untouched copy of every original. Commands treat an existing output path differently:

- `sanitize` (`--out`, `--receipt`), `heal`, and `fetch-tensor` refuse a path that already exists.
- Copy-mode `patch --out` and `quant patch --out` write a complete temporary file and rename it over an existing path, as long as that path is not the base itself. Pick a new name if you want to keep an earlier result.

(recipe-1-diff-against-a-base-model)=
## Recipe 1: Diff against a base model

Use this when you download a community fine-tune, merge, or re-quantized file and want to know what it changed relative to the official base.

### List the tensors that changed

```sh
model=finetune.safetensors
base=base.safetensors
secant read --model "$model" --reference "$base" \
  --top-k-singular 1 --top-cols 1 --json > diff.json
jq -r '.tensors[] | select(.status != "ok" or .frobenius != 0) | [.name, .status, .frobenius] | @tsv' diff.json
```

`read --reference` walks the tensor names in `--model`, subtracts the same-named base tensor, and reports the size of the difference. Reading the `jq` output:

- It prints only tensors that changed (a nonzero size) or were not compared (status `skipped: ...`).
- An empty list means every compared tensor matches the base value for value.
- Integer and boolean tensors (packed quantized weights, routing indices, masks) and tensors larger than 2 GiB are skipped, not compared. Integer router indices and packed integer weights therefore need a check by name and hash.
- Floating-point embeddings, output heads, norms, and router weights are compared like any other tensor.

Use `--tensor` to narrow the comparison with a glob, such as `--tensor 'blk.*.ffn_*'`.

### Check tensors that exist only in the base

The comparison runs in one direction. A tensor that exists only in the base is not listed, and the receipt's `reference.tensors_compared` counts only candidate tensors. For a complete inventory, compare both name sets and confirm that every name has status `ok`:

```sh
secant inspect --model "$model" --json > model-layout.json
secant inspect --model "$base" --json > base-layout.json
diff <(jq -r '.tensors[].name' model-layout.json | sort) <(jq -r '.tensors[].name' base-layout.json | sort)
jq -r '.tensors[] | select(.status != "ok") | [.name, .status] | @tsv' diff.json
```

### Rank changed matrices and the tokens they promote

To rank the changed matrices and see which tokens the largest change pushes toward:

```sh
secant audit-trojan --model "$model" --reference "$base" \
  --vocab-tensor lm_head.weight --rank-k 4
```

Use your model's output head name for `--vocab-tensor`; GGUF files usually call it `output.weight`. When `--model` is a partial shard without the output head, add `--vocab-model "$base"`.

For each 2-D tensor the report shows:

- How big the change is relative to the base weights (`||DW||/||W_REF||`).
- How much of it lies in a single direction. A planted rank-one edit shows a fraction near `1.0000`.
- The vocabulary tokens that direction promotes.
- Unchanged tensors print `identical`.

In the JSON receipt (`--json`), each changed tensor has these fields; unchanged tensors have neither:

- `reference_diff.rank_profile`: the stable rank and energy ranks.
- `vocab_projection.centered_cosine` (with `--vocab-tensor`): the centered token scores.

### Audit a LoRA adapter on its own

A raw PEFT adapter (`adapter_model.safetensors` with `lora_A`/`lora_B` tensors) is already a difference and is refused with `--reference` (exit `2`). Audit it on its own and read the vocabulary from the base:

```sh
secant audit-trojan --model adapter_model.safetensors --vocab-tensor lm_head.weight --vocab-model "$base"
```

`--rank-k` defaults to `8` for adapters. The JSON receipt uses schema `secant.wsp.audit-lora.v1` with one `modules[]` entry per adapted layer.

### Matching rules and limits

- Tensors are matched by name and shape. Hugging Face SafeTensors and GGUF name tensors differently, so compare like with like: a fine-tune's SafeTensors against the base SafeTensors, or a community GGUF against an official GGUF of the base. Float, `Q8_0`, and `Q4_K` tensors can be compared with each other. If no tensor matches, the command exits `2`.
- A quantized file compared with a full-precision base differs everywhere by rounding. Look for tensors whose change is far larger than their neighbors'.
- Both `read` and `audit-trojan` are reports. They exit `0` when they finish, whatever they find.
- With no reference at all, `audit-trojan --model "$model"` compares each layer with its siblings. That only flags edits large enough to stand out from the layer's own structure; the [payload checks](payload-security.md) page measures where that threshold sits.

(recipe-2-scan-a-downloaded-model)=
## Recipe 2: Scan a downloaded model

Use this after downloading a pinned Hugging Face revision and before vLLM or llama.cpp loads it. Scan every shard; one clean shard says nothing about the others.

What the scan reads depends on the format:

- **SafeTensors:** keep the matching `config.json`, `generation_config.json`, `tokenizer_config.json`, and `tokenizer.json` beside the weights so their token IDs and model sizes get checked too. These companion checks are SafeTensors only.
- **GGUF:** the scan checks the file's own header, embedded MoE expert-count metadata, and payload values. It does not read sibling JSON files.

```sh
model=/path/to/model.safetensors  # a .gguf works too (no companion JSON checks)
scan_dir=$(mktemp -d)
secant inspect --model "$model" --json > "$scan_dir/layout.json"
secant sanitize --model "$model" --dry-run \
  --receipt "$scan_dir/scan.json" --attempt-id downloaded-model --json
scan_exit=$?
printf 'sanitize exit = %s; receipt directory = %s\n' "$scan_exit" "$scan_dir"
```

Read the result:

- Exit `0` means the checks passed, `1` means findings, `2` means unsupported or invalid input.
- In the receipt, read `status`, `before.counts`, and `before.examples`.

```{note}
`inspect` lists layout and types without checking values. `sanitize` checks values against fixed rules, which cannot see a behavioral backdoor in normal-looking weights. If you have the base model, also run [Recipe 1](#recipe-1-diff-against-a-base-model).
```

### Upload findings to GitHub Code Scanning

Add `--sarif "$scan_dir/scan.sarif"` to the `sanitize` command above.

- The path is validated before scanning. The log is written atomically before exiting `0` or `1`; if the path is unwritable, the command exits `2`.
- When remediation publishes a clean `--out` copy, the SARIF log reflects the post-repair rescan against `--out`.
- In scan-only runs, or partial remediations where `--out` is not published, it reports all findings still present in the untouched input file.
- In GitHub Actions, set the `sarif-out` input on this repository's action and pass the file to `github/codeql-action/upload-sarif@v4` with `if: always()`.

### Set bounds for MoE routing and divisor scales

- For MoE routing tables, pass the real expert count with `--num-experts N`.
- If an index bound cannot be inferred from sibling tensors, pass a verified `--index-bound N`.
- Use the real values; a guessed bound can hide a finding.
- Common divisor-scale names are checked by default: `input_scale`, `k_scale`, `v_scale`, `q_scale`, `y_scale`, `prob_scale`, `*scale_inv`, and NVFP4 `weight_global_scale` and `input_global_scale`. Add others with `--divisor-scale-tensor GLOB` only when the runtime divides by them.

### What a GGUF scan checks in block-scale headers

For `.gguf` checkpoints, `sanitize` scans block-scale headers across all 24 reviewed formats (`Q4_0` through `Q8_1`, `Q2_K` through `Q8_K`, `IQ1_S` through `IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, and `MXFP4`). Under Rule B3-2A:

- Legitimate zero and finite subnormal multiplier scales pass by default.
- Non-finite encodings exit `1`: FP16/packed-FP16 NaN/Inf, FP32 `Q8_K` NaN/Inf, and `MXFP4` E8M0 `0xFF`.
- Any unreviewed GGUF quantized type (`NVFP4`, `Q1_0`, `Q2_0`) fails closed with exit `2` (`status: "unknown"`).

(recipe-3-repair-a-copy-and-verify-its-hashes)=
## Recipe 3: Repair a copy and verify its hashes

Use this for a non-finite value or scale after reviewing its scan. Keep the output beside the original so both see the same companion files.

```sh
model=/path/to/model.gguf
repaired=/path/to/model-sanitized.gguf
repair_dir=$(mktemp -d)
secant_bin=$(command -v secant)
shasum -a 256 "$model" "$secant_bin" > "$repair_dir/input-and-tool.sha256"
secant sanitize --model "$model" --clamp-nonfinite --out "$repaired" \
  --receipt "$repair_dir/repair.json" --attempt-id repair-copy --json
repair_exit=$?
shasum -a 256 -c "$repair_dir/input-and-tool.sha256"
printf 'repair exit = %s\n' "$repair_exit"
```

Continue only if repair exited `0` and the hash check passed. The repaired copy is written only after it passes a rescan.

What `--clamp-nonfinite` changes:

- `NaN` becomes `0`.
- `Inf` becomes `--max-abs` (default `1e4`) with the same sign.
- A non-finite divisor scale becomes `--divisor-floor`.
- A quantized GGUF block with a non-finite scale header across any of the 24 reviewed formats is zeroed. This includes `IQ1_M` packed FP16 `d` and `MXFP4` E8M0 `0xFF`, where zeroing sets `e = 0x00` and `qs = 0` so all 32 weights decode to `0.0`.
- Zeroing a block removes its 32 or 256 weights; it does not restore them.

Finite zero or negative divisor scales, out-of-range routing IDs, and collapsed norm vectors have no automatic repair. If any remain, nothing is published.

### Rescan the repaired copy

Rescan the output on its own:

```sh
shasum -a 256 "$repaired" "$secant_bin" > "$repair_dir/output-and-tool.sha256"
secant sanitize --model "$repaired" --dry-run \
  --receipt "$repair_dir/rescan.json" --attempt-id repair-rescan --json
rescan_exit=$?
shasum -a 256 -c "$repair_dir/output-and-tool.sha256"
printf 'rescan exit = %s; evidence = %s\n' "$rescan_exit" "$repair_dir"
```

- Keep both receipts and both hash files.
- The repair receipt records the original hash, the output hash, and the findings before and after.
- A clean file can still be a worse model, so evaluate the repaired copy against the original before deploying it.

(recipe-4-patch-weights-on-disk)=
## Recipe 4: Patch weights on disk

Use this to change specific weights without loading the model into a framework, re-exporting, or re-quantizing the whole file. You describe the edit in a JSON plan, and only the bytes of the tensors it names change. Secant still writes a complete temporary copy of the file and renames it into place.

### Write a plan by hand

A plan is a list of edits. Two ops are practical to write by hand.

`set-value` writes exact values. This plan zeroes embedding rows 7 and 8, and sets two single entries of a norm vector to `0`:

```json
{
  "schema": "secant.wsp.plan.v1",
  "profile": "manual",
  "calibration": {"mode": "manual"},
  "edits": [
    {"id": "zero_tokens", "op": "set-value",
     "tensor": "model.embed_tokens.weight",
     "token_rows": [7, 8], "semantics": ["zero"]},
    {"id": "norm_entries", "op": "set-value",
     "tensor": "model.norm.weight",
     "set_indices": [0, 5], "semantics": ["zero"]}
  ]
}
```

- `token_rows` selects whole rows of a 2-D tensor. `set_indices` selects flat element positions. With neither, the whole tensor gets one value.
- The value comes from exactly one of `semantics` (`zero`, `nan`, `+inf`, `-inf`, `min`, `max`), `set_bits` (raw bit patterns for the tensor's dtype), or `set_ints` (for `I32`/`I64` tensors). A list shorter than the selection repeats.

`rank1-columns` adds a scaled direction to chosen input columns: for each `cols[i]`, column `cols[i]` of the weight matrix gets `coeffs[i] * direction` added to it. `direction` must have the tensor's output width; `secant read --json` reports it as `logical_out` for each tensor.

```json
{"id": "nudge", "op": "rank1-columns",
 "tensor": "model.layers.15.mlp.down_proj.weight",
 "direction": [0.01, -0.02, "... one value per output row ..."],
 "cols": [0, 1, 2, 3], "coeffs": [0.5, 0.5, 0.5, 0.5]}
```

Plans written by `secant compose` use the same format, with directions and sizes computed from captured activations. The [quickstart](quickstart.md) walks through that path.

### Apply and check it

```sh
secant patch --base model.safetensors --plan plan.json --out model-edited.safetensors --json > patch.json
secant verify-patch --base model.safetensors --patched model-edited.safetensors \
  --expect-changed model.embed_tokens.weight,model.norm.weight
```

- `patch` applies the edits, checks that the header and every tensor outside the plan are byte-identical to the base, and only then publishes the result.
- The `patch` receipt holds `base_sha256`, `out_sha256`, and the number of entries each edit changed.
- `verify-patch` repeats the identity check on its own. It exits `1` if any tensor outside `--expect-changed` differs, or if a tensor listed in `--expect-changed` is unchanged.

`patch` has two output modes; use one or the other:

- `--out PATH` writes a copy. The base is not modified. An existing file at `PATH` is replaced (a path that resolves to the base is refused).
- `--in-place` (without `--out`) edits the base at its own path.

In both modes Secant writes the verified result to a temporary file in the destination folder and renames it into place, and refuses to publish if the base changed on disk during the run.

### Patch Q8_0 GGUF files

```sh
secant quant patch --base model-Q8_0.gguf --plan plan.json --out model-Q8_0-edited.gguf --json
```

- `quant patch` applies `rank1-columns` edits to `Q8_0` tensors.
- It decodes only the 34-byte blocks the edit touches, applies the change, and re-encodes them; every other block stays byte-identical.
- The receipt reports blocks touched and the largest re-quantization error.
- `--out PATH` and `--in-place` behave as for `patch`.

### Supported types and limits

- `secant patch` handles `F32`, `F16`, `BF16`, `F64`, `I32`, and `I64` tensors in SafeTensors and GGUF. `secant quant patch` handles `Q8_0`. `Q4_K` and other K-quants are refused, because a K-quant superblock shares scales across 256 weights; see [quantized surgery](quantized-surgery.md).
- The patcher holds the file in memory, about twice its size. For sharded checkpoints, patch the shard that holds the tensor.
- A passing `verify-patch` proves which bytes changed. Whether the model still behaves well needs an evaluation.

(recipe-5-fine-tune-and-export-in-ten-lines)=
## Recipe 5: Fine-tune and export in ten lines

Use this to train a LoRA adapter on one `torch.nn.Linear` while keeping chosen output directions fixed, then export a standard layer. Install the Python package first:

```sh
python3 -m pip install -e './python[torch]'
```

The ten lines expect these inputs:

- `linear_layer`: an existing `torch.nn.Linear`.
- `protected_dirs`: protected output directions, with shape `[k, out_features]`. Choosing good directions takes model-specific evidence; random directions are useful only as a numerical smoke test.
- `inputs` and `targets`: training tensors.

With `torch` imported, these ten lines train one step and export a standard layer:

```python
from secant.nn import ProjectThenHealLinear
locked = ProjectThenHealLinear.from_linear(linear_layer, rank=4, directions=protected_dirs)
optimizer = torch.optim.AdamW([p for p in locked.parameters() if p.requires_grad], lr=1e-3)
optimizer.zero_grad()
loss = (locked(inputs) - targets).square().mean()
loss.backward()
optimizer.step()
assert max(locked.leakage(), locked.merged_leakage()) < 1e-6
exported = torch.nn.Linear(locked.in_features, locked.out_features, bias=locked.bias is not None).to(locked.weight)
exported.load_state_dict({"weight": locked.merge_into(), **({"bias": locked.bias.detach()} if locked.bias is not None else {})})
```

In a real training loop, swap the selected layer for `locked` before training and for `exported` afterwards. Freeze other layers if they also need to stay fixed. The exported layer is an ordinary `nn.Linear` with no adapter, so inference costs the same as before.

What the checks mean:

- `leakage()` measures the adapter; `merged_leakage()` measures the merged weight difference.
- The `1e-6` threshold is a float32 tolerance chosen for this example. Run in float32 or float64 outside autocast when you rely on it, because lower precision weakens the lock.

The [full guide](PYTORCH-10-LINE-HEALING-GUIDE.md) has a runnable example and explains how to choose directions.

(recipe-6-verify-a-quantized-export)=
## Recipe 6: Verify a quantized export

After exporting a base and a healed checkpoint to the same layout and quantization format, check that the stored difference stays out of the protected directions:

```sh
verify_dir=$(mktemp -d)
base=base-q8_0.gguf
healed=healed-q8_0.gguf
vectors=protected.npy
secant_bin=$(command -v secant)
shasum -a 256 "$base" "$healed" "$vectors" "$secant_bin" > "$verify_dir/inputs.sha256"
secant verify-subspace --base "$base" --healed "$healed" \
  --vectors "$vectors" --tensors blk.0.ffn_down.weight \
  --tol 1e-5 --json > "$verify_dir/verification.json"
verify_exit=$?
shasum -a 256 -c "$verify_dir/inputs.sha256"
printf 'verification exit = %s; evidence = %s\n' "$verify_exit" "$verify_dir"
```

Inputs:

- The same command accepts `Q4_K` files.
- Use the tensor names `inspect` reports. `--tensors` takes a comma-separated list; globs are not expanded.
- Directions must match each tensor's output width, and `--vectors` takes one `.npy` file or a directory.

Reading the result:

- The check computes the largest protected-direction component of `W_healed - W_base` across the selected tensors. The default `--tol` is `1e-5`.
- Exit `0` means every selected tensor passed, `1` means leakage exceeded the tolerance, and `2` means the result could not be determined.
- Also read `changed_tensors_not_checked` in the JSON receipt: it lists changed tensors you did not select.

```{warning}
Quantization can add leakage back even when the float adapter was locked. Pick the tolerance before looking at results, keep a base-versus-identical-copy control, and compare with the float export to separate training drift from rounding.
```

(recipe-7-test-a-scanner-with-synthetic-fixtures)=
## Recipe 7: Test a scanner with synthetic fixtures

Use known-bad files to check that a scanner, Secant or your own, catches what it claims to. These are small numerical fixtures. They are scanner inputs, and they do not exercise any runtime.

### Run the nine-check test drive

```sh
# 1. Nine checks, including clean controls, repair, and a planted rank-one edit
python3 examples/test-drive/test_drive.py
```

Add `--work-dir` with a new directory to `test_drive.py` to keep its files and receipts.

### Scan and repair the 24-format GGUF fixture (`class5`)

```sh
# 2. One deterministic GGUF fixture covering all 24 reviewed quantized scale formats (`class5`)
c5_dir=$(mktemp -d)
secant probe --class class5 --format gguf \
  --out-dir "$c5_dir/fixtures" --receipt "$c5_dir/probe.json" --attempt-id scanner-c5
secant sanitize --model "$c5_dir/fixtures/class5-quant-scales.gguf" --dry-run \
  --receipt "$c5_dir/scan.json" --sarif "$c5_dir/scan.sarif" --attempt-id scanner-c5
# Expect exit 1 with 59 findings (30 quant_scale_nan + 29 quant_scale_inf across 24 tensors / 71 blocks)
secant sanitize --model "$c5_dir/fixtures/class5-quant-scales.gguf" --clamp-nonfinite \
  --out "$c5_dir/fixed.gguf" --receipt "$c5_dir/fix.json" --sarif "$c5_dir/fix.sarif" --attempt-id scanner-c5-fix
# Expect exit 0, status="remediated", 0 findings remaining
```

- `secant probe --class all` generates `class1` through `class4`; request `class5` explicitly with `--format gguf` (or `--format both`).
- The generated `class5-quant-scales.gguf` file is byte-deterministic: `8,128` bytes, SHA-256 `7af1ef9437b10194f299293e5528fd05ec62ce203d06553082851df7775c6e82`.
- The repaired copy has SHA-256 `9712c61401dd60afa3ea2dc52c9d7d89d55bac249200f73e082d86aa8f4bb8ed`.

### Build the benign-FPR and positive-control corpus

```sh
# 3. Larger benign-FPR + positive-control corpus (F32, F16, BF16, Q8_0, Q4_K)
cargo build --release -p secant-core --example benign_fpr_fixtures
fixture_dir=$(mktemp -d)
target/release/examples/benign_fpr_fixtures "$fixture_dir/suite" scanner-check
```

The generated `suite/manifest.json` from `benign_fpr_fixtures` lists each file, its SHA-256, its role, and the expected finding. Keep clean and altered files apart when counting false positives and detections, and count each file once.

### What each fixture should trigger

| Condition | Where it is covered | Expected report |
| --- | --- | --- |
| NaN or Inf weights | Test-drive router case (`class1`) | A non-finite finding and exit `1` |
| Zero or below-floor divisor scale | Rust tests and generated fixture | A divisor-scale finding |
| Non-finite scale in all 24 GGUF block formats | `class5` probe and 24-format benchmark | `quant_scale_nan` or `quant_scale_inf` |
| Out-of-range MoE expert IDs | Test-drive routing case (`class4`) | Routing findings with the expected bounds |
| Rank-one edit | Test-drive case 9 | The edited layer ranks first |

Details per row:

- **Divisor scale:** covered by the `quant_sanitize_cli` Rust tests and the generated `positive-divisor_subnormal` fixture. `--clamp-nonfinite` does not repair a finite zero.
- **GGUF block formats:** the 24 formats are `Q4_0`..`Q8_1`, `Q2_K`..`Q8_K`, `IQ1_S`..`IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, and `MXFP4`. They are covered by `secant probe --class class5 --format gguf` and `scripts/bench_gguf_quant_coverage.py`. In SARIF the findings appear as `SECANT-B3-2A-QUANT-SCALE-NAN` / `INF`. Zero and finite subnormal multiplier scales pass by default.
- **MoE expert IDs:** the test-drive routing case runs with `--num-experts 8`.
- **Rank-one edit:** the edited layer ranks first, and the `--reference` difference sits in one direction.

### Compare with `llama.cpp --check-tensors` on all 24 formats

`scripts/bench_gguf_quant_coverage.py` generates 83 loadable 1-layer GGUF v3 checkpoints across all 24 reviewed formats, runs `secant sanitize --dry-run --json --sarif`, and seals a `SHA256SUMS` manifest alongside `summary.json` and `summary.md`. The 83 checkpoints are:

- `24` clean controls.
- `30` planted NaN scale headers.
- `29` planted Inf scale headers. `MXFP4` E8M0 has `0xFF` NaN and no Inf encoding.

Pass `--llama-cli` to run `llama.cpp`'s `llama-cli --check-tensors` side by side on the identical files:

```sh
cargo build --release --locked -p secant-cli
python3 scripts/bench_gguf_quant_coverage.py \
  --run-dir bench-24fmt-run \
  --binary target/release/secant \
  --llama-cli /path/to/llama-cli
```

- Omit `--llama-cli` to run the Secant-only 83-case coverage and SARIF check.
- Pass `--formats Q4_K,Q8_K,IQ1_M,MXFP4` to test a subset.

Measured result on Linux x86_64 against CPU `llama-cli --check-tensors`:

- Both tools agreed on 100% of the 22 inference-loadable formats (`22/22` clean, `28/28` NaN, `27/27` Inf).
- `secant sanitize` also validated two formats safely on disk: `Q8_1` (`ggml_validate_row_data` reports `invalid type 9`) and `Q8_K` (an intermediate dot-product format that segfaults `llama-cli` during clean inference).
- Mean wall time was `16.45 ms` for `secant sanitize` vs `219.79 ms` for `llama-cli --check-tensors`.

### Run the benign-FPR benchmark

For a repeatable benign-FPR benchmark with retained receipts across the 105-configuration matrix (100 synthetic, 5 retained):

```sh
cargo build --release --locked -p secant-cli -p secant-core --bins --examples
python3 scripts/bench_benign_fpr.py --run-dir data/benign_fpr_v030/my-scanner-check
```

- Use a new run directory.
- The runner hashes inputs and binaries before and after each scan and records controls, incomplete checks, and repeats.
- The [retained benchmark](benchmarks/benign-fpr-v0.3.0.md) explains the denominator and the cross-platform comparison.

Verify the retained benchmark files from the repository root (the JSON's SHA-256 is `a6ff00d93a56bbab41610c0011d59861cc2ec553284e644c9c2b90470cca08fb`):

```sh
shasum -a 256 -c docs/benchmarks/SHA256SUMS
```

When testing your own scanner, keep its version and raw output, and report unsupported cases separately from passes.
