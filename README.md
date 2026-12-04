<div align="center">

<img src="docs/assets/secant-logo.svg" alt="Secant Logo" width="84" height="84" />

# Secant

**Scan, diff, and patch `.safetensors` and `.gguf` model files on disk.**

[![Documentation](https://img.shields.io/badge/Docs-professor--moody.github.io%2Fsecant-0A66C2?style=flat-square)](https://professor-moody.github.io/secant/)
[![Technical Paper](https://img.shields.io/badge/Paper-MyST_%2F_Quarto-8A2BE2?style=flat-square)](https://professor-moody.github.io/secant/paper)
[![Blog Series](https://img.shields.io/badge/Blog_Series-m00dy.sh-12704f?style=flat-square)](https://m00dy.sh/notes/sparks-to-secant-weight-space-programming-series)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange?style=flat-square)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square)](https://www.python.org/)

[Recipes](docs/RECIPES.md) · [Quickstart](docs/quickstart.md) · [Test drive](examples/test-drive/README.md) · [PyTorch guide](docs/PYTORCH-10-LINE-HEALING-GUIDE.md) · [Technical paper](docs/PAPER.md)

</div>

Secant is a single Rust CLI that reads `.safetensors` and `.gguf` files directly. It needs no Python and no GPU, and nothing is loaded into PyTorch, llama.cpp, or vLLM.

```sh
cargo install --git https://github.com/professor-moody/secant --locked secant-cli
# or, from a local clone:
cargo install --path crates/secant-cli
```

Secant does three separate jobs. Each has its own commands, its own receipts, and its own limits.

| Function | Commands | Question it answers |
| --- | --- | --- |
| [1. Pre-load value hygiene and parser safety](#1-pre-load-value-hygiene-and-parser-safety) | `sanitize`, `probe`, `scan-sinks`, `inspect` | Is this file safe to hand to a loader? |
| [2. Diff-aware weight forensics](#2-diff-aware-weight-forensics) | `read --reference`, `audit-trojan`, `fetch-tensor` | What changed relative to a trusted base, and which tokens does the change move? |
| [3. Byte-exact weight surgery and subspace healing](#3-byte-exact-weight-surgery-and-subspace-healing) | `compose`, `patch [--in-place]`, `verify-patch`, `heal`, `verify-subspace`, `quant` | How do I edit weights on disk and prove nothing else changed? |

## Exit codes

Exit `0` means passed and `1` means a gate failed. Exit `2` means a usage error, I/O error, unsupported input, or incomplete check, with one exception: `patch` reports a base file it cannot open or read as a failed gate (`1`).

| Exit | `sanitize`, `verify-patch`, `verify-subspace`, `quant patch` | Next step |
| --- | --- | --- |
| `0` | Passed, or a repaired copy passed its rescan | Keep the receipt |
| `1` | Findings remain, or a verification failed | Read the findings before loading the file |
| `2` | Bad usage, I/O error, unsupported input, or an incomplete check | Treat the result as unknown and rerun |

`patch` treats every failure to apply the plan as a failed gate:

| Exit | `patch` | Next step |
| --- | --- | --- |
| `0` | The edited file was written and passed its byte-identity check | Keep the receipt |
| `1` | The plan could not be applied, including a missing or unreadable base file or a failed identity check; nothing was published | Fix the input and rerun |
| `2` | Bad usage, or the plan file could not be read or parsed | Fix the command or the plan |

`read` and `audit-trojan` are reports with no gate. They exit `0` whenever they finish and `2` on usage or I/O errors.

`sanitize` and `fetch-tensor` refuse a receipt or output path that already exists. Copy-mode `patch --out` writes a temporary file and renames it over the output path, replacing any file already there.

## 1. Pre-load value hygiene and parser safety

```sh
secant sanitize --model model.gguf --receipt scan.json --attempt-id pre-load
```

On CPU, with no inference, `sanitize` checks for:

- `NaN` and `Inf` weights, and finite values above `--max-abs` (default `1e4`)
- bad scale headers in 24 GGUF block formats (`Q4_0` to `Q8_1`, `Q2_K` to `Q8_K`, `IQ1_S` to `IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, and `MXFP4`)
- zero or tiny divisor scales such as `k_scale`, `*scale_inv` and NVFP4 `*_global_scale`, and zero `rope_freqs` entries
- MoE expert indices outside the expert count (pass `--num-experts N`)
- token IDs in `config.json` (including nested `text_config`, `llm_config`, `language_config`), `generation_config.json`, `tokenizer_config.json` (`added_tokens_decoder`) and `tokenizer.json` (`added_tokens`) that point past the vocabulary or the embedding rows, and impossible structural counts such as `num_hidden_layers <= 0`

Integer and packed SafeTensors payloads (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) are extent-checked and passed through, so the float scales beside them in W8A8, NVFP4, EXL3, MLX and GPTQ/AWQ exports are still scanned. Tensors whose legitimate values exceed `--max-abs` keep their NaN/Inf checks but skip the magnitude bound: `rope_freqs` (llama.cpp writes `1e30` to disable rotation), NVFP4 `*_global_scale` divisors (`448 * 6 / amax`), SSM state parameters (`A_log`, `D`, `dt_bias`, `ssm_a`, `ssm_d`, `ssm_dt.bias`) and BatchNorm `running_var` (negative variances are findings). Static attention-mask buffers (a one-element `*.masked_bias`, square `*.attn.bias`) may hold `-Inf` or large negative fill. Each exemption is counted in the receipt's `info` map. A GGUF with `general.type = "imatrix"` holds activation statistics, not weights, and is refused with exit `2`.

The JSON receipt lists every finding with counts and examples. Pass `--sarif scan.sarif` (or `sarif-out` in `action.yml`) to also write a SARIF 2.1.0 report for GitHub Code Scanning (`github/codeql-action/upload-sarif@v3`); SARIF reflects the post-repair rescan against `--out` only when a clean repaired copy is published, and otherwise reports the untouched input file's findings.

To write a repaired copy, add a repair flag and an output path. The copy is published only if it passes a rescan:

```sh
secant sanitize --model model.gguf --clamp-nonfinite --out model-fixed.gguf \
  --receipt fix.json --attempt-id repair
```

`probe` writes header-valid boundary-value fixtures (NaN rows, extreme scales, out-of-range routing ids, all 24 GGUF scale formats with `--class class5`) for testing a loader or another scanner. `scan-sinks` searches C, C++, CUDA and Rust sources for code paths where a weight value reaches an index, a division or an abort. `inspect` prints the architecture, dtype layout and payload offsets of a file.

## 2. Diff-aware weight forensics

Got a community fine-tune, merge, or re-quantized file? Compare it with the official base and see which tensors changed.

```sh
secant read --model finetune.safetensors --reference base.safetensors \
  --top-k-singular 1 --top-cols 1 --json \
  | jq -r '.tensors[] | select(.status != "ok" or .frobenius != 0) | [.name, .status, .frobenius] | @tsv'
```

Each tensor is compared with the same-named tensor in the base, and every statistic describes `Delta W = W - W_ref`. Tensors that match the base are filtered out above; tensors the base does not have are listed as skipped. Each compared tensor also reports the shape of its change:

- `reference_diff.nonzero_columns`: a k-column edit reads exactly k.
- `reference_diff.rank_profile.stable_rank` (`||Delta W||_F^2 / sigma_1^2`) and `energy_top_k`: a rank-1 edit sits near 1, and a rank-r LoRA merge reaches energy near 1 at k = r. A full fine-tune often spreads further, but training every parameter sets no lower bound on the rank of one tensor's update. Pass `--top-k-singular 16` to resolve ranks up to 16. When `sigma_1` does not converge, `rank_profile.status` is `unresolved` and the stable rank and energy ranks are omitted.

To rank the changes and see which vocabulary tokens the biggest change pushes toward:

```sh
secant audit-trojan --model finetune.safetensors --reference base.safetensors \
  --vocab-tensor lm_head.weight
```

```text
  TENSOR (DELTA W)                     ||DW||/||W_REF||  SIGMA_1     SIGMA_1^2/||DW||^2  STABLE RANK  NONZERO COLS  CENTERED COS SPIKE  PROMOTED TOKENS OF DW u_1
  model.layers.1.mlp.down_proj.weight  7.8112e-1         1.414214e0  1.0000              1.000        8/128         2.63                22(5.373e-2) 45(5.217e-2) ...
  model.layers.0.mlp.down_proj.weight  0.0000e0          identical   n/a                 n/a          0/128         n/a
  model.layers.2.mlp.down_proj.weight  0.0000e0          identical   n/a                 n/a          0/128         n/a
```

That output is from the [test drive](examples/test-drive/README.md): a rank-one edit on 8 columns of layer 1 shows up as the only changed layer, with all of its change in one direction (`1.0000`, stable rank `1.000`). The tiny test-drive vocabulary carries no token structure, so its centered-cosine spike is small. Use the tensor names your file actually has; `secant inspect` lists them.

The vocabulary readout projects the leading output direction `u_1` of `Delta W` through the unembedding. The raw scores `E u_1` scale with each token row's norm and with the embedding's shared mean direction, which differ between model families. `vocab_projection.centered_cosine` removes both: rows are centered on the mean vocabulary row and scaled to unit length, the mean direction is removed from `u_1`, and the cosines are z-scored. Its `spike` does not depend on row norms or the shared mean direction, so it is more comparable across families than `raw_spike`, which is kept beside it. The maximum z-score still grows with vocabulary size and depends on the shape of the score distribution, so compare spikes between vocabularies of similar size. When the edited file holds only the changed tensors, pass `--vocab-model base.safetensors` to read the unembedding from the base.

`fetch-tensor` downloads one tensor from a pinned Hugging Face revision with HTTP range requests, so a single layer can be diffed without the full checkpoint.

## 3. Byte-exact weight surgery and subspace healing

Describe the edit in a small JSON plan, then apply it. This one zeroes the embedding row for token 7:

```json
{
  "schema": "secant.wsp.plan.v1",
  "profile": "manual",
  "calibration": {"mode": "manual"},
  "edits": [
    {"id": "zero_token_7", "op": "set-value",
     "tensor": "model.embed_tokens.weight",
     "token_rows": [7], "semantics": ["zero"]}
  ]
}
```

```sh
secant patch --base model.safetensors --plan zero-row.json --in-place --json > patch-receipt.json
```

Only the bytes of the named tensors change. Before the file is replaced, Secant checks that the header and every other tensor are byte-identical to the original. The receipt records the SHA-256 before (`base_sha256`) and after (`out_sha256`). Drop `--in-place` and pass `--out new.safetensors` to write a copy instead. `verify-patch` repeats the identity check on any pair of files.

`secant patch` handles F32, F16, BF16, and F64 weights (and I32/I64 tables) in both formats. Plans can also add a rank-one update to chosen columns (`rank1-columns`); `compose` orthogonalizes directions and calibrates such a plan. For `Q8_0` GGUF files, `secant quant patch` applies `rank1-columns` edits and re-encodes only the 34-byte blocks the edit touches. [Recipe 4](docs/RECIPES.md#recipe-4-patch-weights-on-disk) covers both.

`heal` locks a LoRA's `B` matrices out of chosen output directions, and `verify-subspace` checks that a healed model's weight difference stays orthogonal to them. The same lock is available during training as an optional Python layer: `ProjectThenHealLinear` wraps an `nn.Linear` so a LoRA adapter cannot write into the protected directions, even under AdamW, and merges into a plain `nn.Linear` afterwards. The lock is exact up to the rounding of the layer's dtype: the `1e-6` bound below holds for float32 and float64 layers, while a BF16 or F16 layer leaks about `1e-3` relative after the final cast.

```python
from secant.nn import ProjectThenHealLinear
locked = ProjectThenHealLinear.from_linear(linear_layer, rank=4, directions=protected_dirs)
optimizer = torch.optim.AdamW([p for p in locked.parameters() if p.requires_grad], lr=1e-3)
# ... train as usual ...
assert max(locked.leakage(), locked.merged_leakage()) < 1e-6
```

Install with `python3 -m pip install -e './python[torch]'`. The [PyTorch guide](docs/PYTORCH-10-LINE-HEALING-GUIDE.md) has a complete runnable example.

## Try it in 30 seconds

```sh
python3 examples/test-drive/test_drive.py
```

This builds tiny SafeTensors and GGUF files, runs nine checks (clean files, broken values, a repair, and a planted rank-one edit found with `--reference`), and prints `RESULT: 9/9`. No model download, GPU, or Python packages are needed. The first run builds the CLI, which needs Rust and can take a few minutes. Add `--work-dir demo` to keep the files, then follow the [quickstart](docs/quickstart.md#try-the-four-jobs-on-demo-files) to run each command on them.

To exercise all 24 GGUF scale formats directly, generate a deterministic `class5` fixture or run the `llama.cpp --check-tensors` differential benchmark:

```sh
secant probe --class class5 --format gguf --out-dir c5 --receipt c5-probe.json --attempt-id demo
python3 scripts/bench_gguf_quant_coverage.py --run-dir bench-24fmt --binary target/release/secant
```

Pass `--llama-cli /path/to/llama-cli` to `bench_gguf_quant_coverage.py` to compare `secant sanitize` side by side against `llama.cpp --check-tensors` across all 83 generated cases.

## Recipes

| You want to | Recipe |
| --- | --- |
| See which tensors a fine-tune, merge, or quant changed | [1. Diff against a base model](docs/RECIPES.md#recipe-1-diff-against-a-base-model) |
| Scan a Hugging Face download before vLLM or llama.cpp loads it | [2. Scan a downloaded model](docs/RECIPES.md#recipe-2-scan-a-downloaded-model) |
| Repair broken scales or values into a hash-checked copy | [3. Repair a copy](docs/RECIPES.md#recipe-3-repair-a-copy-and-verify-its-hashes) |
| Edit a few weights without re-exporting the model | [4. Patch weights on disk](docs/RECIPES.md#recipe-4-patch-weights-on-disk) |
| Train a LoRA that cannot touch protected directions | [5. Fine-tune and export in ten lines](docs/RECIPES.md#recipe-5-fine-tune-and-export-in-ten-lines) |
| Check a Q8_0 or Q4_K export kept those directions | [6. Verify a quantized export](docs/RECIPES.md#recipe-6-verify-a-quantized-export) |
| Test a model-file scanner across all 24 GGUF formats and `llama.cpp` | [7. Test a scanner](docs/RECIPES.md#recipe-7-test-a-scanner-with-synthetic-fixtures) |

## Scope

- **A clean scan covers the listed checks.** It will not find a behavioral backdoor hidden in normal-looking weights; that is what the diff in function 2 is for. On 105 benign test configurations (100 synthetic, 5 retained) the scanner raised no false positives on either test host ([benign FPR benchmark](docs/benchmarks/benign-fpr-v0.3.0.md)). Across all 24 reviewed GGUF block formats, the differential suite ([payload checks](docs/payload-security.md#quantized-scale-headers-24-gguf-standard-k-quant-iq-ternary-and-mxfp4-formats)) verified 24/24 clean controls, 30/30 planted NaN headers, and 29/29 planted Inf headers against `llama.cpp --check-tensors`.
- **Diffing needs a trusted base with the same tensor names and shapes.** Without one, `audit-trojan` can only flag edits large enough to stand out from the layer's own structure; the [paper](docs/PAPER.md) measures that threshold. A quantized file compared with a full-precision base shows small rounding changes everywhere, so look for tensors that changed much more than their neighbors. The forensic statistics are leads: no threshold on them has been calibrated as a backdoor detector.
- **Patching supports float tensors and `Q8_0` blocks.** `Q4_K` files can be read, diffed, scanned, and verified, but not patched. The other 22 reviewed GGUF block formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_1`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`) are checked by `sanitize` only. The patcher holds the file in memory (about twice its size), so patch sharded checkpoints one shard at a time. `--in-place` writes a verified temporary file in the same folder and renames it over the original, so it needs free disk space equal to the file.
- **The LoRA lock covers the wrapped layers and the directions you pass in.** Measure leakage again after merging or quantizing.

## More

- [Quickstart](docs/quickstart.md): install, the four jobs on demo files, and the full edit workflow on a 1.7B checkpoint with terminal recordings.
- [CLI, Python, and C reference](docs/cli-and-python-reference.md): every command, flag, exit code, and receipt field.
- [Payload checks](docs/payload-security.md): the exact rules `sanitize` applies.
- [Quantized surgery](docs/quantized-surgery.md): how Q8_0 block edits work and why Q4_K patching is refused.
- [Paper](docs/PAPER.md): derivations, experiments on checkpoints from 0.8B to 72.7B parameters, and their limits.

<p align="center">
  <img src="docs/assets/secant-patch.gif" alt="secant patch terminal recording" width="49%" />
  <img src="docs/assets/secant-probe.gif" alt="secant probe terminal recording" width="49%" />
</p>

## Citation

```bibtex
@software{keys2026secant,
  title   = {Secant: Deterministic Weight-Space Programming, In-Place Quantized Block Surgery, and Subspace-Locked LoRA},
  author  = {Keys, Nathan},
  year    = {2026},
  url     = {https://github.com/professor-moody/secant}
}
```
