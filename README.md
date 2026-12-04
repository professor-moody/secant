<div align="center">

<img src="docs/assets/secant-logo.svg" alt="Secant Logo" width="84" height="84" />

# Secant

**Scan, diff, and patch `.safetensors` and `.gguf` model files directly on disk.**

[![Documentation](https://img.shields.io/badge/Docs-professor--moody.github.io%2Fsecant-0A66C2?style=flat-square)](https://professor-moody.github.io/secant/)
[![Technical Paper](https://img.shields.io/badge/Paper-MyST_%2F_Quarto-8A2BE2?style=flat-square)](https://professor-moody.github.io/secant/paper)
[![Blog Series](https://img.shields.io/badge/Blog_Series-m00dy.sh-12704f?style=flat-square)](https://m00dy.sh/notes/sparks-to-secant-weight-space-programming-series)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange?style=flat-square)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square)](https://www.python.org/)

[Quickstart](docs/quickstart.md) · [Recipes](docs/RECIPES.md) · [CLI & Python Reference](docs/cli-and-python-reference.md) · [Payload Checks](docs/payload-security.md) · [Technical Paper](docs/PAPER.md)

</div>

Secant is a standalone Rust CLI (no Python, no GPU) for auditing, diffing, and editing `.safetensors` and `.gguf` checkpoints on disk without loading them into PyTorch, `llama.cpp`, or `vLLM`.

```sh
cargo install --git https://github.com/professor-moody/secant --locked secant-cli
```

## What it does

| Job | Commands | Docs |
| --- | --- | --- |
| **1. Pre-load hygiene & parser safety** | `sanitize`, `probe`, `scan-sinks`, `inspect` | [Payload checks](docs/payload-security.md) · [Recipe 2](docs/RECIPES.md#recipe-2-scan-a-downloaded-model) |
| **2. Diff-aware weight forensics** | `read --reference`, `audit-trojan`, `fetch-tensor` | [Recipe 1](docs/RECIPES.md#recipe-1-diff-against-a-base-model) · [CLI reference](docs/cli-and-python-reference.md) |
| **3. Byte-exact on-disk patching & subspace healing** | `compose`, `patch`, `verify-patch`, `heal`, `verify-subspace`, `quant` | [Recipe 4](docs/RECIPES.md#recipe-4-patch-weights-on-disk) · [Quantized surgery](docs/quantized-surgery.md) · [PyTorch guide](docs/PYTORCH-10-LINE-HEALING-GUIDE.md) |

```sh
# 1. Scan a checkpoint before loading (exit 0 pass, 1 findings, 2 usage/IO/unsupported)
secant sanitize --model model.gguf --receipt scan.json --attempt-id pre-load

# 2. Diff a fine-tune or LoRA against its base and inspect pushed vocabulary tokens
secant audit-trojan --model finetune.safetensors --reference base.safetensors --vocab-tensor lm_head.weight

# 3. Patch tensor bytes directly on disk with SHA-256 proof that untouched tensors match
secant patch --base model.safetensors --plan edit.json --in-place --json > patch-receipt.json
```

For LoRA training locked out of protected directions (`ProjectThenHealLinear`), install the optional Python package (`pip install -e './python[torch]'`) and see the [10-line PyTorch guide](docs/PYTORCH-10-LINE-HEALING-GUIDE.md).

## Try it in 30 seconds

```sh
python3 examples/test-drive/test_drive.py
```

Runs 9 offline checks on tiny generated SafeTensors and GGUF fixtures (clean controls, broken values, repair, and a planted rank-one edit caught with `--reference`) with no model download or GPU required. See the [test drive guide](examples/test-drive/README.md) and [quickstart](docs/quickstart.md).

<p align="center">
  <img src="docs/assets/secant-patch.gif" alt="secant patch terminal recording" width="49%" />
  <img src="docs/assets/secant-probe.gif" alt="secant probe terminal recording" width="49%" />
</p>

## Documentation

- [Quickstart](docs/quickstart.md) -- install, demo walkthrough, and full 1.7B edit workflow
- [Recipes](docs/RECIPES.md) -- 7 copy-paste recipes (diff, scan, repair, patch, locked LoRA, quantized export, scanner benchmark)
- [CLI, Python, and C Reference](docs/cli-and-python-reference.md) -- all 16 subcommands, exit codes (`0`/`1`/`2`), JSON receipts, and `libsecant` C ABI
- [Payload Checks](docs/payload-security.md) -- exact `sanitize` rules across 24 GGUF block formats, SafeTensors, and companion configs
- [Quantized Surgery](docs/quantized-surgery.md) -- block-aligned `Q8_0` patching and why `Q4_K` patching is refused
- [Technical Paper](docs/PAPER.md) -- derivations, experiments across 0.8B--72.7B checkpoints, and scope limits
- [Changelog](CHANGELOG.md) -- release history and recent additions

## Citation

```bibtex
@software{keys2026secant,
  title   = {Secant: Deterministic Weight-Space Programming, In-Place Quantized Block Surgery, and Subspace-Locked LoRA},
  author  = {Keys, Nathan},
  year    = {2026},
  url     = {https://github.com/professor-moody/secant}
}
```
