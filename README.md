<div align="center">

<img src="docs/assets/secant-logo.svg" alt="Secant Logo" width="84" height="84" />

# Secant

**Scan, diff, and patch `.safetensors` and `.gguf` model files directly on disk.**

[![Documentation](https://img.shields.io/badge/Docs-professor--moody.github.io%2Fsecant-0A66C2?style=flat-square)](https://professor-moody.github.io/secant/)
[![Technical Paper](https://img.shields.io/badge/Paper-Full_Technical_Paper-8A2BE2?style=flat-square)](https://professor-moody.github.io/secant/paper)
[![Blog Series](https://img.shields.io/badge/Blog_Series-m00dy.sh-12704f?style=flat-square)](https://m00dy.sh/notes/sparks-to-secant-weight-space-programming-series)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-orange?style=flat-square)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square)](https://www.python.org/)

[Docs](https://professor-moody.github.io/secant/) · [Quickstart](https://professor-moody.github.io/secant/quickstart) · [Recipes](https://professor-moody.github.io/secant/recipes) · [CLI & Python Reference](https://professor-moody.github.io/secant/cli-and-python-reference) · [Paper](https://professor-moody.github.io/secant/paper)

</div>

Secant is a standalone Rust CLI (no Python, no GPU) for auditing, diffing, and editing `.safetensors` and `.gguf` checkpoints on disk without loading them into PyTorch, `llama.cpp`, or `vLLM`.

```sh
cargo install --git https://github.com/professor-moody/secant --locked secant-cli
```

This builds `main`; add `--tag v0.3.0` for the latest release. Changes since that tag are listed under `[Unreleased]` in `CHANGELOG.md`.

## What it does

| Job | Commands | Docs |
| --- | --- | --- |
| **1. Scan before loading** | `sanitize`, `probe`, `scan-sinks`, `inspect` | [Payload checks](https://professor-moody.github.io/secant/payload-security) · [Recipe 2](https://professor-moody.github.io/secant/recipes#recipe-2-scan-a-downloaded-model) |
| **2. Diff against a base or audit a LoRA adapter** | `read --reference`, `audit-trojan`, `fetch-tensor` | [Recipe 1](https://professor-moody.github.io/secant/recipes#recipe-1-diff-against-a-base-model) · [CLI reference](https://professor-moody.github.io/secant/cli-and-python-reference) |
| **3. Patch weights directly on disk** | `compose`, `patch`, `verify-patch`, `quant patch` | [Recipe 4](https://professor-moody.github.io/secant/recipes#recipe-4-patch-weights-on-disk) · [Quantized surgery](https://professor-moody.github.io/secant/quantized-surgery) |
| **4. Lock LoRA fine-tuning out of chosen directions** | Python `ProjectThenHealLinear`; `heal`, `verify-subspace` | [PyTorch guide](https://professor-moody.github.io/secant/pytorch-10-line-healing-guide) · [Recipe 5](https://professor-moody.github.io/secant/recipes#recipe-5-fine-tune-and-export-in-ten-lines) |

```sh
# 1. Scan a checkpoint before loading (exit 0 pass, 1 findings, 2 usage/IO/unsupported)
secant sanitize --model model.gguf --receipt scan.json --attempt-id pre-load

# 2a. Diff a merged fine-tune against its base
secant audit-trojan --model finetune.safetensors --reference base.safetensors --vocab-tensor lm_head.weight

# 2b. Audit a raw PEFT LoRA adapter; the vocabulary comes from the base
secant audit-trojan --model adapter_model.safetensors --vocab-tensor lm_head.weight --vocab-model base.safetensors

# 3. Patch a copy on disk with SHA-256 proof that untouched tensors match
secant patch --base model.safetensors --plan edit.json --out edited.safetensors --json > patch-receipt.json
```

Job 4 is a PyTorch layer (`pip install -e './python[torch]'` from a clone). It wraps an `nn.Linear` so LoRA updates cannot write into the directions you protect:

```python
from secant.nn import ProjectThenHealLinear
locked = ProjectThenHealLinear.from_linear(linear_layer, rank=4, directions=protected_dirs)
```

## Try it in 30 seconds

From a clone of this repository:

```sh
python3 examples/test-drive/test_drive.py
```

Runs 9 offline checks on tiny generated SafeTensors and GGUF fixtures with no model download or GPU required. The script uses `secant` from `SECANT_BIN`, the repository build, or `PATH`, and builds it with Cargo if none is found.

<p align="center">
  <img src="docs/assets/secant-patch.gif" alt="secant patch terminal recording" width="49%" />
  <img src="docs/assets/secant-probe.gif" alt="secant probe terminal recording" width="49%" />
</p>

## Documentation

Full guides, recipes, CLI/C-ABI reference, and technical paper live at **[professor-moody.github.io/secant](https://professor-moody.github.io/secant/)**:

- [Start Here](https://professor-moody.github.io/secant/) -- overview and quick install
- [Quickstart](https://professor-moody.github.io/secant/quickstart) -- demo walkthrough and full 1.7B edit workflow
- [Practical Recipes](https://professor-moody.github.io/secant/recipes) -- 7 copy-paste recipes (diff, scan, repair, patch, locked LoRA, quantized export, benchmark)
- [PyTorch 10-Line Healing Guide](https://professor-moody.github.io/secant/pytorch-10-line-healing-guide) -- subspace-locked LoRA training (`ProjectThenHealLinear`)
- [CLI, Python & C-ABI Reference](https://professor-moody.github.io/secant/cli-and-python-reference) -- all 16 subcommands, exit codes (`0`/`1`/`2`), and receipts
- [Payload Security](https://professor-moody.github.io/secant/payload-security) -- `sanitize` rules across 24 GGUF formats, SafeTensors, and companion configs
- [Quantized Surgery](https://professor-moody.github.io/secant/quantized-surgery) -- block-aligned `Q8_0` patching and why `Q4_K` is refused
- [Technical Paper](https://professor-moody.github.io/secant/paper) -- derivations, multi-model experiments (0.8B--72.7B), and scope limits

## Citation

```bibtex
@software{keys2026secant,
  title   = {Secant: Deterministic Weight-Space Programming, In-Place Quantized Block Surgery, and Subspace-Locked LoRA},
  author  = {Keys, Nathan},
  year    = {2026},
  url     = {https://github.com/professor-moody/secant}
}
```
