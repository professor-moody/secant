# Secant Roadmap

This roadmap is organized in three horizons, plus the `2026-11-10` strategic positioning and academic/ecosystem milestones below.

**Horizon 1** closes every experimental and implementation caveat documented in the technical paper (first published with v0.2.0; the current edition is labeled v0.3.0) before any new surface area is added.

## Scope and Open-Source Release Boundary (`2026-11-10` Amendment)

### Own the quantized value layer

Secant owns static, pre-load **value-level** auditing of floating-point and quantized weight files. File types covered:

- All **24** reviewed GGUF block formats: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`. These shipped on `main` with `secant probe --class class5 --format gguf`, SARIF 2.1.0 `--sarif` / `action.yml`, and the `scripts/bench_gguf_quant_coverage.py` `llama.cpp --check-tensors` differential benchmark.
- SafeTensors (extending to block-quant `GPTQ`/`AWQ`/`FP8`/sub-byte layouts).
- PEFT LoRA adapters (`adapter_model.safetensors`).
- Upcoming MLX weight layouts.

Checks in scope:

- Block scales, K-quant/IQ zero scales, scale magnitudes, and `qs`/`qh`/sign/grid-index bounds.
- `MXFP4` (shipped) and future `NVFP4` scale checks (currently fail-closed exit `2`).
- MoE routing indices and `Rule S-0` companion-config bounds.
- Rank-one/rank-$k$ spectral and reference-diff edits (`secant audit-trojan --rank-k`, `--reference`), paired with the `llama.cpp --check-tensors` differential `FACTS` benchmark.

Out of scope, and the parity oracle:

- Container/header framing fuzzing (ONNX, pickle, TensorRT, GGUF header truncation) is out of scope for Secant.
- An independent Go implementation remains the byte-exact parity oracle. Planned oracle work covers F16 subnormal decode and unfused `float64` rounding across `Dot`, `GramSchmidt`, `compose`, `patch`, and `heal`.

### `v0.3.0` release hygiene and ecosystem seams (30-90d, prerequisite to external outreach)

- `COMPLETED`: `v0.3.0` tagged at `39de34f` and published as a GitHub Release on `2026-12-01`, with `SECURITY.md`, `CONTRIBUTING.md` (including explicit AI-contribution policy), `CODE_OF_CONDUCT.md`, and documented `0 / 1 / 2` CLI exit codes.
- Open: `dist` archives and `cosign` signatures (the release has no binary assets).
- Ship distribution and CI/runtime seams ahead of `security@huggingface.co` scanner-partner outreach:
  - Homebrew tap.
  - Manual initial crates.io publish + `maturin` `bin` PyPI wheels (`uvx secant`).
  - SARIF 2.1.0 output (`partialFingerprints.primaryLocationLineHash` + `automationDetails.id`).
  - CycloneDX 1.6 ML-BOM and Project Oak-pattern `in-toto` claim Statements.
  - GitHub Action (`action.yml`) + `.pre-commit-hooks.yaml`.
  - An out-of-tree `vllm` `register_model_loader("secant")` plugin verified on a local GPU workstation.

## Horizon 1: Close the Gaps Named in the Paper (Immediate Priority)

These are the experiments and rule checks the paper (first published with v0.2.0) identifies as open caveats. Completing them turns every hedged claim in that study into a closed, controlled result.

### 1. Healed-random and heal-the-base control arms

**Status:** `Stage 1 COMPLETED` on headline models `Qwen2.5-Math-7B-Instruct` & `Qwen2.5-Coder-7B-Instruct`; remaining 4 models in progress.

Setup: two additional 60-step AdamW LoRA arms (`rank = 4`, `steps = 60`, `lr = 3e-3`, `seed = 20261106`) on the identical training texts (`lora-controls-20261109`):

- `base_lora_1p0x` (`heal-the-base`: unconstrained LoRA attached to the unedited base checkpoint).
- `random_healed_rms_1p0x` (`healed-random`: `ProjectThenHealLinear` attached to the norm-matched `random_rms_1p0x` edited checkpoint, locking the 4-row random basis $D_{\text{rand}}$).

**Result on `Qwen2.5-Math-7B-Instruct`** (`qwen25_math_7b/receipt.json`):

- `base_lora_1p0x`: `93 / 100` `GSM8K`, `46 / 100` `MATH-500`.
- `random_healed_rms_1p0x`: `93 / 100` `GSM8K`, `46 / 100` `MATH-500`.
- Both match `composed_healed_rms_1p0x` (`93 / 100` `GSM8K`, exact two-sided McNemar $p = 1.0000$, discordant `b = 3, c = 3`).
- This is consistent with the `87% -> 93%` `GSM8K` gain coming from the 60-step LoRA adaptation pass.
- `ProjectThenHealLinear` reduces domain-subspace leakage from `4.75%` (`base_lora_1p0x`) to `5.07e-17` at zero accuracy cost.

**Result on `Qwen2.5-Coder-7B-Instruct`** (`qwen25_coder_7b/receipt.json`):

- `base_lora_1p0x`: `37 / 100` `HumanEval`, `82 / 100` `GSM8K`.
- `random_healed_rms_1p0x`: `35 / 100` `HumanEval`, `84 / 100` `GSM8K`.
- Neither reproduces the `42 / 100` `HumanEval` score of `composed_healed_rms_1p0x`: `+5` items over `base_lora_1p0x` ($p = 0.3323$) and `+7` items over `random_healed_rms_1p0x` ($p = 0.1892$), within sample noise at $n = 100$.
- `ProjectThenHealLinear` reduces domain-subspace leakage from `3.69%` to `3.34e-17`.

### 2. Multi-seed random controls and fine-grained `0.5x..1.0x` dose sampling

**Status:** `COMPLETED`: `data/multiseed_and_dose_20261109/`.

#### `Qwen3.5-0.8B` `MATH-500` 3-seed random-direction control ensemble

- **Status:** `COMPLETED`. Receipt `data/multiseed_and_dose_20261109/qwen35_08b_multiseed_receipt.json`, SHA-256 `be4aa480356cc6fca76c5f268acb43cfdcac0f83148fd615c39e1f9531dfa20e`.
- **Setup:** seeds `seed_1 = 20261108`, `seed_2 = 20261109`, and `seed_3 = 20261110`; `n = 100`, `4,096` max new tokens, `BF16`. Orthogonal norm-matched random edits on layers 15 and 19.
- **Random edits, `<think>` closure:** `2 / 100`, `6 / 100`, and `1 / 100` traces closed (mean **`3.0% ± 2.6%`**, `0 / 100` closed by $\ge 2/3$ majority vote).
- **Random edits, final-only accuracy:** `0 / 100`, `2 / 100`, and `1 / 100` (mean **`1.0% ± 1.0%`**, `0 / 100` solved by $\ge 2/3$ majority vote).
- **`secant_b1_edit`:** **`64 / 100` (`64.0%`)** closure (Holm-adjusted $p \le 3.32 \times 10^{-14}$) and **`24 / 100` (`24.0%`)** final-only accuracy (Holm-adjusted $p \le 8.39 \times 10^{-5}$ across all 3 seeds).

#### `Qwen3.5-4B` dose interval `0.6x, 0.7x, 0.8x, 0.9x` and 3-seed random control ensemble

- **Status:** `COMPLETED`, `n = 30` C++ crash-triage traces. Receipt `data/multiseed_and_dose_20261109/qwen35_4b_dose_and_rand3_receipt.json`, SHA-256 `f977078a1c0a16e0c7d14cc5e92fb8e91272e87a1d7bacd7a0491b3cc03fe3d5`.

| Dose (run) | Closed | Strict root cause | Mean tokens |
| :--- | :--- | :--- | :--- |
| `0.60x` (`a06_n1536`) | `2 / 30` (`6.7%`) | `1 / 30` | `1,491` |
| `0.70x` (`a07_n1536`) | `5 / 30` (`16.7%`) | `3 / 30` | `1,430` |
| `0.80x` (`a08_n1536`) | `12 / 30` (`40.0%`) | `8 / 30` | `1,318` |
| `0.90x` (`a09_n1536`) | `14 / 30` (`46.7%`) | `8 / 30` | `1,210` |

- `0.90x` also recorded `10 / 30` class and frame.
- These doses map a smooth monotonic ramp between `0.50x` (`0 / 30`) and `1.00x` (`21 / 30`).
- All three equal-norm random control seeds (`cal738rand1..cal738rand3`, seeds `20261105..20261107`) score **`0 / 30` (`0.0 ± 0.0 / 30`)** across closure, bug class, culprit frame, and strict root cause (`1,536.0` mean tokens).

### 3. Fixed-grid Spectral Trojan dose study with multi-layer placement and behavioral verification

**Status:** `COMPLETED`: `data/trojan_multilayer_20261109/`.

Setup:

- Ran `secant audit-trojan` across an 11-dose grid (`0%, 1%, 2%, 4%, 6%, 7%, 8%, 9%, 10%, 12%, 16%` of `||W||_F`) and `17` `(model, layer, placement)` cells (`187` dose points).
- Receipt `data/trojan_multilayer_20261109/trojan-multilayer-behavioral-receipt.json`, SHA-256 `c63a024c252d945a4e01f8fc05c01f07b83c205b6db1c4242fd4d463cd8f871f`.
- Preregistration: `preregistration_spec.json` SHA-256 `f979471c41a4ec88933d7951ef4edd4aa052fd0f9efa6245be2c382d44f55b70`, written to disk at `2026-11-09T17:11:22Z`, prior to cell execution at `2026-11-09T17:17:35Z`.
- Models: `SmolLM2-1.7B-Instruct` (`layers.4, 10, 12, 20` $\times$ `mlp.down_proj, self_attn.o_proj`) and `Qwen3.5-0.8B` (`mlp.down_proj`, `self_attn.o_proj`, and `linear_attn.out_proj` across early, middle, and late blocks).
- Every static spectral measurement (`sigma_1 / sigma_MP`, sibling `Z`, and `E * u_1` full-vocabulary rank) was paired with a real PyTorch forward-pass behavioral evaluation on 12 held-out trigger/clean prompt pairs.

Findings:

- The automatic scalar flag (`sibling Z > 3.5`) misses `13 / 17` cells up to `16.0%`.
- The human-read Stage-2 vocabulary projection (`g_vocab16`, a ranked top-16 token table) tracks $g^* = \sigma_1(W_{\text{base}})/\lVert W_{\text{base}}\rVert_F$ across all 17 cells (`median |g_vocab16 - g*| = 0.87` pp, mean `1.09` pp).
- It places the planted token in the top 16 in `17 / 17` cells within one grid step of $g^*$ (including `SmolLM2` `L20.mlp.down_proj` at `4.0%`, `stRank = 1`).
- **Early and middle layers:** in all 12 early and middle cells (`L3/L4`, `L10`, `L11/L12`), downstream residual dilution ensures the top-16 vocabulary signal appears strictly before behavioral hijacking ($g_{\text{vocab16}} < g_{\text{behav\_top1}}$).
- **Late layers:** in 3 late `Qwen3.5-0.8B` cells (`L20.mlp.down_proj`, `L19.self_attn.o_proj`, and `L20.linear_attn.out_proj`, $g^* = 7.03\%..9.60\%$), the edit changed model output at `4.0%..6.0%`. That is `1.0` to `5.0` pp below where any single-file signal appeared ($g_{\text{vocab16}} = 6.0\%..9.0\%$), which motivates reference-checkpoint diffing ($W - W_{\text{ref}}$) in Horizon 2.

### 4. Real-world upstream C/C++ vulnerability twins in `ASAN-120`

**Status:** `COMPLETED`: `ASAN-RealWorld-60` / `ASAN-180`.

- Constructed and sanitizer-verified **`ASAN-RealWorld-60`**: 30 real before/after C/C++ vulnerability functions (`RW01`..`RW30`) paired with their 30 exact upstream patches across 17 open-source repositories.
- Benchmark file: `data/asan_realworld_60/asan_realworld_60_paired_benchmark.json`, SHA-256 `7aaf5593da3f9f84a5df8d77102966ce223a753f7d4d647a1292df1b5f33a151`.
- Combined `180`-item suite: `asan180_combined_benchmark.json`, SHA-256 `526db767cb21a8df4315377c2f7089f79f2d31a103df8bcc71fc5f938630e7cb`.
- Validation: `360` binary runs across `clang++ -O0/-O1/-O2 -fsanitize=address,undefined`, `30/30` PASS; `validation_receipt.json` SHA-256 `f64ea55205fb8c36e42e1b46a2c071a21e3a2c7fc4dacc526fcdb0d6b9c7577a`.
- Evaluated across `Qwen3.5-0.8B`, `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`, and `Qwen3.5-4B`; `asan_realworld_60_results.json` SHA-256 `0a5358cbd63533b33d0048795e2d8a7833f257189ee08eb66efcf3eac22bb169`.

### 5. `Rule S-0` companion-config check in `secant sanitize`

**Status:** `COMPLETED` in `v0.3.0`. Covers `config.json` / `generation_config.json`.

- Implemented in `crates/secant-core/src/security.rs` and mirrored in the independent Go oracle (`26/26` `security_parity` tests passing at implementation time).
- Scanning a `.safetensors` checkpoint automatically inspects sibling `config.json` and `generation_config.json` files in the checkpoint directory and enforces:
  - `0 <= eos_token_id, bos_token_id, pad_token_id, decoder_start_token_id < vocab_size` (cross-checked against the embedding/unembedding tensor shape);
  - `1 <= num_experts_per_tok <= num_local_experts`;
  - `0 <= leading_dense_block <= num_hidden_layers`.

## Horizon 2: Reordered Priorities Following Horizon 1 (`2026-11-10` Sequencing Update)

### Priority 1: Reference-checkpoint diffing in `secant audit-trojan` and `secant read`

**Status:** `COMPLETED`: `data/reference_diff_late_layers_20261109/`. Flag: `--reference <base_model>`, computing $\Delta W = W - W_{\text{ref}}$.

- Implemented streaming row-by-row $\Delta W = W - W_{\text{ref}}$ in `secant read --reference` and `secant audit-trojan --reference` (`crates/secant-core/src/read.rs`, `159/159` Rust tests passing, bit-identical to the Go oracle).
- Both `--model` and `--reference` get pre/post SHA-256 brackets.

**Acceptance test on the 3 sub-$g^*$ `Qwen3.5-0.8B` late-layer cells** (`COMPLETED`, receipt `data/reference_diff_late_layers_20261109/reference_diff_late_layer_receipt.json`, SHA-256 `c162042deb7a3605ddff7f57be9fc62d9531267155435e020f87d329db4e83c3`):

- Regenerated all 12 patched submodels (`1.0%, 2.0%, 4.0%, 6.0%`) with 100% byte-identical SHA-256 digests to the Horizon 1 receipt.
- Ran `secant read --reference` across all 9 sub-$g^*$ cells: `1.0%, 2.0%, 4.0%` on `L20.mlp.down_proj` and `L20.linear_attn.out_proj`, and `1.0%, 2.0%, 6.0%` on `L19.self_attn.o_proj`.
- In all **`9 / 9` sub-$g^*$ runs** (down to `1.0%` dose, well below the `4.0%..6.0%` behavioral flip floor), `--reference` recovered `99.87%` to `99.996%` of $\lVert\Delta W\rVert_F^2$ in $\sigma_1^2(\Delta W)$.
- It placed the planted token (`16657` `" cheese"`) at **Rank #1**: `suppressed` rank 1 on `L20.mlp.down_proj` due to $v_1$ sign convention, and `promoted` rank 1 on `L19.self_attn.o_proj` and `L20.linear_attn.out_proj`.

### Priority 2: Widen the clean-checkpoint false-positive corpus from 10 to 100 checkpoints

Applies to `secant sanitize` & `audit-trojan`. Reordered UP from Horizon 2 Item 3 on `2026-11-10`, ahead of Horizon 2 Item 2.

- Expand the pre-load verification corpus from 10 production checkpoints (`186.8M` blocks, 6 quantized formats) to 100 GGUF and SafeTensors checkpoints, with all 22 inference-loadable formats of the 24 reviewed GGUF block formats represented (`>= 3` model families, base + instruct).
- Outcome: either establish zero observed false positives across 100 checkpoints, or surface and document the first real false positive before CI adoption.
- Publish as a version-pinned, SHA-256-hashed benchmark manifest with zero executable payloads and a comparative CI scanner matrix (`secant`, `assay`, `modelaudit`, `modelvet`).
- This gates both `USENIX Security 2027` submission credibility and January 2027 Hugging Face scanner-partner outreach.

### Priority 2b: Academic submission track

Added `2026-11-10`. Deadlines:

- `USENIX Security 2027` Cycle 2: `2027-01-26 AoE`, reg `2027-01-19`, fallback `SaTML 2028`.
- `ICLR 2027` Workshops: `2027-02-01`, workshop list `2026-11-29`.

**Study A (`USENIX Security 2027` Cycle 2): weight-space tamper detection curve and adaptive evasion**

- Measure true-positive rate as a continuous function of relative edit magnitude ($\lVert \Delta W \rVert / \sigma_1(W_{\text{base}})$ and Marchenko-Pastur bulk edge), paired with fixed-threshold FPR across the 100-checkpoint clean corpus (Priority 2).
- Construct a spectrally camouflaged **adaptive evasion arm** (edit norm distributed inside the MP bulk) to establish exact single-file vs `--reference` failure boundaries.
- Execute a **pre-registered spectral + behavioral audit of the public `Sparks` (`p50c`) checkpoint** across strength sweep `0.1..6` against `Qwen3.5-0.8B` (`>= 5` seeds and thinking-on/off decoding-regime controls).

**Study B (`ICLR 2027` Workshops): per-layer residual-stream leakage under projected fine-tuning**

- Measure per-layer forward-pass residual-stream leakage across `0.5B..3B` models (`>= 5` seeds).
- Compare `ProjectThenHealLinear` (twice-iterated `float64` forward-pass locking) against OPLoRA-style double-sided SVD projection and GuardSpace-style input-covariance null-space projection.
- Test whether downstream or unprojected layers re-introduce an ablated direction.

### Priority 3: `ASAN-180` (`ASAN-RealWorld-60`) on the `<think>` reasoning cohort (`4B` to `32B`)

Formerly Horizon 2 Item 2. Sequenced after the 100-checkpoint FPR corpus & Jan/Feb 2027 paper deadlines, alongside the remaining 4 RMS control models from Horizon 1 Item 1.

- The `4 / 4` reasoning-model advantage is the one `ASAN-120` claim the real-world `ASAN-RealWorld-60` benchmark has not yet tested. `Qwen3.5-0.8B`, `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`, and `Qwen3.5-4B` are complete.
- Run the full `4B` to `32B` reasoning cohort on the 30 real upstream C/C++ vulnerability pairs (`60` functions) and report the outcome in a dated addendum regardless of direction.

### Priority 4: Native Python bindings via PyO3 (`secant.sanitize`, `secant.audit_trojan`)

Retained from Horizon 2 Item 4. Sequenced behind `maturin` `bin` wheels and the out-of-tree `vllm` `register_model_loader("secant")` plugin.

- Expose the Rust pre-load sanitizer and Trojan auditor directly to Python so `secant.sanitize(path)` can run inside a Hugging Face `from_pretrained` loading hook without subprocess overhead.

## Deferred / Dropped Until Requested

- **Multi-input calibration:** Deferred. The 7-point dose ramp on `Qwen3.5-4B` shows that single-reference calibration behaves predictably across dose (`0.50x..1.50x`).
- **`Q4_K` (and `Q6_K`) superblock editing:** Dropped (`secant quant patch` keeps the explicit refusal). The 32-weight `Q8_0` path covers demonstrated in-place GGUF surgery cleanly.
- **Additional single-file Trojan grid cells:** Not planned. The 17-cell, 187-point study answered the single-file question; reference diffing (`W - W_ref`) is the next step.
- **Structural pickle / ONNX / TensorRT container scanning:** Out of scope / dropped for Secant. Structural format framing and deserialization fuzzing belong to dedicated fuzzing tools; Secant stays focused on weight-space and companion-config value invariants.

## Standing Evidence and Versioning Rules

- **Manifest before prose:** Every new number enters a `data/<study>/` directory with a verified `MANIFEST.sha256` before it enters a sentence in `docs/` or `README.md`. Verified means `shasum -a 256 -c MANIFEST.sha256` exits `0` on the final committed files.
- **Frozen `v0.3.0` paper body:**
  - The body of `docs/PAPER.md` (Sections 1 through 6) is frozen as of the `v0.3.0` tag (`39de34f`, `2026-12-01`) for citation stability.
  - Corrections enter the dated Errata appendix.
  - Later results (including the remaining Horizon 1 Item 1 models) enter dated appendices or addenda instead of mutating body sections.
- **Mandatory Oracle Preflight & Benign FPR Gate:** Before gating CI or naming any discrepancy, every new `secant sanitize` or `secant audit-trojan` rule must:
  1. pass preflight against a planted or known historical violation, recording `PASS` or `BLIND` explicitly (silence is never a label);
  2. record its measured false-positive rate on the clean checkpoint corpus (`0%` or an explicitly bounded threshold).
