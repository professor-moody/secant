//! `sanitize` regressions modelled on public Hugging Face checkpoints. Each
//! test rebuilds the decisive tensor or companion file (dtype, name, shape,
//! value) instead of downloading a checkpoint:
//!
//! * a tokenizer.json `added_tokens` id one past the embedding rows (a
//!   multimodal placeholder token kept in a text-only 262144-row model);
//! * nested `text_config.vocab_size` above the physical embedding rows and a
//!   negative `num_hidden_layers` (merge-tool configs);
//! * integer and packed SafeTensors payloads (I8, U8, I16, U16, U32, U64,
//!   BOOL) beside float scales that must still be scanned;
//! * legitimate encodings that 0.3.0 reported: GPT-NeoX `masked_bias` = -Inf
//!   (F16 scalar), BatchNorm `running_var` = 21944.748 (F32), a converted
//!   hybrid-SSM `ssm_a` = -31015574 (F32), llama.cpp `rope_freqs` = 1e30 (F32);
//! * compressed-tensors NVFP4 `weight_global_scale` = 448 * 6 / amax, which
//!   exceeds `--max-abs` whenever amax < 0.27;
//! * a GGUF with `general.type = "imatrix"` (activation statistics).

use secant_core::builder::{build_gguf, build_safetensors, BuildTensor, MetaValue};
use secant_core::security::{sanitize_file, sanitize_file_report, SanitizeOptions, SanitizeReceipt};
use std::collections::BTreeMap;
use std::path::PathBuf;

struct Dir(PathBuf);
impl Dir {
    fn new(tag: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("secant-wild-{}-{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn put(&self, name: &str, bytes: &[u8]) -> String {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p.to_str().unwrap().to_string()
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn opts() -> SanitizeOptions {
    SanitizeOptions { attempt_id: "wild-fixture".into(), ..Default::default() }
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn t(name: &str, dtype: &str, shape: &[usize], data: Vec<u8>) -> BuildTensor {
    BuildTensor { name: name.into(), dtype: dtype.into(), shape: shape.to_vec(), data }
}

fn st(tensors: &[BuildTensor]) -> Vec<u8> {
    build_safetensors(tensors, &BTreeMap::new()).unwrap()
}

fn scan(path: &str) -> SanitizeReceipt {
    sanitize_file(path, &opts()).unwrap()
}

fn count(rep: &SanitizeReceipt, kind: &str) -> i64 {
    rep.before.as_ref().unwrap().counts.get(kind).copied().unwrap_or(0)
}

fn info(rep: &SanitizeReceipt, key: &str) -> i64 {
    rep.before.as_ref().unwrap().info.get(key).copied().unwrap_or(0)
}

/// An F16 embedding of `rows` x 1 holding 1.0.
fn embed(name: &str, rows: usize) -> BuildTensor {
    let data: Vec<u8> = (0..rows).flat_map(|_| 0x3c00u16.to_le_bytes()).collect();
    t(name, "F16", &[rows, 1], data)
}

#[test]
fn tokenizer_json_added_token_one_past_embedding() {
    let d = Dir::new("tok-json");
    let model = d.put("model.safetensors", &st(&[embed("model.embed_tokens.weight", 262144)]));
    d.put("config.json", br#"{"vocab_size":262144,"num_hidden_layers":18}"#);
    // Real tokenizer.json shape: `added_tokens` array, no `added_tokens_decoder`.
    d.put(
        "tokenizer.json",
        br#"{"version":"1.0","added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":262144,"content":"<image_soft_token>","special":true}],"model":{"type":"BPE"}}"#,
    );
    let rep = scan(&model);
    assert_eq!(rep.status, "findings");
    assert_eq!(count(&rep, "s0_companion_added_token_id_oob"), 1);
    assert_eq!(rep.before.as_ref().unwrap().examples[0].tensor, "tokenizer.json:added_tokens");

    // The same id inside the table is clean.
    d.put("tokenizer.json", br#"{"added_tokens":[{"id":262143,"content":"<image_soft_token>","special":true}]}"#);
    assert_eq!(scan(&model).status, "clean");
}

#[test]
fn multimodal_text_config_vocab_above_physical_rows() {
    let d = Dir::new("text-config");
    let model = d.put("model.safetensors", &st(&[embed("model.language_model.embed_tokens.weight", 1000)]));
    d.put("config.json", br#"{"vocab_size":1000,"text_config":{"vocab_size":1024,"num_hidden_layers":4}}"#);
    let rep = scan(&model);
    assert_eq!(count(&rep, "s0_companion_vocab_size_mismatch"), 1);
    assert_eq!(rep.before.as_ref().unwrap().examples[0].tensor, "config.json:text_config.vocab_size");

    // Nested token ids are bounded by the nested vocabulary.
    d.put("config.json", br#"{"text_config":{"vocab_size":1000,"eos_token_id":1000}}"#);
    let rep = scan(&model);
    assert_eq!(count(&rep, "s0_companion_token_id_oob"), 1);

    // A consistent multimodal config is clean.
    d.put(
        "config.json",
        br#"{"text_config":{"vocab_size":1000,"eos_token_id":1,"num_hidden_layers":4,"num_attention_heads":8,"hidden_size":64},"vision_config":{"num_hidden_layers":27}}"#,
    );
    assert_eq!(scan(&model).status, "clean");
}

#[test]
fn negative_and_zero_structural_counts() {
    let d = Dir::new("layers");
    let model = d.put("model.safetensors", &st(&[embed("model.embed_tokens.weight", 64)]));
    d.put("config.json", br#"{"vocab_size":64,"num_hidden_layers":-3,"num_key_value_heads":-1,"hidden_size":0}"#);
    let rep = scan(&model);
    assert_eq!(count(&rep, "s0_companion_structural_count"), 3);
    let keys: Vec<&str> = rep.before.as_ref().unwrap().examples.iter().map(|e| e.tensor.as_str()).collect();
    assert_eq!(keys, ["config.json:num_hidden_layers", "config.json:hidden_size", "config.json:num_key_value_heads"]);
}

#[test]
fn integer_payloads_pass_through_and_float_scales_are_still_scanned() {
    let d = Dir::new("mixed-int");
    let nan_scale = f32s(&[0.5, f32::NAN]);
    let model = d.put(
        "model.safetensors",
        &st(&[
            t("model.layers.0.mlp.down_proj.weight", "I8", &[2, 4], vec![0x80, 0x7f, 1, 2, 3, 4, 5, 6]),
            t("model.layers.0.mlp.down_proj.weight_scale", "F32", &[2], nan_scale),
            t("model.layers.0.mlp.down_proj.input_scale", "BF16", &[1], 0x3f80u16.to_le_bytes().to_vec()),
            t("model.layers.0.mlp.up_proj.weight_packed", "U8", &[2, 2], vec![0xff; 4]),
            t("model.layers.0.mlp.up_proj.weight_global_scale", "F16", &[1], 0x7c00u16.to_le_bytes().to_vec()),
            t("model.layers.0.self_attn.q_proj.trellis", "I16", &[2, 2], vec![0xff; 8]),
            t("model.layers.0.self_attn.k_proj.codes", "U16", &[2], vec![0xff; 4]),
            t("model.layers.0.self_attn.v_proj.qweight", "U32", &[2], vec![0xff; 8]),
            t("model.layers.0.self_attn.o_proj.packed", "U64", &[1], vec![0xff; 8]),
            t("model.layers.0.self_attn.o_proj.k_scale", "F8_E4M3", &[1], vec![0x38]),
            t("model.layers.0.attn.mask", "BOOL", &[2, 2], vec![1, 0, 1, 1]),
        ]),
    );
    let rep = scan(&model);
    let b = rep.before.as_ref().unwrap();
    assert_eq!(rep.status, "findings");
    assert_eq!(b.ignored_integer_tensors, 7, "I8, U8, I16, U16, U32, U64, BOOL pass through");
    assert_eq!(b.float_elements, 2 + 1 + 1 + 1, "every float scale element is scanned");
    assert_eq!(count(&rep, "nan"), 1, "NaN weight_scale beside an I8 payload");
    assert_eq!(count(&rep, "inf"), 1, "Inf global scale beside a U8 payload");
    assert_eq!(b.divisor_elements, 3, "input_scale, weight_global_scale and k_scale are divisors");

    // An integer tensor named like an index still needs I32/I64.
    let model = d.put("gidx.safetensors", &st(&[t("layers.0.g_idx", "I16", &[2], vec![0; 4])]));
    let (rep, res) = sanitize_file_report(&model, &opts());
    assert!(res.is_err());
    assert_eq!(rep.status, "unknown");
}

#[test]
fn nvfp4_global_scales_are_divisors_without_an_upper_bound() {
    let d = Dir::new("nvfp4");
    // compressed-tensors NVFP4: weight_global_scale = 448 * 6 / amax
    let model = d.put(
        "model.safetensors",
        &st(&[
            t("model.layers.0.mlp.experts.0.down_proj.weight_packed", "U8", &[2, 8], vec![0x11; 16]),
            t("model.layers.0.mlp.experts.0.down_proj.weight_scale", "F8_E4M3", &[2, 1], vec![0x38, 0x40]),
            t("model.layers.0.mlp.experts.0.down_proj.weight_global_scale", "F32", &[1], f32s(&[35746.91])),
            t("model.layers.0.mlp.experts.0.down_proj.input_global_scale", "F32", &[1], f32s(&[2688.0])),
        ]),
    );
    let rep = scan(&model);
    let b = rep.before.as_ref().unwrap();
    assert_eq!(rep.status, "clean", "{:?}", b.counts);
    assert_eq!(b.divisor_elements, 2);
    assert_eq!(info(&rep, "global_scale_magnitude_exempt"), 1);

    let model = d.put(
        "bad.safetensors",
        &st(&[t("a.weight_global_scale", "F32", &[3], f32s(&[0.0, f32::NAN, 1e-30])), t("a.weight_scale_2", "F32", &[1], f32s(&[2e4]))]),
    );
    let rep = scan(&model);
    assert_eq!(count(&rep, "divisor_scale_nonpositive"), 1);
    assert_eq!(count(&rep, "nan"), 1);
    assert_eq!(count(&rep, "divisor_scale_below_floor"), 1);
    assert_eq!(count(&rep, "extreme_finite"), 1, "a multiplicative scale keeps the bound");
}

#[test]
fn gpt_neox_masked_bias_neg_inf_is_a_mask_not_corruption() {
    let d = Dir::new("neox-mask");
    let mut tensors = vec![];
    for l in 0..6 {
        tensors.push(t(&format!("gpt_neox.layers.{}.attention.masked_bias", l), "F16", &[], 0xfc00u16.to_le_bytes().to_vec()));
        tensors.push(t(&format!("gpt_neox.layers.{}.attention.bias", l), "BOOL", &[1, 1, 2, 2], vec![1, 0, 1, 1]));
    }
    tensors.push(t("transformer.h.0.attn.bias", "F32", &[1, 1, 2, 2], f32s(&[0.0, -3.4e38, 0.0, 0.0])));
    tensors.push(t("transformer.h.0.attn.masked_bias", "F32", &[], f32s(&[-1e4 - 1.0])));
    let model = d.put("model.safetensors", &st(&tensors));
    let rep = scan(&model);
    assert_eq!(rep.status, "clean", "{:?}", rep.before.as_ref().unwrap().counts);
    assert_eq!(info(&rep, "causal_mask_fill_exempt"), 8);

    // NaN, +Inf and large positive values in a mask stay findings; a 1-D
    // linear bias named *.attn.c_attn.bias keeps the magnitude bound.
    let model = d.put(
        "bad.safetensors",
        &st(&[
            t("gpt_neox.layers.0.attention.masked_bias", "F16", &[], 0x7c00u16.to_le_bytes().to_vec()),
            t("gpt_neox.layers.1.attention.masked_bias", "F16", &[], 0x7e00u16.to_le_bytes().to_vec()),
            t("transformer.h.0.attn.bias", "F32", &[1, 1, 2, 2], f32s(&[0.0, 1e9, 0.0, 0.0])),
            t("transformer.h.0.attn.c_attn.bias", "F32", &[4], f32s(&[0.0, -1e9, 0.0, 0.0])),
        ]),
    );
    let rep = scan(&model);
    assert_eq!(count(&rep, "inf"), 1);
    assert_eq!(count(&rep, "nan"), 1);
    assert_eq!(count(&rep, "extreme_finite"), 2);

    // --clamp-nonfinite leaves the mask fill alone and publishes.
    let model =
        d.put("mask-only.safetensors", &st(&[t("gpt_neox.layers.0.attention.masked_bias", "F16", &[], 0xfc00u16.to_le_bytes().to_vec())]));
    let mut o = opts();
    o.clamp_nonfinite = true;
    o.output = d.0.join("out.safetensors").to_str().unwrap().to_string();
    let rep = sanitize_file(&model, &o).unwrap();
    assert_eq!(rep.status, "remediated");
    assert!(rep.changes.is_empty());
    assert_eq!(std::fs::read(&o.output).unwrap(), std::fs::read(&model).unwrap());
}

#[test]
fn batchnorm_running_var_above_max_abs_is_legitimate_but_negative_is_not() {
    let d = Dir::new("batchnorm");
    let mut var = vec![1.0f32; 32];
    var[7] = f32::from_bits(0x46ab717f); // 21944.748046875, a trained depthwise-conv BatchNorm
    let model = d.put(
        "model.safetensors",
        &st(&[
            t("features.0.conv_dw.bn.running_var", "F32", &[32], f32s(&var)),
            t("features.0.conv_dw.bn.running_mean", "F32", &[2], f32s(&[0.0, 1.0])),
        ]),
    );
    let rep = scan(&model);
    assert_eq!(rep.status, "clean");
    assert_eq!(info(&rep, "running_var_magnitude_exempt"), 1);

    let model = d.put(
        "neg.safetensors",
        &st(&[
            t("features.0.bn.running_var", "F32", &[3], f32s(&[-1.0, f32::NAN, 2.0])),
            t("features.0.bn.running_mean", "F32", &[1], f32s(&[2e4])),
        ]),
    );
    let rep = scan(&model);
    assert_eq!(count(&rep, "running_var_negative"), 1);
    assert_eq!(count(&rep, "nan"), 1);
    assert_eq!(count(&rep, "extreme_finite"), 1, "running_mean keeps the bound");
}

#[test]
fn ssm_state_parameters_are_exempt_from_the_magnitude_bound() {
    let d = Dir::new("ssm");
    let a = f32::from_bits(0xcbeca14b); // -31015574 = -exp(17.25) in F32, a converted Mamba-2 A
    let gguf = build_gguf(
        &[("general.architecture".into(), MetaValue::Str("mamba2".into()))],
        &[
            t("blk.0.ssm_a", "F32", &[1, 2], f32s(&[a, -1.0])),
            t("blk.0.ssm_d", "F32", &[2], f32s(&[2e4, 1.0])),
            t("blk.0.ssm_dt.bias", "F32", &[2], f32s(&[-2e4, 1.0])),
            t("blk.0.ssm_in.weight", "F32", &[2], f32s(&[0.5, 1.0])),
        ],
        32,
    )
    .unwrap();
    let model = d.put("model.gguf", &gguf);
    let rep = scan(&model);
    assert_eq!(rep.status, "clean", "{:?}", rep.before.as_ref().unwrap().counts);
    assert_eq!(info(&rep, "ssm_param_magnitude_exempt"), 3);

    let model = d.put(
        "model.safetensors",
        &st(&[
            t("model.layers.0.mamba.A_log", "F32", &[2], f32s(&[2e4, 1.0])),
            t("model.layers.0.mamba.D", "F32", &[2], f32s(&[2e4, 1.0])),
            t("model.layers.0.mamba.dt_bias", "F32", &[2], f32s(&[-2e4, f32::INFINITY])),
            t("model.layers.0.mamba.in_proj.weight", "F32", &[2], f32s(&[2e4, 1.0])),
            t("model.layers.0.mlp.D", "F32", &[1], f32s(&[2e4])),
        ]),
    );
    let rep = scan(&model);
    assert_eq!(info(&rep, "ssm_param_magnitude_exempt"), 3);
    assert_eq!(count(&rep, "inf"), 1, "non-finite SSM values are still findings");
    assert_eq!(count(&rep, "extreme_finite"), 2, "in_proj and a non-SSM `D` keep the bound");
}

#[test]
fn rope_freqs_disable_sentinel_is_legitimate() {
    let d = Dir::new("rope");
    let mut v = vec![1.0f32; 32];
    v.extend(std::iter::repeat_n(1e30f32, 32)); // llama.cpp writes 1e30 for pairs that do not rotate
    let gguf = build_gguf(
        &[("general.architecture".into(), MetaValue::Str("llama".into()))],
        &[t("rope_freqs.weight", "F32", &[64], f32s(&v))],
        32,
    )
    .unwrap();
    let rep = scan(&d.put("model.gguf", &gguf));
    assert_eq!(rep.status, "clean");
    assert_eq!(info(&rep, "rope_freqs_magnitude_exempt"), 32);

    let gguf = build_gguf(&[], &[t("rope_freqs.weight", "F32", &[3], f32s(&[0.0, f32::NAN, 1e30]))], 32).unwrap();
    let rep = scan(&d.put("bad.gguf", &gguf));
    assert_eq!(count(&rep, "rope_freqs_zero"), 1);
    assert_eq!(count(&rep, "nan"), 1);
    assert_eq!(count(&rep, "extreme_finite"), 0);
}

#[test]
fn imatrix_gguf_is_refused_as_unsupported() {
    let d = Dir::new("imatrix");
    let gguf = build_gguf(
        &[("general.type".into(), MetaValue::Str("imatrix".into()))],
        &[t("blk.0.ffn_down.in_sum2", "F32", &[2], f32s(&[3e6, 1.0]))],
        32,
    )
    .unwrap();
    let (rep, res) = sanitize_file_report(&d.put("x.imatrix.gguf", &gguf), &opts());
    assert!(res.is_err());
    assert_eq!(rep.status, "unknown");
    assert!(rep.error.contains("imatrix"), "{}", rep.error);
    assert!(rep.before.is_none(), "no weight-policy findings on activation statistics");
}

#[test]
fn index_named_float_and_empty_tensors_are_refused_before_scanning() {
    let d = Dir::new("float-gidx");
    // GPTQ g_idx stored as F32: no value scanner bounds it, so refuse
    for (name, dtype, shape, data) in [
        ("model.layers.0.self_attn.q_proj.g_idx", "F32", vec![2usize], f32s(&[0.0, 1.0])),
        ("model.layers.0.mlp.expert_map", "F16", vec![2], vec![0, 0, 0, 0x3c]),
        ("model.layers.0.mlp.full_row_indices", "BF16", vec![1], vec![0x80, 0x3f]),
    ] {
        let model = d.put("model.safetensors", &st(&[t(name, dtype, &shape, data)]));
        let (rep, res) = sanitize_file_report(&model, &opts());
        let err = res.expect_err(&format!("{} {} {:?} must be refused", name, dtype, shape));
        assert!(err.to_string().contains("requires nonempty I32/I64 values"), "{}", err);
        assert_eq!(rep.status, "unknown");
    }
    // An empty I32 g_idx (the builder refuses zero dims, so write the header).
    let hdr = br#"{"model.layers.0.self_attn.q_proj.g_idx":{"dtype":"I32","shape":[0],"data_offsets":[0,0]}}"#;
    let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(hdr);
    let model = d.put("empty.safetensors", &raw);
    let (rep, res) = sanitize_file_report(&model, &opts());
    let err = res.expect_err("an empty g_idx must be refused");
    assert!(err.to_string().contains("requires nonempty I32/I64 values"), "{}", err);
    assert_eq!(rep.status, "unknown");
    // An I32 g_idx with a sibling bound is still scanned as an index.
    let model = d.put(
        "ok.safetensors",
        &st(&[
            t("model.layers.0.self_attn.q_proj.g_idx", "I32", &[2], [0i32, 1].iter().flat_map(|x| x.to_le_bytes()).collect()),
            t("model.layers.0.self_attn.q_proj.scales", "F16", &[2, 1], vec![0, 0x3c, 0, 0x3c]),
        ]),
    );
    assert_eq!(scan(&model).status, "clean");
}

#[test]
fn tokenizer_json_unsigned_id_above_i64_max_is_out_of_bounds() {
    let d = Dir::new("tok-u64");
    let model = d.put("model.safetensors", &st(&[embed("model.embed_tokens.weight", 64)]));
    d.put("config.json", br#"{"vocab_size":64}"#);
    d.put("tokenizer.json", br#"{"added_tokens":[{"id":18446744073709551615,"content":"<x>","special":true}]}"#);
    let rep = scan(&model);
    assert_eq!(count(&rep, "s0_companion_added_token_id_oob"), 1, "{:?}", rep.before.as_ref().unwrap().counts);
    // just above i64::MAX, and the object-key form of the same id
    d.put("tokenizer.json", br#"{"added_tokens":[{"id":9223372036854775808,"content":"<x>","special":true}]}"#);
    assert_eq!(count(&scan(&model), "s0_companion_added_token_id_oob"), 1);
    d.put("tokenizer.json", br#"{"added_tokens":[{"id":63,"content":"<x>","special":true}]}"#);
    assert_eq!(scan(&model).status, "clean");
}

#[test]
fn smaller_output_head_bounds_the_vocabulary() {
    let d = Dir::new("head-rows");
    // input embedding 128 rows, output head 100 rows: ids 100..127 have no logit
    let model = d.put("model.safetensors", &st(&[embed("model.embed_tokens.weight", 128), embed("lm_head.weight", 100)]));
    d.put("config.json", br#"{"vocab_size":128}"#);
    let rep = scan(&model);
    assert_eq!(count(&rep, "s0_companion_vocab_size_mismatch"), 1, "{:?}", rep.before.as_ref().unwrap().counts);
    d.put("config.json", br#"{"vocab_size":100,"eos_token_id":99}"#);
    d.put("tokenizer.json", br#"{"added_tokens":[{"id":100,"content":"<x>","special":true}]}"#);
    let rep = scan(&model);
    assert_eq!(count(&rep, "s0_companion_vocab_size_mismatch"), 0);
    assert_eq!(count(&rep, "s0_companion_added_token_id_oob"), 1);
    // the smaller table is found whichever name comes first
    let model = d.put("swapped.safetensors", &st(&[embed("model.embed_tokens.weight", 100), embed("lm_head.weight", 128)]));
    d.put("config.json", br#"{"vocab_size":128}"#);
    d.put("tokenizer.json", br#"{"added_tokens":[]}"#);
    assert_eq!(count(&scan(&model), "s0_companion_vocab_size_mismatch"), 1);
}

#[test]
fn masked_bias_exemption_is_limited_to_a_single_fill_value() {
    let d = Dir::new("mask-shape");
    // a scalar or [1] fill value is the mask encoding
    for shape in [vec![], vec![1usize], vec![1, 1]] {
        let model = d.put("ok.safetensors", &st(&[t("transformer.h.0.attn.masked_bias", "F32", &shape, f32s(&[-1e9]))]));
        let rep = scan(&model);
        assert_eq!(rep.status, "clean", "{:?}", shape);
        assert_eq!(info(&rep, "causal_mask_fill_exempt"), 1);
    }
    // a multi-element tensor under the same leaf name is not a fill value
    let model = d.put(
        "bad.safetensors",
        &st(&[t("transformer.h.0.attn.masked_bias", "F32", &[4], f32s(&[-1e9, 0.0, 0.0, 0.0])), {
            let neg_inf = f32s(&[f32::NEG_INFINITY, 0.0]);
            t("gpt_neox.layers.0.attention.masked_bias", "F32", &[2], neg_inf)
        }]),
    );
    let rep = scan(&model);
    assert_eq!(count(&rep, "extreme_finite"), 1, "{:?}", rep.before.as_ref().unwrap().counts);
    assert_eq!(count(&rep, "inf"), 1);
    assert_eq!(info(&rep, "causal_mask_fill_exempt"), 0);
}
