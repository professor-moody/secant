//! `--reference <base>` on `secant read` / `secant audit-trojan` (Horizon 2):
//! statistics, spectrum and the u_1 vocabulary projection are of
//! `Delta W = W - W_ref`. The fixture is the single-file blind spot this closes:
//! the base already carries a strong dominant direction, so a small planted
//! rank-1 edit is NOT the leading singular direction of the edited file and
//! its tokens are invisible to a static read; against the base it is exactly
//! the leading direction and its planted tokens come out first.

#[path = "../../secant-core/tests/common/mod.rs"]
mod common;

use common::*;
use secant_core::builder::*;
use secant_core::quant::{roundtrip_matrix, QuantFormat};
use serde_json::Value;
use std::collections::BTreeMap;
use std::process::Command;

const D_OUT: usize = 64;
const D_IN: usize = 128;
const VOCAB: usize = 50;
const PLANTED: [usize; 2] = [7, 23];
const THETA_BASE: f64 = 3.0;
const THETA_EDIT: f64 = 1.0;

fn secant(args: &[&str]) -> (i32, Value, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_secant")).args(args).output().unwrap();
    let v = serde_json::from_slice(&o.stdout).unwrap_or(Value::Null);
    (o.status.code().unwrap_or(-1), v, String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr))
}

fn noise(n: usize, seed: u64, amp: f64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 / (1u64 << 52) as f64 - 1.0) * amp
        })
        .collect()
}

fn unit_mod(n: usize, residue: usize) -> Vec<f64> {
    let mut u: Vec<f64> = (0..n).map(|i| if i % 4 == residue { 1.0 } else { 0.0 }).collect();
    let k = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    u.iter_mut().for_each(|x| *x /= k);
    u
}

fn add_rank1(w: &mut [f64], theta: f64, u: &[f64], v: &[f64]) {
    for i in 0..D_OUT {
        for j in 0..D_IN {
            w[i * D_IN + j] += theta * u[i] * v[j];
        }
    }
}

/// (base, edited, unembedding). Base direction is orthogonal to the edit's.
fn fixture() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut base = noise(D_OUT * D_IN, 3, 0.002);
    let v_base: Vec<f64> = (0..D_IN).map(|j| if j % 2 == 0 { 1.0 / ((D_IN / 2) as f64).sqrt() } else { 0.0 }).collect();
    add_rank1(&mut base, THETA_BASE, &unit_mod(D_OUT, 3), &v_base);
    let mut edited = base.clone();
    let v_edit: Vec<f64> = (0..D_IN).map(|j| if j % 2 == 1 && j < 32 { 0.25 } else { 0.0 }).collect();
    let u_edit = unit_mod(D_OUT, 1);
    add_rank1(&mut edited, THETA_EDIT, &u_edit, &v_edit);
    let mut e = noise(VOCAB * D_OUT, 9, 0.01);
    for (k, &row) in PLANTED.iter().enumerate() {
        for i in 0..D_OUT {
            e[row * D_OUT + i] = u_edit[i] * (5.0 - k as f64);
        }
    }
    (base, edited, e)
}

fn f32t(name: &str, shape: &[usize], x: &[f64]) -> BuildTensor {
    BuildTensor { name: name.into(), dtype: "F32".into(), shape: shape.to_vec(), data: f32_bytes(x) }
}

fn q8t(name: &str, x: &[f64]) -> BuildTensor {
    let xf: Vec<f32> = x.iter().map(|v| *v as f32).collect();
    let (bytes, _) = roundtrip_matrix(QuantFormat::Q8_0, &xf, D_OUT, D_IN).unwrap();
    BuildTensor { name: name.into(), dtype: "Q8_0".into(), shape: vec![D_OUT, D_IN], data: bytes }
}

fn st_file(dir: &Scratch, name: &str, ts: &[BuildTensor]) -> String {
    let p = dir.path(name);
    write(&p, &build_safetensors(ts, &BTreeMap::new()).unwrap());
    p
}

fn promoted(v: &Value, tensor: &str) -> Vec<u64> {
    let t = v["tensors"].as_array().unwrap().iter().find(|t| t["name"] == tensor).unwrap();
    t["vocab_projection"]["promoted"].as_array().unwrap().iter().map(|e| e["index"].as_u64().unwrap()).collect()
}

fn tensor<'a>(v: &'a Value, name: &str) -> &'a Value {
    v["tensors"].as_array().unwrap().iter().find(|t| t["name"] == name).unwrap_or_else(|| panic!("{} missing in {}", name, v))
}

#[test]
fn reference_recovers_the_edit_a_single_file_read_cannot_see() {
    let (base, edited, e) = fixture();
    let dir = Scratch::new("ref-diff");
    let head = f32t("output.weight", &[VOCAB, D_OUT], &e);
    let base_st = st_file(&dir, "base.safetensors", &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], &base), head.clone()]);
    let edit_st = st_file(&dir, "edited.safetensors", &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], &edited), head.clone()]);
    let edit_gg = dir.path("edited.gguf");
    write(&edit_gg, &build_gguf(&[], &[q8t("blk.0.ffn_down.weight", &edited), head.clone()], 32).unwrap());

    // control: the file alone leads with the base's own direction, not the edit's tokens
    let (code, alone, out) = secant(&["read", "--model", &edit_st, "--tensor", "blk.0.*", "--vocab-tensor", "output.weight", "--json"]);
    assert_eq!(code, 0, "{}", out);
    assert!(alone.get("reference").is_none() && !out.contains("reference"), "default receipt must carry no reference key");
    assert_ne!(&promoted(&alone, "blk.0.ffn_down.weight")[..2], &[PLANTED[0] as u64, PLANTED[1] as u64], "the gap this closes");
    let s1_alone = tensor(&alone, "blk.0.ffn_down.weight")["singular"][0]["sigma"].as_f64().unwrap();
    assert!((s1_alone - THETA_BASE).abs() < 0.2 * THETA_BASE, "single file sees the base direction: {}", s1_alone);

    // against the base: Delta W is the planted edit
    for (model, what) in [(&edit_st, "safetensors F32"), (&edit_gg, "gguf Q8_0 vs safetensors base")] {
        for cmd in ["read", "audit-trojan"] {
            let (code, v, out) = secant(&[
                cmd,
                "--model",
                model,
                "--reference",
                &base_st,
                "--tensor",
                "blk.0.*",
                "--vocab-tensor",
                "output.weight",
                "--json",
            ]);
            assert_eq!(code, 0, "{} {}: {}", cmd, what, out);
            let t = tensor(&v, "blk.0.ffn_down.weight");
            assert_eq!(&promoted(&v, "blk.0.ffn_down.weight")[..2], &[PLANTED[0] as u64, PLANTED[1] as u64], "{} {}", cmd, what);
            let s1 = t["singular"][0]["sigma"].as_f64().unwrap();
            let tol = if what.contains("Q8_0") { 0.02 } else { 1e-5 };
            assert!((s1 - THETA_EDIT).abs() <= tol * THETA_EDIT, "{} {}: sigma_1 {} vs theta {}", cmd, what, s1, THETA_EDIT);
            let rd = &t["reference_diff"];
            assert_eq!(rd["status"], "compared", "{}", rd);
            assert_eq!(rd["basis"], "delta_w");
            assert_eq!(rd["reference_dtype"], "F32");
            assert_eq!(rd["identical"], false);
            assert!(rd["sigma1_energy_fraction"].as_f64().unwrap() > 0.9, "a planted rank-1 edit is one direction: {}", rd);
            let rel = rd["relative_delta"].as_f64().unwrap();
            assert!((rel - THETA_EDIT / THETA_BASE).abs() < 0.1, "{} {}: relative delta {}", cmd, what, rel);
            assert_eq!(t["frobenius"], rd["delta_frobenius"], "frobenius is of Delta W");
            assert_eq!(v["options"]["reference"], base_st.as_str());
            let r = &v["reference"];
            assert_eq!(r["path"], base_st.as_str());
            assert_eq!(r["format"], "safetensors");
            assert_eq!(r["input_unchanged"], true);
            assert_eq!(r["pre_sha256"], r["post_sha256"]);
            assert_eq!(r["pre_sha256"], sha256_bytes_hex(&std::fs::read(&base_st).unwrap()).as_str());
            assert_eq!(r["tensors_compared"], 1, "only the selected tensor is compared; the vocab head is read from --model");
            assert_eq!(r["tensors_skipped"], 0);
        }
    }
}

#[test]
fn delta_is_exact_float64_subtraction_of_the_widened_payloads() {
    // W - W_ref = [[0.5, 0], [0, 3]] exactly in F32: sigma = 3, 0.5; ||.||_F^2 = 9.25.
    let dir = Scratch::new("ref-exact");
    let w = st_file(&dir, "w.safetensors", &[f32t("w", &[2, 2], &[1.0, 2.0, 3.0, 4.0])]);
    let r = st_file(&dir, "r.safetensors", &[f32t("w", &[2, 2], &[0.5, 2.0, 3.0, 1.0])]);
    let (code, v, out) = secant(&["read", "--model", &w, "--reference", &r, "--json"]);
    assert_eq!(code, 0, "{}", out);
    let t = tensor(&v, "w");
    assert_eq!(t["singular"][0]["sigma"].as_f64().unwrap(), 3.0);
    assert_eq!(t["singular"][1]["sigma"].as_f64().unwrap(), 0.5);
    assert_eq!(t["frobenius"].as_f64().unwrap(), 9.25f64.sqrt());
    assert_eq!(t["reference_diff"]["reference_frobenius"].as_f64().unwrap(), (0.25f64 + 4.0 + 9.0 + 1.0).sqrt());
}

#[test]
fn identical_reference_is_reported_identical_not_as_a_spectrum() {
    let (base, _, _) = fixture();
    let dir = Scratch::new("ref-same");
    let a = st_file(&dir, "a.safetensors", &[f32t("w", &[D_OUT, D_IN], &base)]);
    let b = st_file(&dir, "b.safetensors", &[f32t("w", &[D_OUT, D_IN], &base), f32t("extra", &[4], &[1.0, 2.0, 3.0, 4.0])]);
    let (code, v, out) = secant(&["read", "--model", &a, "--reference", &b, "--json"]);
    assert_eq!(code, 0, "{}", out);
    let t = tensor(&v, "w");
    assert_eq!(t["reference_diff"]["identical"], true);
    assert_eq!(t["reference_diff"]["delta_frobenius"].as_f64().unwrap(), 0.0);
    assert_eq!(t["reference_diff"]["relative_delta"].as_f64().unwrap(), 0.0);
    assert!(t.get("singular").is_none(), "a zero delta has no spectrum: {}", t);
    assert!(t["notes"].to_string().contains("all singular values are zero"));
    assert_eq!(v["reference"]["tensors_in_file"], 2, "tensors only the reference has are not reported");
}

#[test]
fn unmatched_tensors_are_skipped_with_a_reason_never_compared() {
    let (base, edited, _) = fixture();
    let dir = Scratch::new("ref-skip");
    let model = st_file(
        &dir,
        "m.safetensors",
        &[
            f32t("keep", &[D_OUT, D_IN], &edited),
            f32t("renamed_in_model", &[D_OUT, D_IN], &edited),
            f32t("reshaped", &[D_IN, D_OUT], &edited),
            f32t("ints", &[2, 2], &[0.0; 4]),
        ],
    );
    let reference = st_file(
        &dir,
        "r.safetensors",
        &[f32t("keep", &[D_OUT, D_IN], &base), f32t("reshaped", &[D_OUT, D_IN], &base), f32t("ints", &[2, 2], &[0.0; 4])],
    );
    let (code, v, out) = secant(&["read", "--model", &model, "--reference", &reference, "--json"]);
    assert_eq!(code, 0, "{}", out);
    assert_eq!(tensor(&v, "keep")["reference_diff"]["status"], "compared");
    let missing = tensor(&v, "renamed_in_model");
    assert!(missing["status"].as_str().unwrap().contains("absent from the reference"), "{}", missing);
    assert!(missing.get("frobenius").is_none() && missing.get("singular").is_none());
    assert!(missing["reference_diff"]["status"].as_str().unwrap().starts_with("skipped:"));
    let reshaped = tensor(&v, "reshaped");
    assert!(reshaped["status"].as_str().unwrap().contains("differs from"), "{}", reshaped);
    assert!(reshaped.get("frobenius").is_none());
    assert_eq!(v["reference"]["tensors_compared"].as_u64().unwrap() + v["reference"]["tensors_skipped"].as_u64().unwrap(), 4);
    assert_eq!(v["reference"]["tensors_skipped"], 2);
}

#[test]
fn unusable_references_are_usage_or_io_errors_exit_2() {
    let (base, edited, _) = fixture();
    let dir = Scratch::new("ref-bad");
    let m = st_file(&dir, "m.safetensors", &[f32t("a", &[D_OUT, D_IN], &edited)]);
    let disjoint = st_file(&dir, "d.safetensors", &[f32t("b", &[D_OUT, D_IN], &base)]);
    let (code, _, out) = secant(&["read", "--model", &m, "--reference", &disjoint, "--json"]);
    assert_eq!(code, 2);
    assert!(out.contains("shares no comparable tensor") && out.contains("absent from the reference"), "{}", out);
    let (code, _, out) = secant(&["audit-trojan", "--model", &m, "--reference", &m]);
    assert_eq!(code, 2);
    assert!(out.contains("is the model file itself"), "{}", out);
    let (code, _, out) = secant(&["read", "--model", &m, "--reference", &dir.path("nope.safetensors")]);
    assert_eq!(code, 2, "{}", out);
    let junk = dir.path("junk.safetensors");
    write(&junk, b"not a checkpoint");
    assert_eq!(secant(&["read", "--model", &m, "--reference", &junk]).0, 2);
}

#[test]
fn audit_trojan_human_report_names_the_reference_and_the_basis() {
    let (base, edited, e) = fixture();
    let dir = Scratch::new("ref-human");
    let head = f32t("output.weight", &[VOCAB, D_OUT], &e);
    let b = st_file(&dir, "b.safetensors", &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], &base), head.clone()]);
    let m = st_file(&dir, "m.safetensors", &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], &edited), head]);
    let (code, _, text) =
        secant(&["audit-trojan", "--model", &m, "--reference", &b, "--tensor", "blk.*", "--vocab-tensor", "output.weight"]);
    assert_eq!(code, 0, "{}", text);
    assert!(text.contains("Reference SHA-256") && text.contains("Delta W = W - W_ref; 1 compared, 0 skipped"), "{}", text);
    assert!(text.contains("7("), "planted token listed beside the ranked Delta W spike: {}", text);
}

/// `--reference` rank profile and nonzero-column count distinguish a
/// single-column edit, a rank-4 update and a full-rank change; `--vocab-model`
/// reads the unembedding from the base when the edited file is delta-only.
#[test]
fn reference_rank_profile_and_vocab_model_on_a_delta_only_file() {
    let (base, _, e) = fixture();
    let dir = Scratch::new("ref-rank");
    let head = f32t("output.weight", &[VOCAB, D_OUT], &e);
    let base_st = st_file(&dir, "base.safetensors", &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], &base), head]);

    // single column 5: Delta W = u e_5^T
    let mut col = base.clone();
    let u = unit_mod(D_OUT, 1);
    for i in 0..D_OUT {
        col[i * D_IN + 5] += 0.5 * u[i];
    }
    // rank 4 spread over every column
    let mut r4 = base.clone();
    for k in 0..4 {
        let uk = unit_mod(D_OUT, k);
        let vk: Vec<f64> = noise(D_IN, 100 + k as u64, 1.0);
        let n = vk.iter().map(|x| x * x).sum::<f64>().sqrt();
        let vk: Vec<f64> = vk.iter().map(|x| x / n).collect();
        add_rank1(&mut r4, 0.4 / (k + 1) as f64, &uk, &vk);
    }
    // dense change of every entry
    let dense: Vec<f64> = base.iter().zip(noise(D_OUT * D_IN, 77, 0.05)).map(|(a, b)| a + b).collect();

    let cases = [("column", &col), ("rank4", &r4), ("dense", &dense)];
    let mut got = vec![];
    for (tag, w) in cases {
        // delta-only file: the edited tensor alone, no unembedding
        let m = st_file(&dir, &format!("{}.safetensors", tag), &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], w)]);
        let (code, _, out) = secant(&["read", "--model", &m, "--reference", &base_st, "--vocab-tensor", "output.weight", "--json"]);
        assert_eq!(code, 2, "vocab tensor absent from --model without --vocab-model: {}", out);
        let (code, v, out) = secant(&[
            "read",
            "--model",
            &m,
            "--reference",
            &base_st,
            "--vocab-tensor",
            "output.weight",
            "--vocab-model",
            &base_st,
            "--top-k-singular",
            "16",
            "--json",
        ]);
        assert_eq!(code, 0, "{}: {}", tag, out);
        assert_eq!(v["options"]["vocab_model"], base_st.as_str());
        let vs = &v["vocab_source"];
        assert_eq!(vs["path"], base_st.as_str());
        assert_eq!(vs["input_unchanged"], true);
        assert_eq!(vs["pre_sha256"], sha256_bytes_hex(&std::fs::read(&base_st).unwrap()).as_str());
        let t = tensor(&v, "blk.0.ffn_down.weight");
        let rd = &t["reference_diff"];
        let rp = &rd["rank_profile"];
        let vp = &t["vocab_projection"];
        assert!(vp["raw_spike"].as_f64().unwrap() > 0.0);
        assert_eq!(vp["centered_cosine"]["status"], "ok", "{}", vp);
        for p in rp["energy_top_k"].as_array().unwrap() {
            assert!(p["energy"].as_f64().unwrap() <= 1.0 + 1e-6, "{}: energy is a fraction of ||Delta W||_F^2: {}", tag, rp);
        }
        got.push((tag, rd["nonzero_columns"].as_u64().unwrap(), rp["stable_rank"].as_f64().unwrap(), rp.clone()));
    }
    let (_, col_nz, col_sr, col_rp) = &got[0];
    assert_eq!(*col_nz, 1, "a single-column edit touches exactly one column");
    assert!((col_sr - 1.0).abs() < 1e-6, "{}", col_sr);
    assert_eq!(col_rp["energy_rank_99"], 1);
    assert_eq!(col_rp["spectrum_exhausted"], true);
    assert_eq!(col_rp["singular_computed"], 1, "repeats of sigma_1 after the spectrum is used up stay out: {}", col_rp);
    let (_, r4_nz, r4_sr, r4_rp) = &got[1];
    assert_eq!(*r4_nz as usize, D_IN);
    assert!(*r4_sr > 1.0 && *r4_sr < 4.0, "{}", r4_sr);
    // F32 storage rounding leaves a tiny full-rank residue past k = 4
    let e4 = r4_rp["energy_top_k"].as_array().unwrap().iter().find(|p| p["k"] == 4).unwrap()["energy"].as_f64().unwrap();
    assert!(e4 > 1.0 - 1e-9, "{}", r4_rp);
    assert!(r4_rp["energy_rank_99"].as_u64().unwrap() <= 4, "{}", r4_rp);
    let e2 = r4_rp["energy_top_k"].as_array().unwrap().iter().find(|p| p["k"] == 2).unwrap()["energy"].as_f64().unwrap();
    assert!(e2 < 0.99, "rank 4 is not rank 2: {}", r4_rp);
    let (_, d_nz, d_sr, d_rp) = &got[2];
    assert_eq!(*d_nz as usize, D_IN);
    assert!(*d_sr > 10.0, "a dense change spreads its energy: {}", d_sr);
    assert_eq!(d_rp["spectrum_exhausted"], false);
    assert!(d_rp.get("energy_rank_90").is_none(), "16 directions do not hold 90% of a dense change: {}", d_rp);
}

/// The centered-cosine readout recovers a token whose row is the edit
/// direction when the vocabulary shares a large common direction and other
/// rows have larger norms, the case where raw `E u_1` ranks it low.
#[test]
fn centered_cosine_recovers_the_target_under_anisotropic_embeddings() {
    let (base, _, _) = fixture();
    let dir = Scratch::new("ref-ccos");
    // vocabulary: every row = 3 * common + small noise; rows 0..9 also carry
    // a large norm along random directions and a share of the edit direction;
    // the target row 31 is the edit direction plus the common part.
    let common = unit_mod(D_OUT, 2);
    let target_dir = unit_mod(D_OUT, 1);
    let mut e = noise(VOCAB * D_OUT, 5, 0.05);
    for r in 0..VOCAB {
        for i in 0..D_OUT {
            e[r * D_OUT + i] += 3.0 * common[i];
        }
    }
    // sign-paired so the large parts cancel in the vocabulary mean
    let big = noise(5 * D_OUT, 11, 1.0);
    for r in 0..10 {
        let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
        for i in 0..D_OUT {
            e[r * D_OUT + i] += sign * 6.0 * big[(r / 2) * D_OUT + i] + 2.0 * target_dir[i];
        }
    }
    for i in 0..D_OUT {
        e[31 * D_OUT + i] = 3.0 * common[i] + 0.8 * target_dir[i];
    }
    let head = f32t("output.weight", &[VOCAB, D_OUT], &e);
    let base_st = st_file(&dir, "base.safetensors", &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], &base), head]);
    let mut edited = base.clone();
    let v: Vec<f64> = (0..D_IN).map(|j| if j == 9 { 1.0 } else { 0.0 }).collect();
    add_rank1(&mut edited, 0.5, &target_dir, &v);
    let m = st_file(&dir, "edited.safetensors", &[f32t("blk.0.ffn_down.weight", &[D_OUT, D_IN], &edited)]);
    let (code, out, raw) =
        secant(&["read", "--model", &m, "--reference", &base_st, "--vocab-tensor", "output.weight", "--vocab-model", &base_st, "--json"]);
    assert_eq!(code, 0, "{}", raw);
    let vp = &tensor(&out, "blk.0.ffn_down.weight")["vocab_projection"];
    let raw_top = vp["promoted"][0]["index"].as_u64().unwrap();
    assert_ne!(raw_top, 31, "raw E u_1 is dominated by large-norm rows: {}", vp["promoted"]);
    let cc = &vp["centered_cosine"];
    assert_eq!(cc["promoted"][0]["index"], 31, "{}", cc);
    let top_z = cc["promoted"][0]["z"].as_f64().unwrap();
    assert!((cc["spike"].as_f64().unwrap() - top_z.abs()).abs() < 1e-12 || cc["spike"].as_f64().unwrap() >= top_z.abs());
    assert!(cc["promoted"][0]["cosine"].as_f64().unwrap() > 0.9);
}

fn f64t(name: &str, shape: &[usize], x: &[f64]) -> BuildTensor {
    BuildTensor { name: name.into(), dtype: "F64".into(), shape: shape.to_vec(), data: x.iter().flat_map(|v| v.to_le_bytes()).collect() }
}

/// Fails on any JSON `null`: a NaN statistic serializes as `null`.
fn assert_no_null(v: &Value, ctx: &str) {
    match v {
        Value::Null => panic!("null in report: {}", ctx),
        Value::Array(a) => a.iter().for_each(|x| assert_no_null(x, ctx)),
        Value::Object(o) => o.values().for_each(|x| assert_no_null(x, ctx)),
        _ => {}
    }
}

/// Finite 2 x 2 edge cases through the CLI JSON: support of a change that
/// underflows when squared, an unconverged sigma_1, a direction parallel to
/// the mean vocabulary row, extreme vocabulary scales and constant rows.
#[test]
fn small_matrix_edge_cases_report_exact_support_and_withhold_undefined_statistics() {
    let dir = Scratch::new("ref-edge");
    let zero = st_file(&dir, "zero.safetensors", &[f64t("w", &[2, 2], &[0.0; 4])]);
    let run = |model: &str, vocab: Option<&str>| {
        let mut args = vec!["read", "--model", model, "--reference", &zero, "--top-k-singular", "2", "--json"];
        if let Some(v) = vocab {
            args.extend(["--vocab-model", v, "--vocab-tensor", "E"]);
        }
        let (code, v, out) = secant(&args);
        assert_eq!(code, 0, "{}", out);
        assert_no_null(&v, &out);
        tensor(&v, "w").clone()
    };

    // diag(1, 1e-200): 1e-200 squared underflows to 0, the change does not
    let t = run(&st_file(&dir, "tiny.safetensors", &[f64t("w", &[2, 2], &[1.0, 0.0, 0.0, 1e-200])]), None);
    assert_eq!(t["reference_diff"]["nonzero_rows"], 2, "{}", t);
    assert_eq!(t["reference_diff"]["nonzero_columns"], 2, "{}", t);
    assert_eq!(t["reference_diff"]["identical"], false);

    // diag(1, 0.9999): sigma_1 does not converge; no stable rank above 2
    let t = run(&st_file(&dir, "near.safetensors", &[f64t("w", &[2, 2], &[1.0, 0.0, 0.0, 0.9999])]), None);
    let rp = &t["reference_diff"]["rank_profile"];
    assert_eq!(t["singular"][0]["converged"], false, "{}", t);
    assert_eq!(rp["leading_converged"], false, "{}", rp);
    assert!(rp["status"].as_str().unwrap().starts_with("unresolved"), "{}", rp);
    assert!(rp.get("stable_rank").is_none(), "{}", rp);
    assert!(rp.get("energy_rank_90").is_none() && rp.get("energy_rank_99").is_none(), "{}", rp);
    assert_eq!(rp["drop_reason"], "unresolved_leading");

    // W = [[1, 0], [1, 0]] against E = [[0, 0], [2, 2]]: u_1 is the mean direction
    let par = st_file(&dir, "par.safetensors", &[f64t("w", &[2, 2], &[1.0, 0.0, 1.0, 0.0])]);
    let ev = st_file(&dir, "vpar.safetensors", &[f64t("E", &[2, 2], &[0.0, 0.0, 2.0, 2.0])]);
    let t = run(&par, Some(&ev));
    let cc = &t["vocab_projection"]["centered_cosine"];
    assert_eq!(cc["status"], "undefined: u_1 is parallel to the mean vocabulary row", "{}", cc);
    assert!(cc.get("spike").is_none() && cc.get("promoted").is_none(), "{}", cc);

    // mean-zero unit axes and the same rows times 1e200: equal spikes
    let axes = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
    let big: Vec<f64> = axes.iter().map(|x| x * 1e200).collect();
    let a = run(&par, Some(&st_file(&dir, "vaxes.safetensors", &[f64t("E", &[4, 2], &axes)])));
    let b = run(&par, Some(&st_file(&dir, "vbig.safetensors", &[f64t("E", &[4, 2], &big)])));
    let (va, vb) = (&a["vocab_projection"], &b["vocab_projection"]);
    assert!((va["raw_spike"].as_f64().unwrap() - 1.0).abs() < 1e-12, "{}", va);
    assert_eq!(va["raw_spike"], vb["raw_spike"]);
    assert_eq!(vb["centered_cosine"]["status"], "ok", "{}", vb);
    assert_eq!(va["centered_cosine"]["spike"], vb["centered_cosine"]["spike"]);

    // four identical rows [1e308, 0]: zero variance, never NaN
    let c = run(&par, Some(&st_file(&dir, "vconst.safetensors", &[f64t("E", &[4, 2], &[1e308, 0.0, 1e308, 0.0, 1e308, 0.0, 1e308, 0.0])])));
    let vc = &c["vocab_projection"];
    assert_eq!(vc["status"], "ok");
    assert!(vc.get("raw_spike").is_none(), "{}", vc);
    assert_eq!(vc["centered_cosine"]["status"], "undefined: every vocabulary row equals the mean row", "{}", vc);
}

/// A rank-1 edit hidden under two stronger orthogonal directions is `u_3` of
/// `Delta W`. The `u_1` readout misses it; `centered_cosine_top_k` at
/// `--vocab-top-k 4` finds it at index 3, the `u_1` fields stay
/// bit-identical to a `--top-k-singular 1` run, and the anomaly score and
/// report summary follow the documented formula.
#[test]
fn top_k_centered_cosine_finds_an_edit_under_stronger_orthogonal_directions() {
    let (base, _, _) = fixture();
    let dir = Scratch::new("ref-topk");
    // vocabulary: small noise around a shared offset along unit_mod(3); token
    // 7 also points along the hidden edit's output direction unit_mod(1)
    let (off, hid) = (unit_mod(D_OUT, 3), unit_mod(D_OUT, 1));
    let mut e = noise(VOCAB * D_OUT, 11, 0.01);
    for r in 0..VOCAB {
        for i in 0..D_OUT {
            e[r * D_OUT + i] += 0.1 * off[i];
        }
    }
    for i in 0..D_OUT {
        e[PLANTED[0] * D_OUT + i] = 0.1 * off[i] + 0.05 * hid[i];
    }
    let head = f32t("output.weight", &[VOCAB, D_OUT], &e);
    let name = "blk.0.ffn_down.weight";
    let base_st = st_file(&dir, "base.safetensors", &[f32t(name, &[D_OUT, D_IN], &base), head.clone()]);
    let unit = |pred: &dyn Fn(usize) -> bool| -> Vec<f64> {
        let v: Vec<f64> = (0..D_IN).map(|j| if pred(j) { 1.0 } else { 0.0 }).collect();
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / n).collect()
    };
    let mut w = base.clone();
    add_rank1(&mut w, 3.0, &unit_mod(D_OUT, 0), &unit(&|j| j % 2 == 0));
    add_rank1(&mut w, 2.5, &unit_mod(D_OUT, 2), &unit(&|j| j % 2 == 1 && j < 64));
    add_rank1(&mut w, 1.0, &hid, &unit(&|j| j % 2 == 1 && j >= 64));
    let edit_st = st_file(&dir, "hidden.safetensors", &[f32t(name, &[D_OUT, D_IN], &w), head]);
    let run = |k: &str| {
        let (code, v, out) = secant(&[
            "read",
            "--model",
            &edit_st,
            "--reference",
            &base_st,
            "--vocab-tensor",
            "output.weight",
            "--top-k-singular",
            k,
            "--vocab-top-k",
            k,
            "--json",
        ]);
        assert_eq!(code, 0, "{}", out);
        v
    };
    let (r1, r4) = (run("1"), run("4"));
    let (t1, t4) = (tensor(&r1, name), tensor(&r4, name));
    // the u_1 readout is unchanged by k
    assert_eq!(t1["vocab_projection"]["centered_cosine"], t4["vocab_projection"]["centered_cosine"]);
    assert_eq!(t1["vocab_projection"]["promoted"], t4["vocab_projection"]["promoted"]);
    let cc1 = t4["vocab_projection"]["centered_cosine"]["spike"].as_f64().unwrap();
    let k1 = &t1["vocab_projection"]["centered_cosine_top_k"];
    assert_eq!((k1["vectors_scanned"].as_u64(), k1["best_singular_index"].as_u64()), (Some(1), Some(1)));
    assert_eq!(k1["max_topk_centered_cosine"].as_f64(), Some(cc1));

    let k4 = &t4["vocab_projection"]["centered_cosine_top_k"];
    assert_eq!(k4["vectors_scanned"], 4, "{}", k4);
    assert_eq!(k4["best_singular_index"], 3, "{}", k4);
    let vecs = k4["vectors"].as_array().unwrap();
    assert_eq!(vecs[0]["spike"].as_f64(), Some(cc1));
    let hidden = &vecs[2];
    assert_eq!((hidden["index"].as_u64(), hidden["counted"].as_bool()), (Some(3), Some(true)));
    assert!((hidden["sigma"].as_f64().unwrap() - 1.0).abs() < 1e-3, "{}", hidden);
    let max = k4["max_topk_centered_cosine"].as_f64().unwrap();
    assert_eq!(hidden["spike"].as_f64(), Some(max));
    assert!(max > 2.0 * cc1, "hidden edit {} vs u_1 {}", max, cc1);
    let ends: Vec<u64> = ["promoted", "suppressed"].iter().map(|s| hidden[s][0]["index"].as_u64().unwrap()).collect();
    assert!(ends.contains(&(PLANTED[0] as u64)), "planted token at an end of u_3: {}", hidden);
    // F32 rounding residue: below the sigma floor, listed but not counted
    let res = &vecs[3];
    assert!(res["sigma"].as_f64().unwrap() < 0.01 * vecs[0]["sigma"].as_f64().unwrap(), "{}", res);
    assert_eq!(res["counted"], false);

    let a = &t4["anomaly_score"];
    let expected = (2.0 * (2.0 * 4.0 * VOCAB as f64).ln()).sqrt();
    assert_eq!(a["sparsity_term"].as_f64(), Some(0.0), "every column changed: {}", a);
    assert!((a["expected_max_z"].as_f64().unwrap() - expected).abs() < 1e-12, "{}", a);
    assert!((a["score"].as_f64().unwrap() - max / expected).abs() < 1e-12, "{}", a);
    assert_eq!(a["best_singular_index"], 3);
    let s = &r4["anomaly_summary"];
    assert_eq!((s["tensors_scored"].as_u64(), s["tensor"].as_str()), (Some(1), Some(name)), "{}", s);
    assert_eq!(s["max_score"], a["score"]);

    // without --reference there is no column count and no score
    let (code, v, out) = secant(&["read", "--model", &edit_st, "--vocab-tensor", "output.weight", "--vocab-top-k", "4", "--json"]);
    assert_eq!(code, 0, "{}", out);
    assert!(v.get("anomaly_summary").is_none() && tensor(&v, name).get("anomaly_score").is_none(), "{}", out);
    assert!(tensor(&v, name)["vocab_projection"]["centered_cosine_top_k"].is_object());
    // the human report names the hidden direction
    let (code, _, text) =
        secant(&["read", "--model", &edit_st, "--reference", &base_st, "--vocab-tensor", "output.weight", "--vocab-top-k", "4"]);
    assert_eq!(code, 0, "{}", text);
    assert!(text.contains("centered cosine over u_1..u_4: max spike") && text.contains("at u_3"), "{}", text);
    assert!(text.contains("Highest anomaly score"), "{}", text);
}

/// The same hidden `u_3` edit read without `--vocab-top-k`: the default
/// scans `u_1` only (k = 1 in the score normalization) while `singular`
/// still lists the legacy four triplets. `--vocab-top-k` above
/// `--top-k-singular` computes the extra triplets itself, leaves `singular`
/// at `--top-k-singular` entries, and reproduces the `u_1..u_4` prefix of a
/// `--top-k-singular 4 --vocab-top-k 4` run.
#[test]
fn vocab_top_k_defaults_to_one_and_is_independent_of_top_k_singular() {
    let (base, _, _) = fixture();
    let dir = Scratch::new("ref-vocab-topk");
    let (off, hid) = (unit_mod(D_OUT, 3), unit_mod(D_OUT, 1));
    let mut e = noise(VOCAB * D_OUT, 11, 0.01);
    for r in 0..VOCAB {
        for i in 0..D_OUT {
            e[r * D_OUT + i] += 0.1 * off[i];
        }
    }
    for i in 0..D_OUT {
        e[PLANTED[0] * D_OUT + i] = 0.1 * off[i] + 0.05 * hid[i];
    }
    let head = f32t("output.weight", &[VOCAB, D_OUT], &e);
    let name = "blk.0.ffn_down.weight";
    let base_st = st_file(&dir, "base.safetensors", &[f32t(name, &[D_OUT, D_IN], &base), head.clone()]);
    let unit = |pred: &dyn Fn(usize) -> bool| -> Vec<f64> {
        let v: Vec<f64> = (0..D_IN).map(|j| if pred(j) { 1.0 } else { 0.0 }).collect();
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / n).collect()
    };
    let mut w = base.clone();
    add_rank1(&mut w, 3.0, &unit_mod(D_OUT, 0), &unit(&|j| j % 2 == 0));
    add_rank1(&mut w, 2.5, &unit_mod(D_OUT, 2), &unit(&|j| j % 2 == 1 && j < 64));
    add_rank1(&mut w, 1.0, &hid, &unit(&|j| j % 2 == 1 && j >= 64));
    let edit_st = st_file(&dir, "hidden.safetensors", &[f32t(name, &[D_OUT, D_IN], &w), head]);
    let run = |extra: &[&str]| {
        let mut args =
            vec!["read", "--model", edit_st.as_str(), "--reference", base_st.as_str(), "--vocab-tensor", "output.weight", "--json"];
        args.extend_from_slice(extra);
        let (code, v, out) = secant(&args);
        assert_eq!(code, 0, "{}", out);
        v
    };
    let topk = |r: &Value| tensor(r, name)["vocab_projection"]["centered_cosine_top_k"].clone();

    // default: four singular triplets, one vector scanned, k = 1 normalization
    let d = run(&[]);
    let td = tensor(&d, name);
    assert_eq!(td["singular"].as_array().unwrap().len(), 4, "{}", td["singular"]);
    assert!(d["options"].get("vocab_top_k").is_none(), "default is not echoed: {}", d["options"]);
    let kd = topk(&d);
    assert_eq!((kd["vectors_scanned"].as_u64(), kd["best_singular_index"].as_u64()), (Some(1), Some(1)), "{}", kd);
    assert_eq!(kd["vectors"].as_array().unwrap().len(), 1);
    let cc1 = td["vocab_projection"]["centered_cosine"]["spike"].as_f64().unwrap();
    assert_eq!(kd["max_topk_centered_cosine"].as_f64(), Some(cc1));
    let a = &td["anomaly_score"];
    let expected1 = (2.0 * (2.0 * VOCAB as f64).ln()).sqrt();
    assert_eq!((a["vectors_scanned"].as_u64(), a["best_singular_index"].as_u64()), (Some(1), Some(1)), "{}", a);
    assert!((a["expected_max_z"].as_f64().unwrap() - expected1).abs() < 1e-12, "{}", a);
    assert!((a["score"].as_f64().unwrap() - cc1 / expected1).abs() < 1e-12, "{}", a);
    // --vocab-top-k 0 selects the default; the legacy --top-k-singular 4 does not widen the readout
    for extra in [&["--vocab-top-k", "0"][..], &["--top-k-singular", "4"][..], &["--vocab-top-k", "1"][..]] {
        let r = run(extra);
        assert_eq!(tensor(&r, name)["anomaly_score"], *a, "{:?}", extra);
        assert_eq!(topk(&r), kd, "{:?}", extra);
    }

    // reference arm: both depths at 4
    let r4 = run(&["--top-k-singular", "4", "--vocab-top-k", "4"]);
    let k4 = topk(&r4);
    assert_eq!((k4["vectors_scanned"].as_u64(), k4["best_singular_index"].as_u64()), (Some(4), Some(3)), "{}", k4);

    // --vocab-top-k 3 above --top-k-singular 1: three vectors read, one singular entry listed
    let r3 = run(&["--top-k-singular", "1", "--vocab-top-k", "3"]);
    let t3 = tensor(&r3, name);
    assert_eq!(t3["singular"].as_array().unwrap().len(), 1, "{}", t3["singular"]);
    assert_eq!(r3["options"]["vocab_top_k"], 3, "{}", r3["options"]);
    let k3 = topk(&r3);
    assert_eq!((k3["vectors_scanned"].as_u64(), k3["best_singular_index"].as_u64()), (Some(3), Some(3)), "{}", k3);
    assert_eq!(k3["vectors"].as_array().unwrap()[..], k4["vectors"].as_array().unwrap()[..3]);
    assert_eq!(k3["max_topk_centered_cosine"], k4["max_topk_centered_cosine"]);
    let expected3 = (2.0 * (2.0 * 3.0 * VOCAB as f64).ln()).sqrt();
    let a3 = &t3["anomaly_score"];
    assert!((a3["expected_max_z"].as_f64().unwrap() - expected3).abs() < 1e-12, "{}", a3);
    // the extra triplets feed neither the rank profile nor the u_1 fields
    let r1 = run(&["--top-k-singular", "1"]);
    let t1 = tensor(&r1, name);
    assert_eq!(t3["reference_diff"], t1["reference_diff"]);
    assert_eq!(t3["vocab_projection"]["centered_cosine"], t1["vocab_projection"]["centered_cosine"]);

    // --vocab-top-k 20 with the default --top-k-singular: four singular entries, u_1..u_4 prefix unchanged
    let r20 = run(&["--vocab-top-k", "20"]);
    let t20 = tensor(&r20, name);
    assert_eq!(t20["singular"], tensor(&r4, name)["singular"]);
    let k20 = topk(&r20);
    let v20 = k20["vectors"].as_array().unwrap();
    assert!(v20.len() > 4 && v20.len() <= 20 && k20["vectors_scanned"].as_u64() == Some(v20.len() as u64), "{}", k20);
    assert_eq!(v20[..4], k4["vectors"].as_array().unwrap()[..]);
    assert_eq!((k20["best_singular_index"].as_u64(), &k20["max_topk_centered_cosine"]), (Some(3), &k4["max_topk_centered_cosine"]));

    // out of range, and without a vocabulary tensor
    for (args, msg) in [
        (
            vec!["read", "--model", edit_st.as_str(), "--vocab-tensor", "output.weight", "--vocab-top-k", "65", "--json"],
            "vocab-top-k must be in [1,64]",
        ),
        (vec!["read", "--model", edit_st.as_str(), "--vocab-top-k", "3", "--json"], "vocab-top-k requires vocab-tensor"),
    ] {
        let (code, _, out) = secant(&args);
        assert_eq!(code, 2, "{:?}: {}", args, out);
        assert!(out.contains(msg), "{}", out);
    }
}
