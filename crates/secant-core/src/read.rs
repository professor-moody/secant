//! Static weight-space reader (`secant read`): per-tensor Frobenius norm,
//! leading singular triplets by deterministic float64 power iteration with
//! deflation, highest-L2 logical input columns (the sparse column selector
//! `compose` consumes), structural anomalies, and the projection of the
//! leading left singular vector `u_1` through a vocabulary unembedding matrix.
//!
//! Determinism contract (mirrors `internal/wsp/read.go`): single-threaded,
//! fixed summation order, a fixed splitmix64 start vector, and every
//! multiply-add as two separately rounded float64 operations (Rust never
//! contracts them), so the same inputs give bit-identical reports on arm64 and
//! amd64. The `--go-arm64-fma` switch deliberately does NOT affect this
//! module: the oracle blocks fusion here with explicit conversions.
//!
//! Extension over the oracle: `Q8_0` / `Q4_K` 2-D tensors are dequantized row
//! by row (ggml float32 semantics) and analysed like any other matrix.

use crate::container::*;
use crate::dtype::*;
use crate::error::{Error, Result};
use crate::numeric::go_fmt_g;
use crate::quant;
use crate::subspace::{npy_bytes_f64, top_k_abs_indices};
use serde::Serialize;
use std::os::unix::fs::MetadataExt;

pub const READ_SCHEMA: &str = "secant.wsp.read.v1";

const MAX_TENSOR_BYTES: i64 = 2 << 30;
const MAX_ITERS: usize = 1000;
const CONVERGE_TOL: f64 = 1e-13;
const RESIDUAL_TOL: f64 = 1e-10;
const START_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const RANK_FLOOR: f64 = 1e-12;
const COLLAPSE_RATIO: f64 = 1e-3;
const SPIKE_MADS: f64 = 10.0;
const SPIKE_MIN_RATIO: f64 = 2.0;
const MAX_MAGNITUDE: f64 = 1e150;
const MAX_EXAMPLES: usize = 32;
const VEC_PREVIEW: usize = 16;
const VOCAB_TOP_N: usize = 16;
const MAD_SCALE: f64 = 1.4826;
const POLICY_VERSION: &str = "wsp-read-v1";
const SIGN_CONVENTION: &str = "sign convention: the largest-magnitude component of v_1 is positive; u_1 follows so that W v_1 = sigma_1 u_1. Promoted and suppressed token lists swap under the opposite sign.";

#[derive(Debug, Clone, Default, Serialize)]
pub struct ReadOptions {
    pub model: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub tensor: String,
    pub top_cols: usize,
    pub top_k_singular: usize,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub vocab_tensor: String,
    pub detect_anomalies: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub vectors_out: String,
    /// Secant extension (Milestone S-2; omitted when false): report the
    /// Marchenko-Pastur bulk edge and `sigma_1 / sigma_MP` per 2-D tensor.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub marchenko_pastur: bool,
    /// Flag threshold on `sigma_1 / sigma_MP`; 0 takes the default. Serialized
    /// only with `marchenko_pastur`.
    #[serde(skip_serializing_if = "is_zero_f")]
    pub mp_threshold: f64,
    /// Secant extension (Horizon 2, omitted when empty): a trusted base
    /// checkpoint. Every spectral statistic of a selected tensor then
    /// describes `Delta W = W - W_ref` (same-named tensor, same logical
    /// geometry), so a rank-1 edit that sits inside a trained matrix's own
    /// spectrum becomes the dominant singular direction. The vocabulary
    /// tensor, when given, is read from `model`, not from the reference.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reference: String,
    /// Secant extension (`audit-trojan --rank-k`, omitted when 0): report the
    /// cumulative top-k singular energy `sum sigma_i^2 / ||M||_F^2` (k in
    /// {1, 2, 4, 8}) of each 2-D tensor, and with a vocabulary tensor the
    /// rank-k subspace coherence of every token. The reader computes
    /// `max(top_k_singular, rank_k)` triplets; `singular`, the
    /// Marchenko-Pastur block and its notes still use the first
    /// `top_k_singular` only, so enabling this never changes them.
    #[serde(skip_serializing_if = "is_zero")]
    pub rank_k: usize,
    /// Secant extension (omitted when empty): read `vocab_tensor` from this
    /// checkpoint instead of `model`. A delta-only file (only the edited
    /// tensors) has no unembedding of its own; pass the base checkpoint.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub vocab_model: String,
    /// Secant extension (omitted at the default 1): how many left singular
    /// vectors `u_1 .. u_k` the `centered_cosine_top_k` readout and
    /// `anomaly_score` scan, 1..64 (0 selects 1). Needs `vocab_tensor`. The
    /// reader then computes `max(top_k_singular, rank_k, vocab_top_k)`
    /// triplets; `singular`, `rank_profile`, the Marchenko-Pastur block and
    /// the rank-k block still use their own counts, so raising this never
    /// changes them.
    #[serde(skip_serializing_if = "is_default_vocab_top_k")]
    pub vocab_top_k: usize,
}

/// Default `--vocab-top-k`: the `u_1` readout only.
pub const VOCAB_TOP_K_DEFAULT: usize = 1;

fn is_default_vocab_top_k(v: &usize) -> bool {
    *v <= VOCAB_TOP_K_DEFAULT
}

/// Default `sigma_1 / sigma_MP` flag threshold.
pub const MP_DEFAULT_THRESHOLD: f64 = 1.5;

fn is_zero_f(v: &f64) -> bool {
    *v == 0.0
}

#[derive(Debug, Clone, Serialize)]
pub struct VecEntry {
    pub index: usize,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ColNorm {
    pub col: usize,
    pub l2: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SingularInfo {
    pub sigma: f64,
    pub iterations: usize,
    pub converged: bool,
    pub residual: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ColStats {
    pub min: f64,
    pub median: f64,
    pub max: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Anomalies {
    pub zero_rows: usize,
    pub zero_row_examples: Vec<usize>,
    pub collapsed_rows: usize,
    pub collapsed_row_examples: Vec<usize>,
    pub median_row_l2: f64,
    pub spike_cols: usize,
    pub spike_col_examples: Vec<ColNorm>,
    pub rule: String,
    pub flagged: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct VocabProjection {
    pub status: String,
    #[serde(skip_serializing_if = "is_zero")]
    pub vocab_size: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub promoted: Vec<VecEntry>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub suppressed: Vec<VecEntry>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note: String,
    /// `max_t |z_t - mean(z)| / sd(z)` of the raw scores `z = E u_1` (population
    /// sd): how far the most extreme token sits from the vocabulary bulk. Raw
    /// scores scale with each row's norm and share the embedding's common
    /// direction, so this is comparable only within one model family. Absent
    /// when every raw score is equal to working precision.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_spike: Option<f64>,
    /// The same readout after removing row norms and the shared mean
    /// direction (see [`CenteredCosine`]). Its maximum z-score still depends
    /// on vocabulary size and on the score distribution.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centered_cosine: Option<CenteredCosine>,
    /// The centered-cosine readout of the left singular vectors `u_1 .. u_k`
    /// (`k` = `--vocab-top-k`, default 1), see [`CenteredCosineTopK`].
    /// Entry 1 repeats `centered_cosine` (same numbers).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centered_cosine_top_k: Option<CenteredCosineTopK>,
}

/// Centered-cosine spikes of `u_1 .. u_k`. An edit can sit below other
/// directions of `Delta W` (for example a rank-1 implant hidden under
/// stronger orthogonal noise), so its token readout is in some `u_i` with
/// `i > 1`. `max_topk_centered_cosine` is the largest spike over the
/// vectors that count (`counted: true`): `u_1`, and every later vector whose
/// power iteration converged and whose singular value is at least
/// `sigma_floor_relative * sigma_1`. `best_singular_index` is its 1-based
/// index (lowest index on ties). Vectors that do not count are still listed.
/// Two kinds are left out: a non-converged vector (after an exactly low-rank
/// spectrum is used up, power iteration re-finds an earlier direction
/// without converging), and the tiny directions left by rounding the edited
/// weights to their storage dtype, whose token readout can be as spiky as a
/// real edit.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CenteredCosineTopK {
    pub vectors_scanned: usize,
    pub sigma_floor_relative: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_topk_centered_cosine: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_singular_index: Option<usize>,
    pub vectors: Vec<SingularVectorCosine>,
}

/// Default `sigma_floor_relative` of [`CenteredCosineTopK`].
pub const TOPK_SIGMA_FLOOR: f64 = 1e-2;

/// One `u_i` of [`CenteredCosineTopK`]: its singular value, convergence,
/// whether it counts toward the maximum, its spike and the [`TOPK_TOKENS`]
/// most promoted and suppressed tokens.
#[derive(Debug, Clone, Serialize)]
pub struct SingularVectorCosine {
    pub index: usize,
    pub sigma: f64,
    pub converged: bool,
    pub counted: bool,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spike: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub promoted: Vec<TokenScore>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub suppressed: Vec<TokenScore>,
}

/// Tokens listed per vector in [`SingularVectorCosine`].
pub const TOPK_TOKENS: usize = 4;

/// Geometry-normalized vocabulary readout of a direction `u` (unit, in the
/// model dimension). With `mu` the mean vocabulary row:
///
/// * each row is centered and scaled to unit length, `e_t = (E_t - mu) / ||E_t - mu||`;
/// * the mean direction is removed from `u`, `w = u - (u . mu_hat) mu_hat`, then `w` is scaled to unit length;
/// * `c_t = e_t . w` is a cosine in [-1, 1], and `z_t = (c_t - mean(c)) / sd(c)`.
///
/// Row norms and the shared mean direction dominate raw `E u` in some
/// families (a target token can rank past 1000 even when `u` is its own
/// embedding row). `c_t` does not depend on row norms, and the mean
/// component is removed from both sides. `spike = max_t |z_t|`. `status` is
/// `undefined: ...` (no spike) when `u` is zero or parallel to `mu`, every
/// row equals `mu`, or every cosine is equal, each to working precision.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CenteredCosine {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spike: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sd: Option<f64>,
    /// Rows equal to the mean row to working precision (no direction); they
    /// score `c_t = 0`.
    #[serde(skip_serializing_if = "is_zero")]
    pub degenerate_rows: usize,
    /// Highest `c_t` first (ties by ascending index).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub promoted: Vec<TokenScore>,
    /// Lowest `c_t` first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub suppressed: Vec<TokenScore>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenScore {
    pub index: usize,
    pub cosine: f64,
    pub z: f64,
}

/// Per-vocabulary constants of [`CenteredCosine`], computed once per run.
/// Every quantity is of `E / scale`, where `scale` is the largest `|E_ij|`, so
/// no sum or sum of squares over finite rows can overflow.
pub(crate) struct VocabGeometry {
    scale: f64,
    mean: Vec<f64>,
    /// `||mu||`; 0 means there is no mean direction to remove (the mean row
    /// is zero to working precision).
    mean_norm: f64,
    /// Bound on the rounding error of `mean` (Euclidean, scaled units).
    mean_err: f64,
    centered_norm: Vec<f64>,
    /// Rows whose centered norm is within `mean_err` of 0: equal to the mean
    /// row to working precision, so they have no direction.
    degenerate: Vec<bool>,
}

/// Relative rounding-error bound of a float64 sum or dot product of `n` terms.
fn roundoff(n: usize) -> f64 {
    4.0 * n.max(1) as f64 * f64::EPSILON
}

impl VocabGeometry {
    pub(crate) fn of(e: &Dense) -> Result<VocabGeometry> {
        if e.rows == 0 || e.cols == 0 {
            return Err(Error::msg(format!("vocab matrix is {} x {}; both dimensions must be positive", e.rows, e.cols)));
        }
        let mut buf = vec![0f64; e.cols];
        let mut scale = 0f64;
        for r in 0..e.rows {
            e.row(r, &mut buf)?;
            for x in &buf {
                if !x.is_finite() {
                    return Err(Error::msg("vocab matrix holds non-finite values; projection undefined"));
                }
                scale = scale.max(x.abs());
            }
        }
        if scale == 0.0 {
            scale = 1.0;
        }
        let mut mean = vec![0f64; e.cols];
        for r in 0..e.rows {
            e.row(r, &mut buf)?;
            for (m, x) in mean.iter_mut().zip(&buf) {
                *m += *x / scale;
            }
        }
        let n = e.rows as f64;
        for m in mean.iter_mut() {
            *m /= n;
        }
        // Each scaled element is at most 1, so each mean component is off by
        // at most `roundoff(rows)`.
        let mean_err = roundoff(e.rows) * (e.cols as f64).sqrt();
        let mut centered_norm = vec![0f64; e.rows];
        let mut degenerate = vec![false; e.rows];
        for r in 0..e.rows {
            e.row(r, &mut buf)?;
            let mut acc = 0f64;
            for (x, m) in buf.iter().zip(&mean) {
                let d = *x / scale - m;
                let sq = d * d;
                acc += sq;
            }
            centered_norm[r] = acc.sqrt();
            degenerate[r] = centered_norm[r] <= mean_err;
        }
        let mut mean_norm = norm2_nf(&mean);
        if mean_norm <= mean_err {
            mean_norm = 0.0;
        }
        Ok(VocabGeometry { scale, mean, mean_norm, mean_err, centered_norm, degenerate })
    }
}

/// Population mean and sd of `v` (finite values), then `max |v - mean| / sd`.
/// The values are divided by `max |v|` before any sum, so the result does
/// not depend on their scale and no sum of squares overflows. The spike is
/// `None` when the values are equal to working precision: `sd` at most
/// `floor` (the rounding error of each value, in the units of `v`) or at
/// most `roundoff(n) * max |v|` (the rounding error of the mean).
fn spike_of(v: &[f64], floor: f64) -> (f64, f64, Option<f64>) {
    let scale = v.iter().fold(0f64, |a, x| a.max(x.abs()));
    if v.is_empty() || scale == 0.0 || !scale.is_finite() {
        return (0.0, 0.0, None);
    }
    let n = v.len() as f64;
    let mut sum = 0f64;
    for x in v {
        sum += *x / scale;
    }
    let mean = sum / n;
    let (mut ss, mut dev) = (0f64, 0f64);
    for x in v {
        let d = *x / scale - mean;
        let sq = d * d;
        ss += sq;
        dev = dev.max(d.abs());
    }
    let sd = (ss / n).sqrt();
    let spread = sd > roundoff(v.len()) && sd * scale > floor;
    (mean * scale, sd * scale, if spread { Some(dev / sd) } else { None })
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}
fn is_zero_i(v: &i64) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorSpectrum {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    #[serde(skip_serializing_if = "is_zero")]
    pub logical_out: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub logical_in: usize,
    pub elements: i64,
    pub status: String,
    pub nonfinite_elements: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frobenius: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub singular: Vec<SingularInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub u1_norm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v1_norm: Option<f64>,
    #[serde(rename = "u1_top_abs", skip_serializing_if = "Vec::is_empty")]
    pub u1_top: Vec<VecEntry>,
    #[serde(rename = "v1_top_abs", skip_serializing_if = "Vec::is_empty")]
    pub v1_top: Vec<VecEntry>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub top_cols: Vec<ColNorm>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub col_l2: Option<ColStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anomalies: Option<Anomalies>,
    #[serde(rename = "vocab_projection", skip_serializing_if = "Option::is_none")]
    pub vocab: Option<VocabProjection>,
    /// Secant extension (`--marchenko-pastur`): bulk edge and spike ratio.
    #[serde(rename = "marchenko_pastur", skip_serializing_if = "Option::is_none")]
    pub spectral_bulk: Option<crate::mp::SpectralBulk>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Secant extension (`--reference`): present on every selected tensor of
    /// a reference run; says whether the statistics above are of `Delta W`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_diff: Option<ReferenceDiff>,
    /// Secant extension (`audit-trojan --rank-k`): cumulative top-k energy
    /// and vocabulary coherence of this tensor (of `Delta W` under `--reference`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank_k: Option<crate::rankk::RankK>,
    /// Secant extension (`--reference` with `--vocab-tensor`): one number
    /// that combines the top-k centered cosine and column sparsity of
    /// `Delta W`, see [`AnomalyScore`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anomaly_score: Option<AnomalyScore>,
}

/// Combined anomaly score of one compared tensor:
///
/// * `cosine_term = max_topk_centered_cosine / expected_max_z`, where
///   `expected_max_z = sqrt(2 ln(2 k V))` is the usual size of the largest
///   `|z|` among `k V` independent standard normal scores (`k` vectors
///   scanned, `V` vocabulary rows). It is near 1 for a direction with no
///   token preference, whatever the vocabulary size or `k`.
/// * `sparsity_term = log2((C + 1) / (n + 1))` with `C` logical input
///   columns and `n` of them changed (add-one smoothing): 0 when every column
///   changed, about `log2(C / n)` bits for an `n`-column edit.
/// * `score = cosine_term + sparsity_term`.
///
/// The cosine term varies continuously, so two different tensors almost
/// never tie. Neither term needs a benign reference set; the score ranks
/// tensors and files, and any alarm threshold must still be calibrated on
/// known-benign changes of the same model family.
#[derive(Debug, Clone, Serialize)]
pub struct AnomalyScore {
    pub score: f64,
    pub cosine_term: f64,
    pub sparsity_term: f64,
    pub max_topk_centered_cosine: f64,
    pub best_singular_index: usize,
    pub expected_max_z: f64,
    pub vectors_scanned: usize,
    pub vocab_size: usize,
    pub nonzero_columns: usize,
    pub logical_columns: usize,
}

/// Report-level summary of [`AnomalyScore`]: the highest-scoring tensor.
#[derive(Debug, Clone, Serialize)]
pub struct AnomalySummary {
    pub rule: &'static str,
    pub tensors_scored: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_score: Option<f64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub tensor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_singular_index: Option<usize>,
}

/// Rule text carried by [`AnomalySummary`].
pub const ANOMALY_RULE: &str = "score = max_topk_centered_cosine / sqrt(2 ln(2 k V)) + log2((C + 1) / (nonzero_columns + 1)); k = vectors scanned, V = vocabulary rows, C = logical input columns; uncalibrated ranking score, not a verdict";

/// The [`AnomalyScore`] of a compared 2-D tensor, or `None` when its
/// top-k centered cosine has no maximum or its column count is unknown.
pub fn anomaly_score(t: &TensorSpectrum) -> Option<AnomalyScore> {
    let d = t.reference_diff.as_ref().filter(|d| d.status == "compared")?;
    let n = d.nonzero_columns?;
    let c = t.logical_in;
    let vp = t.vocab.as_ref()?;
    let tk = vp.centered_cosine_top_k.as_ref()?;
    let (m, best) = (tk.max_topk_centered_cosine?, tk.best_singular_index?);
    if c == 0 || vp.vocab_size == 0 || tk.vectors_scanned == 0 {
        return None;
    }
    let expected = (2.0 * (2.0 * tk.vectors_scanned as f64 * vp.vocab_size as f64).ln()).sqrt();
    let cosine_term = m / expected;
    let sparsity_term = ((c as f64 + 1.0) / (n.min(c) as f64 + 1.0)).log2();
    Some(AnomalyScore {
        score: cosine_term + sparsity_term,
        cosine_term,
        sparsity_term,
        max_topk_centered_cosine: m,
        best_singular_index: best,
        expected_max_z: expected,
        vectors_scanned: tk.vectors_scanned,
        vocab_size: vp.vocab_size,
        nonzero_columns: n,
        logical_columns: c,
    })
}

/// The highest [`AnomalyScore`] over `tensors` (ties: first by name).
pub fn anomaly_summary(tensors: &[TensorSpectrum]) -> AnomalySummary {
    let mut s = AnomalySummary { rule: ANOMALY_RULE, tensors_scored: 0, max_score: None, tensor: String::new(), best_singular_index: None };
    for t in tensors {
        let Some(a) = t.anomaly_score.as_ref() else { continue };
        s.tensors_scored += 1;
        let better = match s.max_score {
            None => true,
            Some(m) => a.score > m || (a.score == m && t.name < s.tensor),
        };
        if better {
            s.max_score = Some(a.score);
            s.tensor = t.name.clone();
            s.best_singular_index = Some(a.best_singular_index);
        }
    }
    s
}

/// Per-tensor outcome of a `--reference` comparison. `status` is `compared`
/// only when the reference holds the same-named tensor with the same logical
/// geometry; every other value is `skipped: <reason>` and the tensor carries
/// no `Delta W` statistics (never a number computed against a mismatch).
#[derive(Debug, Clone, Serialize)]
pub struct ReferenceDiff {
    pub status: String,
    /// Always `delta_w` when `status == "compared"`: the Frobenius norm,
    /// column statistics, anomalies and spectrum of the tensor are `W - W_ref`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub basis: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reference_dtype: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_frobenius: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_frobenius: Option<f64>,
    /// `||Delta W||_F / ||W_ref||_F`, absent when the reference norm is 0 or undefined.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative_delta: Option<f64>,
    /// `Delta W` is exactly zero everywhere (the two payloads decode equal).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identical: Option<bool>,
    /// `sigma_1^2 / ||Delta W||_F^2`: near 1 means the whole difference is one
    /// rank-1 direction (a targeted edit); small means diffuse change (a
    /// fine-tune). Absent when the delta is zero or has no computed spectrum.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma1_energy_fraction: Option<f64>,
    /// Logical input columns of `Delta W` holding any nonzero value. A
    /// k-column edit (`compose --top-k`) reads exactly k here.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nonzero_columns: Option<usize>,
    /// Logical output rows of `Delta W` holding any nonzero value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nonzero_rows: Option<usize>,
    /// Shape of the `Delta W` spectrum from the computed singular values.
    /// Absent when the delta is zero or has no computed spectrum.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank_profile: Option<RankProfile>,
}

/// How many directions `Delta W` occupies, from the leading singular values
/// the run computed (`--top-k-singular`; `audit-trojan --rank-k` adds more).
/// A rank-1 or single-column edit has `stable_rank` near 1 and
/// `energy_top_k[k=1]` near 1; a rank-r LoRA merge reaches
/// `energy_top_k[k=r]` near 1 (BF16 rounding of `W + B A` adds a small
/// full-rank residue). A dense update spreads energy over more directions,
/// but training every parameter sets no lower bound on the rank of any one
/// tensor's update.
#[derive(Debug, Clone, Serialize)]
pub struct RankProfile {
    /// `ok`, or `unresolved: <reason>` when `sigma_1` did not converge or is
    /// inconsistent with the matrix size. An unresolved profile has no
    /// `stable_rank`, energy curve or energy ranks.
    pub status: String,
    /// The power iteration for `sigma_1` met its convergence test.
    pub leading_converged: bool,
    /// Every computed singular value met its convergence test.
    pub all_converged: bool,
    /// `||Delta W||_F^2 / sigma_1^2`, in `[1, min(rows, cols)]`. Needs only a
    /// converged `sigma_1`, so it does not depend on k.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stable_rank: Option<f64>,
    /// Singular values the energy curve uses.
    pub singular_computed: usize,
    /// Computed values left out of the curve (see `drop_reason`).
    #[serde(skip_serializing_if = "_z_usize")]
    pub values_dropped: usize,
    /// Why the curve stops before the last computed value:
    /// `exhausted_repeat`: the curve already holds all of the energy, and
    /// power iteration re-found an earlier direction after deflation used up
    /// an exactly low-rank spectrum;
    /// `unconverged_order`: a value exceeds its predecessor (or pushes the
    /// energy past 1) before the energy is exhausted, so the order of the
    /// computed values is unresolved and the curve ends at a lower bound;
    /// `unresolved_leading`: `sigma_1` itself is unresolved (see `status`).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub drop_reason: String,
    /// Cumulative `sum_{i<=k} sigma_i^2 / ||Delta W||_F^2` at k = 1, 2, 4,
    /// 8, 16, 32, 64 up to `singular_computed`, and at `singular_computed`.
    /// A non-converged value after `sigma_1` under-estimates its singular
    /// value (`all_converged` is then false), so the curve is a lower bound.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub energy_top_k: Vec<crate::rankk::EnergyPoint>,
    /// Smallest k whose cumulative energy reaches 0.90 / 0.99; absent when
    /// the curve does not reach it (the rank is then larger than
    /// `singular_computed`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_rank_90: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_rank_99: Option<usize>,
    /// The curve holds all of the energy (to 1e-8): `Delta W` has exactly
    /// `singular_computed` directions above the rank floor.
    pub spectrum_exhausted: bool,
}

fn _z_usize(n: &usize) -> bool {
    *n == 0
}

/// Relative slack for the prefix rule in [`rank_profile`].
const PROFILE_SLACK: f64 = 1e-6;

/// The rank profile of a `rows x cols` delta with Frobenius energy `frob_sq`
/// and computed singular values `singular` in solver order (empty, zero
/// energy or a zero `sigma_1` gives `None`).
pub fn rank_profile(singular: &[SingularInfo], frob_sq: f64, rows: usize, cols: usize) -> Option<RankProfile> {
    let first = singular.first()?;
    if !frob_sq.is_finite() || frob_sq <= 0.0 || !first.sigma.is_finite() || first.sigma <= 0.0 {
        return None;
    }
    let mut p = RankProfile {
        status: "ok".into(),
        leading_converged: first.converged,
        all_converged: singular.iter().all(|s| s.converged),
        stable_rank: None,
        singular_computed: 0,
        values_dropped: singular.len(),
        drop_reason: "unresolved_leading".into(),
        energy_top_k: vec![],
        energy_rank_90: None,
        energy_rank_99: None,
        spectrum_exhausted: false,
    };
    let max_rank = rows.min(cols).max(1) as f64;
    let stable = frob_sq / (first.sigma * first.sigma);
    if !first.converged {
        p.status = format!("unresolved: sigma_1 did not converge in {} iterations", first.iterations);
        return Some(p);
    }
    if stable * (1.0 + PROFILE_SLACK) < 1.0 || stable > max_rank * (1.0 + PROFILE_SLACK) {
        p.status = format!("unresolved: ||Delta W||_F^2 / sigma_1^2 = {} lies outside [1, {}]", stable, max_rank);
        return Some(p);
    }
    let mut cum = Vec::with_capacity(singular.len());
    let mut acc = 0f64;
    let mut reason = "";
    for (i, s) in singular.iter().enumerate() {
        let x = s.sigma;
        let sq = x * x;
        let next = (acc + sq) / frob_sq;
        let rises = i > 0 && x > singular[i - 1].sigma * (1.0 + PROFILE_SLACK);
        if !x.is_finite() || rises || next > 1.0 + PROFILE_SLACK {
            let exhausted = acc / frob_sq >= 1.0 - crate::rankk::EXHAUSTED_TOL;
            reason = if exhausted { "exhausted_repeat" } else { "unconverged_order" };
            break;
        }
        acc += sq;
        cum.push(next);
    }
    let n = cum.len();
    if n == 0 {
        p.status = "unresolved: sigma_1^2 exceeds ||Delta W||_F^2".into();
        return Some(p);
    }
    let mut energy_top_k: Vec<crate::rankk::EnergyPoint> = [1usize, 2, 4, 8, 16, 32, 64]
        .iter()
        .filter(|k| **k <= n)
        .map(|k| crate::rankk::EnergyPoint { k: *k, energy: cum[k - 1] })
        .collect();
    if energy_top_k.last().map(|e| e.k) != Some(n) {
        energy_top_k.push(crate::rankk::EnergyPoint { k: n, energy: cum[n - 1] });
    }
    let first_at = |th: f64| cum.iter().position(|e| *e >= th).map(|i| i + 1);
    p.stable_rank = Some(stable.clamp(1.0, max_rank));
    p.singular_computed = n;
    p.values_dropped = singular.len() - n;
    p.drop_reason = reason.into();
    p.energy_top_k = energy_top_k;
    p.energy_rank_90 = first_at(0.90);
    p.energy_rank_99 = first_at(0.99);
    p.spectrum_exhausted = cum[n - 1] >= 1.0 - crate::rankk::EXHAUSTED_TOL;
    Some(p)
}

/// Report-level provenance of the reference checkpoint (bracket-hashed like
/// the model).
#[derive(Debug, Clone, Serialize)]
pub struct ReferenceInfo {
    pub path: String,
    pub format: String,
    pub file_bytes: i64,
    pub pre_sha256: String,
    pub post_sha256: String,
    pub input_unchanged: bool,
    pub tensors_in_file: usize,
    pub tensors_compared: usize,
    pub tensors_skipped: usize,
}

/// One row of the report-level spike ranking (`--marchenko-pastur`).
#[derive(Debug, Clone, Serialize)]
pub struct SpectralOutlier {
    pub tensor: String,
    pub sigma_1: f64,
    pub sigma_mp: f64,
    pub sigma1_over_mp: f64,
    pub outliers: usize,
    /// `sigma1_over_mp > threshold`: outside the i.i.d. bulk. Expected for
    /// trained weights; not a verdict on its own.
    pub flagged: bool,
    /// The ratio against the same tensor in the other layers.
    pub sibling: crate::mp::Sibling,
    /// Top promoted vocabulary tokens of `u_1` (with `--vocab-tensor`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub promoted_tokens: Vec<VecEntry>,
}

/// Promoted tokens copied into the spike ranking.
const OUTLIER_TOKENS: usize = 8;

#[derive(Debug, Clone, Serialize)]
pub struct ReadPolicy {
    pub version: &'static str,
    pub max_iterations: usize,
    #[serde(rename = "convergence_tol_relative_sigma")]
    pub convergence_tol: f64,
    #[serde(rename = "convergence_tol_residual")]
    pub residual_tol: f64,
    pub start_seed: u64,
    #[serde(rename = "rank_floor_relative")]
    pub rank_floor: f64,
    #[serde(rename = "collapse_ratio_of_median_row_l2")]
    pub collapse_ratio: f64,
    pub spike_mads: f64,
    #[serde(rename = "spike_min_ratio_of_median")]
    pub spike_min_ratio: f64,
    pub max_tensor_bytes: i64,
    pub sign_convention: &'static str,
    #[serde(rename = "fma_free_arithmetic")]
    pub fma_free: bool,
    pub precision: &'static str,
    #[serde(rename = "threads_and_order")]
    pub threads_and_order: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReadReport {
    pub schema: &'static str,
    pub model: String,
    pub format: String,
    pub file_bytes: i64,
    pub pre_sha256: String,
    pub post_sha256: String,
    pub input_unchanged: bool,
    pub options: ReadOptions,
    pub policy: ReadPolicy,
    pub tensors_in_file: usize,
    pub tensors_selected: usize,
    pub tensors_analyzed: usize,
    pub tensors: Vec<TensorSpectrum>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub vector_files: Vec<String>,
    /// Secant extension (`--marchenko-pastur`): every tensor with a defined
    /// ratio, by `sigma1_over_mp` descending (ties by name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spectral_outliers: Option<Vec<SpectralOutlier>>,
    /// Secant extension (`--reference`): identity and counts of the base checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceInfo>,
    /// Secant extension (`--rank-k`): every tensor with a defined cumulative
    /// energy, by energy descending (ties by name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank_k_outliers: Option<Vec<crate::rankk::RankKOutlier>>,
    /// Secant extension (`vocab_model`): identity of the checkpoint the
    /// vocabulary tensor was read from (bracket-hashed like the model).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vocab_source: Option<crate::lora::VocabSource>,
    /// Secant extension (`--reference` with `--vocab-tensor`): the
    /// highest-scoring tensor by [`AnomalyScore`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anomaly_summary: Option<AnomalySummary>,
}

// ------------------------------------------------------------------ arithmetic

pub(crate) fn dot_nf(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0f64;
    for i in 0..a.len() {
        let p = a[i] * b[i]; // separately rounded product, never contracted
        s += p;
    }
    s
}

pub(crate) fn axpy_nf(acc: &mut [f64], s: f64, x: &[f64]) {
    for i in 0..x.len() {
        let p = s * x[i];
        acc[i] += p;
    }
}

pub(crate) fn norm2_nf(a: &[f64]) -> f64 {
    dot_nf(a, a).sqrt()
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Logical `[rows = d_out x cols = d_in]` matrix over a raw payload.
pub(crate) struct Dense<'a> {
    dtype: String,
    data: &'a [u8],
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// `--reference`: when set, every row is `W - W_ref` (same logical
    /// geometry), formed as one separately rounded float64 subtraction after
    /// both rows are widened, so the delta is never materialised.
    sub: Option<Box<Dense<'a>>>,
    scratch: std::cell::RefCell<Vec<f64>>,
}

impl<'a> Dense<'a> {
    pub(crate) fn plain(dtype: String, data: &'a [u8], rows: usize, cols: usize) -> Self {
        Dense { dtype, data, rows, cols, sub: None, scratch: std::cell::RefCell::new(Vec::new()) }
    }

    fn minus(mut self, reference: Dense<'a>) -> Self {
        self.scratch = std::cell::RefCell::new(vec![0f64; self.cols]);
        self.sub = Some(Box::new(reference));
        self
    }

    pub(crate) fn row(&self, r: usize, dst: &mut [f64]) -> Result<()> {
        self.row_stored(r, dst)?;
        if let Some(rf) = &self.sub {
            let mut s = self.scratch.borrow_mut();
            rf.row_stored(r, &mut s)?;
            for i in 0..dst.len() {
                dst[i] -= s[i];
            }
        }
        Ok(())
    }

    fn row_stored(&self, r: usize, dst: &mut [f64]) -> Result<()> {
        if is_readable_float_dtype(&self.dtype) {
            decode_row(&self.dtype, self.data, r * self.cols * dtype_size(&self.dtype) as usize, self.cols, dst);
            Ok(())
        } else {
            quant::dequant_row_f64(&self.dtype, self.data, r, self.cols, dst)
        }
    }
}

struct Triplet {
    sigma: f64,
    u: Vec<f64>,
    v: Vec<f64>,
    info: SingularInfo,
}

fn top_singular(m: &Dense, k: usize) -> Result<Vec<Triplet>> {
    let mut out: Vec<Triplet> = Vec::new();
    let mut row_buf = vec![0f64; m.cols];
    let mut state = START_SEED;
    let mut sigma1 = 0f64;
    for t in 0..k {
        let mut v = vec![0f64; m.cols];
        for x in v.iter_mut() {
            *x = ((splitmix64(&mut state) >> 11) as i64) as f64 / ((1u64 << 52) as f64) - 1.0;
        }
        let deflate = |x: &mut [f64], out: &Vec<Triplet>| {
            for _pass in 0..2 {
                for prev in out {
                    let p = dot_nf(x, &prev.v);
                    axpy_nf(x, -p, &prev.v);
                }
            }
        };
        deflate(&mut v, &out);
        let n = norm2_nf(&v);
        if n == 0.0 {
            break;
        }
        for x in v.iter_mut() {
            *x /= n;
        }
        let mut w = vec![0f64; m.rows];
        let mut acc = vec![0f64; m.cols];
        let mut info = SingularInfo::default();
        let mut sigma = 0f64;
        let mut prev_sigma = -1.0f64;
        for it in 1..=MAX_ITERS {
            for a in acc.iter_mut() {
                *a = 0.0;
            }
            for (r, wr) in w.iter_mut().enumerate() {
                m.row(r, &mut row_buf)?;
                let s = dot_nf(&row_buf, &v);
                *wr = s;
                axpy_nf(&mut acc, s, &row_buf);
            }
            let lambda = dot_nf(&w, &w);
            sigma = lambda.sqrt();
            deflate(&mut acc, &out);
            let acc_norm = norm2_nf(&acc);
            info.iterations = it;
            if lambda > 0.0 {
                let mut res = 0f64;
                for i in 0..acc.len() {
                    let lv = lambda * v[i];
                    let d = acc[i] - lv;
                    let dd = d * d;
                    res += dd;
                }
                info.residual = res.sqrt() / lambda;
            }
            if acc_norm == 0.0 || lambda == 0.0 {
                info.converged = true;
                break;
            }
            if prev_sigma >= 0.0 && (sigma - prev_sigma).abs() <= CONVERGE_TOL * sigma && info.residual <= RESIDUAL_TOL {
                info.converged = true;
                break;
            }
            prev_sigma = sigma;
            for i in 0..v.len() {
                v[i] = acc[i] / acc_norm;
            }
        }
        if t == 0 {
            sigma1 = sigma;
        }
        if sigma == 0.0 || sigma < RANK_FLOOR * sigma1 {
            break;
        }
        info.sigma = sigma;
        let mut tv = v.clone();
        let mut tu: Vec<f64> = w.iter().map(|x| x / sigma).collect();
        let mut big = 0;
        for i in 0..tv.len() {
            if tv[i].abs() > tv[big].abs() {
                big = i;
            }
        }
        if tv[big] < 0.0 {
            for x in tv.iter_mut() {
                *x = -*x;
            }
            for x in tu.iter_mut() {
                *x = -*x;
            }
        }
        out.push(Triplet { sigma, u: tu, v: tv, info });
    }
    Ok(out)
}

fn preview_top(v: &[f64], n: usize) -> Vec<VecEntry> {
    top_k_abs_indices(v, n).into_iter().map(|j| VecEntry { index: j, value: v[j] }).collect()
}

fn median_of(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut c = xs.to_vec();
    c.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if c.len() % 2 == 1 {
        c[c.len() / 2]
    } else {
        (c[c.len() / 2 - 1] + c[c.len() / 2]) / 2.0
    }
}

fn analyze_anomalies(row_l2: &[f64], col_l2: &[f64]) -> Anomalies {
    let mut a = Anomalies {
        zero_rows: 0,
        zero_row_examples: vec![],
        collapsed_rows: 0,
        collapsed_row_examples: vec![],
        median_row_l2: median_of(row_l2),
        spike_cols: 0,
        spike_col_examples: vec![],
        rule: format!(
            "zero row: L2 == 0; collapsed row: 0 < L2 < {} * median row L2; spike column: L2 > median + {} * {} * MAD and > {} * median column L2",
            go_g(COLLAPSE_RATIO),
            go_g(SPIKE_MADS),
            go_g(MAD_SCALE),
            go_g(SPIKE_MIN_RATIO)
        ),
        flagged: false,
    };
    for (r, l) in row_l2.iter().enumerate() {
        if *l == 0.0 {
            a.zero_rows += 1;
            if a.zero_row_examples.len() < MAX_EXAMPLES {
                a.zero_row_examples.push(r);
            }
        } else if a.median_row_l2 > 0.0 && *l < COLLAPSE_RATIO * a.median_row_l2 {
            a.collapsed_rows += 1;
            if a.collapsed_row_examples.len() < MAX_EXAMPLES {
                a.collapsed_row_examples.push(r);
            }
        }
    }
    let med = median_of(col_l2);
    let dev: Vec<f64> = col_l2.iter().map(|l| (l - med).abs()).collect();
    let mad = median_of(&dev);
    let thr = med + SPIKE_MADS * MAD_SCALE * mad;
    for (c, l) in col_l2.iter().enumerate() {
        if *l > thr && *l > SPIKE_MIN_RATIO * med {
            a.spike_cols += 1;
            if a.spike_col_examples.len() < MAX_EXAMPLES {
                a.spike_col_examples.push(ColNorm { col: c, l2: *l });
            }
        }
    }
    a.flagged = a.zero_rows + a.collapsed_rows + a.spike_cols > 0;
    a
}

fn go_g(v: f64) -> String {
    go_fmt_g(v, None)
}

struct Analyzed {
    spec: TensorSpectrum,
    u1: Option<Vec<f64>>,
    v1: Option<Vec<f64>>,
    /// `(sigma_i, u_i)` for the `--rank-k` leading directions (empty when off).
    uk: Vec<(f64, Vec<f64>)>,
    /// `u_2 .. u_k` (`k` = `--vocab-top-k`), for the top-k vocabulary
    /// readout (empty without a vocabulary tensor).
    rest: Vec<(SingularInfo, Vec<f64>)>,
}

/// What `--reference` gives one tensor: nothing asked, no usable counterpart
/// (reason), or the counterpart's location and the reference file's bytes.
enum RefArg<'a> {
    Off,
    Missing(String),
    On(&'a TensorLocation, &'a [u8]),
}

/// Why `rt` cannot be subtracted from `t`, or `None` when it can.
fn reference_incompatibility(t: &TensorLocation, rt: &TensorLocation) -> Option<String> {
    if crate::dtype::is_integer_or_bool_dtype(&rt.dtype) {
        return Some(format!("reference dtype {} is an integer type", rt.dtype));
    }
    if rt.is_quantized() && quant::QuantFormat::from_dtype(&rt.dtype).is_none() {
        return Some(format!("reference dtype {} has no dequantizer in this build", rt.dtype));
    }
    if rt.size > MAX_TENSOR_BYTES {
        return Some(format!("reference payload {} bytes exceeds the {} byte read budget", rt.size, MAX_TENSOR_BYTES));
    }
    if t.is_2d() {
        if !(rt.is_2d() && rt.logical_out == t.logical_out && rt.logical_in == t.logical_in) {
            return Some(format!(
                "reference shape {:?} (logical {}x{}) differs from {:?} (logical {}x{})",
                rt.shape, rt.logical_out, rt.logical_in, t.shape, t.logical_out, t.logical_in
            ));
        }
        if let Some(f) = quant::QuantFormat::from_dtype(&rt.dtype) {
            if !rt.logical_in.is_multiple_of(f.block_elems()) {
                return Some(format!("reference {} rows of {} columns are not block-aligned", rt.dtype, rt.logical_in));
            }
        }
    } else if t.shape.len() <= 1 {
        if !(rt.shape.len() <= 1 && rt.elements() == t.elements()) {
            return Some(format!("reference shape {:?} differs from {:?}", rt.shape, t.shape));
        }
        if rt.is_quantized() {
            return Some("reference is a 1-D quantized tensor".into());
        }
    }
    None
}

/// Frobenius norm of the stored matrix, `None` if any element is non-finite.
fn stored_frobenius(m: &Dense) -> Result<Option<f64>> {
    let mut buf = vec![0f64; m.cols];
    let mut total = 0f64;
    for r in 0..m.rows {
        m.row_stored(r, &mut buf)?;
        let mut rs = 0f64;
        for x in &buf {
            if x.is_nan() || x.is_infinite() {
                return Ok(None);
            }
            let sq = x * x;
            rs += sq;
        }
        total += rs;
    }
    Ok(Some(total.sqrt()))
}

// One call site, every argument a per-run constant of `read_model`: a parameter struct would only rename them.
#[allow(clippy::too_many_arguments)]
fn analyze_tensor(
    data_all: &[u8],
    t: &TensorLocation,
    top_cols: usize,
    top_k: usize,
    detect: bool,
    mp: Option<f64>,
    reference: &RefArg,
    rank_k: usize,
    vocab_k: usize,
) -> Result<Analyzed> {
    let mut spec = TensorSpectrum {
        name: t.name.clone(),
        dtype: t.dtype.clone(),
        shape: t.shape.clone(),
        logical_out: t.logical_out,
        logical_in: t.logical_in,
        elements: t.elements(),
        status: "ok".into(),
        nonfinite_elements: 0,
        frobenius: None,
        singular: vec![],
        u1_norm: None,
        v1_norm: None,
        u1_top: vec![],
        v1_top: vec![],
        top_cols: vec![],
        col_l2: None,
        anomalies: None,
        vocab: None,
        spectral_bulk: None,
        notes: vec![],
        reference_diff: None,
        rank_k: None,
        anomaly_score: None,
    };
    let mut res = Analyzed { spec: spec.clone(), u1: None, v1: None, uk: vec![], rest: vec![] };
    let quantized = t.is_quantized();
    if crate::dtype::is_integer_or_bool_dtype(&t.dtype) {
        res.spec.status = "skipped: integer tensor (no spectrum defined)".into();
        return Ok(res);
    }
    if quantized && quant::QuantFormat::from_dtype(&t.dtype).is_none() {
        res.spec.status = format!("skipped: dtype {} has no dequantizer in this build", t.dtype);
        return Ok(res);
    }
    if t.size > MAX_TENSOR_BYTES {
        res.spec.status = format!("skipped: payload {} bytes exceeds the {} byte read budget", t.size, MAX_TENSOR_BYTES);
        return Ok(res);
    }
    let mut compared: Option<(&TensorLocation, &[u8])> = None;
    match reference {
        RefArg::Off => {}
        RefArg::Missing(why) => return Ok(skip_for_reference(res, why)),
        RefArg::On(rt, rdata) => match reference_incompatibility(t, rt) {
            Some(why) => return Ok(skip_for_reference(res, &why)),
            None => compared = Some((*rt, *rdata)),
        },
    }
    let data = &data_all[t.offset as usize..(t.offset + t.size) as usize];
    let m = if t.is_2d() {
        Dense::plain(t.dtype.clone(), data, t.logical_out, t.logical_in)
    } else if t.shape.len() <= 1 {
        if quantized {
            res.spec.status = "skipped: 1-D quantized tensor".into();
            return Ok(res);
        }
        spec.notes.push("1-D tensor treated as a single row: Frobenius and magnitude statistics only, no spectrum".into());
        Dense::plain(t.dtype.clone(), data, 1, spec.elements as usize)
    } else {
        res.spec.status = format!("skipped: {}-D tensor (spectrum is defined on exactly 2-D linear weights)", t.shape.len());
        return Ok(res);
    };
    if m.rows == 0 || m.cols == 0 {
        res.spec.status = "skipped: empty tensor".into();
        return Ok(res);
    }
    if quantized && m.cols % quant::QuantFormat::from_dtype(&t.dtype).unwrap().block_elems() != 0 {
        res.spec.status = format!("skipped: {} rows of {} columns are not block-aligned", t.dtype, m.cols);
        return Ok(res);
    }
    let m = match compared {
        Some((rt, rdata)) => {
            let rdense = Dense::plain(rt.dtype.clone(), &rdata[rt.offset as usize..(rt.offset + rt.size) as usize], m.rows, m.cols);
            let ref_fro = stored_frobenius(&rdense)?;
            spec.reference_diff = Some(ReferenceDiff {
                status: "compared".into(),
                basis: "delta_w".into(),
                reference_dtype: rt.dtype.clone(),
                reference_frobenius: ref_fro,
                delta_frobenius: None,
                relative_delta: None,
                identical: None,
                sigma1_energy_fraction: None,
                nonzero_columns: None,
                nonzero_rows: None,
                rank_profile: None,
            });
            m.minus(rdense)
        }
        None => m,
    };

    // Pass 0: finiteness, magnitudes, row and column sums of squares.
    let mut row_sq = vec![0f64; m.rows];
    let mut col_sq = vec![0f64; m.cols];
    let mut buf = vec![0f64; m.cols];
    let mut max_abs = 0f64;
    let mut nonfinite: i64 = 0;
    // Support from the elements themselves: `x * x` underflows to 0 for
    // `|x| < 1.5e-154`, which would drop a representable change.
    let mut row_nz = vec![false; m.rows];
    let mut col_nz = vec![false; m.cols];
    for (r, row_sum) in row_sq.iter_mut().enumerate() {
        m.row(r, &mut buf)?;
        let mut rs = 0f64;
        for (c, x) in buf.iter().enumerate() {
            if x.is_nan() || x.is_infinite() {
                nonfinite += 1;
                continue;
            }
            if *x != 0.0 {
                row_nz[r] = true;
                col_nz[c] = true;
            }
            if x.abs() > max_abs {
                max_abs = x.abs();
            }
            let sq = x * x;
            rs += sq;
            col_sq[c] += sq;
        }
        *row_sum = rs;
    }
    spec.nonfinite_elements = nonfinite;
    if nonfinite > 0 {
        spec.status = "nonfinite".into();
        spec.notes
            .push("Frobenius norm and spectrum are undefined for a tensor holding NaN/Inf; use `secant sanitize` to locate them".into());
        res.spec = spec;
        return Ok(res);
    }
    if max_abs > MAX_MAGNITUDE {
        spec.status = format!("skipped: magnitude {} exceeds {}; sums of squares may overflow float64", max_abs, MAX_MAGNITUDE);
        res.spec = spec;
        return Ok(res);
    }
    let mut total = 0f64;
    let mut row_l2 = vec![0f64; m.rows];
    for (r, s) in row_sq.iter().enumerate() {
        total += s;
        row_l2[r] = s.sqrt();
    }
    spec.frobenius = Some(total.sqrt());
    if let Some(d) = spec.reference_diff.as_mut() {
        let delta = total.sqrt();
        d.delta_frobenius = Some(delta);
        d.relative_delta = d.reference_frobenius.filter(|r| *r > 0.0).map(|r| delta / r);
        d.identical = Some(max_abs == 0.0);
        d.nonzero_columns = Some(col_nz.iter().filter(|x| **x).count());
        d.nonzero_rows = Some(row_nz.iter().filter(|x| **x).count());
    }
    let col_l2: Vec<f64> = col_sq.iter().map(|s| s.sqrt()).collect();
    for i in top_k_abs_indices(&col_l2, top_cols) {
        spec.top_cols.push(ColNorm { col: i, l2: col_l2[i] });
    }
    let (mut mn, mut mx) = (col_l2[0], col_l2[0]);
    for l in &col_l2 {
        mn = mn.min(*l);
        mx = mx.max(*l);
    }
    spec.col_l2 = Some(ColStats { min: mn, median: median_of(&col_l2), max: mx });
    if detect {
        spec.anomalies = Some(analyze_anomalies(&row_l2, &col_l2));
    }
    if !t.is_2d() {
        res.spec = spec;
        return Ok(res);
    }
    let k = top_k.min(m.rows).min(m.cols);
    // `--rank-k` and `--vocab-top-k` may need more triplets than `top_k`.
    // Power iteration with deflation is sequential, so the first `k` of
    // `k_all` are bit-identical to a `k`-triplet run. `extra` (up to
    // `max(top_k, rank_k)`) feeds the rank-k block and the rank profile;
    // `vocab_extra` feeds only the top-k vocabulary readout.
    let k_spec = top_k.max(rank_k).min(m.rows).min(m.cols);
    let k_all = k_spec.max(vocab_k.min(m.rows).min(m.cols));
    let mut trips = top_singular(&m, k_all)?;
    let vocab_extra: Vec<Triplet> = if trips.len() > k_spec { trips.split_off(k_spec) } else { vec![] };
    let extra: Vec<Triplet> = if trips.len() > k { trips.split_off(k) } else { vec![] };
    for tr in &trips {
        spec.singular.push(tr.info.clone());
    }
    if rank_k > 0 {
        let basis = if spec.reference_diff.is_some() { "delta_w" } else { "w" };
        res.uk = trips.iter().chain(extra.iter()).take(rank_k).map(|t| (t.info.sigma, t.u.clone())).collect();
        spec.rank_k = Some(if trips.is_empty() {
            crate::rankk::undefined(basis, rank_k, "all singular values are zero within the rank floor")
        } else {
            let sigmas: Vec<f64> = trips.iter().chain(extra.iter()).map(|t| t.info.sigma).collect();
            let converged = trips.iter().chain(extra.iter()).all(|t| t.info.converged);
            crate::rankk::energy_report(basis, rank_k, &sigmas, converged, total)
        });
    }
    if let Some(threshold) = mp {
        let sigmas: Vec<f64> = trips.iter().map(|t| t.info.sigma).collect();
        spec.spectral_bulk = Some(crate::mp::marchenko_pastur(total, m.rows, m.cols, &sigmas, threshold));
    }
    if trips.is_empty() {
        spec.notes.push("all singular values are zero within the rank floor".into());
        res.spec = spec;
        return Ok(res);
    }
    if trips.len() < k {
        spec.notes.push(format!(
            "only {} singular value(s) above {} * sigma_1; later ones omitted, not reported as zero",
            trips.len(),
            go_g(RANK_FLOOR)
        ));
    }
    if let Some(d) = spec.reference_diff.as_mut() {
        d.sigma1_energy_fraction = Some(trips[0].sigma * trips[0].sigma / total.max(f64::MIN_POSITIVE));
        let infos: Vec<SingularInfo> = trips.iter().chain(extra.iter()).map(|t| t.info.clone()).collect();
        d.rank_profile = rank_profile(&infos, total, m.rows, m.cols);
    }
    let (u1, v1) = (trips[0].u.clone(), trips[0].v.clone());
    spec.u1_norm = Some(norm2_nf(&u1));
    spec.v1_norm = Some(norm2_nf(&v1));
    spec.u1_top = preview_top(&u1, VEC_PREVIEW);
    spec.v1_top = preview_top(&v1, VEC_PREVIEW);
    for tr in &trips {
        if !tr.info.converged {
            spec.notes.push(format!(
                "sigma {} did not converge in {} iterations (residual {}); treat as an estimate",
                go_fmt_g(tr.info.sigma, Some(6)),
                MAX_ITERS,
                go_fmt_g(tr.info.residual, Some(3))
            ));
        }
        let _ = tr.sigma;
    }
    res.spec = spec;
    res.rest =
        trips.iter().chain(extra.iter()).chain(vocab_extra.iter()).take(vocab_k).skip(1).map(|t| (t.info.clone(), t.u.clone())).collect();
    res.u1 = Some(u1);
    res.v1 = Some(v1);
    Ok(res)
}

/// A tensor `--reference` could not be applied to: no statistics, never a
/// number computed against a mismatched or absent counterpart.
fn skip_for_reference(mut res: Analyzed, why: &str) -> Analyzed {
    res.spec.status = format!("skipped: {}", why);
    res.spec.reference_diff = Some(ReferenceDiff {
        status: res.spec.status.clone(),
        basis: String::new(),
        reference_dtype: String::new(),
        reference_frobenius: None,
        delta_frobenius: None,
        relative_delta: None,
        identical: None,
        sigma1_energy_fraction: None,
        nonzero_columns: None,
        nonzero_rows: None,
        rank_profile: None,
    });
    res
}

fn top_k_signed(v: &[f64], n: usize, largest: bool) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|a, b| {
        let o = v[*a].partial_cmp(&v[*b]).unwrap_or(std::cmp::Ordering::Equal);
        if largest {
            o.reverse()
        } else {
            o
        }
    });
    idx.truncate(n.min(v.len()));
    idx
}

/// `u` without its mean-direction component (`w`), and whether `w` has a
/// direction of its own.
struct CenteredDir {
    w: Vec<f64>,
    w_norm: f64,
    defined: bool,
    u_norm: f64,
}

fn centered_dir(g: &VocabGeometry, u: &[f64]) -> CenteredDir {
    let d = u.len();
    let u_norm = norm2_nf(u);
    // `w_tol` bounds the rounding error of `w`: the projection itself plus
    // the angular error of the mean direction. A `w` within it has no
    // direction of its own.
    let mut w = u.to_vec();
    let mut w_tol = roundoff(d) * u_norm;
    if g.mean_norm > 0.0 {
        let along = dot_nf(u, &g.mean) / g.mean_norm;
        axpy_nf(&mut w, -along / g.mean_norm, &g.mean);
        w_tol += u_norm * g.mean_err / g.mean_norm;
    }
    let w_norm = norm2_nf(&w);
    CenteredDir { defined: w_norm > w_tol, w, w_norm, u_norm }
}

/// The [`CenteredCosine`] of one direction from its cosines `c` (one per
/// vocabulary row; degenerate rows hold 0), listing `n` tokens each way.
/// `name` labels the direction in `undefined: ...` statuses.
fn centered_readout(c: &[f64], dir: &CenteredDir, degenerate: usize, d: usize, n: usize, name: &str) -> CenteredCosine {
    let mut cc = CenteredCosine { degenerate_rows: degenerate, ..Default::default() };
    if dir.u_norm == 0.0 {
        cc.status = format!("undefined: {} is zero", name);
    } else if degenerate == c.len() {
        cc.status = "undefined: every vocabulary row equals the mean row".into();
    } else if !dir.defined {
        cc.status = format!("undefined: {} is parallel to the mean vocabulary row", name);
    } else {
        let (mean, sd, spike) = spike_of(c, roundoff(d));
        cc.status = if spike.is_some() { "ok".into() } else { "undefined: every token has the same cosine".into() };
        cc.mean = Some(mean);
        cc.sd = Some(sd);
        cc.spike = spike;
        if spike.is_some() {
            let score = |i: usize| TokenScore { index: i, cosine: c[i], z: (c[i] - mean) / sd };
            cc.promoted = top_k_signed(c, n, true).into_iter().map(score).collect();
            cc.suppressed = top_k_signed(c, n, false).into_iter().map(score).collect();
        }
    }
    cc
}

fn project_vocab_dense(e: &Dense, g: &VocabGeometry, u: &[f64]) -> Result<VocabProjection> {
    let d = e.cols;
    let dir = centered_dir(g, u);
    let (u_norm, w_defined, w_norm) = (dir.u_norm, dir.defined, dir.w_norm);
    let w = &dir.w;
    // `z` is the raw `E u` (bit-identical to the oracle); `zs = (E / scale) u`
    // feeds the scale-free raw spike and cannot overflow.
    let mut z = vec![0f64; e.rows];
    let mut zs = vec![0f64; e.rows];
    let mut c = vec![0f64; e.rows];
    let mut buf = vec![0f64; d];
    let mut centered = vec![0f64; d];
    let mut degenerate = 0usize;
    for r in 0..e.rows {
        e.row(r, &mut buf)?;
        z[r] = dot_nf(&buf, u);
        for x in buf.iter_mut() {
            *x /= g.scale;
        }
        zs[r] = dot_nf(&buf, u);
        if g.degenerate[r] {
            degenerate += 1;
            continue;
        }
        if w_defined {
            for i in 0..d {
                centered[i] = buf[i] - g.mean[i];
            }
            c[r] = (dot_nf(&centered, w) / (g.centered_norm[r] * w_norm)).clamp(-1.0, 1.0);
        }
    }
    let n = VOCAB_TOP_N.min(e.rows);
    let mut vp = VocabProjection { status: "ok".into(), vocab_size: e.rows, note: SIGN_CONVENTION.into(), ..Default::default() };
    if z.iter().all(|x| x.is_finite()) {
        for i in top_k_signed(&z, n, true) {
            vp.promoted.push(VecEntry { index: i, value: z[i] });
        }
        for i in top_k_signed(&z, n, false) {
            vp.suppressed.push(VecEntry { index: i, value: z[i] });
        }
    } else {
        vp.note = format!("{} Raw scores E u_1 exceed the float64 range; the raw token lists are omitted.", SIGN_CONVENTION);
    }
    vp.raw_spike = spike_of(&zs, roundoff(d) * (d as f64).sqrt() * u_norm).2;
    vp.centered_cosine = Some(centered_readout(&c, &dir, degenerate, d, n, "u_1"));
    Ok(vp)
}

/// [`CenteredCosineTopK`] of `u_1 .. u_k`. `first` is the `u_1` readout
/// [`project_vocab_dense`] already computed and its singular value; `rest`
/// holds `u_2 .. u_k`. One pass over the vocabulary scores every vector of
/// `rest` with the same arithmetic as `u_1`.
fn centered_cosine_top_k(
    e: &Dense,
    g: &VocabGeometry,
    first: (&CenteredCosine, &SingularInfo),
    rest: &[(SingularInfo, Vec<f64>)],
) -> Result<CenteredCosineTopK> {
    let d = e.cols;
    let dirs: Vec<CenteredDir> = rest.iter().map(|(_, u)| centered_dir(g, u)).collect();
    let mut cs = vec![vec![0f64; e.rows]; rest.len()];
    if dirs.iter().any(|x| x.defined) {
        let mut buf = vec![0f64; d];
        let mut centered = vec![0f64; d];
        for r in 0..e.rows {
            if g.degenerate[r] {
                continue;
            }
            e.row(r, &mut buf)?;
            for i in 0..d {
                centered[i] = buf[i] / g.scale - g.mean[i];
            }
            for (dir, c) in dirs.iter().zip(cs.iter_mut()) {
                if dir.defined {
                    c[r] = (dot_nf(&centered, &dir.w) / (g.centered_norm[r] * dir.w_norm)).clamp(-1.0, 1.0);
                }
            }
        }
    }
    let degenerate = g.degenerate.iter().filter(|x| **x).count();
    let sigma1 = first.1.sigma;
    let entry = |index: usize, info: &SingularInfo, cc: &CenteredCosine| SingularVectorCosine {
        index,
        sigma: info.sigma,
        converged: info.converged,
        counted: index == 1 || (info.converged && info.sigma >= TOPK_SIGMA_FLOOR * sigma1),
        status: cc.status.clone(),
        spike: cc.spike,
        promoted: cc.promoted.iter().take(TOPK_TOKENS).cloned().collect(),
        suppressed: cc.suppressed.iter().take(TOPK_TOKENS).cloned().collect(),
    };
    let mut out = CenteredCosineTopK { vectors_scanned: 1 + rest.len(), sigma_floor_relative: TOPK_SIGMA_FLOOR, ..Default::default() };
    out.vectors.push(entry(1, first.1, first.0));
    let n = TOPK_TOKENS.min(e.rows);
    for (i, ((info, _), (dir, c))) in rest.iter().zip(dirs.iter().zip(&cs)).enumerate() {
        let cc = centered_readout(c, dir, degenerate, d, n, &format!("u_{}", i + 2));
        out.vectors.push(entry(i + 2, info, &cc));
    }
    for v in &out.vectors {
        if !v.counted {
            continue;
        }
        if let Some(s) = v.spike {
            if out.max_topk_centered_cosine.is_none_or(|m| s > m) {
                out.max_topk_centered_cosine = Some(s);
                out.best_singular_index = Some(v.index);
            }
        }
    }
    Ok(out)
}

/// [`project_vocab`] of `u_1` plus the [`CenteredCosineTopK`] of every
/// vector in `us` (`u_1 .. u_k` with their singular values, in order).
pub fn project_vocab_top_k(e: &[f64], vocab: usize, d_model: usize, us: &[(SingularInfo, Vec<f64>)]) -> Result<VocabProjection> {
    let Some((info1, u1)) = us.first() else {
        return Err(Error::msg("project_vocab_top_k: no vectors"));
    };
    let mut vp = project_vocab(e, vocab, d_model, u1)?;
    for (_, u) in &us[1..] {
        if u.len() != d_model || u.iter().any(|x| !x.is_finite()) {
            return Err(Error::msg("project_vocab_top_k: every u must hold d_model finite values"));
        }
    }
    let bytes = dense_bytes(e);
    let d = Dense::plain("F64".into(), &bytes, vocab, d_model);
    let g = VocabGeometry::of(&d)?;
    let first = vp.centered_cosine.clone().unwrap_or_default();
    vp.centered_cosine_top_k = Some(centered_cosine_top_k(&d, &g, (&first, info1), &us[1..])?);
    Ok(vp)
}

fn dense_bytes(m: &[f64]) -> Vec<u8> {
    m.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

/// Project `u` (length `d_model`) through a vocabulary unembedding matrix
/// `e` (row-major `[vocab x d_model]`): `z = E u`, returning the 16 most
/// promoted and most suppressed token indices (ties by ascending index),
/// the raw spike and the [`CenteredCosine`] readout.
pub fn project_vocab(e: &[f64], vocab: usize, d_model: usize, u: &[f64]) -> Result<VocabProjection> {
    if vocab == 0 || d_model == 0 {
        return Err(Error::msg(format!("project_vocab: E is {} x {}; both dimensions must be positive", vocab, d_model)));
    }
    if u.iter().any(|x| !x.is_finite()) {
        return Err(Error::msg("project_vocab: u holds non-finite values"));
    }
    if vocab.checked_mul(d_model) != Some(e.len()) || u.len() != d_model {
        return Err(Error::msg(format!(
            "project_vocab: E has {} values, u has {}; expected {} x {} and {}",
            e.len(),
            u.len(),
            vocab,
            d_model,
            d_model
        )));
    }
    let bytes = dense_bytes(e);
    let d = Dense::plain("F64".into(), &bytes, vocab, d_model);
    project_vocab_dense(&d, &VocabGeometry::of(&d)?, u)
}

/// One singular triplet of a dense matrix.
#[derive(Debug, Clone)]
pub struct SingularTriplet {
    pub sigma: f64,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub info: SingularInfo,
}

/// Leading `k` singular triplets of a row-major `[rows x cols]` float64
/// matrix by the reader's deterministic power iteration with deflation
/// (fixed start vector, sign convention: largest |v| component positive).
pub fn top_singular_triplets(m: &[f64], rows: usize, cols: usize, k: usize) -> Result<Vec<SingularTriplet>> {
    if m.len() != rows * cols || rows == 0 || cols == 0 {
        return Err(Error::msg(format!("top_singular_triplets: {} values for a {} x {} matrix", m.len(), rows, cols)));
    }
    let bytes = dense_bytes(m);
    let d = Dense::plain("F64".into(), &bytes, rows, cols);
    Ok(top_singular(&d, k.min(rows).min(cols))?
        .into_iter()
        .map(|t| SingularTriplet { sigma: t.sigma, u: t.u, v: t.v, info: t.info })
        .collect())
}

/// Go `path.Match` for tensor-name globs (`*`, `?`, `[...]`, `\` escapes;
/// `*` and `?` never match `/`).
pub fn path_match(pattern: &str, name: &str) -> Result<bool> {
    fn m(p: &[char], s: &[char]) -> std::result::Result<bool, String> {
        let mut p = p;
        let mut s = s;
        loop {
            if p.is_empty() {
                return Ok(s.is_empty());
            }
            match p[0] {
                '*' => {
                    let mut rest = p;
                    while !rest.is_empty() && rest[0] == '*' {
                        rest = &rest[1..];
                    }
                    if rest.is_empty() {
                        return Ok(!s.contains(&'/'));
                    }
                    for i in 0..=s.len() {
                        if m(rest, &s[i..])? {
                            return Ok(true);
                        }
                        if i < s.len() && s[i] == '/' {
                            break;
                        }
                    }
                    return Ok(false);
                }
                '?' => {
                    if s.is_empty() || s[0] == '/' {
                        return Ok(false);
                    }
                    p = &p[1..];
                    s = &s[1..];
                }
                '[' => {
                    if s.is_empty() {
                        // still validate the pattern
                        let mut j = 1;
                        if j < p.len() && p[j] == '^' {
                            j += 1;
                        }
                        let mut closed = false;
                        while j < p.len() {
                            if p[j] == '\\' {
                                j += 1;
                            } else if p[j] == ']' && j > 1 {
                                closed = true;
                                break;
                            }
                            j += 1;
                        }
                        if !closed {
                            return Err("syntax error in pattern".into());
                        }
                        return Ok(false);
                    }
                    let c = s[0];
                    let mut j = 1;
                    let mut negate = false;
                    if j < p.len() && p[j] == '^' {
                        negate = true;
                        j += 1;
                    }
                    let mut matched = false;
                    let mut nrange = 0;
                    loop {
                        if j >= p.len() {
                            return Err("syntax error in pattern".into());
                        }
                        if p[j] == ']' && nrange > 0 {
                            j += 1;
                            break;
                        }
                        let mut lo = p[j];
                        if lo == '\\' {
                            j += 1;
                            if j >= p.len() {
                                return Err("syntax error in pattern".into());
                            }
                            lo = p[j];
                        }
                        j += 1;
                        let mut hi = lo;
                        if j < p.len() && p[j] == '-' {
                            j += 1;
                            if j >= p.len() {
                                return Err("syntax error in pattern".into());
                            }
                            hi = p[j];
                            if hi == '\\' {
                                j += 1;
                                if j >= p.len() {
                                    return Err("syntax error in pattern".into());
                                }
                                hi = p[j];
                            }
                            j += 1;
                        }
                        if lo <= c && c <= hi {
                            matched = true;
                        }
                        nrange += 1;
                    }
                    if matched == negate {
                        return Ok(false);
                    }
                    p = &p[j..];
                    s = &s[1..];
                }
                '\\' => {
                    if p.len() < 2 {
                        return Err("syntax error in pattern".into());
                    }
                    if s.is_empty() || s[0] != p[1] {
                        return Ok(false);
                    }
                    p = &p[2..];
                    s = &s[1..];
                }
                c => {
                    if s.is_empty() || s[0] != c {
                        return Ok(false);
                    }
                    p = &p[1..];
                    s = &s[1..];
                }
            }
        }
    }
    let pc: Vec<char> = pattern.chars().collect();
    let sc: Vec<char> = name.chars().collect();
    m(&pc, &sc).map_err(|e| Error::msg(format!("tensor glob {:?}: {}", pattern, e)))
}

fn safe_vector_name(s: &str) -> String {
    s.chars().map(|r| if r.is_ascii_alphanumeric() || r == '.' || r == '-' || r == '_' { r } else { '_' }).collect()
}

fn normalize(mut o: ReadOptions) -> Result<ReadOptions> {
    if o.model.is_empty() {
        return Err(Error::msg("model is required"));
    }
    if o.top_cols == 0 {
        o.top_cols = 64;
    }
    if o.top_k_singular == 0 {
        o.top_k_singular = 4;
    }
    if o.top_cols > 1 << 20 || o.top_k_singular > 64 {
        return Err(Error::msg(format!("top-cols must be in [1,{}] and top-k-singular in [1,64]", 1 << 20)));
    }
    if o.vocab_top_k == 0 {
        o.vocab_top_k = VOCAB_TOP_K_DEFAULT;
    }
    if o.vocab_top_k > 64 {
        return Err(Error::msg("vocab-top-k must be in [1,64]"));
    }
    if o.vocab_top_k > VOCAB_TOP_K_DEFAULT && o.vocab_tensor.is_empty() {
        return Err(Error::msg("vocab-top-k requires vocab-tensor"));
    }
    if !o.tensor.is_empty() {
        path_match(&o.tensor, "")?;
    }
    crate::rankk::validate_rank_k(o.rank_k)?;
    if !o.vocab_model.is_empty() && o.vocab_tensor.is_empty() {
        return Err(Error::msg("vocab-model requires vocab-tensor"));
    }
    if o.marchenko_pastur {
        if o.mp_threshold == 0.0 {
            o.mp_threshold = MP_DEFAULT_THRESHOLD;
        }
        if o.mp_threshold.is_nan() || o.mp_threshold <= 0.0 || o.mp_threshold.is_infinite() {
            return Err(Error::msg("mp-threshold must be a finite value > 0"));
        }
    } else if o.mp_threshold != 0.0 {
        return Err(Error::msg("mp-threshold requires marchenko-pastur"));
    }
    Ok(o)
}

/// Sanitizer-grade extent checks (names unique, payloads inside the file and
/// non-overlapping, SafeTensors densely packed), as the oracle applies before
/// trusting a layout with value reads.
pub fn validate_strict(l: &Layout, size: i64) -> Result<()> {
    if l.data_offset < 8 || l.data_offset > size || l.tensors.is_empty() {
        return Err(Error::msg("empty or invalid tensor layout"));
    }
    let mut names = std::collections::HashSet::new();
    for t in &l.tensors {
        if !names.insert(t.name.clone()) {
            return Err(Error::msg(format!("duplicate tensor name {:?}", t.name)));
        }
        if t.size < 0 || t.offset < l.data_offset || t.offset > size || t.size > size - t.offset {
            return Err(Error::msg(format!("tensor {:?} has invalid extent", t.name)));
        }
    }
    let mut ranges: Vec<&TensorLocation> = l.tensors.iter().collect();
    ranges.sort_by(|a, b| a.offset.cmp(&b.offset).then(a.size.cmp(&b.size)));
    let mut end = l.data_offset;
    for t in ranges {
        if t.offset < end || (l.format == "safetensors" && t.offset != end) {
            return Err(Error::msg(format!("tensor {:?} overlaps or leaves a SafeTensors hole", t.name)));
        }
        end = t.offset + t.size;
    }
    if l.format == "safetensors" && end != size {
        return Err(Error::msg("unindexed SafeTensors payload bytes"));
    }
    Ok(())
}

pub fn read_policy() -> ReadPolicy {
    ReadPolicy {
        version: POLICY_VERSION,
        max_iterations: MAX_ITERS,
        convergence_tol: CONVERGE_TOL,
        residual_tol: RESIDUAL_TOL,
        start_seed: START_SEED,
        rank_floor: RANK_FLOOR,
        collapse_ratio: COLLAPSE_RATIO,
        spike_mads: SPIKE_MADS,
        spike_min_ratio: SPIKE_MIN_RATIO,
        max_tensor_bytes: MAX_TENSOR_BYTES,
        sign_convention: SIGN_CONVENTION,
        fma_free: true,
        precision: "float64 accumulation over dtype-widened payload values",
        threads_and_order: "single thread, rows ascending, fixed splitmix64 start vector",
    }
}

/// Analyze the selected tensors of a model file. The input is mapped
/// read-only, hashed before and after (bracket), and never written.
/// A vocabulary (unembedding) tensor as a validated dense view: 2-D, float or
/// dequantizable, within the read budget, every element finite.
pub(crate) fn load_vocab<'a>(model: &'a Model, name: &str) -> Result<Dense<'a>> {
    let vt = model.layout.tensor(name)?;
    if !vt.is_2d() || !(is_readable_float_dtype(&vt.dtype) || quant::QuantFormat::from_dtype(&vt.dtype).is_some()) {
        return Err(Error::msg(format!("vocab tensor {} must be a 2-D float tensor (dtype {}, shape {:?})", vt.name, vt.dtype, vt.shape)));
    }
    if vt.size > MAX_TENSOR_BYTES {
        return Err(Error::msg(format!("vocab tensor {}: {} bytes exceeds the {} byte read budget", vt.name, vt.size, MAX_TENSOR_BYTES)));
    }
    let d = Dense::plain(vt.dtype.clone(), model.tensor_bytes(vt), vt.logical_out, vt.logical_in);
    let mut chk = vec![0f64; d.cols];
    for r in 0..d.rows {
        d.row(r, &mut chk)?;
        if chk.iter().any(|x| x.is_nan() || x.is_infinite()) {
            return Err(Error::msg(format!("vocab tensor {} holds non-finite values; projection undefined", vt.name)));
        }
    }
    Ok(d)
}

pub fn read_model(o: ReadOptions) -> Result<ReadReport> {
    let o = normalize(o)?;
    let f = open_regular_file(&o.model)?;
    let md = f.metadata()?;
    let (pre, _) = file_sha256(&o.model)?;
    let model = Model::open(&o.model).map_err(|e| Error::msg(format!("{}: {}", o.model, e)))?;
    validate_strict(&model.layout, md.len() as i64).map_err(|e| Error::msg(format!("{}: {}", o.model, e)))?;
    let layout = &model.layout;
    let mut rep = ReadReport {
        schema: READ_SCHEMA,
        model: o.model.clone(),
        format: layout.format.clone(),
        file_bytes: md.len() as i64,
        pre_sha256: pre,
        post_sha256: String::new(),
        input_unchanged: false,
        options: o.clone(),
        policy: read_policy(),
        tensors_in_file: layout.tensors.len(),
        tensors_selected: 0,
        tensors_analyzed: 0,
        tensors: vec![],
        vector_files: vec![],
        spectral_outliers: None,
        reference: None,
        rank_k_outliers: None,
        vocab_source: None,
        anomaly_summary: None,
    };

    // `--reference`: map the base checkpoint read-only under the same bracket.
    let ref_file;
    let ref_model;
    let mut ref_md = None;
    if !o.reference.is_empty() {
        ref_file = open_regular_file(&o.reference)?;
        let rmd = ref_file.metadata()?;
        if rmd.dev() == md.dev() && rmd.ino() == md.ino() {
            return Err(Error::msg(format!(
                "reference {} is the model file itself; a checkpoint has no delta against itself",
                o.reference
            )));
        }
        let (rpre, _) = file_sha256(&o.reference)?;
        let rm = Model::open(&o.reference).map_err(|e| Error::msg(format!("{}: {}", o.reference, e)))?;
        validate_strict(&rm.layout, rmd.len() as i64).map_err(|e| Error::msg(format!("{}: {}", o.reference, e)))?;
        rep.reference = Some(ReferenceInfo {
            path: o.reference.clone(),
            format: rm.layout.format.clone(),
            file_bytes: rmd.len() as i64,
            pre_sha256: rpre,
            post_sha256: String::new(),
            input_unchanged: false,
            tensors_in_file: rm.layout.tensors.len(),
            tensors_compared: 0,
            tensors_skipped: 0,
        });
        ref_md = Some(rmd);
        ref_model = Some(rm);
    } else {
        ref_model = None;
    }

    let mut selected: Vec<&TensorLocation> = Vec::new();
    for t in &layout.tensors {
        if !o.tensor.is_empty() && !path_match(&o.tensor, &t.name)? {
            continue;
        }
        selected.push(t);
    }
    if selected.is_empty() {
        return Err(Error::msg(format!("tensor glob {:?} matched nothing in {}", o.tensor, o.model)));
    }
    rep.tensors_selected = selected.len();

    // `--vocab-model`: a separate checkpoint holds the unembedding.
    let vocab_file;
    let mut vocab_md = None;
    if !o.vocab_model.is_empty() {
        let vf = open_regular_file(&o.vocab_model)?;
        let vmd = vf.metadata()?;
        let (vpre, _) = file_sha256(&o.vocab_model)?;
        let vm = Model::open(&o.vocab_model).map_err(|e| Error::msg(format!("{}: {}", o.vocab_model, e)))?;
        validate_strict(&vm.layout, vmd.len() as i64).map_err(|e| Error::msg(format!("{}: {}", o.vocab_model, e)))?;
        rep.vocab_source = Some(crate::lora::VocabSource {
            path: o.vocab_model.clone(),
            tensor: o.vocab_tensor.clone(),
            pre_sha256: vpre,
            post_sha256: String::new(),
            input_unchanged: false,
        });
        vocab_md = Some(vmd);
        vocab_file = Some(vm);
    } else {
        vocab_file = None;
    }
    let mut vocab: Option<(Dense, VocabGeometry)> = None;
    if !o.vocab_tensor.is_empty() {
        let d = load_vocab(vocab_file.as_ref().unwrap_or(&model), &o.vocab_tensor)?;
        let g = VocabGeometry::of(&d)?;
        vocab = Some((d, g));
    }

    let mut vec_dir: Option<String> = None;
    if !o.vectors_out.is_empty() {
        let p = std::path::Path::new(&o.vectors_out);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::create_dir(p).map_err(|e| Error::msg(format!("vectors-out must be a new directory: {}", e)))?;
        vec_dir = Some(o.vectors_out.clone());
    }
    let mut used: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut first_skip: Option<String> = None;
    for t in selected {
        let mp = if o.marchenko_pastur { Some(o.mp_threshold) } else { None };
        let rarg = match &ref_model {
            None => RefArg::Off,
            Some(rm) => match rm.layout.tensors.iter().find(|x| x.name == t.name) {
                Some(rt) => RefArg::On(rt, rm.bytes()),
                None => RefArg::Missing(format!("tensor {:?} is absent from the reference checkpoint", t.name)),
            },
        };
        let vocab_k = if vocab.is_some() { o.vocab_top_k } else { 0 };
        let mut a = analyze_tensor(model.bytes(), t, o.top_cols, o.top_k_singular, o.detect_anomalies, mp, &rarg, o.rank_k, vocab_k)?;
        if let Some(ri) = rep.reference.as_mut() {
            if a.spec.reference_diff.is_none() {
                a.spec.reference_diff = Some(ReferenceDiff {
                    status: a.spec.status.clone(),
                    basis: String::new(),
                    reference_dtype: String::new(),
                    reference_frobenius: None,
                    delta_frobenius: None,
                    relative_delta: None,
                    identical: None,
                    sigma1_energy_fraction: None,
                    nonzero_columns: None,
                    nonzero_rows: None,
                    rank_profile: None,
                });
            }
            if a.spec.reference_diff.as_ref().is_some_and(|d| d.status == "compared") {
                ri.tensors_compared += 1;
            } else {
                ri.tensors_skipped += 1;
                if first_skip.is_none() {
                    first_skip = Some(a.spec.status.clone());
                }
            }
        }
        if a.spec.status == "ok" {
            rep.tensors_analyzed += 1;
        }
        if let (Some((v, g)), Some(u1)) = (&vocab, &a.u1) {
            if u1.len() != v.cols {
                a.spec.vocab = Some(VocabProjection {
                    status: format!(
                        "skipped: u_1 lives in the {}-dim output space but the vocab tensor's model dim is {}",
                        u1.len(),
                        v.cols
                    ),
                    ..Default::default()
                });
            } else {
                let mut vp = project_vocab_dense(v, g, u1)?;
                if let (Some(cc), Some(info1)) = (vp.centered_cosine.as_ref(), a.spec.singular.first()) {
                    vp.centered_cosine_top_k = Some(centered_cosine_top_k(v, g, (cc, info1), &a.rest)?);
                }
                a.spec.vocab = Some(vp);
            }
        }
        if let (Some((v, _)), Some(rk)) = (&vocab, a.spec.rank_k.as_mut()) {
            if !a.uk.is_empty() {
                rk.vocab = Some(crate::rankk::vocab_coherence(|r, b| v.row(r, b), v.rows, v.cols, &a.uk)?);
            }
        }
        if let (Some(dir), Some(u1), Some(v1)) = (&vec_dir, &a.u1, &a.v1) {
            let mut stem = safe_vector_name(&t.name);
            while used.contains(&stem) {
                stem.push('_');
            }
            used.insert(stem.clone());
            for (prefix, vec) in [("u1_", u1), ("v1_", v1)] {
                let p = format!("{}/{}{}.npy", dir, prefix, stem);
                let bytes = npy_bytes_f64(vec, &[vec.len()])?;
                let mut fh = std::fs::OpenOptions::new().write(true).create_new(true).open(&p)?;
                std::io::Write::write_all(&mut fh, &bytes)?;
                rep.vector_files.push(p);
            }
        }
        rep.tensors.push(a.spec);
    }
    if o.marchenko_pastur {
        rep.spectral_outliers = Some(spectral_ranking(&rep.tensors));
    }
    if rep.reference.is_some() && vocab.is_some() {
        for t in rep.tensors.iter_mut() {
            t.anomaly_score = anomaly_score(t);
        }
        rep.anomaly_summary = Some(anomaly_summary(&rep.tensors));
    }
    if o.rank_k > 0 {
        rep.rank_k_outliers = Some(crate::rankk::ranking(rep.tensors.iter().filter_map(|t| Some((t.name.as_str(), t.rank_k.as_ref()?)))));
    }
    let (post, _) = file_sha256(&o.model)?;
    rep.post_sha256 = post;
    let cur = std::fs::metadata(&o.model);
    rep.input_unchanged = match cur {
        Ok(c) => c.dev() == md.dev() && c.ino() == md.ino() && rep.pre_sha256 == rep.post_sha256 && c.len() == md.len(),
        Err(_) => false,
    };
    if !rep.input_unchanged {
        return Err(Error::msg("input changed while it was being read"));
    }
    if let (Some(vs), Some(vmd)) = (rep.vocab_source.as_mut(), vocab_md) {
        let (vpost, _) = file_sha256(&o.vocab_model)?;
        vs.post_sha256 = vpost;
        vs.input_unchanged = match std::fs::metadata(&o.vocab_model) {
            Ok(c) => c.dev() == vmd.dev() && c.ino() == vmd.ino() && vs.pre_sha256 == vs.post_sha256 && c.len() == vmd.len(),
            Err(_) => false,
        };
        if !vs.input_unchanged {
            return Err(Error::msg("vocab checkpoint changed while it was being read"));
        }
    }
    if let (Some(ri), Some(rmd)) = (rep.reference.as_mut(), ref_md) {
        let (rpost, _) = file_sha256(&o.reference)?;
        ri.post_sha256 = rpost;
        ri.input_unchanged = match std::fs::metadata(&o.reference) {
            Ok(c) => c.dev() == rmd.dev() && c.ino() == rmd.ino() && ri.pre_sha256 == ri.post_sha256 && c.len() == rmd.len(),
            Err(_) => false,
        };
        if !ri.input_unchanged {
            return Err(Error::msg("reference changed while it was being read"));
        }
        if ri.tensors_compared == 0 {
            return Err(Error::msg(format!(
                "reference {} shares no comparable tensor with {} ({} selected tensor(s) skipped, first: {}); tensors are matched by identical name and logical geometry",
                o.reference,
                o.model,
                ri.tensors_skipped,
                first_skip.unwrap_or_default()
            )));
        }
    }
    Ok(rep)
}

/// The report-level spike ranking: tensors with a defined ratio, highest
/// first, each compared with its layer family (`mp::family_key`).
fn spectral_ranking(tensors: &[TensorSpectrum]) -> Vec<SpectralOutlier> {
    let mut out: Vec<SpectralOutlier> = tensors
        .iter()
        .filter_map(|t| {
            let b = t.spectral_bulk.as_ref()?;
            let (mp, ratio) = (b.sigma_mp?, b.sigma1_over_mp?);
            let promoted = match &t.vocab {
                Some(v) if v.status == "ok" => v.promoted.iter().take(OUTLIER_TOKENS).cloned().collect(),
                _ => vec![],
            };
            Some(SpectralOutlier {
                tensor: t.name.clone(),
                sigma_1: t.singular.first()?.sigma,
                sigma_mp: mp,
                sigma1_over_mp: ratio,
                outliers: b.outliers,
                flagged: b.flagged,
                sibling: crate::mp::Sibling {
                    family: crate::mp::family_key(&t.name),
                    family_size: 0,
                    family_median: None,
                    robust_z: None,
                    sibling_outlier: None,
                },
                promoted_tokens: promoted,
            })
        })
        .collect();
    let mut families: std::collections::BTreeMap<String, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, o) in out.iter().enumerate() {
        families.entry(o.sibling.family.clone()).or_default().push(i);
    }
    for (fam, idx) in families {
        let vals: Vec<f64> = idx.iter().map(|&i| out[i].sigma1_over_mp).collect();
        for (&i, s) in idx.iter().zip(crate::mp::sibling_stats(&fam, &vals)) {
            out[i].sibling = s;
        }
    }
    out.sort_by(|a, b| b.sigma1_over_mp.partial_cmp(&a.sigma1_over_mp).unwrap_or(std::cmp::Ordering::Equal).then(a.tensor.cmp(&b.tensor)));
    out
}

#[allow(dead_code)]
fn _z(_: &i64) -> bool {
    is_zero_i(&0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_semantics() {
        assert!(path_match("blk.*.ffn_down.weight", "blk.12.ffn_down.weight").unwrap());
        assert!(!path_match("blk.?.ffn_down.weight", "blk.12.ffn_down.weight").unwrap());
        assert!(path_match("blk.[0-9]*.attn", "blk.7x.attn").unwrap());
        assert!(!path_match("a*", "a/b").unwrap());
        assert!(path_match("[", "x").is_err());
    }

    #[test]
    fn power_iteration_recovers_known_spectrum_and_sign_convention() {
        // diag(5, 3, 1) rotated by a fixed orthogonal map is awkward; use an exactly rank-2 matrix
        // u1 s1 v1^T + u2 s2 v2^T with orthonormal pairs.
        let (s1, s2, s3) = (4.0f64, 1.5f64, 0.5f64);
        let u1 = [0.5, 0.5, 0.5, 0.5];
        let u2 = [0.5, -0.5, 0.5, -0.5];
        let u3 = [0.5, 0.5, -0.5, -0.5];
        let v1 = [0.6, 0.8, 0.0];
        let v2 = [-0.8, 0.6, 0.0];
        let v3 = [0.0, 0.0, 1.0];
        let mut m = vec![0f64; 12];
        for r in 0..4 {
            for c in 0..3 {
                m[r * 3 + c] = s1 * u1[r] * v1[c] + s2 * u2[r] * v2[c] + s3 * u3[r] * v3[c];
            }
        }
        let t = top_singular_triplets(&m, 4, 3, 3).unwrap();
        assert!((t[2].sigma - s3).abs() < 1e-9);
        assert_eq!(t.len(), 3);
        assert!((t[0].sigma - s1).abs() < 1e-9 && (t[1].sigma - s2).abs() < 1e-9);
        // sign convention: largest |v| component positive
        let big = t[0].v.iter().cloned().fold(0.0f64, |a, x| if x.abs() > a.abs() { x } else { a });
        assert!(big > 0.0);
        // W v = sigma u
        for r in 0..4 {
            let wv: f64 = (0..3).map(|c| m[r * 3 + c] * t[0].v[c]).sum();
            assert!((wv - t[0].sigma * t[0].u[r]).abs() < 1e-9);
        }
        // determinism: bit-identical on a rerun
        let t2 = top_singular_triplets(&m, 4, 3, 3).unwrap();
        assert_eq!(t[0].sigma.to_bits(), t2[0].sigma.to_bits());
    }

    #[test]
    fn rank_deficient_matrix_reports_an_honest_non_converged_repeat() {
        // Deflation by projection cannot remove the ~1e-11 residue of v1 left by a finite
        // convergence tolerance, and a zero singular value cannot damp it: the third
        // iteration re-finds sigma_1. The reader must flag it (converged = false), never
        // present it as a converged value. (Same behaviour as the Go oracle.)
        let (s1, s2) = (4.0f64, 1.5f64);
        let (u1, u2) = ([0.5, 0.5, 0.5, 0.5], [0.5, -0.5, 0.5, -0.5]);
        let (v1, v2) = ([0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]);
        let mut m = vec![0f64; 12];
        for r in 0..4 {
            for c in 0..3 {
                m[r * 3 + c] = s1 * u1[r] * v1[c] + s2 * u2[r] * v2[c];
            }
        }
        let t = top_singular_triplets(&m, 4, 3, 3).unwrap();
        assert!(t[0].info.converged && t[1].info.converged);
        if t.len() == 3 {
            assert!(!t[2].info.converged && t[2].info.residual > 1e-3, "spurious repeat must be flagged");
        }
    }

    #[test]
    fn vocab_projection_ranks_tokens() {
        // 4 tokens, d_model 2; u = [1, 0] => z = first column
        let e = [0.1, 9.0, -3.0, 0.0, 2.0, 0.0, -0.5, 7.0];
        let vp = project_vocab(&e, 4, 2, &[1.0, 0.0]).unwrap();
        assert_eq!(vp.promoted[0].index, 2);
        assert_eq!(vp.suppressed[0].index, 1);
    }

    fn lcg(n: usize, seed: u64) -> Vec<f64> {
        let mut st = seed;
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    #[test]
    fn centered_cosine_ignores_row_norms() {
        let (v, d) = (40, 6);
        let mut e = lcg(v * d, 3);
        // rows 0 and 1 mirror each other around the mean m of rows 2.., so
        // the vocabulary mean is m and rescaling both about m keeps it
        let m: Vec<f64> = (0..d).map(|c| (2..v).map(|r| e[r * d + c]).sum::<f64>() / (v - 2) as f64).collect();
        for c in 0..d {
            e[d + c] = 2.0 * m[c] - e[c];
        }
        let u: Vec<f64> = {
            let x = lcg(d, 9);
            let n = norm2_nf(&x);
            x.iter().map(|y| y / n).collect()
        };
        let base = project_vocab(&e, v, d, &u).unwrap().centered_cosine.unwrap();
        assert_eq!(base.status, "ok");
        let cos_of = |cc: &CenteredCosine, i: usize| cc.promoted.iter().chain(&cc.suppressed).find(|t| t.index == i).map(|t| t.cosine);
        let mut scaled_pair = e.clone();
        for c in 0..d {
            scaled_pair[c] = m[c] + 25.0 * (e[c] - m[c]);
            scaled_pair[d + c] = m[c] - 25.0 * (e[c] - m[c]);
        }
        let mut scaled_all = e.clone();
        for x in scaled_all.iter_mut() {
            *x *= 0.01;
        }
        for variant in [&scaled_pair, &scaled_all] {
            let got = project_vocab(variant, v, d, &u).unwrap().centered_cosine.unwrap();
            for i in 0..v {
                if let (Some(a), Some(b)) = (cos_of(&got, i), cos_of(&base, i)) {
                    assert!((a - b).abs() < 1e-12, "token {}: {} vs {}", i, a, b);
                }
            }
        }
        // the raw spike follows the rescaled rows
        let raw0 = project_vocab(&e, v, d, &u).unwrap().raw_spike.unwrap();
        let raw1 = project_vocab(&scaled_pair, v, d, &u).unwrap().raw_spike.unwrap();
        assert!(raw1 > raw0);
        // u along the mean only: undefined, never a number
        let mut flat = vec![0.0; v * d];
        for r in 0..v {
            flat[r * d] = 1.0 + r as f64;
        }
        let cc = project_vocab(&flat, v, d, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap().centered_cosine.unwrap();
        assert!(cc.status.starts_with("undefined"), "{}", cc.status);
        assert!(cc.spike.is_none());
    }

    fn sv(sigmas: &[f64], converged: &[bool]) -> Vec<SingularInfo> {
        sigmas.iter().zip(converged).map(|(s, c)| SingularInfo { sigma: *s, iterations: 1, converged: *c, residual: 0.0 }).collect()
    }

    #[test]
    fn rank_profile_of_known_spectra() {
        // rank 2 with sigma = 3, 1: stable rank 10/9, exhausted at k = 2
        let p = rank_profile(&sv(&[3.0, 1.0], &[true; 2]), 10.0, 4, 4).unwrap();
        assert_eq!(p.status, "ok");
        assert!(p.leading_converged && p.all_converged);
        assert!((p.stable_rank.unwrap() - 10.0 / 9.0).abs() < 1e-15);
        assert_eq!(p.energy_rank_90, Some(1));
        assert_eq!(p.energy_rank_99, Some(2));
        assert!(p.spectrum_exhausted);
        assert_eq!((p.values_dropped, p.drop_reason.as_str()), (0, ""));
        assert_eq!(p.energy_top_k.iter().map(|e| e.k).collect::<Vec<_>>(), vec![1, 2]);
        // 5 computed values of a larger matrix: curve at 1, 2, 4 and 5
        let p = rank_profile(&sv(&[1.0; 5], &[true; 5]), 20.0, 32, 32).unwrap();
        assert_eq!(p.energy_top_k.iter().map(|e| e.k).collect::<Vec<_>>(), vec![1, 2, 4, 5]);
        assert!((p.stable_rank.unwrap() - 20.0).abs() < 1e-15);
        assert_eq!(p.energy_rank_90, None);
        assert!(!p.spectrum_exhausted);
        assert!(rank_profile(&[], 1.0, 2, 2).is_none());
        assert!(rank_profile(&sv(&[1.0], &[true]), 0.0, 2, 2).is_none());
        assert!(rank_profile(&sv(&[0.0], &[true]), 1.0, 2, 2).is_none());
    }

    #[test]
    fn rank_profile_separates_an_exhausted_spectrum_from_an_unresolved_order() {
        // rank-2 spectrum exhausted, then a non-converged re-find of sigma_1
        let p = rank_profile(&sv(&[3.0, 1.0, 3.0, 0.5], &[true, true, false, false]), 10.0, 4, 4).unwrap();
        assert_eq!((p.singular_computed, p.values_dropped), (2, 2));
        assert_eq!(p.drop_reason, "exhausted_repeat");
        assert!(p.leading_converged && !p.all_converged);
        assert!(p.spectrum_exhausted && p.energy_top_k.iter().all(|e| e.energy <= 1.0));
        // a value above its predecessor while half the energy is unaccounted
        // for: the order is unresolved, not the end of the spectrum
        let p = rank_profile(&sv(&[3.0, 1.0, 2.0], &[true, false, false]), 20.0, 4, 4).unwrap();
        assert_eq!((p.singular_computed, p.values_dropped), (2, 1));
        assert_eq!(p.drop_reason, "unconverged_order");
        assert!(!p.spectrum_exhausted);
        assert_eq!(p.energy_rank_90, None);
    }

    #[test]
    fn rank_profile_withholds_estimates_when_sigma_1_did_not_converge() {
        // diag(1, 0.9999): stable rank 1.99980001. Two nearly equal singular
        // values stall power iteration for sigma_1 at the iteration limit.
        let m = [1.0, 0.0, 0.0, 0.9999];
        let t = top_singular_triplets(&m, 2, 2, 2).unwrap();
        assert!(!t[0].info.converged, "fixture must stall sigma_1: {:?}", t[0].info);
        let infos: Vec<SingularInfo> = t.iter().map(|x| x.info.clone()).collect();
        let frob = 1.0 + 0.9999f64 * 0.9999;
        let p = rank_profile(&infos, frob, 2, 2).unwrap();
        assert!(p.status.starts_with("unresolved: sigma_1 did not converge"), "{}", p.status);
        assert!(!p.leading_converged && !p.all_converged);
        assert_eq!(p.stable_rank, None);
        assert_eq!((p.energy_rank_90, p.energy_rank_99), (None, None));
        assert!(p.energy_top_k.is_empty() && !p.spectrum_exhausted);
        assert_eq!((p.singular_computed, p.values_dropped, p.drop_reason.as_str()), (0, infos.len(), "unresolved_leading"));
        let json = serde_json::to_value(&p).unwrap();
        assert!(json.get("stable_rank").is_none(), "{}", json);
        // a converged sigma_1 inconsistent with the matrix size is withheld too
        let p = rank_profile(&sv(&[1.0], &[true]), 2.5, 2, 2).unwrap();
        assert!(p.status.starts_with("unresolved: "), "{}", p.status);
        assert_eq!(p.stable_rank, None);
        // within the slack the stable rank is clamped to [1, min(rows, cols)]
        let p = rank_profile(&sv(&[1.0, 1.0], &[true; 2]), 2.0 * (1.0 + 1e-9), 2, 2).unwrap();
        assert_eq!(p.stable_rank, Some(2.0));
    }

    /// Every number in the serialized readout is finite: a NaN would print as
    /// JSON `null` beside `status: "ok"`.
    fn assert_no_null(v: &serde_json::Value) {
        match v {
            serde_json::Value::Null => panic!("null in report"),
            serde_json::Value::Array(a) => a.iter().for_each(assert_no_null),
            serde_json::Value::Object(o) => o.values().for_each(assert_no_null),
            _ => {}
        }
    }

    #[test]
    fn centered_cosine_is_undefined_when_u_is_parallel_to_the_mean_row_up_to_roundoff() {
        // W = [[1, 0], [1, 0]]: u_1 = [1, 1] / sqrt(2), exactly the direction of
        // the mean vocabulary row [1, 1] of E = [[0, 0], [2, 2]].
        let t = top_singular_triplets(&[1.0, 0.0, 1.0, 0.0], 2, 2, 1).unwrap();
        let u = &t[0].u;
        assert!((u[0] - u[1]).abs() < 1e-15 && u[0] > 0.7);
        let vp = project_vocab(&[0.0, 0.0, 2.0, 2.0], 2, 2, u).unwrap();
        let cc = vp.centered_cosine.as_ref().unwrap();
        assert_eq!(cc.status, "undefined: u_1 is parallel to the mean vocabulary row");
        assert!(cc.spike.is_none() && cc.promoted.is_empty() && cc.suppressed.is_empty());
        assert_no_null(&serde_json::to_value(&vp).unwrap());
        // a direction a few degrees off the mean is still read
        let off = [0.75f64.sqrt(), 0.5];
        let cc = project_vocab(&[0.0, 0.0, 2.0, 2.0, 2.0, 0.0], 3, 2, &off).unwrap().centered_cosine.unwrap();
        assert_eq!(cc.status, "ok", "{:?}", cc);
    }

    #[test]
    fn vocab_spikes_do_not_depend_on_the_scale_of_e() {
        // four mean-zero unit-axis rows; scaling every row by 1e200 changes no
        // cosine and no z-score
        let unit = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
        let u = [0.6, 0.8];
        let a = project_vocab(&unit, 4, 2, &u).unwrap();
        for s in [1e200, 1e-200, 1e300] {
            let scaled: Vec<f64> = unit.iter().map(|x| x * s).collect();
            let b = project_vocab(&scaled, 4, 2, &u).unwrap();
            assert_eq!(a.raw_spike, b.raw_spike, "scale {}", s);
            assert!(a.raw_spike.unwrap() > 1.0);
            let (ca, cb) = (a.centered_cosine.as_ref().unwrap(), b.centered_cosine.as_ref().unwrap());
            assert_eq!(cb.status, "ok");
            assert_eq!(ca.spike, cb.spike, "scale {}", s);
            for (x, y) in ca.promoted.iter().zip(&cb.promoted) {
                assert_eq!((x.index, x.cosine, x.z), (y.index, y.cosine, y.z));
            }
            assert_eq!(a.promoted[0].index, b.promoted[0].index);
            assert_no_null(&serde_json::to_value(&b).unwrap());
        }
    }

    #[test]
    fn constant_vocab_rows_report_zero_variance_without_nan() {
        // four identical rows [1e308, 0]: the unscaled mean and sums of squares
        // overflow float64
        let e = [1e308, 0.0, 1e308, 0.0, 1e308, 0.0, 1e308, 0.0];
        let vp = project_vocab(&e, 4, 2, &[1.0, 0.0]).unwrap();
        assert_eq!(vp.status, "ok");
        assert_eq!(vp.raw_spike, None);
        assert!(vp.promoted.iter().all(|t| t.value == 1e308));
        let cc = vp.centered_cosine.as_ref().unwrap();
        assert_eq!(cc.status, "undefined: every vocabulary row equals the mean row");
        assert_eq!(cc.degenerate_rows, 4);
        assert!(cc.spike.is_none() && cc.mean.is_none() && cc.sd.is_none());
        let json = serde_json::to_value(&vp).unwrap();
        assert_no_null(&json);
        assert!(json.get("raw_spike").is_none(), "{}", json);
        // identical rows whose mean does not round back to the row
        let e = [0.1, 0.3, 0.1, 0.3, 0.1, 0.3];
        let vp = project_vocab(&e, 3, 2, &[0.6, 0.8]).unwrap();
        assert_eq!(vp.raw_spike, None);
        assert_eq!(vp.centered_cosine.unwrap().status, "undefined: every vocabulary row equals the mean row");
        // raw scores above the float64 range: lists omitted, spikes still read
        let e = [1e308, 1e308, 1e308, 1e308, -1e308, -1e308, -1e308, -1e308, 1e308, -1e308, 0.0, 0.0];
        let vp = project_vocab(&e, 3, 4, &[0.5; 4]).unwrap();
        assert!(vp.promoted.is_empty() && vp.suppressed.is_empty());
        assert!(vp.note.contains("exceed the float64 range"));
        assert!(vp.raw_spike.unwrap().is_finite());
        assert_eq!(vp.centered_cosine.as_ref().unwrap().status, "ok");
        assert_no_null(&serde_json::to_value(&vp).unwrap());
    }

    #[test]
    fn project_vocab_rejects_empty_dimensions_and_nonfinite_input() {
        assert!(project_vocab(&[], 0, 2, &[1.0, 0.0]).is_err());
        assert!(project_vocab(&[], 3, 0, &[]).is_err());
        assert!(project_vocab(&[], 0, 0, &[]).is_err());
        assert!(project_vocab(&[f64::NAN, 0.0], 1, 2, &[1.0, 0.0]).is_err());
        assert!(project_vocab(&[1.0, 0.0], 1, 2, &[f64::INFINITY, 0.0]).is_err());
        assert!(project_vocab(&[1.0, 0.0], 1, 2, &[1.0]).is_err());
        // a single row is its own mean
        let cc = project_vocab(&[1.0, 2.0], 1, 2, &[1.0, 0.0]).unwrap().centered_cosine.unwrap();
        assert!(cc.status.starts_with("undefined"), "{}", cc.status);
    }

    #[test]
    fn top_k_readout_counts_converged_vectors_above_the_sigma_floor() {
        let (v, d) = (40, 6);
        let mut e = lcg(v * d, 5);
        // token 3 lies along axis 2, far outside the bulk
        for c in 0..d {
            e[3 * d + c] = if c == 2 { 4.0 } else { 0.0 };
        }
        let axis = |i: usize| -> Vec<f64> { (0..d).map(|c| if c == i { 1.0 } else { 0.0 }).collect() };
        let info = |sigma: f64, converged: bool| SingularInfo { sigma, iterations: 1, converged, residual: 0.0 };
        let us = vec![
            (info(4.0, true), axis(0)),
            (info(3.0, true), axis(2)),
            (info(2.0, false), axis(2)),
            (info(0.039, true), axis(2)),
            (info(0.04, true), vec![0.0; d]),
        ];
        let vp = project_vocab_top_k(&e, v, d, &us).unwrap();
        let cc = vp.centered_cosine.as_ref().unwrap();
        let tk = vp.centered_cosine_top_k.as_ref().unwrap();
        assert_eq!((tk.vectors_scanned, tk.vectors.len(), tk.sigma_floor_relative), (5, 5, TOPK_SIGMA_FLOOR));
        // entry 1 repeats the u_1 readout
        let first = &tk.vectors[0];
        assert_eq!((first.index, first.spike, first.status.as_str()), (1, cc.spike, cc.status.as_str()));
        assert_eq!(first.promoted.len(), TOPK_TOKENS);
        for (a, b) in first.promoted.iter().zip(&cc.promoted) {
            assert_eq!((a.index, a.cosine.to_bits(), a.z.to_bits()), (b.index, b.cosine.to_bits(), b.z.to_bits()));
        }
        // the same direction gives the same spike at every index
        assert_eq!(tk.vectors[1].spike, tk.vectors[2].spike);
        assert_eq!(tk.vectors[1].spike, tk.vectors[3].spike);
        assert_eq!(tk.vectors[1].promoted[0].index, 3);
        assert!(tk.vectors[1].spike.unwrap() > cc.spike.unwrap());
        // non-converged and below-floor vectors are listed but do not count
        let counted: Vec<bool> = tk.vectors.iter().map(|x| x.counted).collect();
        assert_eq!(counted, vec![true, true, false, false, true]);
        assert_eq!(tk.vectors[4].status, "undefined: u_5 is zero");
        assert!(tk.vectors[4].spike.is_none());
        assert_eq!(tk.best_singular_index, Some(2));
        assert_eq!(tk.max_topk_centered_cosine, tk.vectors[1].spike);
        assert_no_null(&serde_json::to_value(&vp).unwrap());
        // a lone vector: the block holds u_1 only
        let one = project_vocab_top_k(&e, v, d, &us[..1]).unwrap();
        let tk1 = one.centered_cosine_top_k.unwrap();
        assert_eq!((tk1.vectors_scanned, tk1.best_singular_index, tk1.max_topk_centered_cosine), (1, Some(1), cc.spike));
        assert!(project_vocab_top_k(&e, v, d, &[]).is_err());
    }

    #[test]
    fn anomaly_score_adds_the_normalized_spike_and_smoothed_column_sparsity() {
        let tk = CenteredCosineTopK {
            vectors_scanned: 4,
            sigma_floor_relative: TOPK_SIGMA_FLOOR,
            max_topk_centered_cosine: Some(10.0),
            best_singular_index: Some(3),
            vectors: vec![],
        };
        let mut t = TensorSpectrum {
            name: "w".into(),
            dtype: "F32".into(),
            shape: vec![8, 1023],
            logical_out: 8,
            logical_in: 1023,
            elements: 8 * 1023,
            status: "ok".into(),
            nonfinite_elements: 0,
            frobenius: None,
            singular: vec![],
            u1_norm: None,
            v1_norm: None,
            u1_top: vec![],
            v1_top: vec![],
            top_cols: vec![],
            col_l2: None,
            anomalies: None,
            vocab: Some(VocabProjection { status: "ok".into(), vocab_size: 1000, centered_cosine_top_k: Some(tk), ..Default::default() }),
            spectral_bulk: None,
            notes: vec![],
            reference_diff: None,
            rank_k: None,
            anomaly_score: None,
        };
        assert!(anomaly_score(&t).is_none(), "no reference comparison, no score");
        let rd = |nz: usize| ReferenceDiff {
            status: "compared".into(),
            basis: "delta_w".into(),
            reference_dtype: "F32".into(),
            reference_frobenius: None,
            delta_frobenius: None,
            relative_delta: None,
            identical: Some(false),
            sigma1_energy_fraction: None,
            nonzero_columns: Some(nz),
            nonzero_rows: None,
            rank_profile: None,
        };
        let expected = (2.0 * (2.0f64 * 4.0 * 1000.0).ln()).sqrt();
        t.reference_diff = Some(rd(1023));
        let dense = anomaly_score(&t).unwrap();
        assert_eq!(dense.sparsity_term, 0.0);
        assert!((dense.expected_max_z - expected).abs() < 1e-12);
        assert!((dense.score - 10.0 / expected).abs() < 1e-12);
        assert_eq!((dense.best_singular_index, dense.nonzero_columns, dense.logical_columns), (3, 1023, 1023));
        t.reference_diff = Some(rd(1));
        let sparse = anomaly_score(&t).unwrap();
        assert!((sparse.sparsity_term - 9.0).abs() < 1e-12, "log2(1024 / 2) = 9: {}", sparse.sparsity_term);
        assert!((sparse.score - (10.0 / expected + 9.0)).abs() < 1e-12);
        // the report summary names the higher score
        let mut t2 = t.clone();
        t2.name = "a".into();
        t2.reference_diff = Some(rd(1023));
        t.anomaly_score = anomaly_score(&t);
        t2.anomaly_score = anomaly_score(&t2);
        let s = anomaly_summary(&[t2.clone(), t.clone()]);
        assert_eq!((s.tensors_scored, s.tensor.as_str(), s.best_singular_index), (2, "w", Some(3)));
        assert_eq!(s.max_score, Some(sparse.score));
        let none = anomaly_summary(&[]);
        assert_eq!((none.tensors_scored, none.max_score), (0, None));
    }

    #[test]
    fn splitmix_first_values() {
        let mut s = START_SEED;
        let a = splitmix64(&mut s);
        let mut s2 = START_SEED;
        assert_eq!(a, splitmix64(&mut s2));
    }
}
