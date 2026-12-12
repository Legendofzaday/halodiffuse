use crate::engine::{
    ADALN_DIM, CONTEXT_REFINER_LAYERS, MAIN_LAYERS, MODEL_DIM, MODEL_FFN_DIM, MODEL_HEAD_DIM,
    MODEL_QKV_DIM, NOISE_REFINER_LAYERS, PATCH_DIM, TEXT_ATTN_OUT_DIM, TEXT_DIM, TEXT_FFN_DIM,
    TEXT_HEAD_DIM, TEXT_HEADS, TEXT_KV_HEADS, TEXT_LAYERS, TEXT_PAD_ID, TEXT_QKV_DIM, TEXT_TOKENS,
    TIME_EMB_DIM, TIME_HID_DIM, WEIGHT_FILES,
};
use hf_hub::HFClientSync;
use rayon::prelude::*;
use safetensors::Dtype;
use safetensors::tensor::{SafeTensors, TensorView, serialize_to_file};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{create_dir_all, read, read_to_string, remove_file, rename};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
const REPO_OWNER: &str = "Tongyi-MAI";
const REPO_NAME: &str = "Z-Image-Turbo";
const PERM_N: [usize; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
const CALIB_PREFIX: [usize; 26] = [
    151_644, 872, 198, 8251, 11, 264, 10_765, 315, 264, 11_202, 3691, 304, 6633, 1189, 11, 6399,
    10_300, 11, 825, 323, 825, 151_645, 198, 151_644, 77_091, 198,
];
type PackedMap = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;
const fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}
const fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7BFF;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u32) << 10;
        let h_frac = frac >> 13;
        let rem = frac & 0x1FFF;
        let round = if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
            1
        } else {
            0
        };
        let res = (h_exp | h_frac) + round;
        return sign | if res >= 0x7C00 { 0x7BFF } else { res as u16 };
    }
    if unbiased >= -24 {
        let shift = (-14 - unbiased) as u32;
        let sig = frac | 0x0080_0000;
        let h_frac = sig >> (shift + 13);
        let half = 1u32 << (shift + 12);
        let rem = sig & ((half << 1) - 1);
        let round = if rem > half || (rem == half && (h_frac & 1) != 0) {
            1
        } else {
            0
        };
        return sign | ((h_frac + round) as u16);
    }
    sign
}
const fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e: u32 = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
}
const fn quant_f16_f32(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
}
struct RawFile<'a> {
    st: SafeTensors<'a>,
}
impl<'a> RawFile<'a> {
    fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        SafeTensors::deserialize(bytes).ok().map(|st| Self { st })
    }
    fn has(&self, key: &str) -> bool {
        self.st.tensor(key).is_ok()
    }
    fn read_f32(&self, key: &str) -> (Vec<usize>, Vec<f32>) {
        decode_view(key, &self.st.tensor(key).unwrap())
    }
}
struct RawSet<'a> {
    shards: Vec<SafeTensors<'a>>,
}
impl<'a> RawSet<'a> {
    fn from_buffers(buffers: &'a [Vec<u8>]) -> Option<Self> {
        let shards = buffers
            .iter()
            .map(|b| SafeTensors::deserialize(b).ok())
            .collect::<Option<Vec<_>>>()?;
        Some(Self { shards })
    }
    fn has(&self, key: &str) -> bool {
        self.shards.iter().any(|st| st.tensor(key).is_ok())
    }
    fn read_f32(&self, key: &str) -> (Vec<usize>, Vec<f32>) {
        let view = self
            .shards
            .iter()
            .find_map(|st| st.tensor(key).ok())
            .unwrap_or_else(|| panic!("missing tensor: {key}"));
        decode_view(key, &view)
    }
}
fn decode_view(key: &str, view: &TensorView<'_>) -> (Vec<usize>, Vec<f32>) {
    let shape = view.shape().to_vec();
    let raw = view.data();
    let vals = match view.dtype() {
        Dtype::F32 => raw
            .par_chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Dtype::F16 => raw
            .par_chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        Dtype::BF16 => raw
            .par_chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        other => panic!("unsupported dtype {other:?} for {key}"),
    };
    (shape, vals)
}
fn f32_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; vals.len() * 2];
    out.par_chunks_exact_mut(2)
        .zip(vals.par_iter())
        .for_each(|(dst, &v)| {
            let bytes = f32_to_f16(v.clamp(-65504.0, 65504.0)).to_le_bytes();
            dst[0] = bytes[0];
            dst[1] = bytes[1];
        });
    out
}
fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; vals.len() * 2];
    out.par_chunks_exact_mut(2)
        .zip(vals.par_iter())
        .for_each(|(dst, &v)| {
            let bytes = f32_to_bf16(v).to_le_bytes();
            dst[0] = bytes[0];
            dst[1] = bytes[1];
        });
    out
}
fn insert_f16(out: &mut PackedMap, key: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
    out.insert(key.into(), (Dtype::F16, shape, f32_to_f16_bytes(vals)));
}
fn insert_bf16(out: &mut PackedMap, key: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
    out.insert(key.into(), (Dtype::BF16, shape, f32_to_bf16_bytes(vals)));
}
fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    dst.par_chunks_exact_mut(rows)
        .enumerate()
        .for_each(|(c, dst_row)| {
            for r in 0..rows {
                dst_row[r] = src[r * cols + c];
            }
        });
    dst
}
fn pack_b_tiles_16x16(b_logical: &[f32], k: usize, n: usize) -> Vec<u8> {
    assert!(k.is_multiple_of(16) && n.is_multiple_of(16));
    let nt_max = n / 16;
    let mut packed = vec![0u8; k * n * 2];
    let kt_stride = 16 * nt_max * 16 * 2;
    packed
        .par_chunks_exact_mut(kt_stride)
        .enumerate()
        .for_each(|(kt, kt_slice)| {
            for (n_in, &nc) in PERM_N.iter().enumerate() {
                for nt in 0..nt_max {
                    let col = nt * 16 + nc;
                    let dst_base = (n_in * nt_max + nt) * 16 * 2;
                    for kr in 0..16 {
                        let row = kt * 16 + kr;
                        let bytes = f32_to_f16(b_logical[row * n + col].clamp(-65504.0, 65504.0))
                            .to_le_bytes();
                        kt_slice[dst_base + kr * 2] = bytes[0];
                        kt_slice[dst_base + kr * 2 + 1] = bytes[1];
                    }
                }
            }
        });
    packed
}
fn insert_packed_nk(out: &mut PackedMap, key: impl Into<String>, w_nk: &[f32], k: usize, n: usize) {
    let w_kn = transpose_2d(w_nk, n, k);
    out.insert(
        key.into(),
        (Dtype::F16, vec![k, n], pack_b_tiles_16x16(&w_kn, k, n)),
    );
}
fn save_packed(out: &PackedMap, path: &Path) -> bool {
    let tmp = path.with_extension("safetensors.tmp");
    let views: Vec<(&str, TensorView<'_>)> = out
        .iter()
        .map(|(k, (dtype, shape, bytes))| {
            (
                k.as_str(),
                TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    if serialize_to_file(views, None, &tmp).is_err() {
        let _ = remove_file(&tmp);
        return false;
    }
    if path.exists() {
        let _ = remove_file(path);
    }
    rename(&tmp, path).is_ok()
}
fn find_key(raw: &RawFile<'_>, prefixes: &[&str], suffix: &str) -> String {
    prefixes
        .iter()
        .map(|p| format!("{p}{suffix}"))
        .find(|cand| raw.has(cand))
        .unwrap_or_else(|| panic!("missing tensor: {suffix}"))
}
fn find_key_set(raw: &RawSet<'_>, prefixes: &[&str], suffix: &str) -> String {
    prefixes
        .iter()
        .map(|p| format!("{p}{suffix}"))
        .find(|cand| raw.has(cand))
        .unwrap_or_else(|| panic!("missing tensor: {suffix}"))
}
fn rmsnorm_f16_sim(x: &[f32], gamma: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_exact_mut(cols)
        .zip(x.par_chunks_exact(cols))
        .for_each(|(out_row, row)| {
            let sq_sum: f32 = row.iter().map(|&v| v * v).sum();
            let rstd = 1.0 / (sq_sum / cols as f32 + 1e-6).sqrt();
            for c in 0..cols {
                out_row[c] = quant_f16_f32(row[c] * rstd * gamma[c]);
            }
        });
    out
}
fn matmul_nt_f32(a: &[f32], b_nk: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    out.par_chunks_mut(n).enumerate().for_each(|(i, out_row)| {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b_nk[j * k..(j + 1) * k];
            let mut sum = 0.0f32;
            for l in 0..k {
                sum += a_row[l] * b_row[l];
            }
            out_row[j] = sum;
        }
    });
    out
}
fn rms_gain(w_nk: &[f32], n: usize) -> f32 {
    let sum_sq: f64 = w_nk.par_iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum_sq / n as f64).sqrt() as f32
}
fn max_row_l2(w_nk: &[f32], n: usize, k: usize) -> f32 {
    w_nk.par_chunks_exact(k)
        .take(n)
        .map(|row| row.iter().map(|&v| v * v).sum::<f32>().sqrt())
        .reduce(|| 0.0f32, f32::max)
}
fn pow2_safe_div(est_rms: f32, est_peak: f32, rms_cap: f32, peak_cap: f32) -> f32 {
    let mut div = 1.0f32;
    while est_rms / div > rms_cap || (est_peak / div > peak_cap && est_rms / (div * 2.0) >= 0.05) {
        div *= 2.0;
    }
    div
}
fn encoder_causal_gqa_f32(
    q_raw: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
) -> Vec<f32> {
    let mut inv_freq = [0.0f32; TEXT_HEAD_DIM / 2];
    for (d, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0 / 1_000_000.0f32.powf((2 * d) as f32 / TEXT_HEAD_DIM as f32);
    }
    let mut q = vec![0.0f32; TEXT_TOKENS * TEXT_HEADS * TEXT_HEAD_DIM];
    for t in 0..TEXT_TOKENS {
        for h in 0..TEXT_HEADS {
            let src = &q_raw
                [(t * TEXT_HEADS + h) * TEXT_HEAD_DIM..(t * TEXT_HEADS + h + 1) * TEXT_HEAD_DIM];
            let sq: f32 = src.iter().map(|&v| v * v).sum();
            let rstd = 1.0 / (sq / TEXT_HEAD_DIM as f32 + 1e-6).sqrt();
            let dst = &mut q
                [(t * TEXT_HEADS + h) * TEXT_HEAD_DIM..(t * TEXT_HEADS + h + 1) * TEXT_HEAD_DIM];
            for (d, &freq) in inv_freq.iter().enumerate() {
                let x0 = src[d] * rstd * q_norm[d];
                let x1 = src[d + TEXT_HEAD_DIM / 2] * rstd * q_norm[d + TEXT_HEAD_DIM / 2];
                let (s, c) = ((t as f32) * freq).sin_cos();
                dst[d] = x0 * c - x1 * s;
                dst[d + TEXT_HEAD_DIM / 2] = x0 * s + x1 * c;
            }
        }
    }
    let mut k = vec![0.0f32; TEXT_TOKENS * TEXT_KV_HEADS * TEXT_HEAD_DIM];
    for t in 0..TEXT_TOKENS {
        for h in 0..TEXT_KV_HEADS {
            let src = &k_raw[(t * TEXT_KV_HEADS + h) * TEXT_HEAD_DIM
                ..(t * TEXT_KV_HEADS + h + 1) * TEXT_HEAD_DIM];
            let sq: f32 = src.iter().map(|&v| v * v).sum();
            let rstd = 1.0 / (sq / TEXT_HEAD_DIM as f32 + 1e-6).sqrt();
            let dst = &mut k[(t * TEXT_KV_HEADS + h) * TEXT_HEAD_DIM
                ..(t * TEXT_KV_HEADS + h + 1) * TEXT_HEAD_DIM];
            for (d, &freq) in inv_freq.iter().enumerate() {
                let x0 = src[d] * rstd * k_norm[d];
                let x1 = src[d + TEXT_HEAD_DIM / 2] * rstd * k_norm[d + TEXT_HEAD_DIM / 2];
                let (s, c) = ((t as f32) * freq).sin_cos();
                dst[d] = x0 * c - x1 * s;
                dst[d + TEXT_HEAD_DIM / 2] = x0 * s + x1 * c;
            }
        }
    }
    let scale = 1.0 / (TEXT_HEAD_DIM as f32).sqrt();
    let group = TEXT_HEADS / TEXT_KV_HEADS;
    let mut out = vec![0.0f32; TEXT_TOKENS * TEXT_HEADS * TEXT_HEAD_DIM];
    out.par_chunks_exact_mut(TEXT_HEADS * TEXT_HEAD_DIM)
        .enumerate()
        .for_each(|(tq, out_tok)| {
            let mut probs = [0.0f32; TEXT_TOKENS];
            for h in 0..TEXT_HEADS {
                let kvh = h / group;
                let q_vec = &q[(tq * TEXT_HEADS + h) * TEXT_HEAD_DIM
                    ..(tq * TEXT_HEADS + h + 1) * TEXT_HEAD_DIM];
                let mut max_s = f32::NEG_INFINITY;
                for (tk, pslot) in probs.iter_mut().enumerate().take(tq + 1) {
                    let k_vec = &k[(tk * TEXT_KV_HEADS + kvh) * TEXT_HEAD_DIM
                        ..(tk * TEXT_KV_HEADS + kvh + 1) * TEXT_HEAD_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..TEXT_HEAD_DIM {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let s = dot * scale;
                    *pslot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f32;
                for pslot in probs.iter_mut().take(tq + 1) {
                    let e = (*pslot - max_s).exp();
                    *pslot = e;
                    denom += e;
                }
                let inv_denom = 1.0 / denom;
                let out_head = &mut out_tok[h * TEXT_HEAD_DIM..(h + 1) * TEXT_HEAD_DIM];
                for (tk, &prob) in probs.iter().enumerate().take(tq + 1) {
                    let p = prob * inv_denom;
                    let v_vec = &v_raw[(tk * TEXT_KV_HEADS + kvh) * TEXT_HEAD_DIM
                        ..(tk * TEXT_KV_HEADS + kvh + 1) * TEXT_HEAD_DIM];
                    for d in 0..TEXT_HEAD_DIM {
                        out_head[d] += p * v_vec[d];
                    }
                }
                for v in out_head.iter_mut() {
                    *v = quant_f16_f32(v.clamp(-65504.0, 65504.0));
                }
            }
        });
    out
}
fn convert_encoder(paths: &[PathBuf], output_path: &Path, cancel: &AtomicBool) -> bool {
    let Some(buffers) = paths
        .iter()
        .map(|p| read(p).ok())
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let Some(raw) = RawSet::from_buffers(&buffers) else {
        return false;
    };
    let pfx = ["model.", ""];
    let mut out = PackedMap::new();
    let res_scale = 8.0f32;
    let (emb_shape, mut emb_vals) = raw.read_f32(&find_key_set(&raw, &pfx, "embed_tokens.weight"));
    for v in &mut emb_vals {
        *v = quant_f16_f32(*v / res_scale);
    }
    insert_f16(&mut out, "embed_tokens.weight", emb_shape, &emb_vals);
    let mut x = vec![0.0f32; TEXT_TOKENS * TEXT_DIM];
    for r in 0..TEXT_TOKENS {
        let tok = *CALIB_PREFIX.get(r).unwrap_or(&(TEXT_PAD_ID as usize));
        let src = &emb_vals[tok * TEXT_DIM..(tok + 1) * TEXT_DIM];
        x[r * TEXT_DIM..(r + 1) * TEXT_DIM].copy_from_slice(src);
    }
    let sqrt_k = (TEXT_DIM as f32).sqrt();
    let kv_dim = TEXT_KV_HEADS * TEXT_HEAD_DIM;
    for i in 0..TEXT_LAYERS {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        let p = format!("layers.{i}");
        let (_, mut ln1) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.input_layernorm.weight"),
        ));
        let (_, q_norm) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.self_attn.q_norm.weight"),
        ));
        let (_, k_norm) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.self_attn.k_norm.weight"),
        ));
        let (_, mut wq) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.self_attn.q_proj.weight"),
        ));
        let (_, mut wk) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.self_attn.k_proj.weight"),
        ));
        let (_, mut wv) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.self_attn.v_proj.weight"),
        ));
        let (_, mut wo) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.self_attn.o_proj.weight"),
        ));
        for v in &mut wo {
            *v /= res_scale;
        }
        loop {
            let ln1_q: Vec<f32> = ln1
                .iter()
                .map(|&v| quant_f16_f32(v.clamp(-65504.0, 65504.0)))
                .collect();
            let norm1_test = rmsnorm_f16_sim(&x, &ln1_q, TEXT_TOKENS, TEXT_DIM);
            if !norm1_test
                .iter()
                .any(|&v| !v.is_finite() || v.abs() > 2000.0)
            {
                break;
            }
            for v in &mut ln1 {
                *v /= 8.0;
            }
            for v in &mut wq {
                *v *= 8.0;
            }
            for v in &mut wk {
                *v *= 8.0;
            }
            for v in &mut wv {
                *v *= 8.0;
            }
        }
        let ln1_q: Vec<f32> = ln1
            .iter()
            .map(|&v| quant_f16_f32(v.clamp(-65504.0, 65504.0)))
            .collect();
        let norm1 = rmsnorm_f16_sim(&x, &ln1_q, TEXT_TOKENS, TEXT_DIM);
        let ln1_rms = (ln1.iter().map(|&v| v * v).sum::<f32>() / TEXT_DIM as f32).sqrt();
        let q_sim = matmul_nt_f32(&norm1, &wq, TEXT_TOKENS, TEXT_ATTN_OUT_DIM, TEXT_DIM);
        let q_max = q_sim.iter().fold(
            max_row_l2(&wq, TEXT_ATTN_OUT_DIM, TEXT_DIM) * sqrt_k * ln1_rms * 0.5,
            |m, &v| m.max(v.abs()),
        );
        let mut q_div = 1.0f32;
        while q_max / q_div > 2000.0 {
            q_div *= 2.0;
        }
        if q_div > 1.0 {
            for v in &mut wq {
                *v /= q_div;
            }
        }
        let k_sim = matmul_nt_f32(&norm1, &wk, TEXT_TOKENS, kv_dim, TEXT_DIM);
        let k_max = k_sim.iter().fold(
            max_row_l2(&wk, kv_dim, TEXT_DIM) * sqrt_k * ln1_rms * 0.5,
            |m, &v| m.max(v.abs()),
        );
        let mut k_div = 1.0f32;
        while k_max / k_div > 2000.0 {
            k_div *= 2.0;
        }
        if k_div > 1.0 {
            for v in &mut wk {
                *v /= k_div;
            }
        }
        let v_sim = matmul_nt_f32(&norm1, &wv, TEXT_TOKENS, kv_dim, TEXT_DIM);
        let v_max = v_sim.iter().fold(
            max_row_l2(&wv, kv_dim, TEXT_DIM) * sqrt_k * ln1_rms * 0.5,
            |m, &v| m.max(v.abs()),
        );
        let wo_max = wo.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let mut v_div = 1.0f32;
        while (v_max / v_div > 2000.0) && (wo_max * v_div * 2.0 < 30_000.0) {
            v_div *= 2.0;
        }
        if v_div > 1.0 {
            for v in &mut wv {
                *v /= v_div;
            }
            for v in &mut wo {
                *v *= v_div;
            }
        }
        let q_scaled = matmul_nt_f32(&norm1, &wq, TEXT_TOKENS, TEXT_ATTN_OUT_DIM, TEXT_DIM);
        let k_scaled = matmul_nt_f32(&norm1, &wk, TEXT_TOKENS, kv_dim, TEXT_DIM);
        let v_scaled = matmul_nt_f32(&norm1, &wv, TEXT_TOKENS, kv_dim, TEXT_DIM);
        let attn_in = encoder_causal_gqa_f32(&q_scaled, &k_scaled, &v_scaled, &q_norm, &k_norm);
        let attn_delta = matmul_nt_f32(&attn_in, &wo, TEXT_TOKENS, TEXT_DIM, TEXT_ATTN_OUT_DIM);
        for idx in 0..x.len() {
            x[idx] = quant_f16_f32((x[idx] + attn_delta[idx]).clamp(-65504.0, 65504.0));
        }
        let (_, mut ln2) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.post_attention_layernorm.weight"),
        ));
        let (_, mut w_gate) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.mlp.gate_proj.weight"),
        ));
        let (_, mut w_up) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.mlp.up_proj.weight"),
        ));
        let (_, mut w_down) = raw.read_f32(&find_key_set(
            &raw,
            &pfx,
            &format!("{p}.mlp.down_proj.weight"),
        ));
        for v in &mut w_down {
            *v /= res_scale;
        }
        loop {
            let ln2_q: Vec<f32> = ln2
                .iter()
                .map(|&v| quant_f16_f32(v.clamp(-65504.0, 65504.0)))
                .collect();
            let norm2_test = rmsnorm_f16_sim(&x, &ln2_q, TEXT_TOKENS, TEXT_DIM);
            if !norm2_test
                .iter()
                .any(|&v| !v.is_finite() || v.abs() > 2000.0)
            {
                break;
            }
            for v in &mut ln2 {
                *v /= 8.0;
            }
            for v in &mut w_gate {
                *v *= 8.0;
            }
            for v in &mut w_up {
                *v *= 8.0;
            }
        }
        let ln2_q: Vec<f32> = ln2
            .iter()
            .map(|&v| quant_f16_f32(v.clamp(-65504.0, 65504.0)))
            .collect();
        let norm2 = rmsnorm_f16_sim(&x, &ln2_q, TEXT_TOKENS, TEXT_DIM);
        let ln2_rms = (ln2.iter().map(|&v| v * v).sum::<f32>() / TEXT_DIM as f32).sqrt();
        let mut gate_act = matmul_nt_f32(&norm2, &w_gate, TEXT_TOKENS, TEXT_FFN_DIM, TEXT_DIM);
        for v in &mut gate_act {
            *v /= 1.0 + (-*v).exp();
        }
        let up_act = matmul_nt_f32(&norm2, &w_up, TEXT_TOKENS, TEXT_FFN_DIM, TEXT_DIM);
        let gate_bound = max_row_l2(&w_gate, TEXT_FFN_DIM, TEXT_DIM) * sqrt_k * ln2_rms * 0.5;
        let up_bound = max_row_l2(&w_up, TEXT_FFN_DIM, TEXT_DIM) * sqrt_k * ln2_rms * 0.5;
        let ffn_raw_max = gate_act
            .iter()
            .zip(up_act.iter())
            .fold(up_bound.max(gate_bound * up_bound * 0.25), |m, (&a, &b)| {
                m.max((a * b).abs()).max(b.abs())
            });
        let down_max = w_down.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let mut ffn_div = 1.0f32;
        while (ffn_raw_max / ffn_div > 2000.0) && (down_max * ffn_div * 2.0 < 30_000.0) {
            ffn_div *= 2.0;
        }
        if ffn_div > 1.0 {
            for v in &mut w_up {
                *v /= ffn_div;
            }
            for v in &mut w_down {
                *v *= ffn_div;
            }
        }
        let ffn_hid: Vec<f32> = gate_act
            .iter()
            .zip(up_act.iter())
            .map(|(&a, &b)| quant_f16_f32(((a * b) / ffn_div).clamp(-65504.0, 65504.0)))
            .collect();
        let ffn_delta = matmul_nt_f32(&ffn_hid, &w_down, TEXT_TOKENS, TEXT_DIM, TEXT_FFN_DIM);
        for idx in 0..x.len() {
            x[idx] = quant_f16_f32((x[idx] + ffn_delta[idx]).clamp(-65504.0, 65504.0));
        }
        insert_f16(
            &mut out,
            format!("layers.{i}.ln1.gamma"),
            vec![TEXT_DIM],
            &ln1,
        );
        insert_f16(
            &mut out,
            format!("layers.{i}.attn.q_norm"),
            vec![TEXT_HEAD_DIM],
            &q_norm,
        );
        insert_f16(
            &mut out,
            format!("layers.{i}.attn.k_norm"),
            vec![TEXT_HEAD_DIM],
            &k_norm,
        );
        let mut wqkv = Vec::with_capacity(TEXT_QKV_DIM * TEXT_DIM);
        wqkv.extend_from_slice(&wq);
        wqkv.extend_from_slice(&wk);
        wqkv.extend_from_slice(&wv);
        insert_packed_nk(
            &mut out,
            format!("layers.{i}.attn.qkv.weight"),
            &wqkv,
            TEXT_DIM,
            TEXT_QKV_DIM,
        );
        insert_packed_nk(
            &mut out,
            format!("layers.{i}.attn.o.weight"),
            &wo,
            TEXT_ATTN_OUT_DIM,
            TEXT_DIM,
        );
        insert_f16(
            &mut out,
            format!("layers.{i}.ln2.gamma"),
            vec![TEXT_DIM],
            &ln2,
        );
        insert_packed_nk(
            &mut out,
            format!("layers.{i}.mlp.gate.weight"),
            &w_gate,
            TEXT_DIM,
            TEXT_FFN_DIM,
        );
        insert_packed_nk(
            &mut out,
            format!("layers.{i}.mlp.up.weight"),
            &w_up,
            TEXT_DIM,
            TEXT_FFN_DIM,
        );
        insert_packed_nk(
            &mut out,
            format!("layers.{i}.mlp.down.weight"),
            &w_down,
            TEXT_FFN_DIM,
            TEXT_DIM,
        );
    }
    save_packed(&out, output_path)
}
fn convert_backbone_gpu(raw: &RawSet<'_>, output_path: &Path, cancel: &AtomicBool) -> bool {
    let pfx = ["", "model.diffusion_model."];
    let mut out = PackedMap::new();
    for (name, k, n) in [
        ("t_embedder.mlp.0", TIME_EMB_DIM, TIME_HID_DIM),
        ("t_embedder.mlp.2", TIME_HID_DIM, TIME_EMB_DIM),
    ] {
        let (_, w) = raw.read_f32(&find_key_set(raw, &pfx, &format!("{name}.weight")));
        let (_, b) = raw.read_f32(&find_key_set(raw, &pfx, &format!("{name}.bias")));
        insert_f16(
            &mut out,
            format!("{name}.weight"),
            vec![k, n],
            &transpose_2d(&w, n, k),
        );
        insert_f16(&mut out, format!("{name}.bias"), vec![n], &b);
    }
    let (_, cap_norm) = raw.read_f32(&find_key_set(raw, &pfx, "cap_embedder.0.weight"));
    let (_, cap_lin_w) = raw.read_f32(&find_key_set(raw, &pfx, "cap_embedder.1.weight"));
    let (_, cap_lin_b) = raw.read_f32(&find_key_set(raw, &pfx, "cap_embedder.1.bias"));
    let (_, cap_pad) = raw.read_f32(&find_key_set(raw, &pfx, "cap_pad_token"));
    insert_f16(
        &mut out,
        "cap_embedder.norm.gamma",
        vec![TEXT_DIM],
        &cap_norm,
    );
    insert_packed_nk(
        &mut out,
        "cap_embedder.linear.weight",
        &cap_lin_w,
        TEXT_DIM,
        MODEL_DIM,
    );
    insert_f16(
        &mut out,
        "cap_embedder.linear.bias",
        vec![MODEL_DIM],
        &cap_lin_b,
    );
    insert_f16(&mut out, "cap_pad_token", vec![MODEL_DIM], &cap_pad);
    let (_, x_w_raw) = raw.read_f32(&find_key_set(raw, &pfx, "all_x_embedder.2-1.weight"));
    let (_, x_b) = raw.read_f32(&find_key_set(raw, &pfx, "all_x_embedder.2-1.bias"));
    let mut x_w_perm = vec![0.0f32; MODEL_DIM * PATCH_DIM];
    for row in 0..MODEL_DIM {
        for p0 in 0..2 {
            for p1 in 0..2 {
                for c in 0..16 {
                    let src_col = (p0 * 2 + p1) * 16 + c;
                    let dst_col = (c * 2 + p0) * 2 + p1;
                    x_w_perm[row * PATCH_DIM + dst_col] = x_w_raw[row * PATCH_DIM + src_col];
                }
            }
        }
    }
    insert_packed_nk(
        &mut out,
        "x_embedder.weight",
        &x_w_perm,
        PATCH_DIM,
        MODEL_DIM,
    );
    insert_f16(&mut out, "x_embedder.bias", vec![MODEL_DIM], &x_b);
    let mut pack_block = |src_p: &str, dst_p: &str, modulated: bool| {
        let (_, an1) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention_norm1.weight"),
        ));
        let (_, an2) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention_norm2.weight"),
        ));
        let (_, fn1) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.ffn_norm1.weight"),
        ));
        let (_, fn2) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.ffn_norm2.weight"),
        ));
        insert_f16(
            &mut out,
            format!("{dst_p}.attn_norm1"),
            vec![MODEL_DIM],
            &an1,
        );
        insert_f16(
            &mut out,
            format!("{dst_p}.attn_norm2"),
            vec![MODEL_DIM],
            &an2,
        );
        insert_f16(
            &mut out,
            format!("{dst_p}.ffn_norm1"),
            vec![MODEL_DIM],
            &fn1,
        );
        insert_f16(
            &mut out,
            format!("{dst_p}.ffn_norm2"),
            vec![MODEL_DIM],
            &fn2,
        );
        let (_, mut wq) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention.to_q.weight"),
        ));
        let (_, mut wk) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention.to_k.weight"),
        ));
        let (_, mut wv) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention.to_v.weight"),
        ));
        let (_, nq) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention.norm_q.weight"),
        ));
        let (_, nk) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention.norm_k.weight"),
        ));
        let (_, mut wo) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.attention.to_out.0.weight"),
        ));
        let (_, w1) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.feed_forward.w1.weight"),
        ));
        let (_, mut w3) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.feed_forward.w3.weight"),
        ));
        let (_, mut w2) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{src_p}.feed_forward.w2.weight"),
        ));
        let (msa_scale_est, mlp_scale_est) = if modulated {
            let (_, ada_w) = raw.read_f32(&find_key_set(
                raw,
                &pfx,
                &format!("{src_p}.adaLN_modulation.0.weight"),
            ));
            let (_, ada_b) = raw.read_f32(&find_key_set(
                raw,
                &pfx,
                &format!("{src_p}.adaLN_modulation.0.bias"),
            ));
            let mut msa_sq = 0.0f64;
            for c in 0..MODEL_DIM {
                let row = &ada_w[c * TIME_EMB_DIM..(c + 1) * TIME_EMB_DIM];
                let l2 = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                let s = (1.0 + ada_b[c]).abs() + l2;
                msa_sq += (s as f64) * (s as f64);
            }
            let mut mlp_sq = 0.0f64;
            for c in (MODEL_DIM * 2)..(MODEL_DIM * 3) {
                let row = &ada_w[c * TIME_EMB_DIM..(c + 1) * TIME_EMB_DIM];
                let l2 = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                let s = (1.0 + ada_b[c]).abs() + l2;
                mlp_sq += (s as f64) * (s as f64);
            }
            insert_f16(
                &mut out,
                format!("{dst_p}.adaln.weight"),
                vec![TIME_EMB_DIM, ADALN_DIM],
                &transpose_2d(&ada_w, ADALN_DIM, TIME_EMB_DIM),
            );
            insert_f16(
                &mut out,
                format!("{dst_p}.adaln.bias"),
                vec![ADALN_DIM],
                &ada_b,
            );
            (
                ((msa_sq / MODEL_DIM as f64).sqrt() as f32).max(1.0),
                ((mlp_sq / MODEL_DIM as f64).sqrt() as f32).max(1.0),
            )
        } else {
            (1.0f32, 1.0f32)
        };
        let an1_rms = (an1.iter().map(|&v| v * v).sum::<f32>() / MODEL_DIM as f32)
            .sqrt()
            .max(0.25)
            * msa_scale_est;
        let q_div = pow2_safe_div(
            rms_gain(&wq, MODEL_DIM) * an1_rms,
            max_row_l2(&wq, MODEL_DIM, MODEL_DIM) * an1_rms,
            2.0,
            32.0,
        );
        let k_div = pow2_safe_div(
            rms_gain(&wk, MODEL_DIM) * an1_rms,
            max_row_l2(&wk, MODEL_DIM, MODEL_DIM) * an1_rms,
            2.0,
            32.0,
        );
        let v_div = pow2_safe_div(
            rms_gain(&wv, MODEL_DIM) * an1_rms,
            max_row_l2(&wv, MODEL_DIM, MODEL_DIM) * an1_rms,
            2.0,
            32.0,
        );
        let v_out_rms = (rms_gain(&wv, MODEL_DIM) * an1_rms / v_div).max(0.5);
        let o_div = pow2_safe_div(
            rms_gain(&wo, MODEL_DIM) * v_out_rms,
            max_row_l2(&wo, MODEL_DIM, MODEL_DIM) * v_out_rms,
            2.0,
            32.0,
        );
        let fn1_rms = (fn1.iter().map(|&v| v * v).sum::<f32>() / MODEL_DIM as f32)
            .sqrt()
            .max(0.25)
            * mlp_scale_est;
        let w1_gain = (rms_gain(&w1, MODEL_FFN_DIM) * fn1_rms).max(1.0);
        let w1_peak = (max_row_l2(&w1, MODEL_FFN_DIM, MODEL_DIM) * fn1_rms).max(1.0);
        let w3_div = pow2_safe_div(
            rms_gain(&w3, MODEL_FFN_DIM) * fn1_rms * w1_gain,
            max_row_l2(&w3, MODEL_FFN_DIM, MODEL_DIM) * fn1_rms * w1_peak,
            2.0,
            64.0,
        );
        let mlp_hid_rms = (rms_gain(&w3, MODEL_FFN_DIM) * fn1_rms * w1_gain / w3_div).max(0.5);
        let w2_div = pow2_safe_div(
            rms_gain(&w2, MODEL_DIM) * mlp_hid_rms,
            max_row_l2(&w2, MODEL_DIM, MODEL_FFN_DIM) * mlp_hid_rms,
            2.0,
            32.0,
        );
        for (slice, div) in [
            (&mut wq, q_div),
            (&mut wk, k_div),
            (&mut wv, v_div),
            (&mut wo, o_div),
            (&mut w3, w3_div),
            (&mut w2, w2_div),
        ] {
            if div > 1.0 {
                for v in slice.iter_mut() {
                    *v /= div;
                }
            }
        }
        let mut wqkv = Vec::with_capacity(MODEL_QKV_DIM * MODEL_DIM);
        wqkv.extend_from_slice(&wq);
        wqkv.extend_from_slice(&wk);
        wqkv.extend_from_slice(&wv);
        insert_packed_nk(
            &mut out,
            format!("{dst_p}.attn.qkv.weight"),
            &wqkv,
            MODEL_DIM,
            MODEL_QKV_DIM,
        );
        insert_f16(
            &mut out,
            format!("{dst_p}.attn.norm_q"),
            vec![MODEL_HEAD_DIM],
            &nq,
        );
        insert_f16(
            &mut out,
            format!("{dst_p}.attn.norm_k"),
            vec![MODEL_HEAD_DIM],
            &nk,
        );
        insert_packed_nk(
            &mut out,
            format!("{dst_p}.attn.out.weight"),
            &wo,
            MODEL_DIM,
            MODEL_DIM,
        );
        insert_packed_nk(
            &mut out,
            format!("{dst_p}.ffn.w1.weight"),
            &w1,
            MODEL_DIM,
            MODEL_FFN_DIM,
        );
        insert_packed_nk(
            &mut out,
            format!("{dst_p}.ffn.w3.weight"),
            &w3,
            MODEL_DIM,
            MODEL_FFN_DIM,
        );
        insert_packed_nk(
            &mut out,
            format!("{dst_p}.ffn.w2.weight"),
            &w2,
            MODEL_FFN_DIM,
            MODEL_DIM,
        );
    };
    for i in 0..CONTEXT_REFINER_LAYERS {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        pack_block(
            &format!("context_refiner.{i}"),
            &format!("context_refiner.{i}"),
            false,
        );
    }
    for i in 0..NOISE_REFINER_LAYERS {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        pack_block(
            &format!("noise_refiner.{i}"),
            &format!("noise_refiner.{i}"),
            true,
        );
    }
    for i in 0..MAIN_LAYERS {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        pack_block(&format!("layers.{i}"), &format!("layers.{i}"), true);
    }
    let (_, fl_ada_w) = raw.read_f32(&find_key_set(
        raw,
        &pfx,
        "all_final_layer.2-1.adaLN_modulation.1.weight",
    ));
    let (_, fl_ada_b) = raw.read_f32(&find_key_set(
        raw,
        &pfx,
        "all_final_layer.2-1.adaLN_modulation.1.bias",
    ));
    let (_, fl_w_raw) = raw.read_f32(&find_key_set(
        raw,
        &pfx,
        "all_final_layer.2-1.linear.weight",
    ));
    let (_, fl_b_raw) = raw.read_f32(&find_key_set(raw, &pfx, "all_final_layer.2-1.linear.bias"));
    let mut fl_w_perm = vec![0.0f32; PATCH_DIM * MODEL_DIM];
    let mut fl_b_perm = vec![0.0f32; PATCH_DIM];
    for p0 in 0..2 {
        for p1 in 0..2 {
            for c in 0..16 {
                let src_row = (p0 * 2 + p1) * 16 + c;
                let dst_row = (c * 2 + p0) * 2 + p1;
                fl_b_perm[dst_row] = fl_b_raw[src_row];
                fl_w_perm[dst_row * MODEL_DIM..(dst_row + 1) * MODEL_DIM]
                    .copy_from_slice(&fl_w_raw[src_row * MODEL_DIM..(src_row + 1) * MODEL_DIM]);
            }
        }
    }
    insert_f16(
        &mut out,
        "final_layer.adaln.weight",
        vec![TIME_EMB_DIM, MODEL_DIM],
        &transpose_2d(&fl_ada_w, MODEL_DIM, TIME_EMB_DIM),
    );
    insert_f16(
        &mut out,
        "final_layer.adaln.bias",
        vec![MODEL_DIM],
        &fl_ada_b,
    );
    insert_packed_nk(
        &mut out,
        "final_layer.linear.weight",
        &fl_w_perm,
        MODEL_DIM,
        PATCH_DIM,
    );
    insert_f16(
        &mut out,
        "final_layer.linear.bias",
        vec![PATCH_DIM],
        &fl_b_perm,
    );
    save_packed(&out, output_path)
}
fn convert_backbone_npu(raw: &RawSet<'_>, output_path: &Path, cancel: &AtomicBool) -> bool {
    let pfx = ["", "model.diffusion_model."];
    let mut out = PackedMap::new();
    for i in 0..MAIN_LAYERS {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        let p = format!("layers.{i}");
        let (_, wq) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{p}.attention.to_q.weight"),
        ));
        let (_, wk) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{p}.attention.to_k.weight"),
        ));
        let (_, wv) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{p}.attention.to_v.weight"),
        ));
        let (_, wo) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{p}.attention.to_out.0.weight"),
        ));
        let (_, w1) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{p}.feed_forward.w1.weight"),
        ));
        let (_, w3) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{p}.feed_forward.w3.weight"),
        ));
        let (_, w2) = raw.read_f32(&find_key_set(
            raw,
            &pfx,
            &format!("{p}.feed_forward.w2.weight"),
        ));
        let mut wqkv = Vec::with_capacity(MODEL_QKV_DIM * MODEL_DIM);
        wqkv.extend_from_slice(&wq);
        wqkv.extend_from_slice(&wk);
        wqkv.extend_from_slice(&wv);
        insert_bf16(
            &mut out,
            format!("{p}.attn.qkv.weight"),
            vec![MODEL_DIM, MODEL_QKV_DIM],
            &transpose_2d(&wqkv, MODEL_QKV_DIM, MODEL_DIM),
        );
        insert_bf16(
            &mut out,
            format!("{p}.attn.out.weight"),
            vec![MODEL_DIM, MODEL_DIM],
            &transpose_2d(&wo, MODEL_DIM, MODEL_DIM),
        );
        insert_bf16(
            &mut out,
            format!("{p}.ffn.w1.weight"),
            vec![MODEL_DIM, MODEL_FFN_DIM],
            &transpose_2d(&w1, MODEL_FFN_DIM, MODEL_DIM),
        );
        insert_bf16(
            &mut out,
            format!("{p}.ffn.w3.weight"),
            vec![MODEL_DIM, MODEL_FFN_DIM],
            &transpose_2d(&w3, MODEL_FFN_DIM, MODEL_DIM),
        );
        insert_bf16(
            &mut out,
            format!("{p}.ffn.w2.weight"),
            vec![MODEL_FFN_DIM, MODEL_DIM],
            &transpose_2d(&w2, MODEL_DIM, MODEL_FFN_DIM),
        );
    }
    save_packed(&out, output_path)
}
fn convert_decoder(input_path: &Path, output_path: &Path) -> bool {
    let Ok(raw_bytes) = read(input_path) else {
        return false;
    };
    let Some(raw) = RawFile::from_bytes(&raw_bytes) else {
        return false;
    };
    let pfx = ["first_stage_model.", ""];
    let is_diffusers = pfx
        .iter()
        .any(|p| raw.has(&format!("{p}decoder.up_blocks.0.resnets.0.conv1.weight")));
    let mut out = PackedMap::new();
    let get_wb = |diff_key: &str, ldm_key: &str| -> (Vec<usize>, Vec<f32>, Vec<f32>) {
        let base = if is_diffusers { diff_key } else { ldm_key };
        let (ws, w) = raw.read_f32(&find_key(&raw, &pfx, &format!("{base}.weight")));
        let (_, b) = raw.read_f32(&find_key(&raw, &pfx, &format!("{base}.bias")));
        (ws, w, b)
    };
    let add_conv3x3 = |out: &mut PackedMap, name: &str, diff_key: &str, ldm_key: &str| {
        let (ws, w, b) = get_wb(diff_key, ldm_key);
        let (f_out, c_in) = (ws[0], ws[1]);
        let mut w_perm = vec![0.0f32; 9 * c_in * f_out];
        for f in 0..f_out {
            for c in 0..c_in {
                for kh in 0..3 {
                    for kw in 0..3 {
                        let src = ((f * c_in + c) * 3 + kh) * 3 + kw;
                        let dst = (((kh * 3 + kw) * c_in + c) * f_out) + f;
                        w_perm[dst] = w[src];
                    }
                }
            }
        }
        out.insert(
            format!("{name}.weight"),
            (
                Dtype::F16,
                vec![9 * c_in, f_out],
                pack_b_tiles_16x16(&w_perm, 9 * c_in, f_out),
            ),
        );
        insert_f16(out, format!("{name}.bias"), vec![f_out], &b);
    };
    let add_conv1x1 = |out: &mut PackedMap, name: &str, diff_key: &str, ldm_key: &str| {
        let (ws, w, b) = get_wb(diff_key, ldm_key);
        insert_packed_nk(out, format!("{name}.weight"), &w, ws[1], ws[0]);
        insert_f16(out, format!("{name}.bias"), vec![ws[0]], &b);
    };
    let add_gn = |out: &mut PackedMap, name: &str, diff_key: &str, ldm_key: &str| {
        let (ws, w, b) = get_wb(diff_key, ldm_key);
        insert_f16(out, format!("{name}.gamma"), ws.clone(), &w);
        insert_f16(out, format!("{name}.beta"), ws, &b);
    };
    add_conv3x3(&mut out, "conv_in", "decoder.conv_in", "decoder.conv_in");
    add_gn(
        &mut out,
        "mid.block_1.norm1",
        "decoder.mid_block.resnets.0.norm1",
        "decoder.mid.block_1.norm1",
    );
    add_conv3x3(
        &mut out,
        "mid.block_1.conv1",
        "decoder.mid_block.resnets.0.conv1",
        "decoder.mid.block_1.conv1",
    );
    add_gn(
        &mut out,
        "mid.block_1.norm2",
        "decoder.mid_block.resnets.0.norm2",
        "decoder.mid.block_1.norm2",
    );
    add_conv3x3(
        &mut out,
        "mid.block_1.conv2",
        "decoder.mid_block.resnets.0.conv2",
        "decoder.mid.block_1.conv2",
    );
    add_gn(
        &mut out,
        "mid.attn.norm",
        "decoder.mid_block.attentions.0.group_norm",
        "decoder.mid.attn_1.norm",
    );
    let (_, wq, bq) = get_wb(
        "decoder.mid_block.attentions.0.to_q",
        "decoder.mid.attn_1.q",
    );
    let (_, wk, bk) = get_wb(
        "decoder.mid_block.attentions.0.to_k",
        "decoder.mid.attn_1.k",
    );
    let (_, wv, bv) = get_wb(
        "decoder.mid_block.attentions.0.to_v",
        "decoder.mid.attn_1.v",
    );
    let mut qkv_w = Vec::with_capacity(1536 * 512);
    qkv_w.extend_from_slice(&wq);
    qkv_w.extend_from_slice(&wk);
    qkv_w.extend_from_slice(&wv);
    let mut qkv_b = Vec::with_capacity(1536);
    qkv_b.extend_from_slice(&bq);
    qkv_b.extend_from_slice(&bk);
    qkv_b.extend_from_slice(&bv);
    insert_packed_nk(&mut out, "mid.attn.qkv.weight", &qkv_w, 512, 1536);
    insert_f16(&mut out, "mid.attn.qkv.bias", vec![1536], &qkv_b);
    add_conv1x1(
        &mut out,
        "mid.attn.proj_out",
        "decoder.mid_block.attentions.0.to_out.0",
        "decoder.mid.attn_1.proj_out",
    );
    add_gn(
        &mut out,
        "mid.block_2.norm1",
        "decoder.mid_block.resnets.1.norm1",
        "decoder.mid.block_2.norm1",
    );
    add_conv3x3(
        &mut out,
        "mid.block_2.conv1",
        "decoder.mid_block.resnets.1.conv1",
        "decoder.mid.block_2.conv1",
    );
    add_gn(
        &mut out,
        "mid.block_2.norm2",
        "decoder.mid_block.resnets.1.norm2",
        "decoder.mid.block_2.norm2",
    );
    add_conv3x3(
        &mut out,
        "mid.block_2.conv2",
        "decoder.mid_block.resnets.1.conv2",
        "decoder.mid.block_2.conv2",
    );
    for up_idx in 0..4 {
        let ldm_up_idx = 3 - up_idx;
        for res_idx in 0..3 {
            let p_diff = format!("decoder.up_blocks.{up_idx}.resnets.{res_idx}");
            let p_ldm = format!("decoder.up.{ldm_up_idx}.block.{res_idx}");
            let prefix = format!("up.{up_idx}.res.{res_idx}");
            add_gn(
                &mut out,
                &format!("{prefix}.norm1"),
                &format!("{p_diff}.norm1"),
                &format!("{p_ldm}.norm1"),
            );
            add_conv3x3(
                &mut out,
                &format!("{prefix}.conv1"),
                &format!("{p_diff}.conv1"),
                &format!("{p_ldm}.conv1"),
            );
            add_gn(
                &mut out,
                &format!("{prefix}.norm2"),
                &format!("{p_diff}.norm2"),
                &format!("{p_ldm}.norm2"),
            );
            add_conv3x3(
                &mut out,
                &format!("{prefix}.conv2"),
                &format!("{p_diff}.conv2"),
                &format!("{p_ldm}.conv2"),
            );
            if (up_idx == 2 || up_idx == 3) && res_idx == 0 {
                add_conv1x1(
                    &mut out,
                    &format!("{prefix}.conv_shortcut"),
                    &format!("{p_diff}.conv_shortcut"),
                    &format!("{p_ldm}.nin_shortcut"),
                );
            }
        }
        if up_idx < 3 {
            add_conv3x3(
                &mut out,
                &format!("up.{up_idx}.upsample_conv"),
                &format!("decoder.up_blocks.{up_idx}.upsamplers.0.conv"),
                &format!("decoder.up.{ldm_up_idx}.upsample.conv"),
            );
        }
    }
    add_gn(
        &mut out,
        "norm_out",
        "decoder.conv_norm_out",
        "decoder.norm_out",
    );
    let (_, w_out, mut b_out) = get_wb("decoder.conv_out", "decoder.conv_out");
    let mut w_out_perm = vec![0.0f32; 3 * 3 * 3 * 128];
    for f in 0..3 {
        let dst_f = 2 - f;
        for c in 0..128 {
            for kh in 0..3 {
                for kw in 0..3 {
                    let src = ((f * 128 + c) * 3 + kh) * 3 + kw;
                    let dst = (((dst_f * 3 + kh) * 3 + kw) * 128) + c;
                    w_out_perm[dst] = w_out[src] * 127.5;
                }
            }
        }
    }
    b_out.swap(0, 2);
    for v in &mut b_out {
        *v = *v * 127.5 + 127.5;
    }
    insert_f16(&mut out, "conv_out.weight", vec![3, 3, 3, 128], &w_out_perm);
    insert_f16(&mut out, "conv_out.bias", vec![3], &b_out);
    save_packed(&out, output_path)
}
fn find_local(filename: &str, raw_dirs: &[PathBuf]) -> Option<PathBuf> {
    let basename = Path::new(filename).file_name()?;
    for d in raw_dirs {
        for cand in [d.join(filename), d.join(basename)] {
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}
fn fetch(client: &HFClientSync, filename: &str, raw_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Some(local) = find_local(filename, raw_dirs) {
        return Some(local);
    }
    client
        .model(REPO_OWNER, REPO_NAME)
        .download_file()
        .filename(filename)
        .send()
        .ok()
}
fn extract_shards(index_path: &Path) -> Option<Vec<String>> {
    let text = read_to_string(index_path).ok()?;
    let wm_start = text.find("\"weight_map\"").unwrap_or(0);
    let mut shards = BTreeSet::new();
    for seg in text[wm_start..].split('"') {
        if seg.ends_with(".safetensors")
            && let Some(name) = Path::new(seg).file_name().and_then(|n| n.to_str())
        {
            shards.insert(name.to_owned());
        }
    }
    (!shards.is_empty()).then(|| shards.into_iter().collect())
}
fn fetch_sharded(
    client: &HFClientSync,
    subdir: &str,
    single_file: &str,
    index_file: &str,
    raw_dirs: &[PathBuf],
    cancel: &AtomicBool,
) -> Option<Vec<PathBuf>> {
    let single_rel = format!("{subdir}/{single_file}");
    if let Some(p) = find_local(&single_rel, raw_dirs) {
        return Some(vec![p]);
    }
    let idx_path = fetch(client, &format!("{subdir}/{index_file}"), raw_dirs)?;
    let shard_names = extract_shards(&idx_path)?;
    let mut out = Vec::with_capacity(shard_names.len());
    for s in shard_names {
        if cancel.load(Ordering::Acquire) {
            return None;
        }
        out.push(fetch(client, &format!("{subdir}/{s}"), raw_dirs)?);
    }
    Some(out)
}
pub fn ensure_weights(
    data_dir: &Path,
    cancel: &AtomicBool,
    on_status: &mut dyn FnMut(&str),
) -> bool {
    if WEIGHT_FILES.iter().all(|f| data_dir.join(f).exists()) {
        return true;
    }
    if create_dir_all(data_dir).is_err() {
        return false;
    }
    let raw_dirs = [data_dir.join("raw"), PathBuf::from("raw")];
    let Ok(client) = HFClientSync::new() else {
        return false;
    };
    let enc_out = data_dir.join(WEIGHT_FILES[0]);
    let bb_gpu_out = data_dir.join(WEIGHT_FILES[1]);
    let bb_npu_out = data_dir.join(WEIGHT_FILES[2]);
    let dec_out = data_dir.join(WEIGHT_FILES[3]);
    if !enc_out.exists() {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        on_status("Downloading encoder (1/4)...");
        let Some(shards) = fetch_sharded(
            &client,
            "text_encoder",
            "model.safetensors",
            "model.safetensors.index.json",
            &raw_dirs,
            cancel,
        ) else {
            return false;
        };
        on_status("Packing encoder (1/4)...");
        if !convert_encoder(&shards, &enc_out, cancel) {
            return false;
        }
    }
    if !bb_gpu_out.exists() || !bb_npu_out.exists() {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        on_status("Downloading backbone (2/4)...");
        let Some(shards) = fetch_sharded(
            &client,
            "transformer",
            "diffusion_pytorch_model.safetensors",
            "diffusion_pytorch_model.safetensors.index.json",
            &raw_dirs,
            cancel,
        ) else {
            return false;
        };
        let Some(buffers) = shards
            .iter()
            .map(|p| read(p).ok())
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let Some(raw) = RawSet::from_buffers(&buffers) else {
            return false;
        };
        if !bb_gpu_out.exists() {
            on_status("Packing backbone GPU (2/4)...");
            if !convert_backbone_gpu(&raw, &bb_gpu_out, cancel) {
                return false;
            }
        }
        if !bb_npu_out.exists() {
            on_status("Packing backbone NPU (3/4)...");
            if !convert_backbone_npu(&raw, &bb_npu_out, cancel) {
                return false;
            }
        }
    }
    if !dec_out.exists() {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        on_status("Downloading decoder (4/4)...");
        let Some(src) = fetch(
            &client,
            "vae/diffusion_pytorch_model.safetensors",
            &raw_dirs,
        ) else {
            return false;
        };
        on_status("Packing decoder (4/4)...");
        if !convert_decoder(&src, &dec_out) {
            return false;
        }
    }
    true
}
