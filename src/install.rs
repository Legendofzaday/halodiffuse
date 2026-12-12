use crate::engine::{
    ADALN_DIM, BFP16_BLOCK, BFP16_BLOCK_BYTES, CONTEXT_REFINER_LAYERS, MAIN_LAYERS, MODEL_DIM,
    MODEL_FFN_DIM, MODEL_QKV_DIM, NOISE_REFINER_LAYERS, PATCH_DIM, SPLIT_FFN_N, SPLIT_MODEL_N,
    TEXT_ATTN_OUT_DIM, TEXT_DIM, TEXT_FFN_DIM, TEXT_LAYERS, TEXT_QKV_DIM, TIME_EMB_DIM,
    TIME_HID_DIM, WEIGHT_FILES, bfp16_bytes,
};
use hf_hub::HFClientSync;
use rayon::prelude::*;
use safetensors::Dtype;
use safetensors::tensor::{SafeTensors, TensorView, serialize_to_file};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{create_dir_all, read, read_to_string, remove_file, rename};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
const REPO_OWNER: &str = "Tongyi-MAI";
const REPO_NAME: &str = "Z-Image-Turbo";
type PackedMap<'a> = BTreeMap<String, (Dtype, Vec<usize>, Cow<'a, [u8]>)>;
const fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}
const fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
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
fn pack_bf16_block8(src16: &[u8], dst9: &mut [u8]) {
    let mut vals = [0.0f32; BFP16_BLOCK];
    let mut max_exp = 0u8;
    let mut max_abs = 0.0f32;
    for j in 0..BFP16_BLOCK {
        let v = bf16_to_f32(src16[j * 2], src16[j * 2 + 1]);
        vals[j] = v;
        if v.is_finite() && v != 0.0 {
            let e = ((v.to_bits() >> 23) & 0xFF) as u8;
            if e > max_exp {
                max_exp = e;
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_exp == 0 {
        dst9[..BFP16_BLOCK_BYTES].fill(0);
        return;
    }
    let mut shared_exp = max_exp;
    let mut scale = 2.0f32.powi(133 - shared_exp as i32);
    if max_abs * scale >= 127.5 && shared_exp < 254 {
        shared_exp += 1;
        scale *= 0.5;
    }
    dst9[0] = shared_exp;
    for (j, &v) in vals.iter().enumerate() {
        let q = (v * scale).round_ties_even().clamp(-128.0, 127.0) as i8;
        dst9[1 + j] = q as u8;
    }
}
fn pack_bf16_slice_into(bf16_src: &[u8], dst: &mut [u8]) -> Option<()> {
    let block_in = BFP16_BLOCK * 2;
    if !bf16_src.len().is_multiple_of(block_in)
        || dst.len() != (bf16_src.len() / block_in) * BFP16_BLOCK_BYTES
    {
        return None;
    }
    dst.par_chunks_exact_mut(BFP16_BLOCK_BYTES)
        .zip(bf16_src.par_chunks_exact(block_in))
        .for_each(|(d, s)| pack_bf16_block8(s, d));
    Some(())
}
fn bf16_rows_to_bfp16(
    bf16_src: &[u8],
    row_cols: usize,
    start_row: usize,
    num_rows: usize,
) -> Option<Vec<u8>> {
    if !row_cols.is_multiple_of(BFP16_BLOCK) {
        return None;
    }
    let row_in = row_cols * 2;
    let slice = bf16_src.get(start_row * row_in..(start_row + num_rows) * row_in)?;
    let mut out = vec![0u8; num_rows * bfp16_bytes(row_cols)];
    pack_bf16_slice_into(slice, &mut out)?;
    Some(out)
}
fn bf16_cols_to_bfp16(
    bf16_src: &[u8],
    rows: usize,
    total_cols: usize,
    start_col: usize,
    col_len: usize,
) -> Option<Vec<u8>> {
    if !col_len.is_multiple_of(BFP16_BLOCK) || start_col + col_len > total_cols {
        return None;
    }
    let src_stride = total_cols * 2;
    if bf16_src.len() < rows * src_stride {
        return None;
    }
    let col_off = start_col * 2;
    let col_in = col_len * 2;
    let dst_stride = bfp16_bytes(col_len);
    let block_in = BFP16_BLOCK * 2;
    let mut out = vec![0u8; rows * dst_stride];
    out.par_chunks_exact_mut(dst_stride)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let s_base = r * src_stride + col_off;
            let src_row = &bf16_src[s_base..s_base + col_in];
            for (d, s) in dst_row
                .chunks_exact_mut(BFP16_BLOCK_BYTES)
                .zip(src_row.chunks_exact(block_in))
            {
                pack_bf16_block8(s, d);
            }
        });
    Some(out)
}
fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; vals.len() * 2];
    out.par_chunks_exact_mut(2)
        .zip(vals.par_iter())
        .for_each(|(dst, &v)| {
            let b = f32_to_bf16(v).to_le_bytes();
            dst[0] = b[0];
            dst[1] = b[1];
        });
    out
}
fn decode_f32(view: &TensorView<'_>) -> Option<(Vec<usize>, Vec<f32>)> {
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
            .map(|c| bf16_to_f32(c[0], c[1]))
            .collect(),
        _ => return None,
    };
    Some((shape, vals))
}
fn view_to_bf16<'a>(view: &TensorView<'a>) -> Option<(Vec<usize>, Cow<'a, [u8]>)> {
    let shape = view.shape().to_vec();
    match view.dtype() {
        Dtype::BF16 => Some((shape, Cow::Borrowed(view.data()))),
        Dtype::F32 => {
            let raw = view.data();
            let mut out = vec![0u8; (raw.len() / 4) * 2];
            out.par_chunks_exact_mut(2)
                .zip(raw.par_chunks_exact(4))
                .for_each(|(d, c)| {
                    let b = f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes();
                    d[0] = b[0];
                    d[1] = b[1];
                });
            Some((shape, Cow::Owned(out)))
        }
        Dtype::F16 => {
            let raw = view.data();
            let mut out = vec![0u8; raw.len()];
            out.par_chunks_exact_mut(2)
                .zip(raw.par_chunks_exact(2))
                .for_each(|(d, c)| {
                    let b = f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).to_le_bytes();
                    d[0] = b[0];
                    d[1] = b[1];
                });
            Some((shape, Cow::Owned(out)))
        }
        _ => None,
    }
}
struct RawFile<'a>(SafeTensors<'a>);
impl<'a> RawFile<'a> {
    fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        SafeTensors::deserialize(bytes).ok().map(Self)
    }
    fn has(&self, key: &str) -> bool {
        self.0.tensor(key).is_ok()
    }
    fn find(&self, prefixes: &[&str], suffix: &str) -> Option<TensorView<'a>> {
        prefixes
            .iter()
            .find_map(|p| self.0.tensor(&format!("{p}{suffix}")).ok())
    }
}
struct RawSet<'a>(Vec<SafeTensors<'a>>);
impl<'a> RawSet<'a> {
    fn from_buffers(buffers: &'a [Vec<u8>]) -> Option<Self> {
        buffers
            .iter()
            .map(|b| SafeTensors::deserialize(b).ok())
            .collect::<Option<Vec<_>>>()
            .map(Self)
    }
    fn find(&self, prefixes: &[&str], suffix: &str) -> Option<TensorView<'a>> {
        for p in prefixes {
            let key = format!("{p}{suffix}");
            for st in &self.0 {
                if let Ok(v) = st.tensor(&key) {
                    return Some(v);
                }
            }
        }
        None
    }
}
fn slice_rows_bytes<'a>(
    src: &'a [u8],
    row_bytes: usize,
    start: usize,
    len: usize,
) -> Option<&'a [u8]> {
    src.get(start * row_bytes..(start + len) * row_bytes)
}
fn slice_cols_bf16(
    src: &[u8],
    rows: usize,
    total_cols: usize,
    start: usize,
    len: usize,
) -> Option<Vec<u8>> {
    if start + len > total_cols || src.len() < rows * total_cols * 2 {
        return None;
    }
    let src_stride = total_cols * 2;
    let dst_stride = len * 2;
    let col_off = start * 2;
    let mut out = vec![0u8; rows * dst_stride];
    out.par_chunks_exact_mut(dst_stride)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let s = r * src_stride + col_off;
            dst_row.copy_from_slice(&src[s..s + dst_stride]);
        });
    Some(out)
}
fn insert_bf16<'a>(
    out: &mut PackedMap<'a>,
    key: impl Into<String>,
    shape: Vec<usize>,
    bytes: Cow<'a, [u8]>,
) {
    out.insert(key.into(), (Dtype::BF16, shape, bytes));
}
fn insert_bf16_owned(
    out: &mut PackedMap<'_>,
    key: impl Into<String>,
    shape: Vec<usize>,
    bytes: Vec<u8>,
) {
    out.insert(key.into(), (Dtype::BF16, shape, Cow::Owned(bytes)));
}
fn insert_bfp16(
    out: &mut PackedMap<'_>,
    key: impl Into<String>,
    rows: usize,
    cols: usize,
    bytes: Vec<u8>,
) {
    out.insert(
        key.into(),
        (Dtype::U8, vec![rows, bfp16_bytes(cols)], Cow::Owned(bytes)),
    );
}
fn save_packed(out: &PackedMap<'_>, path: &Path) -> bool {
    let tmp = path.with_extension("safetensors.tmp");
    let Some(views): Option<Vec<(&str, TensorView<'_>)>> = out
        .iter()
        .map(|(k, (dtype, shape, bytes))| {
            TensorView::new(*dtype, shape.clone(), bytes.as_ref())
                .ok()
                .map(|v| (k.as_str(), v))
        })
        .collect()
    else {
        return false;
    };
    if serialize_to_file(views, None, &tmp).is_err() {
        let _ = remove_file(&tmp);
        return false;
    }
    if path.exists() {
        let _ = remove_file(path);
    }
    rename(&tmp, path).is_ok()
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
    convert_encoder_inner(&raw, output_path, cancel)
}
fn convert_encoder_inner<'a>(raw: &RawSet<'a>, output_path: &Path, cancel: &AtomicBool) -> bool {
    let pfx = ["model.", ""];
    let mut out: PackedMap<'a> = PackedMap::new();
    let Some((s, b)) = raw
        .find(&pfx, "embed_tokens.weight")
        .and_then(|v| view_to_bf16(&v))
    else {
        return false;
    };
    insert_bf16(&mut out, "embed_tokens.weight", s, b);
    for i in 0..TEXT_LAYERS {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        let p = format!("layers.{i}");
        for (dst, src) in [
            ("ln1.gamma", "input_layernorm.weight"),
            ("ln2.gamma", "post_attention_layernorm.weight"),
            ("attn.q_norm", "self_attn.q_norm.weight"),
            ("attn.k_norm", "self_attn.k_norm.weight"),
        ] {
            let Some((s, b)) = raw
                .find(&pfx, &format!("{p}.{src}"))
                .and_then(|v| view_to_bf16(&v))
            else {
                return false;
            };
            insert_bf16(&mut out, format!("{p}.{dst}"), s, b);
        }
        let (Some((_, bq)), Some((_, bk)), Some((_, bv))) = (
            raw.find(&pfx, &format!("{p}.self_attn.q_proj.weight"))
                .and_then(|v| view_to_bf16(&v)),
            raw.find(&pfx, &format!("{p}.self_attn.k_proj.weight"))
                .and_then(|v| view_to_bf16(&v)),
            raw.find(&pfx, &format!("{p}.self_attn.v_proj.weight"))
                .and_then(|v| view_to_bf16(&v)),
        ) else {
            return false;
        };
        let mut qkv = Vec::with_capacity(TEXT_QKV_DIM * TEXT_DIM * 2);
        qkv.extend_from_slice(&bq);
        qkv.extend_from_slice(&bk);
        qkv.extend_from_slice(&bv);
        insert_bf16_owned(
            &mut out,
            format!("{p}.attn.qkv.weight"),
            vec![TEXT_QKV_DIM, TEXT_DIM],
            qkv,
        );
        for (dst, src, shape) in [
            (
                "attn.o.weight",
                "self_attn.o_proj.weight",
                vec![TEXT_DIM, TEXT_ATTN_OUT_DIM],
            ),
            (
                "mlp.gate.weight",
                "mlp.gate_proj.weight",
                vec![TEXT_FFN_DIM, TEXT_DIM],
            ),
            (
                "mlp.up.weight",
                "mlp.up_proj.weight",
                vec![TEXT_FFN_DIM, TEXT_DIM],
            ),
            (
                "mlp.down.weight",
                "mlp.down_proj.weight",
                vec![TEXT_DIM, TEXT_FFN_DIM],
            ),
        ] {
            let Some((_, b)) = raw
                .find(&pfx, &format!("{p}.{src}"))
                .and_then(|v| view_to_bf16(&v))
            else {
                return false;
            };
            insert_bf16(&mut out, format!("{p}.{dst}"), shape, b);
        }
    }
    save_packed(&out, output_path)
}
fn convert_backbone<'a>(
    raw: &RawSet<'a>,
    gpu_path: &Path,
    npu_path: &Path,
    cancel: &AtomicBool,
) -> bool {
    let pfx = ["", "model.diffusion_model."];
    let mut gpu: PackedMap<'a> = PackedMap::new();
    let mut npu: PackedMap<'a> = PackedMap::new();
    for (name, shape_w, shape_b) in [
        (
            "t_embedder.mlp.0",
            vec![TIME_HID_DIM, TIME_EMB_DIM],
            vec![TIME_HID_DIM],
        ),
        (
            "t_embedder.mlp.2",
            vec![TIME_EMB_DIM, TIME_HID_DIM],
            vec![TIME_EMB_DIM],
        ),
    ] {
        let (Some((_, bw)), Some((_, bb))) = (
            raw.find(&pfx, &format!("{name}.weight"))
                .and_then(|v| view_to_bf16(&v)),
            raw.find(&pfx, &format!("{name}.bias"))
                .and_then(|v| view_to_bf16(&v)),
        ) else {
            return false;
        };
        insert_bf16(&mut gpu, format!("{name}.weight"), shape_w, bw);
        insert_bf16(&mut gpu, format!("{name}.bias"), shape_b, bb);
    }
    for (dst, src, shape) in [
        (
            "cap_embedder.norm.gamma",
            "cap_embedder.0.weight",
            vec![TEXT_DIM],
        ),
        (
            "cap_embedder.linear.weight",
            "cap_embedder.1.weight",
            vec![MODEL_DIM, TEXT_DIM],
        ),
        (
            "cap_embedder.linear.bias",
            "cap_embedder.1.bias",
            vec![MODEL_DIM],
        ),
        ("cap_pad_token", "cap_pad_token", vec![MODEL_DIM]),
        (
            "x_embedder.bias",
            "all_x_embedder.2-1.bias",
            vec![MODEL_DIM],
        ),
    ] {
        let Some((_, b)) = raw.find(&pfx, src).and_then(|v| view_to_bf16(&v)) else {
            return false;
        };
        insert_bf16(&mut gpu, dst, shape, b);
    }
    let Some((_, bx)) = raw
        .find(&pfx, "all_x_embedder.2-1.weight")
        .and_then(|v| view_to_bf16(&v))
    else {
        return false;
    };
    if bx.len() < MODEL_DIM * PATCH_DIM * 2 {
        return false;
    }
    let mut x_perm = vec![0u8; MODEL_DIM * PATCH_DIM * 2];
    for row in 0..MODEL_DIM {
        for p0 in 0..2 {
            for p1 in 0..2 {
                for c in 0..16 {
                    let src_idx = (row * PATCH_DIM + (p0 * 2 + p1) * 16 + c) * 2;
                    let dst_idx = (row * PATCH_DIM + (c * 2 + p0) * 2 + p1) * 2;
                    x_perm[dst_idx] = bx[src_idx];
                    x_perm[dst_idx + 1] = bx[src_idx + 1];
                }
            }
        }
    }
    insert_bf16_owned(
        &mut gpu,
        "x_embedder.weight",
        vec![MODEL_DIM, PATCH_DIM],
        x_perm,
    );
    let mut pack_block = |p: &str,
                          modulated: bool,
                          split_attn: bool,
                          split_ffn: bool|
     -> Option<()> {
        for (dst, src) in [
            ("attn_norm1", "attention_norm1.weight"),
            ("attn_norm2", "attention_norm2.weight"),
            ("ffn_norm1", "ffn_norm1.weight"),
            ("ffn_norm2", "ffn_norm2.weight"),
            ("attn.norm_q", "attention.norm_q.weight"),
            ("attn.norm_k", "attention.norm_k.weight"),
        ] {
            let (s, b) = view_to_bf16(&raw.find(&pfx, &format!("{p}.{src}"))?)?;
            insert_bf16(&mut gpu, format!("{p}.{dst}"), s, b);
        }
        if modulated {
            let (_, aw) =
                view_to_bf16(&raw.find(&pfx, &format!("{p}.adaLN_modulation.0.weight"))?)?;
            let (_, ab) = view_to_bf16(&raw.find(&pfx, &format!("{p}.adaLN_modulation.0.bias"))?)?;
            insert_bf16(
                &mut gpu,
                format!("{p}.adaln.weight"),
                vec![ADALN_DIM, TIME_EMB_DIM],
                aw,
            );
            insert_bf16(&mut gpu, format!("{p}.adaln.bias"), vec![ADALN_DIM], ab);
        }
        let (_, bq) = view_to_bf16(&raw.find(&pfx, &format!("{p}.attention.to_q.weight"))?)?;
        let (_, bk) = view_to_bf16(&raw.find(&pfx, &format!("{p}.attention.to_k.weight"))?)?;
        let (_, bv) = view_to_bf16(&raw.find(&pfx, &format!("{p}.attention.to_v.weight"))?)?;
        let (_, bo) = view_to_bf16(&raw.find(&pfx, &format!("{p}.attention.to_out.0.weight"))?)?;
        if split_attn {
            let row_b = MODEL_DIM * 2;
            let mut qkv_g = Vec::with_capacity(SPLIT_MODEL_N.gpu_len * 3 * row_b);
            qkv_g.extend_from_slice(slice_rows_bytes(
                &bq,
                row_b,
                SPLIT_MODEL_N.gpu_offset,
                SPLIT_MODEL_N.gpu_len,
            )?);
            qkv_g.extend_from_slice(slice_rows_bytes(
                &bk,
                row_b,
                SPLIT_MODEL_N.gpu_offset,
                SPLIT_MODEL_N.gpu_len,
            )?);
            qkv_g.extend_from_slice(slice_rows_bytes(
                &bv,
                row_b,
                SPLIT_MODEL_N.gpu_offset,
                SPLIT_MODEL_N.gpu_len,
            )?);
            insert_bf16_owned(
                &mut gpu,
                format!("{p}.attn.qkv.weight"),
                vec![SPLIT_MODEL_N.gpu_len * 3, MODEL_DIM],
                qkv_g,
            );
            let bo_g = slice_cols_bf16(
                &bo,
                MODEL_DIM,
                MODEL_DIM,
                SPLIT_MODEL_N.gpu_offset,
                SPLIT_MODEL_N.gpu_len,
            )?;
            insert_bf16_owned(
                &mut gpu,
                format!("{p}.attn.out.weight"),
                vec![MODEL_DIM, SPLIT_MODEL_N.gpu_len],
                bo_g,
            );
            let chunk_out = SPLIT_MODEL_N.npu_len * bfp16_bytes(MODEL_DIM);
            let mut qkv_n = vec![0u8; chunk_out * 3];
            pack_bf16_slice_into(
                slice_rows_bytes(&bq, row_b, SPLIT_MODEL_N.npu_offset, SPLIT_MODEL_N.npu_len)?,
                &mut qkv_n[0..chunk_out],
            )?;
            pack_bf16_slice_into(
                slice_rows_bytes(&bk, row_b, SPLIT_MODEL_N.npu_offset, SPLIT_MODEL_N.npu_len)?,
                &mut qkv_n[chunk_out..chunk_out * 2],
            )?;
            pack_bf16_slice_into(
                slice_rows_bytes(&bv, row_b, SPLIT_MODEL_N.npu_offset, SPLIT_MODEL_N.npu_len)?,
                &mut qkv_n[chunk_out * 2..],
            )?;
            insert_bfp16(
                &mut npu,
                format!("{p}.attn.qkv.weight"),
                SPLIT_MODEL_N.npu_len * 3,
                MODEL_DIM,
                qkv_n,
            );
            let bo_n = bf16_cols_to_bfp16(
                &bo,
                MODEL_DIM,
                MODEL_DIM,
                SPLIT_MODEL_N.npu_offset,
                SPLIT_MODEL_N.npu_len,
            )?;
            insert_bfp16(
                &mut npu,
                format!("{p}.attn.out.weight"),
                MODEL_DIM,
                SPLIT_MODEL_N.npu_len,
                bo_n,
            );
        } else {
            let mut qkv = Vec::with_capacity(MODEL_QKV_DIM * MODEL_DIM * 2);
            qkv.extend_from_slice(&bq);
            qkv.extend_from_slice(&bk);
            qkv.extend_from_slice(&bv);
            insert_bf16_owned(
                &mut gpu,
                format!("{p}.attn.qkv.weight"),
                vec![MODEL_QKV_DIM, MODEL_DIM],
                qkv,
            );
            insert_bf16(
                &mut gpu,
                format!("{p}.attn.out.weight"),
                vec![MODEL_DIM, MODEL_DIM],
                bo,
            );
        }
        let (_, bw1) = view_to_bf16(&raw.find(&pfx, &format!("{p}.feed_forward.w1.weight"))?)?;
        let (_, bw3) = view_to_bf16(&raw.find(&pfx, &format!("{p}.feed_forward.w3.weight"))?)?;
        let (_, bw2) = view_to_bf16(&raw.find(&pfx, &format!("{p}.feed_forward.w2.weight"))?)?;
        if split_ffn {
            let row_b = MODEL_DIM * 2;
            let mut w13_g = Vec::with_capacity(SPLIT_FFN_N.gpu_len * 2 * row_b);
            w13_g.extend_from_slice(slice_rows_bytes(
                &bw1,
                row_b,
                SPLIT_FFN_N.gpu_offset,
                SPLIT_FFN_N.gpu_len,
            )?);
            w13_g.extend_from_slice(slice_rows_bytes(
                &bw3,
                row_b,
                SPLIT_FFN_N.gpu_offset,
                SPLIT_FFN_N.gpu_len,
            )?);
            insert_bf16_owned(
                &mut gpu,
                format!("{p}.ffn.w13.weight"),
                vec![SPLIT_FFN_N.gpu_len * 2, MODEL_DIM],
                w13_g,
            );
            let bw2_g = slice_cols_bf16(
                &bw2,
                MODEL_DIM,
                MODEL_FFN_DIM,
                SPLIT_FFN_N.gpu_offset,
                SPLIT_FFN_N.gpu_len,
            )?;
            insert_bf16_owned(
                &mut gpu,
                format!("{p}.ffn.w2.weight"),
                vec![MODEL_DIM, SPLIT_FFN_N.gpu_len],
                bw2_g,
            );
            let w1_n =
                bf16_rows_to_bfp16(&bw1, MODEL_DIM, SPLIT_FFN_N.npu_offset, SPLIT_FFN_N.npu_len)?;
            let w3_n =
                bf16_rows_to_bfp16(&bw3, MODEL_DIM, SPLIT_FFN_N.npu_offset, SPLIT_FFN_N.npu_len)?;
            let w2_n = bf16_cols_to_bfp16(
                &bw2,
                MODEL_DIM,
                MODEL_FFN_DIM,
                SPLIT_FFN_N.npu_offset,
                SPLIT_FFN_N.npu_len,
            )?;
            insert_bfp16(
                &mut npu,
                format!("{p}.ffn.w1.weight"),
                SPLIT_FFN_N.npu_len,
                MODEL_DIM,
                w1_n,
            );
            insert_bfp16(
                &mut npu,
                format!("{p}.ffn.w3.weight"),
                SPLIT_FFN_N.npu_len,
                MODEL_DIM,
                w3_n,
            );
            insert_bfp16(
                &mut npu,
                format!("{p}.ffn.w2.weight"),
                MODEL_DIM,
                SPLIT_FFN_N.npu_len,
                w2_n,
            );
        } else {
            let mut w13 = Vec::with_capacity(MODEL_FFN_DIM * 2 * MODEL_DIM * 2);
            w13.extend_from_slice(&bw1);
            w13.extend_from_slice(&bw3);
            insert_bf16_owned(
                &mut gpu,
                format!("{p}.ffn.w13.weight"),
                vec![MODEL_FFN_DIM * 2, MODEL_DIM],
                w13,
            );
            insert_bf16(
                &mut gpu,
                format!("{p}.ffn.w2.weight"),
                vec![MODEL_DIM, MODEL_FFN_DIM],
                bw2,
            );
        }
        Some(())
    };
    for i in 0..CONTEXT_REFINER_LAYERS {
        if cancel.load(Ordering::Acquire)
            || pack_block(&format!("context_refiner.{i}"), false, false, false).is_none()
        {
            return false;
        }
    }
    for i in 0..NOISE_REFINER_LAYERS {
        if cancel.load(Ordering::Acquire)
            || pack_block(&format!("noise_refiner.{i}"), true, false, true).is_none()
        {
            return false;
        }
    }
    for i in 0..MAIN_LAYERS {
        if cancel.load(Ordering::Acquire)
            || pack_block(&format!("layers.{i}"), true, true, true).is_none()
        {
            return false;
        }
    }
    let (Some((_, fl_ada_w)), Some((_, fl_ada_b)), Some((_, fl_w_raw)), Some((_, fl_b_raw))) = (
        raw.find(&pfx, "all_final_layer.2-1.adaLN_modulation.1.weight")
            .and_then(|v| view_to_bf16(&v)),
        raw.find(&pfx, "all_final_layer.2-1.adaLN_modulation.1.bias")
            .and_then(|v| view_to_bf16(&v)),
        raw.find(&pfx, "all_final_layer.2-1.linear.weight")
            .and_then(|v| view_to_bf16(&v)),
        raw.find(&pfx, "all_final_layer.2-1.linear.bias")
            .and_then(|v| view_to_bf16(&v)),
    ) else {
        return false;
    };
    if fl_w_raw.len() < PATCH_DIM * MODEL_DIM * 2 || fl_b_raw.len() < PATCH_DIM * 2 {
        return false;
    }
    let mut fl_w_perm = vec![0u8; PATCH_DIM * MODEL_DIM * 2];
    let mut fl_b_perm = vec![0u8; PATCH_DIM * 2];
    let fl_row_b = MODEL_DIM * 2;
    for p0 in 0..2 {
        for p1 in 0..2 {
            for c in 0..16 {
                let src_row = (p0 * 2 + p1) * 16 + c;
                let dst_row = (c * 2 + p0) * 2 + p1;
                fl_b_perm[dst_row * 2] = fl_b_raw[src_row * 2];
                fl_b_perm[dst_row * 2 + 1] = fl_b_raw[src_row * 2 + 1];
                fl_w_perm[dst_row * fl_row_b..(dst_row + 1) * fl_row_b]
                    .copy_from_slice(&fl_w_raw[src_row * fl_row_b..(src_row + 1) * fl_row_b]);
            }
        }
    }
    insert_bf16(
        &mut gpu,
        "final_layer.adaln.weight",
        vec![MODEL_DIM, TIME_EMB_DIM],
        fl_ada_w,
    );
    insert_bf16(
        &mut gpu,
        "final_layer.adaln.bias",
        vec![MODEL_DIM],
        fl_ada_b,
    );
    insert_bf16_owned(
        &mut gpu,
        "final_layer.linear.weight",
        vec![PATCH_DIM, MODEL_DIM],
        fl_w_perm,
    );
    insert_bf16_owned(
        &mut gpu,
        "final_layer.linear.bias",
        vec![PATCH_DIM],
        fl_b_perm,
    );
    let ok = save_packed(&gpu, gpu_path);
    drop(gpu);
    ok && save_packed(&npu, npu_path)
}
fn convert_decoder(input_path: &Path, output_path: &Path) -> bool {
    let Ok(raw_bytes) = read(input_path) else {
        return false;
    };
    let Some(raw) = RawFile::from_bytes(&raw_bytes) else {
        return false;
    };
    convert_decoder_inner(&raw, output_path)
}
fn convert_decoder_inner<'a>(raw: &RawFile<'a>, output_path: &Path) -> bool {
    let pfx = ["first_stage_model.", ""];
    let is_diffusers = pfx
        .iter()
        .any(|p| raw.has(&format!("{p}decoder.up_blocks.0.resnets.0.conv1.weight")));
    let mut out: PackedMap<'a> = PackedMap::new();
    let get_wb =
        |diff_key: &str, ldm_key: &str| -> Option<(Vec<usize>, Cow<'a, [u8]>, Cow<'a, [u8]>)> {
            let base = if is_diffusers { diff_key } else { ldm_key };
            let (ws, bw) = view_to_bf16(&raw.find(&pfx, &format!("{base}.weight"))?)?;
            let (_, bb) = view_to_bf16(&raw.find(&pfx, &format!("{base}.bias"))?)?;
            Some((ws, bw, bb))
        };
    let add_conv =
        |out: &mut PackedMap<'a>, name: &str, diff_key: &str, ldm_key: &str| -> Option<()> {
            let (ws, bw, bb) = get_wb(diff_key, ldm_key)?;
            let f_out = *ws.first()?;
            insert_bf16(out, format!("{name}.weight"), ws, bw);
            insert_bf16(out, format!("{name}.bias"), vec![f_out], bb);
            Some(())
        };
    let add_gn =
        |out: &mut PackedMap<'a>, name: &str, diff_key: &str, ldm_key: &str| -> Option<()> {
            let (ws, bw, bb) = get_wb(diff_key, ldm_key)?;
            insert_bf16(out, format!("{name}.gamma"), ws.clone(), bw);
            insert_bf16(out, format!("{name}.beta"), ws, bb);
            Some(())
        };
    let pack = (|| -> Option<()> {
        add_conv(&mut out, "conv_in", "decoder.conv_in", "decoder.conv_in")?;
        for (idx, bname) in [(0, "mid.block_1"), (1, "mid.block_2")] {
            let ldm = if idx == 0 {
                "decoder.mid.block_1"
            } else {
                "decoder.mid.block_2"
            };
            add_gn(
                &mut out,
                &format!("{bname}.norm1"),
                &format!("decoder.mid_block.resnets.{idx}.norm1"),
                &format!("{ldm}.norm1"),
            )?;
            add_conv(
                &mut out,
                &format!("{bname}.conv1"),
                &format!("decoder.mid_block.resnets.{idx}.conv1"),
                &format!("{ldm}.conv1"),
            )?;
            add_gn(
                &mut out,
                &format!("{bname}.norm2"),
                &format!("decoder.mid_block.resnets.{idx}.norm2"),
                &format!("{ldm}.norm2"),
            )?;
            add_conv(
                &mut out,
                &format!("{bname}.conv2"),
                &format!("decoder.mid_block.resnets.{idx}.conv2"),
                &format!("{ldm}.conv2"),
            )?;
        }
        add_gn(
            &mut out,
            "mid.attn.norm",
            "decoder.mid_block.attentions.0.group_norm",
            "decoder.mid.attn_1.norm",
        )?;
        let (_, bq, bbq) = get_wb(
            "decoder.mid_block.attentions.0.to_q",
            "decoder.mid.attn_1.q",
        )?;
        let (_, bk, bbk) = get_wb(
            "decoder.mid_block.attentions.0.to_k",
            "decoder.mid.attn_1.k",
        )?;
        let (_, bv, bbv) = get_wb(
            "decoder.mid_block.attentions.0.to_v",
            "decoder.mid.attn_1.v",
        )?;
        let mut qkv_w = Vec::with_capacity(1536 * 512 * 2);
        qkv_w.extend_from_slice(&bq);
        qkv_w.extend_from_slice(&bk);
        qkv_w.extend_from_slice(&bv);
        let mut qkv_b = Vec::with_capacity(1536 * 2);
        qkv_b.extend_from_slice(&bbq);
        qkv_b.extend_from_slice(&bbk);
        qkv_b.extend_from_slice(&bbv);
        insert_bf16_owned(&mut out, "mid.attn.qkv.weight", vec![1536, 512], qkv_w);
        insert_bf16_owned(&mut out, "mid.attn.qkv.bias", vec![1536], qkv_b);
        add_conv(
            &mut out,
            "mid.attn.proj_out",
            "decoder.mid_block.attentions.0.to_out.0",
            "decoder.mid.attn_1.proj_out",
        )?;
        for up_idx in 0..4 {
            let ldm_up = 3 - up_idx;
            for res_idx in 0..3 {
                let pd = format!("decoder.up_blocks.{up_idx}.resnets.{res_idx}");
                let pl = format!("decoder.up.{ldm_up}.block.{res_idx}");
                let p = format!("up.{up_idx}.res.{res_idx}");
                add_gn(
                    &mut out,
                    &format!("{p}.norm1"),
                    &format!("{pd}.norm1"),
                    &format!("{pl}.norm1"),
                )?;
                add_conv(
                    &mut out,
                    &format!("{p}.conv1"),
                    &format!("{pd}.conv1"),
                    &format!("{pl}.conv1"),
                )?;
                add_gn(
                    &mut out,
                    &format!("{p}.norm2"),
                    &format!("{pd}.norm2"),
                    &format!("{pl}.norm2"),
                )?;
                add_conv(
                    &mut out,
                    &format!("{p}.conv2"),
                    &format!("{pd}.conv2"),
                    &format!("{pl}.conv2"),
                )?;
                if (up_idx == 2 || up_idx == 3) && res_idx == 0 {
                    add_conv(
                        &mut out,
                        &format!("{p}.conv_shortcut"),
                        &format!("{pd}.conv_shortcut"),
                        &format!("{pl}.nin_shortcut"),
                    )?;
                }
            }
            if up_idx < 3 {
                add_conv(
                    &mut out,
                    &format!("up.{up_idx}.upsample_conv"),
                    &format!("decoder.up_blocks.{up_idx}.upsamplers.0.conv"),
                    &format!("decoder.up.{ldm_up}.upsample.conv"),
                )?;
            }
        }
        add_gn(
            &mut out,
            "norm_out",
            "decoder.conv_norm_out",
            "decoder.norm_out",
        )?;
        let (_, w_out) = decode_f32(&raw.find(&pfx, "decoder.conv_out.weight")?)?;
        let (_, mut b_out) = decode_f32(&raw.find(&pfx, "decoder.conv_out.bias")?)?;
        if w_out.len() < 3 * 128 * 3 * 3 || b_out.len() < 3 {
            return None;
        }
        let mut w_bgr = vec![0.0f32; 3 * 128 * 3 * 3];
        for f in 0..3 {
            let dst_f = 2 - f;
            for idx in 0..(128 * 3 * 3) {
                w_bgr[dst_f * (128 * 3 * 3) + idx] = w_out[f * (128 * 3 * 3) + idx] * 127.5;
            }
        }
        b_out.swap(0, 2);
        for v in &mut b_out {
            *v = *v * 127.5 + 127.5;
        }
        insert_bf16_owned(
            &mut out,
            "conv_out.weight",
            vec![3, 128, 3, 3],
            f32_to_bf16_bytes(&w_bgr),
        );
        insert_bf16_owned(
            &mut out,
            "conv_out.bias",
            vec![3],
            f32_to_bf16_bytes(&b_out),
        );
        Some(())
    })();
    pack.is_some() && save_packed(&out, output_path)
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
        on_status("Packing encoder BF16 (1/4)...");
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
        on_status("Packing backbone 50/50 BF16+BFP16 (2-3/4)...");
        if !convert_backbone(&raw, &bb_gpu_out, &bb_npu_out, cancel) {
            return false;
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
        on_status("Packing decoder BF16 (4/4)...");
        if !convert_decoder(&src, &dec_out) {
            return false;
        }
    }
    true
}
