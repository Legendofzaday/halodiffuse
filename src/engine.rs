#![allow(dead_code)]
use crate::install;
use crate::tokenizer::PromptTokenizer;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
pub const IMG_SIZE: usize = 1024;
pub const IMG_CHANNELS: usize = 3;
pub const IMG_STRIDE: usize = IMG_SIZE * IMG_CHANNELS;
pub const IMG_BYTES: usize = IMG_STRIDE * IMG_SIZE;
pub const STEPS: usize = 8;
pub const SIGMA_SHIFT: f32 = 3.0;
pub const LATENT_C: usize = 16;
pub const LATENT_H: usize = 128;
pub const LATENT_W: usize = 128;
pub const PATCH_TOKENS: usize = 4096;
pub const PATCH_DIM: usize = 64;
pub const LATENT_BYTES: usize = PATCH_TOKENS * PATCH_DIM * 2;
pub const LATENT_PAIRS: u32 = (LATENT_BYTES / 4) as u32;
pub const TEXT_TOKENS: usize = 256;
pub const TEXT_VOCAB: usize = 151_936;
pub const TEXT_PAD_ID: u32 = 151_643;
pub const TEXT_LAYERS: usize = 35;
pub const TEXT_DIM: usize = 2560;
pub const TEXT_HEADS: usize = 32;
pub const TEXT_KV_HEADS: usize = 8;
pub const TEXT_HEAD_DIM: usize = 128;
pub const TEXT_QKV_DIM: usize = 6144;
pub const TEXT_ATTN_OUT_DIM: usize = 4096;
pub const TEXT_FFN_DIM: usize = 9728;
pub const UNIFIED_TOKENS: usize = PATCH_TOKENS + TEXT_TOKENS;
pub const MODEL_DIM: usize = 3840;
pub const MODEL_HEADS: usize = 30;
pub const MODEL_HEAD_DIM: usize = 128;
pub const MODEL_QKV_DIM: usize = MODEL_DIM * 3;
pub const MODEL_FFN_DIM: usize = 10_240;
pub const ADALN_DIM: usize = MODEL_DIM * 4;
pub const TIME_HID_DIM: usize = 1024;
pub const TIME_EMB_DIM: usize = 256;
pub const CONTEXT_REFINER_LAYERS: usize = 2;
pub const NOISE_REFINER_LAYERS: usize = 2;
pub const MAIN_LAYERS: usize = 30;
pub const ROPE_T_OFFSET: u32 = 257;
pub const DECODER_ARENA_BYTES: usize = IMG_SIZE * IMG_SIZE * 256 * 2;
pub const DECODER_QKV_BYTES: usize = LATENT_H * LATENT_W * 1536 * 2;
pub const TILE_ALIGN: usize = 128;
pub const BFP16_BLOCK: usize = 8;
pub const BFP16_BLOCK_BYTES: usize = 9;
pub const RIDGE_FLOPS_PER_BYTE: usize = 512;
pub const WEIGHT_FILES: [&str; 4] = [
    "encoder.safetensors",
    "backbone_gpu.safetensors",
    "backbone_npu.safetensors",
    "decoder.safetensors",
];
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ComputeRoute {
    GpuOnly,
    Split5050,
}
#[derive(Clone, Copy)]
pub struct TileSplit {
    pub gpu_offset: usize,
    pub gpu_len: usize,
    pub npu_offset: usize,
    pub npu_len: usize,
}
pub const fn split_dim(total: usize, npu_num: usize, npu_den: usize, align: usize) -> TileSplit {
    let raw = (total * npu_num) / npu_den;
    let npu_len = (raw / align) * align;
    let gpu_len = total - npu_len;
    TileSplit {
        gpu_offset: 0,
        gpu_len,
        npu_offset: gpu_len,
        npu_len,
    }
}
pub const fn bfp16_bytes(elems: usize) -> usize {
    (elems / BFP16_BLOCK) * BFP16_BLOCK_BYTES
}
pub const fn route_gemm(m: usize, k: usize, n: usize, repeats: usize) -> ComputeRoute {
    if repeats <= 1 {
        return ComputeRoute::GpuOnly;
    }
    let flops = 2 * m * k * n;
    let bytes = (m * k + k * n + m * n) * 2;
    if flops / bytes >= RIDGE_FLOPS_PER_BYTE {
        ComputeRoute::Split5050
    } else {
        ComputeRoute::GpuOnly
    }
}
pub const ROUTE_ENCODER_FFN: ComputeRoute = route_gemm(TEXT_TOKENS, TEXT_DIM, TEXT_FFN_DIM, 1);
pub const ROUTE_NOISE_FFN: ComputeRoute = route_gemm(PATCH_TOKENS, MODEL_DIM, MODEL_FFN_DIM, STEPS);
pub const ROUTE_MAIN_QKV: ComputeRoute =
    route_gemm(UNIFIED_TOKENS, MODEL_DIM, MODEL_QKV_DIM, STEPS);
pub const ROUTE_MAIN_FFN: ComputeRoute =
    route_gemm(UNIFIED_TOKENS, MODEL_DIM, MODEL_FFN_DIM, STEPS);
pub const SPLIT_HEADS: TileSplit = split_dim(MODEL_HEADS, 1, 2, 1);
pub const SPLIT_MODEL_N: TileSplit = TileSplit {
    gpu_offset: 0,
    gpu_len: SPLIT_HEADS.gpu_len * MODEL_HEAD_DIM,
    npu_offset: SPLIT_HEADS.npu_offset * MODEL_HEAD_DIM,
    npu_len: SPLIT_HEADS.npu_len * MODEL_HEAD_DIM,
};
pub const SPLIT_FFN_N: TileSplit = split_dim(MODEL_FFN_DIM, 1, 2, TILE_ALIGN);
pub const SPLIT_UNIFIED_M: TileSplit = split_dim(UNIFIED_TOKENS, 1, 2, TILE_ALIGN);
pub const SPLIT_PATCH_M: TileSplit = split_dim(PATCH_TOKENS, 1, 2, TILE_ALIGN);
pub const SIGMAS: [f32; STEPS + 1] = {
    let mut out = [0.0f32; STEPS + 1];
    let mut i = 0;
    while i < STEPS {
        let s = 1.0f32 - (i as f32) / (STEPS as f32);
        out[i] = (SIGMA_SHIFT * s) / (1.0f32 + (SIGMA_SHIFT - 1.0f32) * s);
        i += 1;
    }
    out
};
pub const TIMESTEPS: [f32; STEPS] = {
    let mut out = [0.0f32; STEPS];
    let mut i = 0;
    while i < STEPS {
        out[i] = (1.0f32 - SIGMAS[i]) * 1000.0f32;
        i += 1;
    }
    out
};
pub const DT: [f32; STEPS] = {
    let mut out = [0.0f32; STEPS];
    let mut i = 0;
    while i < STEPS {
        out[i] = SIGMAS[i] - SIGMAS[i + 1];
        i += 1;
    }
    out
};
pub type Frame = Arc<[u8]>;
pub struct Engine {
    tokenizer: Option<PromptTokenizer>,
}
impl Engine {
    pub const fn new() -> Self {
        Self { tokenizer: None }
    }
    pub fn initialize(
        &mut self,
        data_dir: &Path,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
    ) -> bool {
        if !install::ensure_weights(data_dir, cancel, on_status) {
            return false;
        }
        on_status("Loading tokenizer...");
        let Some(tok) = PromptTokenizer::new() else {
            return false;
        };
        self.tokenizer = Some(tok);
        true
    }
    pub fn generate(
        &mut self,
        prompt: &str,
        _seed: u64,
        _cancel: &AtomicBool,
        _on_step: &mut dyn FnMut(u8, Option<Frame>),
    ) -> Option<Frame> {
        let (_token_ids, _valid_len) = self.tokenizer.as_ref()?.encode(prompt);
        None
    }
}
