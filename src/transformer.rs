//! Minimal Zero-Dependency Quantized Vision-Language Micro-Transformer Runner
//.
//! Executes a complete multimodal forward pass entirely in packed 4-bit `Q4_AWQ` weights:
//! - Vision Patch Linear Projection (`patch_dim -> d_model`, e.g. 8x8 RGB = 192 -> 64)
//! - RMSNorm (`x / rms(x) * gamma`)
//! - RoPE (Rotary Positional Embeddings)
//! - Grouped-Query Attention (GQA: 4 query heads sharing 2 KV heads + preallocated KV cache)
//! - SwiGLU Feed-Forward Network (`W_down(SiLU(W_gate * x) * (W_up * x))`)

use crate::quant::QuantMatrixQ4;

#[derive(Debug, Clone)]
pub struct MicroVlmConfig {
    pub d_model: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub patch_dim: usize,
    pub max_seq_len: usize,
}

impl Default for MicroVlmConfig {
    fn default() -> Self {
        Self {
            d_model: 64,
            hidden_dim: 128,
            n_heads: 4,
            n_kv_heads: 2,
            vocab_size: 64,
            patch_dim: 64, // e.g., 8x8 grayscale edge patch
            max_seq_len: 64,
        }
    }
}

pub struct MicroVlmQ4 {
    pub cfg: MicroVlmConfig,
    pub token_emb: Vec<f32>, // [vocab_size * d_model]
    pub patch_proj: QuantMatrixQ4,
    pub rms_att: Vec<f32>,
    pub wq: QuantMatrixQ4,
    pub wk: QuantMatrixQ4,
    pub wv: QuantMatrixQ4,
    pub wo: QuantMatrixQ4,
    pub rms_ffn: Vec<f32>,
    pub w_gate: QuantMatrixQ4,
    pub w_up: QuantMatrixQ4,
    pub w_down: QuantMatrixQ4,
    pub rms_final: Vec<f32>,
    pub lm_head: QuantMatrixQ4,
    pub key_cache: Vec<f32>,
    pub val_cache: Vec<f32>,
}

pub fn rms_norm(x: &[f32], weight: &[f32], out: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ss + 1e-5).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Applies Rotary Positional Embeddings (Su et al., 2021) in-place across all heads.
pub fn apply_rope(vec: &mut [f32], head_dim: usize, pos: usize) {
    for h_slice in vec.chunks_exact_mut(head_dim) {
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0 / 10000.0f32.powf((i as f32) / (head_dim as f32));
            let angle = (pos as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let v0 = h_slice[i];
            let v1 = h_slice[i + 1];
            h_slice[i] = v0 * cos_a - v1 * sin_a;
            h_slice[i + 1] = v0 * sin_a + v1 * cos_a;
        }
    }
}

pub fn softmax_inplace(scores: &mut [f32]) {
    let max_v = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max_v).exp();
        sum += *s;
    }
    if sum > 0.0 {
        for s in scores.iter_mut() {
            *s /= sum;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl MicroVlmQ4 {
    /// Initializes a deterministic, reproducible quantized VLM checkpoint from a PRNG seed.
    pub fn deterministic_synthetic(cfg: MicroVlmConfig, seed: u64) -> Self {
        let mut st = seed;
        let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (((st >> 32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0) * scale
                })
                .collect()
        };

        let d = cfg.d_model;
        let h = cfg.hidden_dim;
        let head_dim = d / cfg.n_heads;
        let kv_dim = cfg.n_kv_heads * head_dim;

        // Simulated calibration activation norms featuring realistic outlier channels (channel 3 & 19).
        let mut act_d = vec![1.0f32; d];
        act_d[3] = 9.5;
        act_d[19 % d] = 7.2;

        let mut act_h = vec![1.0f32; h];
        act_h[5] = 8.0;
        act_h[37 % h] = 6.5;

        let act_p = vec![1.0f32; cfg.patch_dim];

        Self {
            token_emb: rand_vec(cfg.vocab_size * d, 0.25),
            patch_proj: QuantMatrixQ4::quantize_q4_awq(
                &rand_vec(d * cfg.patch_dim, 0.2),
                d,
                cfg.patch_dim,
                &act_p,
                0.5,
            ),
            rms_att: vec![1.0; d],
            wq: QuantMatrixQ4::quantize_q4_awq(&rand_vec(d * d, 0.2), d, d, &act_d, 0.5),
            wk: QuantMatrixQ4::quantize_q4_awq(&rand_vec(kv_dim * d, 0.2), kv_dim, d, &act_d, 0.5),
            wv: QuantMatrixQ4::quantize_q4_awq(&rand_vec(kv_dim * d, 0.2), kv_dim, d, &act_d, 0.5),
            wo: QuantMatrixQ4::quantize_q4_awq(&rand_vec(d * d, 0.2), d, d, &act_d, 0.5),
            rms_ffn: vec![1.0; d],
            w_gate: QuantMatrixQ4::quantize_q4_awq(&rand_vec(h * d, 0.2), h, d, &act_d, 0.5),
            w_up: QuantMatrixQ4::quantize_q4_awq(&rand_vec(h * d, 0.2), h, d, &act_d, 0.5),
            w_down: QuantMatrixQ4::quantize_q4_awq(&rand_vec(d * h, 0.2), d, h, &act_h, 0.5),
            rms_final: vec![1.0; d],
            lm_head: QuantMatrixQ4::quantize_q4_awq(
                &rand_vec(cfg.vocab_size * d, 0.2),
                cfg.vocab_size,
                d,
                &act_d,
                0.5,
            ),
            key_cache: vec![0.0; cfg.max_seq_len * kv_dim],
            val_cache: vec![0.0; cfg.max_seq_len * kv_dim],
            cfg,
        }
    }

    pub fn total_quantized_weight_bytes(&self) -> usize {
        self.patch_proj.footprint_bytes()
            + self.wq.footprint_bytes()
            + self.wk.footprint_bytes()
            + self.wv.footprint_bytes()
            + self.wo.footprint_bytes()
            + self.w_gate.footprint_bytes()
            + self.w_up.footprint_bytes()
            + self.w_down.footprint_bytes()
            + self.lm_head.footprint_bytes()
    }

    /// Projects an image patch (`patch_dim` floats in `[0, 1]`) into the model embedding space
    /// and advances one causal Transformer step at sequence position `pos`.
    pub fn forward_vision_patch(&mut self, patch: &[f32], pos: usize) -> Vec<f32> {
        let mut x = vec![0.0f32; self.cfg.d_model];
        self.patch_proj.gemv(patch, &mut x);
        self.forward_hidden(x, pos)
    }

    /// Advances one causal Transformer step for a discrete text token ID at sequence position `pos`.
    pub fn forward_token(&mut self, token_id: usize, pos: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        let x = self.token_emb[token_id * d..(token_id + 1) * d].to_vec();
        self.forward_hidden(x, pos)
    }

    fn forward_hidden(&mut self, mut x: Vec<f32>, pos: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        let h_dim = d / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * h_dim;
        let kv_mul = self.cfg.n_heads / self.cfg.n_kv_heads;

        // 1. Pre-Attention RMSNorm + QKV Q4_AWQ GEMV
        let mut x_norm = vec![0.0f32; d];
        rms_norm(&x, &self.rms_att, &mut x_norm);

        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.wq.gemv(&x_norm, &mut q);
        self.wk.gemv(&x_norm, &mut k);
        self.wv.gemv(&x_norm, &mut v);

        apply_rope(&mut q, h_dim, pos);
        apply_rope(&mut k, h_dim, pos);

        self.key_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
        self.val_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

        // 2. Grouped-Query Causal Self-Attention
        let mut att_out = vec![0.0f32; d];
        let scale = 1.0 / (h_dim as f32).sqrt();

        for head in 0..self.cfg.n_heads {
            let kv_head = head / kv_mul;
            let q_slice = &q[head * h_dim..(head + 1) * h_dim];
            let mut scores = vec![0.0f32; pos + 1];

            for t in 0..=pos {
                let k_slice =
                    &self.key_cache[t * kv_dim + kv_head * h_dim..t * kv_dim + (kv_head + 1) * h_dim];
                let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                scores[t] = dot * scale;
            }
            softmax_inplace(&mut scores);

            let out_head = &mut att_out[head * h_dim..(head + 1) * h_dim];
            for t in 0..=pos {
                let v_slice =
                    &self.val_cache[t * kv_dim + kv_head * h_dim..t * kv_dim + (kv_head + 1) * h_dim];
                let w = scores[t];
                for i in 0..h_dim {
                    out_head[i] += w * v_slice[i];
                }
            }
        }

        let mut proj = vec![0.0f32; d];
        self.wo.gemv(&att_out, &mut proj);
        for i in 0..d {
            x[i] += proj[i];
        }

        // 3. Pre-FFN RMSNorm + SwiGLU Q4_AWQ MLP
        rms_norm(&x, &self.rms_ffn, &mut x_norm);
        let mut gate = vec![0.0f32; self.cfg.hidden_dim];
        let mut up = vec![0.0f32; self.cfg.hidden_dim];
        self.w_gate.gemv(&x_norm, &mut gate);
        self.w_up.gemv(&x_norm, &mut up);

        for i in 0..self.cfg.hidden_dim {
            gate[i] = silu(gate[i]) * up[i];
        }

        let mut down = vec![0.0f32; d];
        self.w_down.gemv(&gate, &mut down);
        for i in 0..d {
            x[i] += down[i];
        }

        // 4. Final RMSNorm + Quantized LM Head Logits
        rms_norm(&x, &self.rms_final, &mut x_norm);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.lm_head.gemv(&x_norm, &mut logits);
        logits
    }
}
