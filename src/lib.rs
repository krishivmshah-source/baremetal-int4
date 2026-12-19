pub mod quant;
pub mod transformer;

#[cfg(test)]
mod tests {
    use crate::quant::{compute_sqnr_db, fp32_gemv, QuantMatrixQ4, QuantMatrixQ8};
    use crate::transformer::{MicroVlmConfig, MicroVlmQ4};

    #[test]
    fn test_q4_0_compression_and_gemv_accuracy() {
        let rows = 64;
        let cols = 128;
        let mut st = 42u64;
        let mut rand_f32 = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((st >> 32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        };

        let w: Vec<f32> = (0..rows * cols).map(|_| rand_f32()).collect();
        let x: Vec<f32> = (0..cols).map(|_| rand_f32()).collect();

        let q4 = QuantMatrixQ4::quantize_q4_0(&w, rows, cols);
        let fp32_bytes = w.len() * 4;
        let ratio = fp32_bytes as f32 / q4.footprint_bytes() as f32;
        assert!((ratio - 6.40).abs() < 0.01);

        let mut y_ref = vec![0.0f32; rows];
        let mut y_q4 = vec![0.0f32; rows];
        fp32_gemv(&w, rows, cols, &x, &mut y_ref);
        q4.gemv(&x, &mut y_q4);

        let sqnr = compute_sqnr_db(&y_ref, &y_q4);
        assert!(sqnr > 18.0, "expected Q4_0 SQNR > 18 dB, got {}", sqnr);
    }

    #[test]
    fn test_q4_awq_beats_naive_q4_on_outlier_activations() {
        let rows = 64;
        let cols = 128;
        let mut st = 999u64;
        let mut rand_f32 = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((st >> 32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        };

        // Realistic weight matrix where outlier columns happen to hold smaller weights than block max,
        // while input activations have massive 40x spikes on channels 7, 39, 71, 103.
        let mut w: Vec<f32> = (0..rows * cols).map(|_| rand_f32() * 0.5).collect();
        let mut act_norms = vec![1.0f32; cols];
        let mut x: Vec<f32> = (0..cols).map(|_| rand_f32() * 0.5).collect();

        for &outlier_col in &[7usize, 39, 71, 103] {
            act_norms[outlier_col] = 45.0;
            x[outlier_col] = 42.0;
            for r in 0..rows {
                w[r * cols + outlier_col] *= 0.25;
            }
        }

        let q4_naive = QuantMatrixQ4::quantize_q4_0(&w, rows, cols);
        let q4_awq = QuantMatrixQ4::quantize_q4_awq(&w, rows, cols, &act_norms, 0.65);
        let q8 = QuantMatrixQ8::quantize(&w, rows, cols);

        let mut y_ref = vec![0.0f32; rows];
        let mut y_naive = vec![0.0f32; rows];
        let mut y_awq = vec![0.0f32; rows];
        let mut y_q8 = vec![0.0f32; rows];

        fp32_gemv(&w, rows, cols, &x, &mut y_ref);
        q4_naive.gemv(&x, &mut y_naive);
        q4_awq.gemv(&x, &mut y_awq);
        q8.gemv(&x, &mut y_q8);

        let sqnr_naive = compute_sqnr_db(&y_ref, &y_naive);
        let sqnr_awq = compute_sqnr_db(&y_ref, &y_awq);
        assert!(
            sqnr_awq > sqnr_naive + 4.0,
            "expected Q4_AWQ ({:.2} dB) to beat Q4_0 ({:.2} dB) by > 4 dB",
            sqnr_awq,
            sqnr_naive
        );
    }

    #[test]
    fn test_multimodal_vlm_patch_and_token_generation() {
        let cfg = MicroVlmConfig::default();
        let mut model = MicroVlmQ4::deterministic_synthetic(cfg.clone(), 2026);
        let patch = vec![0.42f32; cfg.patch_dim];

        // Feed 2 vision patches followed by 4 autoregressive text tokens.
        let _ = model.forward_vision_patch(&patch, 0);
        let logits_p2 = model.forward_vision_patch(&patch, 1);
        assert_eq!(logits_p2.len(), cfg.vocab_size);
        assert!(logits_p2.iter().all(|v| v.is_finite()));

        let mut next_tok = 3usize;
        for pos in 2..6 {
            let logits = model.forward_token(next_tok, pos);
            next_tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
        }
        assert!(next_tok < cfg.vocab_size);
    }
}
