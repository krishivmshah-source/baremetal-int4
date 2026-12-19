use std::time::Instant;
use baremetal_int4::quant::{compute_sqnr_db, fp32_gemv, QuantMatrixQ4, QuantMatrixQ8};
use baremetal_int4::transformer::{MicroVlmConfig, MicroVlmQ4};

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    match mode.as_str() {
        "infer" => run_vlm_inference_demo(),
        "bench" => run_roofline_benchmarks(),
        _ => {
            run_vlm_inference_demo();
            println!();
            run_roofline_benchmarks();
        }
    }
}

fn run_vlm_inference_demo() {
    println!("=== BareMetal-Int4: Zero-Dependency VLM Micro-Inference (Pure std Rust) ===");
    let cfg = MicroVlmConfig::default();
    let mut vlm = MicroVlmQ4::deterministic_synthetic(cfg.clone(), 0xBEEF_2026);
    let q_bytes = vlm.total_quantized_weight_bytes();

    // Synthetic 4-patch visual scene (e.g. 16x16 image split into four 8x8 patches) + text prompt
    let patches: Vec<Vec<f32>> = (0..4)
        .map(|p| {
            (0..cfg.patch_dim)
                .map(|i| (((i + p * 7) % 16) as f32) / 16.0)
                .collect()
        })
        .collect();

    let t0 = Instant::now();
    let mut pos = 0usize;
    let mut last_logits = Vec::new();
    for patch in &patches {
        last_logits = vlm.forward_vision_patch(patch, pos);
        pos += 1;
    }

    let prompt_tokens = [1usize, 14, 27];
    for &tok in &prompt_tokens {
        last_logits = vlm.forward_token(tok, pos);
        pos += 1;
    }

    let mut generated = Vec::new();
    for _ in 0..12 {
        let next_tok = last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        generated.push(next_tok);
        last_logits = vlm.forward_token(next_tok, pos);
        pos += 1;
    }
    let elapsed_us = t0.elapsed().as_micros();
    let total_steps = patches.len() + prompt_tokens.len() + generated.len();

    println!(
        "Model Footprint (Q4_AWQ): {} bytes ({:.2} KB) | Steps: {} (4 vision patches + 15 tokens)",
        q_bytes,
        q_bytes as f64 / 1024.0,
        total_steps
    );
    println!(
        "Total Latency: {} us ({:.0} tokens/sec on CPU)",
        elapsed_us,
        (total_steps as f64) / (elapsed_us as f64 / 1e6)
    );
    println!("Generated Token IDs: {:?}", generated);
}

fn run_roofline_benchmarks() {
    println!("=== Hardware Roofline & Outlier-Aware Quantization Benchmark (1024 x 2048 GEMV) ===");
    let rows = 1024usize;
    let cols = 2048usize;
    let iters = 60usize;

    let mut st = 0x1234_5678_9ABC_DEF0u64;
    let mut next_f = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    };

    let mut w: Vec<f32> = (0..rows * cols).map(|_| next_f() * 0.4).collect();
    let mut act_norms = vec![1.0f32; cols];
    let mut x: Vec<f32> = (0..cols).map(|_| next_f() * 0.5).collect();

    // Inject realistic heavy-tailed LLM/VLM activation outlier channels (1% of channels at 45x scale).
    for c in (11..cols).step_by(97) {
        act_norms[c] = 45.0;
        x[c] = 40.0;
        for r in 0..rows {
            w[r * cols + c] *= 0.22;
        }
    }

    let q8 = QuantMatrixQ8::quantize(&w, rows, cols);
    let q4_0 = QuantMatrixQ4::quantize_q4_0(&w, rows, cols);
    let q4_awq = QuantMatrixQ4::quantize_q4_awq(&w, rows, cols, &act_norms, 0.65);

    let mut y_fp32 = vec![0.0f32; rows];
    let mut y_q8 = vec![0.0f32; rows];
    let mut y_q4_0 = vec![0.0f32; rows];
    let mut y_q4_awq = vec![0.0f32; rows];

    let t_fp = Instant::now();
    for _ in 0..iters {
        fp32_gemv(&w, rows, cols, &x, &mut y_fp32);
    }
    let fp_us = (t_fp.elapsed().as_secs_f64() * 1e6) / iters as f64;

    let t_q8 = Instant::now();
    for _ in 0..iters {
        q8.gemv(&x, &mut y_q8);
    }
    let q8_us = (t_q8.elapsed().as_secs_f64() * 1e6) / iters as f64;

    let t_q4 = Instant::now();
    for _ in 0..iters {
        q4_0.gemv(&x, &mut y_q4_0);
    }
    let q4_us = (t_q4.elapsed().as_secs_f64() * 1e6) / iters as f64;

    let t_awq = Instant::now();
    for _ in 0..iters {
        q4_awq.gemv(&x, &mut y_q4_awq);
    }
    let awq_us = (t_awq.elapsed().as_secs_f64() * 1e6) / iters as f64;

    let fp_bytes = w.len() * 4;
    let ops = (2 * rows * cols) as f64;

    println!(
        "{:<10} | {:>9} | {:>7} | {:>10} | {:>10} | {:>10}",
        "Format", "Footprint", "Ratio", "SQNR (dB)", "Latency", "Throughput"
    );
    println!("{}", "-".repeat(69));
    println!(
        "{:<10} | {:>7.2} MB | {:>6.2}x | {:>10} | {:>7.1} us | {:>6.2} GFLOP/s",
        "FP32",
        fp_bytes as f64 / 1e6,
        1.0,
        "baseline",
        fp_us,
        (ops / (fp_us * 1e-6)) / 1e9
    );
    println!(
        "{:<10} | {:>7.2} MB | {:>6.2}x | {:>7.2} dB | {:>7.1} us | {:>6.2} GFLOP/s",
        "Q8_0",
        q8.footprint_bytes() as f64 / 1e6,
        fp_bytes as f64 / q8.footprint_bytes() as f64,
        compute_sqnr_db(&y_fp32, &y_q8),
        q8_us,
        (ops / (q8_us * 1e-6)) / 1e9
    );
    println!(
        "{:<10} | {:>7.2} MB | {:>6.2}x | {:>7.2} dB | {:>7.1} us | {:>6.2} GFLOP/s",
        "Q4_0",
        q4_0.footprint_bytes() as f64 / 1e6,
        fp_bytes as f64 / q4_0.footprint_bytes() as f64,
        compute_sqnr_db(&y_fp32, &y_q4_0),
        q4_us,
        (ops / (q4_us * 1e-6)) / 1e9
    );
    println!(
        "{:<10} | {:>7.2} MB | {:>6.2}x | {:>7.2} dB | {:>7.1} us | {:>6.2} GFLOP/s",
        "Q4_AWQ",
        q4_awq.footprint_bytes() as f64 / 1e6,
        fp_bytes as f64 / q4_awq.footprint_bytes() as f64,
        compute_sqnr_db(&y_fp32, &y_q4_awq),
        awq_us,
        (ops / (awq_us * 1e-6)) / 1e9
    );
}
