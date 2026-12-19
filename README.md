# baremetal-int4

4-bit block-quantized matrix-vector kernels and a minimal Vision-Language Transformer forward pass in pure Rust (no external crates).

## Overview

Single-batch autoregressive decoding on CPUs is bottlenecked by memory bandwidth rather than FMA throughput. Packing 32 `f32` weights into 16 nibble bytes plus a block scale (`Q4_0`) cuts weight traffic by 6.4x, but naive symmetric 4-bit quantization loses precision when input activations contain large outlier channels.

`baremetal-int4` implements activation-aware column pre-scaling (`Q4_AWQ`):
- During quantization, input channels with large calibration RMS norms scale their corresponding weight columns by `s_j = clamp((norm_j / mean_norm)^alpha, 0.25, 12.0)` before rounding into 4-bit blocks.
- During `gemv`, the input vector is divided by `s_j` once (`O(cols)`) before running split-half nibble unpacking in registers.

`src/transformer.rs` uses these `Q4_AWQ` matrices to run a small causal VLM block (`VisionPatchProjector`, `RMSNorm`, in-place `RoPE`, Grouped-Query Attention with KV cache, and `SwiGLU` MLP).

## Benchmark (`1024 x 2048` GEMV)

Measured with `cargo run --release -- bench` (1% of activation channels scaled to ~40x magnitude to model heavy-tailed outlier channels):

| Format | Weight size | Ratio | SQNR | Latency | Effective GFLOP/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FP32` | 8.39 MB | 1.00x | baseline | 2,528.6 us | 1.66 |
| `Q8_0` | 2.36 MB | 3.56x | 35.60 dB | 3,689.0 us | 1.14 |
| `Q4_0` | 1.31 MB | 6.40x | 9.74 dB | 1,443.4 us | 2.91 |
| `Q4_AWQ` | 1.32 MB | 6.36x | 30.53 dB | 1,461.1 us | 2.87 |

Because `Q4_AWQ` reads 1.32 MB instead of 8.39 MB per call, it runs ~1.73x faster than `FP32` on CPU while recovering +20.8 dB SQNR over unscaled `Q4_0`.

## Usage

```bash
cargo test --release
cargo run --release -- infer
cargo run --release -- bench
```

## License

MIT
