# ENR MIMO Transfer Analysis (H2D / D2H)

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## 1. Transfer inventory (decode, per token, after full-block fusion)

All copies are synchronous (`cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2`) on the default stream.

| Tensor | Direction | Bytes | Count/token | Consumer | Eliminable? |
|---|---|---|---|---|---|
| residual x (block input) | H2D | 16 KB | 32 | device block | yes (device-resident stream) |
| residual x_new (block output) | D2H | 16 KB | 32 | host residual | yes (device-resident stream) |
| alpha + betaRaw (g/beta) | D2H | 256 B | 24 | host softplus/sigmoid | yes (device double softplus) |
| g + beta (activated) | H2D | 256 B | 24 | delta rule | yes (device double softplus) |
| full-attn qg | D2H | 32 KB | 8 | host split | yes (full-attn fusion) |
| full-attn k | D2H | 4 KB | 8 | host rmsNorm | yes |
| full-attn v | D2H | 4 KB | 8 | KV append | partially |
| full-attn q (rope+attn) | H2D | 16 KB | 8 | attentionHybrid | yes |
| full-attn k (rope) | H2D | 4 KB | 8 | rope | yes |
| full-attn flat (attn out) | D2H | 16 KB | 8 | sigmoid | yes |
| full-attn flat (sigmoid in) | H2D | 16 KB | 8 | sigmoid | yes |
| full-attn out (projection) | D2H | 16 KB | 8 | host residual | yes |
| attn_norm / post_norm weights | H2D | 16 KB | 32 (delta) | fnRmsnorm | cached? no (re-uploaded) |
| ssm_conv1d kernel | H2D | 128 KB | 24 | conv | cacheable |
| logits | D2H | ~993 KB | 1 | CPU sampler | yes (GPU sampler) |

The dominant recurring transfers (by count) after the delta-net fusion were the full-attention layers (8 × ~7 transfers) and the residual stream (2 × 32). The full-block fusion removed the per-layer `attn_norm`/`post_norm` residual re-uploads for the 24 delta-net layers.

## 2. D2H findings

- **Logits (993 KB)** is the single largest transfer (1/token). It is genuinely consumed by the CPU argmax/sampler. A GPU-side sampler would remove it, but must preserve sampler semantics (deterministic argmax / temperature / top-k) — not changed in this task.
- **Delta-net intermediates** (qkv 32 KB, conv 32 KB, core 16 KB, mixer 16 KB) no longer round-trip in the fused path — they stay on the device.
- **Recurrent/conv state** never round-trips (resident device buffers keyed by host array identity; mutated in place by kernels).

## 3. H2D findings

- **Residual stream x** is re-uploaded every block (16 KB × 32). It is host-resident only because the layer loop keeps `x` as a `float[]`. A device-resident stream would remove 32 uploads + 32 downloads/token.
- **ssm_conv1d weight (128 KB)** is re-uploaded per call (`uploadRawFloats` has no cache); the stable-weight cache (`upload`) is not used for these hybrid weights. 24 × 128 KB = 3 MB/token of avoidable H2D. Low cost but unnecessary.
- **attn_norm / post_norm weights (16 KB)** re-uploaded per block; likewise cacheable.

## 4. Transfer-count reduction achieved

| Configuration | est. round-trips/token | measured `other` % |
|---|---|---|
| baseline | ~240 | 41.1 |
| delta-net fusion | ~186 | 29.0 |
| full-block fusion | ~130 | 22.1 |

## 5. Rules honored

- No asynchronous copy was introduced that the consumer cannot absorb (host code still consumes residuals synchronously).
- No additional pinned memory was introduced; the existing single reusable pinned staging buffer (`staging`) is retained.
- VRAM impact measured: 8155 → 8183 MB (+28 MB across full-block fusion) — no material increase.
