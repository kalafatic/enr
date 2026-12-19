# ENR MIMO GPU Execution Graph

**Date:** 2026-12-18 · **Repo:** `/home/petr/git/enr-221126`

## 1. One-token decode: complete execution graph

`HybridTransformer.runLayersLocked` (holds `executionLock`):

```
embed(ids)                          CPU: token_embd.getRow -> x[4096] (host)
for b in 0..31:
  [seq==1 && !fullAttention[b] && fused] -> deltaBlockQ8Decode (device-resident, see §2)
  else:
    xn = rmsNorm(x, attn_norm)        GPU: upload x (H2D) + fnRmsnorm + download (D2H)
    mixer = deltaNetLayer | fullAttentionLayer
    x = x + mixer                     CPU (addInPlace)
    xn2 = rmsNorm(x, post_norm)       GPU: H2D + fnRmsnorm + D2H
    mlp = denseMlp(xn2)               fused denseMlpQ8 (H2D + 4 kernels + D2H)
    x = x + mlp                       CPU (addInPlace)
out = rmsNorm(x, output_norm)         GPU: H2D + fnRmsnorm + D2H
logits = matmul("output.weight", out) GPU: H2D + gemv_q8_0_warp (248320 rows) + D2H
argmax/sample                         CPU over 248320 floats
```

## 2. deltaBlockQ8Decode (fused full delta-net block, seq==1, 24 layers)

All device-resident; one host upload (x), one host download (new x), plus one small scalar round-trip (g/beta):

```
xDev = upload(x)                                     H2D (16 KB)
fnRmsnorm(xDev, attnNorm -> xnDev)                   GPU
gemv_q8_0_warp(xnDev, qkvW -> qkvDev)                GPU  4096->8192
gemv_q8_0_warp(xnDev, gateW -> zDev)                 GPU  4096->4096
gemv_q8_0_warp(xnDev, alphaW -> aDev)                GPU  4096->32
gemv_q8_0_warp(xnDev, betaW -> bDev)                 GPU  4096->32
[sync] download aDev/bDev (32 f32 each) -> host softplus/sigmoid -> upload gDev/betaDev
conv1d_batch_causal_silu(qkvDev, convState -> convDev)  GPU (resident conv state)
qkv_gather(convDev -> qDev/kDev/vDev)                GPU (pure remap)
delta_rule_batch(qDev,kDev,vDev,gDev,betaDev, recState -> coreDev)  GPU (resident recurrent state)
rmsnorm_gated_silu(coreDev, zDev, ssmNorm)           GPU (in place)
gemv_q8_0_warp(coreDev, outW -> mixerDev)            GPU  4096->4096
fnAdd(xDev, mixerDev -> residualDev)                 GPU
fnRmsnorm(residualDev, postNorm -> xn2Dev)           GPU
gemv_q8_0_warp(xn2Dev, ffnGateW -> gateBuf)          GPU  4096->12288
gemv_q8_0_warp(xn2Dev, ffnUpW -> upBuf)              GPU  4096->12288
silu_mul(gateBuf, upBuf -> hBuf)                     GPU
gemv_q8_0_warp(hBuf, ffnDownW -> mlpOut)             GPU  12288->4096
fnAdd(residualDev, mlpOut -> xNewDev)                GPU
[sync] download xNewDev                              D2H (16 KB)
```

## 3. deltaNetLayer (non-fused fallback / prefill seq>1)

Per-matrix path with one host round-trip per op:

```
qkv   = matmul(attn_qkv)     H2D xn + gemv_q8_0_warp + D2H   (8192)
z     = matmul(attn_gate)    H2D xn + gemv + D2H             (4096)
alpha = matmul(ssm_alpha)    H2D xn + gemv + D2H             (32)
beta  = matmul(ssm_beta)     H2D xn + gemv + D2H             (32)
host: softplus/sigmoid -> g, beta
conv  = conv1d_batch(qkv)    H2D + kernel + D2H              (8192)
host: arraycopy split q/k/v
core  = deltaRuleBatch(...)  H2D×5 + kernel + D2H            (4096)
gatedRmsNormSilu(core, z)    H2D×3 + kernel + D2H (in place)
out   = matmul(ssm_out)      H2D + gemv + D2H                (4096)
```

## 4. fullAttentionLayer (seq==1, 8 layers; not fused)

```
qg = matmul(attn_q)          H2D + gemv + D2H                (8192)
k  = matmul(attn_k)          H2D + gemv + D2H                (1024)
v  = matmul(attn_v)          H2D + gemv + D2H                (1024)
host: split qg->q,gate; per-head rmsNorm(q, qNorm) [double]; per-head rmsNorm(k, kNorm)
partialRopeHalf(q)           H2D + kernel + D2H (in place)
partialRopeHalf(k)           H2D + kernel + D2H (in place)
flat = attentionHybrid(q, residentK/V)  H2D q + kernel + D2H  (4096)
sigmoidMul(flat, gate)       H2D×2 + kernel + D2H (in place)
out = matmul(attn_output)    H2D + gemv + D2H                (4096)
```

## 5. CPU↔GPU boundary inventory (decode, per token, after full-block fusion)

| Boundary | Direction | Producer → consumer | Required? |
|---|---|---|---|
| x (residual) upload | H2D | host residual → device block | yes (residual is host-resident) |
| x_new download | D2H | device block → host residual | yes (residual stream is host-held) |
| alpha/beta download + g/beta upload | D2H+H2D | projections → host softplus/sigmoid → delta rule | yes (double-precision activation on host) |
| full-attention q/k/v/flat | D2H/H2D | 8 layers, per-op | artifact (not fused) |
| logits download | D2H | output projection → CPU sampler | yes (CPU argmax/sampler) |

## 6. Remaining (not yet removed) boundaries

1. Full-attention layers (8) still use ~11 round-trips each (q/k/v/flat/rope/sigmoid/output + per-head rmsNorm on host). The per-head attention RMSNorm uses **double** accumulation (`HybridOps.rmsNorm`), so fusing it to a float GPU kernel would change numerics; a double-precision device norm is required for a bit-exact fusion.
2. The residual stream `x` is host-resident, so every layer still uploads/downloads `x` (16 KB each way). A fully device-resident forward pass would remove this, but requires the recurrent/KV state and the residual to live on the device across the whole forward — the larger change that an earlier device-resident attempt (`deltaNetQ8`) regressed.
3. g/beta activation (softplus/sigmoid in double) is computed on the host between the projections and the delta rule; a device-side double-softplus kernel could remove this 24×/token round-trip.
