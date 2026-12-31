# Strata NVLink Tensor & Expert Parallelism Plan (2× RTX 2080 Ti 22 GB, `sm_75`)

Repo: `Niko1221/Strata` `v0.2.42` (`64056e7`), engine `0.1.94`, compiled geometry `q4_lite` (`-DCMAKE_CUDA_ARCHITECTURES=75-real`).

## 1. Measured Hardware Topology (`strata-topo --json`, `CUDA_VISIBLE_DEVICES=2,1`)

| Metric | GPU 2 → GPU 1 | GPU 1 → GPU 2 | vs Host-Staged PCIe 3.0 x16 |
| --- | ---: | ---: | --- |
| Path | `p2p_nvlink` (NV2) | `p2p_nvlink` (NV2) | `can_access=true`, `topology_safe=true`, `data_ok=true`, `atomics=true` |
| P2P Bandwidth | **46.90 GB/s** | **46.92 GB/s** | **4.6× faster** than staged (`10.25 / 10.00 GB/s`) |
| P2P Latency | **5.67 µs** | **5.60 µs** | **1.7× lower** than staged (`9.71 / 9.58 µs`) |
| Per-Card HBM/GDDR6 | 539.5 GB/s | 484.8 GB/s | 22 GB each (44 GB combined); GPU 0 RTX 4080 untouched |

## 2. Measured Baseline A/B Benchmark (`UD-Q4_K_XL`, `q4_lite` `0.1.94`, `sm_75`, MTP `spec=3`)

Model: `Qwen4-35B-A3B Abliterated UD-Q4_K_XL`, `kv=int8`, `max-context=131072`, `10240/10240` experts resident in VRAM across GPUs `2,1`.

| Arm | 128p Prefill | 256p Prefill | 2K Prefill | 8K Prefill | 256p Decode | 2K Decode | 8K Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline Layer Split (`--layer-split auto`) | 839.4 tok/s | 1,381.1 tok/s | 2,460.2 tok/s | 3,353.7 tok/s | 171.7 tok/s | 124.9 tok/s | 198.5 tok/s |
| 2. + `STRATA_P2P_HANDOFF=1` | **944.0 (+12.5%)** | 1,428.6 (+3.4%) | 2,576.8 (+4.7%) | 3,420.6 (+2.0%) | 172.3 (+0.3%) | **128.2 (+2.6%)** | 196.7 (−0.9%) |
| 3. + `STRATA_P2P_HANDOFF=1` + `--pipeline-windows 2` | **1,001.0 (+19.3%)** | **1,533.2 (+11.0%)** | **2,624.6 (+6.7%)** | **3,501.9 (+4.4%)** | **193.4 (+12.6%)** | 120.3 (−3.7%*) | 189.4 (−4.6%*) |

*\*Draft acceptance shifted slightly on arm 3 (2K: `125/187` vs `131/190`; 8K: `93/99` vs `101/104`). Note also `RLIMIT_MEMLOCK` was still 0 GiB during these runs (`up to +6%` decode once unlocked).*

**Live Strata Desktop config warning:**
`/home/intellgent-one/.local/share/strata/install/strata-qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-q4-k-xl.json` currently has `"gpu": 2`, which overrides `"gpu_roles": {"0": "off", "1": "main", "2": "helper"}` (`engine` started at `05:25:11` without `--layer-split`).

## 3. Existing Repo Building Blocks & Exact Source Map

| Area | File | Key Lines / Symbols | Current State |
| --- | --- | --- | --- |
| Qwen4 geometry | `engine/include/strata/core/geometries/q4_lite.hpp` | `kCompiledGeometry` (`n_embd=2048`, `n_layers=40`, `16:2` QSA heads, `32` GDN v-heads, `256` experts top-8, `ff=512`, `hc_lr=256`) | Built into `strata` via `-DSTRATA_GEOMETRY=q4_lite` |
| CLI, Layer Split, P2P | `engine/src/program/generate.cpp` | `--layer-split` (4706), `--pipeline-windows` (4769), `peer_autonomous_guard` (4116), `STRATA_P2P_HANDOFF` (17739–17768) | Ready; `STRATA_P2P_HANDOFF=1` works over NV2 |
| Autonomous Peer Gate | `engine/include/strata/core/peer_autonomous_policy.hpp` | `peer_autonomous_decide()` | Gated to `sm_120` unless `STRATA_PEER_AUTONOMOUS_FORCE=1` |
| Peer Experts (EP=2 base) | `engine/src/core/peer_experts.cpp` | `PeerExperts::open` (188, P2P enable 217–220), `launch_window` (396), `launch` (462), `finish` (582), `STRATA_UNIEP_MULTICAST` (15, 515) | Existing 2-card expert-tier runner with doorbell spin kernel |
| Verify / Decode Loop | `engine/src/core/verify.cpp` | `set_peer` (1108), GDN loop (3021–3156), router & `resident_plan` (4728–4923), `doorbell_publish*` (4924–4941), shared expert (4951–5260), MoE combine (5450–5477), layer-split handoff (5595–5616) | Supports `peer_`, `peer_autonomous_`, and `hand_out_` |
| Prefill Loop | `engine/src/prefill/prefill.cpp` | `cudaDeviceEnablePeerAccess` + `p2p_stage` handoff (10490–10532) | Supports direct P2P stage handoff |
| Unwired NVLink Layer | `engine/src/mgpu/probe.cpp`, `transport_choice.cpp`, `transport_rt.cpp` | `strata_mgpu`, `Path::P2PNvlink`, `Mode::PeerCopy` | Built via `strata-topo`, not yet called by `generate.cpp` |
| Unwired Multicast / Comm-Comp | `engine/src/comm/uniep.hpp`, `uniep_kernels.cuh`, `uniep_kernels.cu` | `quantize_q8`, `gather_rows`, `expand_partial`, `combine_rank_order`, `comm_comp_run` | `STRATA_UNIEP_MULTICAST` wired in `peer_experts.cpp`; `comm_comp_run` unused |
| Unwired NCCL/MPI | `engine/src/tp/nccl_session.cpp`, `mpi_runtime.cpp` | NCCL/MPI scaffolding | Not needed for 2-GPU NVLink (direct P2P atomics beat NCCL latency on 16–64 KB) |

## 4. Phased Implementation Plan

### Phase 0 — Free Immediate Wins (before custom CUDA)
1. Unlock `RLIMIT_MEMLOCK=unlimited` (eliminates reclaimable PLE warning, up to ~6% decode gain).
2. Fix `"gpu": [2, 1]` (or remove stale `"gpu": 2`) in the live Strata config and add `"STRATA_P2P_HANDOFF": "1"` to `"env"`.
3. Optionally test `--draft dflash2` vs `mtp` (`spec=3`) and `--pipeline-windows 2`.

### Phase 1 — NVLink P2P Expert Parallelism (`EP=2`)
Goal: Split the 256 routed experts per layer **128 / 128** across GPU 2 and GPU 1 across all 40 layers, running both 2080 Tis simultaneously on every decode window instead of alternating 20-layer stages.
1. **Test existing path first:** Run `UD-Q4_K_XL` with `--peer-device 1` (single primary + peer) and `STRATA_PEER_AUTONOMOUS=1 STRATA_PEER_AUTONOMOUS_FORCE=1 STRATA_UNIEP_MULTICAST=1` to see whether `sm_75` avoids the `sm_86`/`sm_89` hang cited in `peer_autonomous_policy.hpp`.
2. **Replace host-mapped doorbell/payload with NVLink P2P direct buffers:**
   - Wire `strata_mgpu` probe (`engine/src/mgpu/`) into `generate.cpp` to confirm `Path::P2PNvlink` + `atomics=true`.
   - In `peer_experts.cpp`, allocate peer input/output buffers in peer VRAM (like `STRATA_P2P_HANDOFF`) instead of mapped pinned host memory so `x` (`T×2048×fp32` or q8) and partial MoE outputs cross NV2 at **46.9 GB/s / 5.6 µs** instead of PCIe 3.0 x16 (`10.2 GB/s / 9.7 µs`).
   - Add a `STRATA_PEER_NVLINK=1` switch and keep `STRATA_PEER_AUTONOMOUS` safe for `sm_75` (explicit fence + release/acquire P2P doorbell using NVLink `atomics=true`).
3. **Verify parity:** Compare greedy logits / first 128 tokens against baseline single-GPU and Layer Split (`--temp 0`, `STRATA_TAP_FILE`).

### Phase 2 — NVLink `TP=2` for Dense, Attention, GDN, Shared Expert & LM Head
Goal: Split the remaining ~40–45% of decode-window time across both 2080 Tis (QKV/output projections, GDN projections, QSA `16:2` heads -> `8:1` per card if replicated KV or `8:1` GQA, shared expert, HC up/down, and vocab output head).
1. **Custom 2-GPU NVLink P2P AllReduce kernel (`engine/src/comm/nvlink_ar2.cu`):**
   - No NCCL dependency (NCCL headers aren't installed and NCCL adds launch overhead on 16–64 KB decode payloads).
   - Two-rank symmetric push/pull over P2P-mapped pointers + release/acquire atomic barrier flags (`atomics=true` verified on NV2).
   - Target <8–10 µs per AllReduce (1.6 ms total across ~160 syncs/window, well inside a 20 ms decode window).
2. **Column/Row splits (in order of bytes saved per token):**
   - Output head (`output.weight`, 248K vocab — largest single dense matvec, easy row-split + top-1/argmax merge).
   - Dense GDN projections (`qkv`, `z`, `out`) and GDN 32 value heads (16 heads per GPU, zero comm between heads).
   - QSA attention (`16` Q heads / `2` KV heads -> `8` Q / `1` KV per GPU, halves KV cache per card for 1M context!).
   - Hyper-connection & shared expert projections.
3. **Target performance:** Move `UD-Q4_K_XL` single-user decode from `~125–172 tok/s` (Layer Split) toward **`~175–220+ tok/s`** while keeping `1M` context streaming cleanly across both cards.

### Phase 3 — Validation & Benchmark Harness
- Automated script comparing `Baseline Layer Split` vs `EP=2 (NVLink)` vs `TP=2 + EP=2 (NVLink)` across:
  - Token/logit parity on fixed prompts (`128`, `256`, `2K`, `8K`, `32K`).
  - `1M` context KV streaming stability & VRAM headroom check (`nvidia-smi` confirming GPU 0 RTX 4080 untouched).
  - Real `decode tok/s`, `prefill tok/s`, and `STRATA_DECODE_TIMING=1` per-phase breakdown.

## 5. Build Command Reference

```bash
export PATH="/usr/local/cuda/bin:$PATH"
SRC="/home/intellgent-one/.gemini/antigravity/scratch/strata-nvlink-tp/engine"
BUILD="$SRC/build/cuda-sm75"
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=75-real \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_PORTABLE=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_HY4_FLASH=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=OFF
cmake --build "$BUILD" --target strata strata-topo -j "$(nproc)"
```
