# Dead ends (measured, so you don't have to)

| Tried | Result | Conclusion |
|---|---|---|
| `NCCL_MIN/MAX_NCHANNELS=4` (from some Spark guides) | Single-stream decode 56 → 42.8 tok/s | Keep the default of 16 channels |
| Newer cuBLAS (13.4.2.4, 13.8.1.7) preloaded under torch 2.13 | Picked the same `cutlass_80_wmma` kernels for all 36 decode shapes: 12,740 / 12,904 / 12,933 µs total vs 13.1.1.3. 13.8 was slower on a few small shapes. | The sm_121 notes cover NVFP4/MXFP8 large GEMMs, not small-M BF16. Use the skinny GEMM instead. |
| Deeper drafts on stock SGLang (NEXTN 7/8, adaptive) | Startup refused: QSA requires `num_draft_tokens <= compress_ratio (4)` | Needs patch 0009. This was a dead end until we wrote it. |
| A *fixed* deeper draft (7 steps / 8 tokens) | Not shipped. From measured per-step cost (4–5 ms) and acceptance lengths, we projected +32% on JSON, −16% on prose and −11% on reasoning. | Use adaptive depth, which got +50% on JSON with prose unchanged |
| GSM8K on the first 300 questions as a quick gate | 96.67% and 97.67% from two runs of one configuration | Too noisy to see a one-point effect. Run all 1319. |
| Active clock cap at 1800 MHz | About 10% slower on prose than uncapped (2200 MHz: about 4%), for 3 W less than 2200 MHz | 2200 MHz is the better trade for us |
| PLE file backend with `SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB=16` (default 8) | No TTFT improvement | Keep 8 |
| `--disable-flashinfer-autotune` | 64.5 vs 65.5 tok/s, within noise | No effect |
| `--boundary-reduction` (resolves to `rs+rsv` for this model) | Profile shows only AllReduce at TP=2 with batch ≤ 4; it falls back as documented | Nothing to gain at our batch sizes |
| A/B with sampled "family" chat prompts | Differences between configs drowned in sampling noise | Use T=0 fixed prompts (det_bench) plus scored gates instead |
| `pinned` PLE backend (table in unified memory) | 18.9 GB free, 49 tok/s on JSON | `file` is better on both counts (43 GB free, 65.5 tok/s) |
| Pipeline parallel (PP=2) instead of TP=2 | We ran it during bring-up and moved to TP=2 | Not re-measured on the current stack |
| A 98,304-id draft vocabulary (49,152 per rank) instead of 65,536 | Same scores; short JSON 114.8 → 106.3 tok/s, prose unchanged. Each draft step got about 1 ms slower. | Keep 65,536; add a code corpus instead ([decisions](decisions.md)) |
| Skinny GEMM plans for the last cuBLAS shapes in the verify graph (patch 0016) | Their profile share fell from 9.4% to 4.9%, but total GPU time per step did not change (2,720 vs 2,727 ms over 40 steps) and tok/s stayed within noise | These GEMMs (shared expert, QSA indexer) run on side streams, off the critical path. Check that a kernel is on the critical path before you chase its profile share. |
| Benchmarking a decode GEMM with one weight in a loop | It stays in L2 and appears faster than DRAM bandwidth allows (367 GB/s against a 273 GB/s peak). Our early 1.3–2.3× claims came from this. | Rotate weight copies larger than L2 |
| Lower default temperature to stop thinking loops | 0.3, 0.6 and 1.0 looped equally often on ambiguous prompts (5, 5 and 6 of 24) | Loops are a post-training issue; use `reasoning_effort` and `max_tokens` instead |
| Server-side thinking budget | `Qwen3ThinkingBudgetLogitProcessor` has the previous generation's token ids and is skipped on the NEXTN verify path. `--enable-strict-thinking` may work but is unreported on this model. | Not adopted |
| Confidence-gated draft depth (stop drafting when the first draft token looks unlikely) | Studied, not built. A verify step (~40 ms over two nodes) dominates a cycle, so even a perfect oracle saves at most about 10% on prose, a realistic gate about 5%. | Not worth a custom patch on this model |
| DFlash / DFlash2 drafters for this model | Community DFlash2 (0.6B) reports +13–23% over the built-in MTP on one GB300 with the FP8 checkpoint, TP=1. A DFlash v1 drafter on 2× GB10 in vLLM measured +3.9% over tuned MTP, and was slower on chat. Needs a newer engine and a capture patch validated only at TP=1. | Not adopted; a drafter is tied to one target model |
| SGLang v0.5.22 / later `main` (checked 2026-10-19 and 2026-11-18) | The Blackwell decode work (sglang#42175) is gated to SM10x, TP=4 and BF16 experts. The FlashInfer low-M BF16 auto-tuner (sglang#43703) is SM100/103-only. The rest targets other hardware, big batches or other drafters. | Rebase only with the next model |
| FlashInfer 0.7.6 (2026-11-25) | The new SM12x MoE path covers FP8 and MXFP8×MXFP4, not NVFP4. Its SM12x GDN fix is for a kernel we don't use. | Nothing to adopt now |
| The SGLang cookbook's GPU-resident PLE and 0.85 memory fraction | Same TPOT as ours (19.94 vs 19.96 ms), with 8–12 GiB free per node instead of 34–37 GiB | Keep file-backed PLE and the headroom |
| journald `SyncIntervalSec=30min` to cut SSD writes | No effect: the kernel's 30 s dirty-page writeback decides when pages hit the disk | Journal in RAM, or find the chatty services ([system](../system)) |

Not tried on purpose, because they break the "no loss beyond the checkpoint" rule:
- FP8 KV
- FP8 dense layers
- INT4 experts
- Fewer active experts
- A 4-bit lm_head
- NVFP4 PLE

Other recipes measure these; see the community links in the [README](../README.md).
