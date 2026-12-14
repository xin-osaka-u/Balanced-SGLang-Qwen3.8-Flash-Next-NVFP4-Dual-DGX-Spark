# Measurements

Every number here comes from our own two boxes, together with the conditions it was measured under. Compare your own numbers against your own earlier runs on the same box. Comparing against other people's boxes, or other people's tables, tells you much less.

**Hardware and software**

| Item | Value |
|---|---|
| Machines | 2× DGX Spark (GB10, sm_121, 128 GB unified memory each; `MemTotal` 129.17 GB with display memory on Auto), DGX OS 7 with OTA 26.09.3 and the October firmware since 2026-11-02 |
| Kernel / driver | 7.0.0-1027-nvidia, driver 580.196.07 since 2026-12-06. The numbers below were measured on 7.0.0-1019-nvidia with driver 580.178.04 (1024 was held back, see [decisions](decisions.md)); a re-check on 2026-12-11 was within the same range. |
| Interconnect | ConnectX-7 direct link, RoCE v2 (two rails per port), NCCL 2.29.7 with 16 channels (default) |
| Engine | SGLang `main@7be5e3473c` plus [patches](../patches) |
| Python stack | torch 2.13.0+cu130, flashinfer 0.7.0.post1, nvidia-cutlass-dsl 4.8.0, quack-kernels 0.6.5 |
| Model | Qwen3.8-Flash-Next NVFP4 (ModelOpt). Experts NVFP4, PLE table FP8, everything else BF16. MTP head BF16. |
| Serving config | TP=2, BF16 KV, NEXTN with adaptive depth (since 2026-10-10; fixed 3/1/4 before), 65,536-id hot-token draft head (code corpus added 2026-11-12), 4 seats, 200K context, 380,928 KV tokens, PLE table resident (since 2026-10-15), default temperature 0.6 (since 2026-11-14) |
| GPU clocks | Since 2026-10-09: capped at 2200 MHz while serving and 1000 MHz when idle ([governor](../ops/gpu-governor)). Sections below say which state they were measured in. |

## Speed: single stream, thinking off, T=0

**Current production** (2026-11-08 to 11-14, several boots; 2200 MHz cap; `tools/bench/det_bench.py`, 3 runs per prompt):

| | tok/s |
|---|---|
| Short JSON | **113–119** warmed up (the first request after a quiet period: 96–114) |
| CN prose | 43.4–45.7 |
| JP prose | 42.7 |
| Python / TypeScript (code-generation prompts) | 63.3 / 62.7 |
| English Markdown / English JSON | 51.8 / 86.1 |
| TTFT, short prompts | 117–163 ms |
| CN/JP gate | 36/36 at every step |

What moved these numbers since 2026-10-10: the resident PLE table (2026-10-15, about +10% on prose), the code corpus in the draft vocabulary (2026-11-12, +20% on code), and run-to-run spread. Real traffic over 4.5 days (1,761 single-stream stretches in the server log, mixed tasks, thinking on and off): median 46 tok/s, median acceptance length 2.43.

English, measured on 2026-10-28 before the code corpus, with a hash-table explanation prompt and max_tokens 400:

| Thinking | Temperature | tok/s (3 runs) | Acceptance length |
|---|---|---|---|
| on | 0.7 | 37.0 / 50.4 / 47.0 | 2.26 |
| off | 0.7 | 54.6 / 49.8 / 51.6 | 2.61 |
| off | 0 | 55.6 / 56.3 / 62.3 | 2.85 |

All four rows (with a Chinese essay as the fourth) took 49–51 ms per verify cycle. Speed differences between tasks come almost entirely from acceptance length.

**Where a decode step goes** (2026-11-12 GPU trace of production, single stream, rank 0):
- A step takes about 37 ms plus 4.7 ms per draft step (regression over the server log). With 1, 2 and 4 concurrent requests a step takes about 51, 62 and 81 ms.
- About 2,000 kernels per step; the GPU is busy 96% of the time, so launch overhead is not the bottleneck.
- Per 50 ms step: skinny BF16 GEMMs 19.8 ms, MoE grouped GEMM 9.8 ms, hyper-connection mix 7.1 ms, NCCL all-reduce 3.7 ms (107 calls), lm_head (cuBLAS WMMA at M=4) 2.8 ms.
- The checkpoint's dense BF16 weights are 16 GB (experts: 60 GB in FP4). Reading the dense half alone takes about 30 ms per step at the ~200 GB/s we measure. Quantizing them would be the next big lever, and it is the one we don't pull.
- Large decode GEMMs run at 79–89% of the 273 GB/s peak; the hyper-connection mix at about 71%.

**Against the SGLang cookbook's dual-Spark numbers.** The official cookbook cell for two Sparks at TP=2 (random 1024-in / 256-out prompts, concurrency 1) reports TTFT 457 ms and TPOT 19.94 ms. The same benchmark on our production on 2026-10-25 (8 requests, starting from an idle 975 MHz clock): TTFT median 518 ms, TPOT median 19.96 ms, acceptance length 3.03. Per-token speed is the same as theirs, with a file-backed PLE table and about 25 GB more free memory per node (their 0.85 memory fraction leaves 8–12 GiB). TTFT is about 13% higher; our requests started from the idle clock cap.

**2026-10-10** (adaptive depth, 2200 MHz cap; two boots), before the resident PLE table:

| | Fixed 3/1/4 + ring fix, same cap | **Production (adaptive)** |
|---|---|---|
| Short JSON | 72.4–72.7 (first run after boot 65, then 76–77) | **about 112** warmed up (87 / 112 / 111 and 81 / 112 / 112) |
| CN prose | 34.2–35.5 | 36.8–37.7 |
| JP prose | 35.1–35.6 | 37.6–38.0 |
| TTFT (short prompts) | 170–210 ms | 190–285 ms |
| CN/JP gate, end-to-end tok/s on the four structured cases | 54–65 | 65–93 |

- The first structured request after a quiet period runs at 80–87 tok/s while the controller's acceptance average warms up.
- Acceptance length: 5.7 on structured output (the cap is 8), 2.2 on prose. On prose the controller falls back to short drafts, which is why prose does not get slower.
- A whole verify cycle takes about 59 ms on prose and about 190 ms on deep structured drafts.

**History: before the cap and before adaptive depth** (uncapped clocks, fixed 3/1/4). Measured with `tools/bench/det_bench.py`: 3 runs per prompt and 3 server boots for the tuned column. The prompts are:
- **Short JSON**: a short Chinese receipt turned into JSON, about 90 tokens of output.
- **CN prose**: a 500-character Chinese essay.
- **JP prose**: a Japanese notice rewrite.

| | Before patches 0002–0005 and the hot-token map | Production |
|---|---|---|
| Short JSON | 64.2 tok/s | **77.8** (75.9 / 77.2 / 80.3) |
| CN prose | 31.4 | **38.4** (37.3 / 38.2 / 39.7) |
| JP prose | 34.7 | **39.0** (36.2 / 38.4 / 42.4) |
| TTFT (short prompts) | 180–270 ms | 180–270 ms |

- **Spread between runs.** Long prose at T=0 does not come out identical from run to run. This engine has the same non-determinism with speculative decoding off, so the speed numbers for prose vary with the text. The JSON task was identical across all runs and all boots.
- **With MTP off:** 24–26 tok/s.
- **MTP acceptance** with 4 draft tokens:

  | Task | Acceptance length | Acceptance rate |
  |---|---|---|
  | Short JSON | 4.00 | 1.00 |
  | Chinese prose | 2.6–3.5 | — |
  | GSM8K, thinking on, 4-way concurrency | 2.67 | 0.56 |

## QSA pending ring: stock vs fixed layout (patch 0009)

Offline replay of verify windows with the real slot builders (`tools/qsa_ring/ring_test_sim.py`), counting compressed keys that do not equal the mean of their true members:

| Layout | Draft tokens | Wrong keys |
|---|---|---|
| Stock, 1 group | 4 | 1558 / 1924 (81%) |
| Upstream draft PR sizing, 2 groups | 8 | 1646 / 3690 |
| Patch 0009: 2 groups | 4 | 0 |
| Patch 0009: 3 groups | 6 or 8 | 0 |
| Patch 0009: 4 / 5 groups | 12 / 16 | 0 |

The CUDA-graph Triton kernel matches the host builders at 1, 2, 3 and 5 groups (`tools/qsa_ring/ring_test_gpu.py`).

**In service** the fix changed nothing we could measure. Same code, three layouts, RULER2 at 32k context (8 samples per task, thinking off, T=0):

| | Stock layout (1 group) | Ring fix, fixed depth (2 groups) | Production (3 groups, adaptive) |
|---|---|---|---|
| mk_niah basic / easy / medium / hard | 1.0 / 0.93 / 0.375 / 0.50 | 1.0 / 0.93 / 0.375 / 0.375 | 1.0 / 0.93 / 0.50 / 0.375 |
| mv_niah basic / easy / medium / hard | 1.0 / 0.29 / 0.13 / 0.75 | 1.0 / 0.29 / 0.13 / 0.64 | 1.0 / 0.29 / 0.13 / 0.76 |
| qa basic / easy / medium / hard | 1.0 / 1.0 / 0.875 / 0.875 | 1.0 / 1.0 / 0.875 / 0.875 | 1.0 / 1.0 / 0.75 / 0.875 |
| Total | 0.727 | 0.707 | 0.717 |

- 9 of the 12 subtasks are identical across the three. The rest differ by one sample (12.5% of a task), in no consistent direction.
- So the aliasing in the stock layout is real, but its effect on block selection is below what this test can resolve. We keep the fix because it is correct and it is what makes deeper drafts possible.
- mv_niah easy/medium are low on all three. That is the model finding only some of several values, not a deployment effect.
- Speed with the ring fix alone is unchanged, and the JSON prompt is byte-identical to the stock layout.

## Prefill on new text

Prompts the server has never seen, so there is no prefix-cache hit, measured with [tools/bench/prefill_probe.py](../tools/bench/prefill_probe.py) and `max_tokens` 1:

| Prompt | Before the resident table (2026-10-15 morning) | Resident table, first read | Same text, re-read with a new opening |
|---|---|---|---|
| zh, 18.6k tokens | 273–891 tok/s (similar texts) | 2,315 tok/s | about 3,000 |
| ja, 9.9k tokens | | 2,395 | |
| zh, 24.0k / 23.9k tokens (after patch 0010) | | 2,606 / 3,054 | 3,091 / 3,095 |
| ja, 5.4k / 11.0k tokens (after patch 0010) | | 2,937 / 3,029 | 2,981 / 3,038 |

Zero disk reads and zero major faults on both nodes once the table is resident. Sweep on 2026-11-07 (unique prefix, corpus text): 1k tokens 0.53–0.74 s, 2k 0.75 s (2,640 tok/s), 4k 1.37 s (2,970), 8k 2.78 s (2,980), 17.6k 5.72 s (3,070).

## PLE placement: `file` vs `pinned`

Same commit and flags, before patches 0002–0008:

| | pinned | **file** |
|---|---|---|
| Free memory after startup (rank 0) | 18.9 GB | **43.0 GB** |
| Short JSON decode | 49.1 tok/s | **65.5** |
| CN / JP prose | 28.8 / 33.8 | 32.1–33.4 / 35.4–35.8 |
| TTFT (short prompts) | 167–254 ms | 185–450 ms |

Moving the 23.8 GiB/rank table out of unified memory made decode *faster* and freed 24 GB. Our unverified guess at the cause: there is less memory reclaim pressure while the CPU launches kernels. TTFT got slightly worse on prompts it had not seen before.

## Boot and SSD writes per node

| | Boot to healthy | SSD written |
|---|---|---|
| Without reuse (delete the table and rebuild) | 8.5–12 min | ~27–29 GB |
| First boot with reuse (builds the table and sidecar) | 514 s | ~29 GB |
| Reuse boot (2026-10-08) | 468 s | 2.7 GB (rank 0) / 1.8 GB (rank 1): logs, JIT cache, swap-out at load |
| Reuse boot with drop-cache-after-load and the malloc settings (2026-10-15 13:44) | 8 min 20 s | 181 MB / 169 MB |
| **Current**: plus patches 0010–0015 (2026-10-15 22:12) | **3 min 17 s** | **42 MB / 83 MB** |
| Cold power-on after the 2026-11-02 OTA (checkpoint read from SSD) | 4 min 03 s | — |

- Boot times are to `/health`. The PLE prewarm then takes 25–47 s in the background.
- **Byte-exact check after reuse:** 64/64 shards identical to the checkpoint on both ranks (`tools/ple/full_compare.py`). Table hashes stayed unchanged after serving requests.
- **Idle SSD writes per node:** 0.1–0.35 GB/day since the changes in [system/](../system), down from 7–10 GB/day. Most of what remains comes from other services on the box.
- **SSD wear on 2026-11-08:** 1.95 TB written on rank 0, 1.42 TB on rank 1, 0% life used, 0 media errors.

## Memory (steady state, model loaded)

- 2026-11-27, server up 4.8 days: `free -g` on rank 0 shows 36 GB available and 35 GB buff/cache. The PLE table is 99.9–100% resident on both nodes.
- The scheduler's anonymous memory stays at about 4.2–4.6 GB per node (checked 2026-10-25 after six days).
- Swap goes to zram first; on 2026-11-27 `/swap.img` held 0 B on both nodes.
- Adaptive depth adds about 1.3 GB of GPU memory.
- After a long evaluation night before 2026-10-15, the scheduler's Python heap had grown to 12–13 GB per node and available memory fell to 26–31 GB. It was flat when idle. A torch profiler run inside our benchmark window was the main contributor; the window script in this repo does not run one.
- Weights take 43.3 GB on rank 0 (main model).

## Power and clocks (GPU rail only, from `nvidia-smi`; wall power not measured)

| State | Clock | GPU power | GPU temp |
|---|---|---|---|
| Model loaded, idle, uncapped | 2405 MHz | 11–12 W | ~50 °C |
| Model loaded, idle, `-lgc 210,1000` | ~980 MHz | 5.7–6.3 W | ~47 °C |
| No model, idle | 208 MHz (P8) | ~4.5 W | — |
| Full load (15 s fp16 4096² matmul) | 2377–2493 MHz | 82–84 W | 63–66 °C |
| Decoding, uncapped | ~2.4 GHz | 19–24 W | 62–63 °C peak |
| Decoding, capped at 2200 MHz (production) | 2200 MHz | 12.5–12.7 W | 56–61 °C peak |
| Decoding, capped at 1800 MHz | 1800 MHz | 9.6–9.8 W | 53–58 °C peak |
| **Latched GB10 (fault)**, under the same load | **611 MHz** | **5.5 W** | — |

## Accuracy

**GSM8K**, using the checkpoint author's protocol (`tools/eval/run_gsm8k.sh`): all 1319 questions, thinking on, T=0.6, top-p 0.95, max_tokens 8192, seed 0, 4 threads. The run took 101 minutes.

On 2026-11-13 we re-ran it at three temperatures on the current production config (table in [decisions.md](decisions.md#default-temperature-06)): 97.19% at 0.3 and 96.97% at both 0.6 and 1.0. The 0.6 run is five questions below the 2026-10-10 run and 0.15 points below the author's BF16 band (97.12–97.50), so by our own gate 3 it is a miss that we have not resolved. In between we enabled `--reasoning-parser qwen3`, which changes how answers are extracted slightly, and we have not compared the two runs question by question. Truncation (10 of 1,319) and tokens per question (393 mean) did not grow.

| | Fixed 3/1/4, stock ring (2026-10-09) | Fixed 3/1/4, ring fix | **Production: adaptive** (2026-10-10) | Checkpoint author (same weights, B200) |
|---|---|---|---|---|
| Accuracy | 97.42% (1285/1319) | 97.42% (1285/1319) | **97.35%** (1284/1319) | 97.27% (BF16 band 97.12–97.50) |
| Truncated at 8192 | 0.91% (12) | 0.61% (8) | 0.91% (12) | 1.14% |
| Mean tokens per question | 411 | 386 | 408 | ~432 |
| Tokens per correct answer | 422 | 396 | 419 | — |
| Median time per question | 7.3 s | 6.0 s | 6.6 s | — |

- The three runs agree to within one question. The first two share 28 of their 34 wrong answers; the rest are sampling at T=0.6.
- Two 300-question subsets of the same configuration scored 96.67% and 97.67%. A subset cannot tell these configurations apart. Run all 1319.
- The time row mixes two effects. The first run started right after a boot with a cold page cache and uncapped clocks; the other two ran warm under the 2200 MHz cap. The fair pair is the last two: adaptive depth is about 10% slower on this 4-way reasoning workload.

Per-question distribution for the first run (`tools/eval/gsm8k_token_stats.py`); the other two have the same shape:

| | n | Mean tokens | Median | p90 | p99 | Mean (median) time |
|---|---|---|---|---|---|---|
| All | 1319 | 411 | 166 | 589 | 5970 | 17.9 s (7.3 s) |
| Correct | 1285 | 340 | 165 | 505 | 4297 | 14.7 s (7.2 s) |
| Wrong | 34 | 3110 | 1730 | 8192 | 8192 | 138 s (81 s) |
| Truncated | 12 | 8192 | — | — | — | 366 s |

Token-count buckets:

| Tokens | Questions | Share |
|---|---|---|
| < 100 | 223 | 17% |
| 100–199 | 567 | 43% |
| 200–399 | 327 | 25% |
| 400–799 | 101 | 8% |
| 800–1999 | 49 | 4% |
| 2000–8191 | 40 | 3% |
| Truncated | 12 | 0.9% |

- 85% of questions finish in ≤ 400 tokens, typically in about 7 s.
- The 12 runaway generations are 0.9% of questions but **18% of all generated tokens**.
- 422 tokens per *correct* answer, which is about 12.7 correct answers per minute at 4-way concurrency.
- The 34 errors are mostly GSM8K label, rounding and units issues. Eight of them are thinking loops cut off by the token limit. We saw no arithmetic-error pattern.

**Non-thinking snapshot** (`tools/eval/run_snapshot.sh`, lm-eval 0.4.13, T=0), taken on the 2026-10-09 config and not repeated with adaptive depth. There is no same-weights reference score for these. Use them as regression baselines, not as leaderboard numbers.

| Task | n | Score |
|---|---|---|
| IFEval, prompt-level strict / loose | 541 | 87.1 / 90.0 |
| IFEval, instruction-level strict / loose | 541 | 91.1 / 93.4 |
| mgsm zh / ja (flexible-extract) | 250 / 250 | 82.0 / 80.0 |
| TruthfulQA mc2, en / zh | 817 / 788 | 66.7 / 56.2 |
| MMLU-Pro, 25 per subject, 5-shot CoT | 350 | 82.0 |

- **mgsm:** some "misses" are answer-extraction noise. For example, the model answers "160 minutes" and then adds "2 h 40 min", and the extractor takes the last number. Compare runs with the same extractor.
- **MMLU-Pro by subject:** math 96, physics 100, engineering 64, law 68.

**RULER2 at 32k** (`tools/eval/run_ruler2.sh`): 0.717 in production. The three-layout table is in the QSA ring section above.

**CN/JP lossless gate** (`tools/bench/lossless_test.py`): 36/36 on every configuration we shipped. The four structured cases score 13/13, 7/7, 7/7 and 9/9.
