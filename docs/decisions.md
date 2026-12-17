# Decisions, and why

Each entry gives the choice, the reason, what we measured or rejected, and when you might choose differently. This file matters more than the scripts. Your hardware, traffic and tolerance for loss are different from ours, so use the reasoning here, not our numbers.

Our constraints, in priority order:
1. **No loss beyond the published checkpoint.** We don't requantize, don't prune experts, and use no FP8 KV. Every change has to pass the CN/JP gate ([validation.md](validation.md)).
2. **Stable for weeks** on two desktop boxes that also run other things.
3. **Cheap to keep:** low SSD wear and low idle power.
4. **Fast enough** for a household's structured-extraction and chat traffic: one request at a time most of the time, at most four at once.

---

### Weights: the stock NVFP4 checkpoint, unchanged

The published ModelOpt NVFP4 checkpoint stores the routed experts in NVFP4, the PLE table in FP8, and everything else in BF16 (attention, shared experts, GDN, the MTP head and the lm_head).

We don't requantize anything else. Some faster community recipes do: INT4 experts, 5-of-10 active experts, a 4-bit lm_head, an NVFP4 PLE table, FP8 dense layers. They publish quality checks, but on 200-question subsets with about ±3 points of noise and no reference run, so a loss of a few points cannot be seen. For a tool that a family relies on to read contracts and bills, we would rather know.

*When to choose differently:* if a scoreboard number matters most to you and you can run your own A/B with enough samples to see a few points, test those quantizations against your own tasks.

### KV cache: BF16

- FP8 KV would roughly double the KV pool. We don't need that: 4 seats × 200K context fit in 380,928 BF16 tokens.
- We haven't measured FP8 KV quality ourselves. We chose not to take the risk.
- A community recipe reported that FP8 KV cost about 0.3 accepted draft tokens per step on this model. So it is not free on speed either.

### KV size: `--max-total-tokens 380928`, `--max-running-requests 4`

- Memory freed by the PLE file backend stays free as headroom: about 35 GB available per node in steady state, with the PLE table resident in page cache. It is not turned into a bigger KV pool.
- On unified memory, headroom matters. The GPU, the page cache that holds the PLE table, JIT compiles and other services all share the same 128 GB.
- Our early instability (OOM hangs during bring-up) came from running without headroom.
- Four seats matches our traffic. If you serve agents, measure aggregate throughput and choose for yourself.

### PLE table on NVMe: `--ple-offload-backend file`

The 23.8 GiB/rank n-gram (PLE) table moves out of unified memory into a file-backed mapping.

| | Free memory after startup | Short-JSON decode |
|---|---|---|
| `pinned` | 18.9 GB | 49 tok/s |
| `file` | 43.0 GB | 65.5 tok/s |

At first, TTFT on prompts the server had not seen got slightly worse: 185–450 ms vs 167–254 ms. The cause was page faults on the table. Keeping it resident (below) fixed that. Full table in [measurements.md](measurements.md).

### PLE table reuse across restarts (patches 0006–0008)

Without reuse, each boot rewrote 25.6 GB per node, about 27–29 GB of SSD writes per restart. The upstream advice was to delete the file before every boot, because rewriting a populated file in place was far slower than writing a fresh sparse one.

Our version:
1. Write the table once.
2. `msync` + `fsync`, then write a sidecar fingerprint (config hashes, shard names/sizes/mtimes, shape, dtype, TP size and rank).
3. On a later boot, map the table **read-only** and check every shard against the checkpoint before using it.

Why each piece:
- **Sidecar after `fsync`:** a crash in the middle of the first write leaves no sidecar, so the next boot rebuilds instead of trusting a half-written table.
- **Read-only mapping:** with a writable mapping, GPU page pinning kept marking pages dirty. The file's mtime advanced for hours and the kernel wrote back data that had not changed.
- **No cross-node check needed:** each rank owns its own half of the rows and checks only that half.

Result: reuse boots in 468 s and writes about 2.7 GB (logs and JIT cache). The next two sections brought that down to 3–4 minutes and well under 200 MB.

### Keeping the PLE table resident (patches 0010–0011, prewarm, guard)

Every prompt token gathers rows from the table. A row that is not in page cache is a 4 KiB random read, and the GPU waits for it. Eleven hours after a boot, only 7–12% of the table was cached; 32–37 GB of page cache held checkpoint files that nothing would read again. Rows are spread by hash, so there is no hot region to prefetch. On new Chinese and Japanese text (encyclopedia articles), prefill ran at 273–891 tok/s; a second read of the same text ran at about 3,000.

What we do now:
1. `--weight-loader-drop-cache-after-load`: the loader drops the checkpoint's page cache as it goes. This also removed the memory peak that used to swap out 2–3 GB at every boot.
2. After health, [tools/ple/ple_prewarm.py](../tools/ple/ple_prewarm.py) runs on both nodes: drop what is left of the checkpoint cache, then read the table twice. The second pass moves it to the active LRU list.
3. `SGLANG_QWEN4_PLE_FILE_POPULATE=1` (patch 0010) maps the whole table into the scheduler's page tables. Pages already in cache but not mapped still cost a GPU-side fault each. It also turns off the stock RSS trimmer, which had dropped the whole mapping 7 times in one day.
4. [ops/ple-guard](../ops/ple-guard) checks residency every 30 minutes and re-reads the table if it falls below 97%. It has fired once since 2026-10-15.

Result: new text prefills at 2,300–3,100 tok/s, the same as a re-read, with zero disk reads. Decode got faster too: CN prose from 37–38 to about 41 tok/s on the same day. The cost is 23.8 GB of page cache per node that the kernel must not reclaim first. zram swap and `vm.swappiness=100` ([system/](../system)) make it compress cold anonymous pages instead.

Patch 0010 also skips reading the 51 GB of n-gram checkpoint files on a reuse boot when a digest of the table matches. Patch 0011 exists because the first version of that skip also skipped a file that holds a scale tensor: the server booted cleanly and produced garbage. Patches 0012/0015 now fail such a boot, and [tools/bench/boot_sanity.py](../tools/bench/boot_sanity.py) asks three known-answer questions after every start.

### Loading weights on unified memory (patch 0014)

Rank 0 took 309–316 s to load the main weights; rank 1 took 125 s. The load diagnostics (patch 0013) showed rank 0's main thread spending 294 s of CPU time with 1.14 million page faults. Reproduced in isolation: a host-to-device copy that reads mmapped checkpoint pages directly makes the GPU fault them in one page at a time. One 340 MB expert file took 1.8 s that way, and 0.21–0.24 s when first copied into anonymous memory by the CPU, on either node.

Patch 0014 copies tensors up to `SGLANG_WEIGHT_LOADER_CLONE_MAX_MB=256` off the mapping on the loader's reader threads. The multi-GB n-gram shards stay mapped. The MTP draft now reads only the 3 files that hold its tensors. Boot to healthy went from 8 min 34 s to **3 min 17 s**; the rest is mostly CUDA graph capture (72 s). We never found out why only rank 0 took the slow path; with the patch, both ranks take the same one.

### glibc allocator: `MALLOC_ARENA_MAX=4`, mmap and trim thresholds

After a night of evaluations, the scheduler's Python heap once stood at 12–13 GB per node, and it stayed there while idle. Most of that was a torch profiler run (see [operations](operations.md)). We also set `MALLOC_ARENA_MAX=4 MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864` on both ranks, so freed heap goes back to the OS. In a 4-way stress test (22 long prompts, 320K tokens) the heap stayed at 4.5–4.6 GB with or without these settings, so this is a guard for high-water nights, not a measured fix. Speed and the CN/JP gate were unchanged. On 2026-10-25, six days after the last restart, the scheduler heap was 4.2–4.6 GB per node.

### Speculative decoding: NEXTN with adaptive depth (patch 0009)

The model's MTP head drafts tokens and the target model verifies every one, so output quality does not depend on draft depth. Depth only changes speed.

**The old cap.** Stock SGLang refuses more than 4 draft tokens on this model. The sparse attention (QSA) keeps a per-request "pending ring" of index keys, one compression group of 4 slots. A verify window wider than 4 would write two positions into the same slot.

**A bug hiding behind the cap.** Even at 4 draft tokens, a verify window that does not start on a multiple of 4 overwrites keys that the open group has already committed. That group's compressed key is then the average of a shifted window. In an offline replay with the real slot builders, the stock layout got 81% of the compressed keys closed inside a verify window wrong. It only affects block *selection*, and only once a sequence exceeds the indexer's 2,048-token budget.

**Patch 0009** sizes the ring to `N = ceil((draft_tokens + 3) / 4)` groups: 2 groups for 4 draft tokens, 3 for 8. The upstream draft PR [sglang#40143](https://github.com/sgl-project/sglang/pull/40143) has the same idea with one group fewer, which still aliases in our replay. `SGLANG_QSA_RING_GROUPS=1` restores the stock layout for A/B runs.

**Why adaptive and not simply deeper.** A draft step is not free: about 4–5 ms each, against a 40 ms plain decode step. Structured output accepts nearly every draft token. Prose and reasoning accept about 2. From our per-step timings, a fixed depth of 8 would have gained about 32% on JSON and *lost* about 16% on prose, so we never shipped it. `--speculative-adaptive` picks 1, 3, 5 or 7 draft steps from recent acceptance:

| Single stream, thinking off, T=0 | Fixed 3/1/4 | Adaptive (up to 8 draft tokens) |
|---|---|---|
| Short JSON | 72–76 tok/s | **112** once warmed up (80–87 on the first request) |
| CN / JP prose | 34–36 / 35–36 | 37–38 / 38 |
| Acceptance length, structured / prose | 4.0 (the cap) / 2.2 | 5.7 / 2.2 |

**What it costs:**
- About 1.3 GB more GPU memory (per-draft Mamba state and four runtime states).
- 4-way concurrent reasoning got about 10% slower than fixed depth: on GSM8K the median question took 6.6 s against 6.0 s. One run each, so treat it as a direction, not a number.

**Accuracy** is unchanged on every gate: full GSM8K 97.35% vs 97.42% (one question), RULER2 32k within single-sample noise, 36/36 on the CN/JP gate, and the JSON prompt byte-identical. See [measurements.md](measurements.md).

*When to choose differently:* if your traffic is mostly concurrent reasoning or agents, keep patch 0009 for the ring fix and run fixed 3/1/4 (drop `--speculative-adaptive`).

### Reduced draft vocabulary: `--speculative-token-map` (65,536 ids)

- On every draft step, the draft head otherwise multiplies by the full lm_head: 124,160 rows per rank at TP=2. Restricting it to tokens we actually produce makes the step cheaper.
- The target model still verifies every token, so output does not change. A token outside the table simply can't be drafted.
- Upstream crashed at TP>1 (it indexed the vocab-sharded head with global ids). Our fix is in patch 0002 and upstream PR [sglang#43249](https://github.com/sgl-project/sglang/pull/43249).
- Build the table per rank, so both shards are balanced: [tools/hot_tokens](../tools/hot_tokens). Ours mixes zh/ja/en word frequencies, our own traffic, and since 2026-11-12 a code and docs corpus (`--code`).
- **Code needs its own corpus.** With the word-frequency table, 17–30% of the tokens in code output were outside the table and could never be drafted. Adding open-source code and docs that ship with Ubuntu changed 7,558 of the 65,536 ids. Single stream, T=0, thinking off, tok/s before → after:

  | Python | TypeScript | SQL + Python | bash | English Markdown | English JSON | CN article | Short JSON | CN prose |
  |---|---|---|---|---|---|---|---|---|
  | 52.0 → 63.3 | 53.1 → 62.7 | 42.5 → 50.6 | 52.5 → 55.6 | 46.3 → 51.8 | 86.1 → 86.1 | 41.5 → 42.8 | 109.4 → 113.4 | 43.3 → 43.4 |

  All gates passed unchanged. The share of out-of-table tokens in Chinese prose rose from 21% to 26%, which we expected to cost about 3%; the measured CN numbers did not show it.
- **A bigger table is slower.** 49,152 ids per rank (98,304 total) scored the same and cost 6–8% on short JSON: every draft step got about 1 ms slower, and prose gained nothing.
- **If most of your traffic is not CJK**, rebuild the table for your languages and check acceptance length before and after.

### sm_121 skinny BF16 GEMM (patches 0002–0005)

**The problem:** on GB10, cuBLAS serves decode-sized BF16 GEMMs (M ≤ 16) with SM80 WMMA kernels at 125–205 of 273 GB/s. In our decode profile these were the largest single cost: about 69% of GPU time was BF16 GEMM/GEMV.

**The port:** vLLM's CuTe-DSL skinny kernel and its SM121 plan table, plus rows we measured for SGLang's fused shapes. Only shapes with a measured plan use it; everything else stays on cuBLAS.

**Measured gains:**
- End to end, together with the token map: +21% JSON, +22% CN prose, +12% JP prose.
- Rank-0 share of time in cuBLAS WMMA kernels: 25% → 6%.
- Kernel level, with weights streamed from DRAM as in decode (rotating copies larger than L2): about 30% faster than cuBLAS at M=1, and 2–8% faster at M ≥ 2. The 124,160 × 2560 lm_head at M=1 takes 2.63 ms instead of 3.63 ms.
- In service, the large projections run at 79–89% of the 273 GB/s peak, and the GPU is busy 96% of the time. There is not much left to gain in these kernels.

**A correction.** Our first write-up quoted 1.3–2.3× isolated speedups and an "in-service slowdown" from stream overlap. Both were artifacts of benchmarking one weight in a loop: it stays in L2, so the kernel appeared to beat DRAM bandwidth (367 GB/s against a 273 GB/s peak). With cold weights the gap to cuBLAS is the one above. A production trace showed that the large projections never overlap with other streams. **Benchmark decode GEMMs with rotating weight copies larger than L2.**

**Numerics:** BF16 with FP32 accumulation, the same precision class as cuBLAS. The reduction order is different, so results are not guaranteed bit-identical. In isolated tests, 99.9–100% of outputs were identical.

**Upstream:** [sglang#51926](https://github.com/sgl-project/sglang/pull/51926) (merged 2026-11-26) added a Triton GEMV that takes BF16 GEMMs with M ≤ 32 and N ≥ 2048 on all SM12x GPUs, including GB10. In our cold-weight comparison it was within 1–6% of this kernel on every such shape except one (2560, 320). We closed our PR [sglang#43250](https://github.com/sgl-project/sglang/pull/43250) in its favour and opened [sglang#53361](https://github.com/sgl-project/sglang/pull/53361) to route the BF16 lm_head through it. Production keeps the skinny kernel until the next rebase.

### NCCL: leave the defaults

`NCCL_MIN/MAX_NCHANNELS=4`, from some Spark guides, dropped single-stream decode from 56 to 42.8 tok/s. We stay on the default 16 channels.

The other `NCCL_*` settings in the launcher are needed for RoCE without GPUDirect on this platform:
- `NET_GDR_LEVEL=0`
- no buffer registration
- RoCE v2 with traffic class 106 / service level 3
- `CROSS_NIC=1` across both rails

### Compile kernels before the model loads; `MAX_JOBS=4`

The first start after a flashinfer upgrade JIT-compiles MoE kernels with about 20 parallel nvcc/cicc jobs. If the model already holds about 90 GB of unified memory at that point, the scheduler gets OOM-killed.

So after any engine upgrade:
1. Compile and warm kernels with no model loaded.
2. Then start serving.
3. Always cap `MAX_JOBS=4`.

### Thinking on or off per task, effort, and a token budget

- Structured extraction (receipts, bills, notices) runs with thinking off. It is faster, and the CN/JP gate passes 36/36 in this mode.
- Reasoning runs with thinking on.
- On GSM8K, 0.9% of questions ran into the 8,192-token limit, and those 12 consumed 18% of all generated tokens. Runaway thinking is also a strong signal of a wrong answer: wrong answers averaged 3,110 tokens, correct ones 340.
- A practical `max_tokens` of 2–4K cuts that tail. The cost is that a few hard questions that would eventually be answered correctly get cut off instead.
- **`reasoning_effort`.** The chat template defaults to `xhigh`. On two deliberately ambiguous prompts (a receipt with contradictory totals, a "one-line fix" with no single right answer), `xhigh` ran into an 8,000-token limit 16 times out of 18; `low` finished every time (about 540 and 2,660 tokens, and the receipt total was right). Our scripted calls that need thinking pass `low` or `medium` through `chat_template_kwargs`, and always set `max_tokens`.
- **Runaway thinking is not a sampling problem.** At temperature 0.3, 0.6 and 1.0 the same two prompts looped equally often (5, 5 and 6 of 24 runs), and GSM8K truncation was 7, 10 and 10 of 1,319. The model keeps overturning its own reading of an ambiguous constraint; it is not repeating text. We read that as post-training, and will check it first on the next model.
- **A server-side thinking budget** (`--enable-strict-thinking`) exists in this SGLang version, but we found no successful report on this model and did not test its cost. The older `Qwen3ThinkingBudgetLogitProcessor` has the previous generation's token ids hard-coded and is not called on the NEXTN verify path. We don't use either.
- **`--reasoning-parser qwen3`** (since 2026-11-14) puts thinking in `reasoning_content` instead of `content`. When thinking is cut off by `max_tokens`, `content` is an empty string. Clients that split on `</think>` themselves keep working. Set it on **both ranks**. Until 2026-12-17 our script set it on rank 0 only: a request with thinking on plus a grammar (`tool_choice: "required"`) hung both nodes until a restart, because rank 1 applied the grammar to the thinking tokens. `/v1/models` kept returning 200 during the hang, so a health check needs a real generation.
- **`--tool-call-parser qwen3_coder`** (since 2026-12-17) returns standard `tool_calls` instead of `<tool_call>` text in `content`.

### Default temperature: 0.6

`generation_config.json` sets the default temperature when a request doesn't send one. The model card recommends 1.0 for thinking mode (top-p 0.95, top-k 20). We changed the default to 0.6 in both nodes' copy of the file; nothing else in the checkpoint changes. Full GSM8K, author protocol except the temperature:

| Temperature | Accuracy | Truncated at 8192 | Mean / median tokens | Wall time | Throughput, 4 threads |
|---|---|---|---|---|---|
| 0.3 | 97.19% (1282) | 7 | 403 / 171 | 4426 s | 120.1 tok/s |
| 0.6 | 96.97% (1279) | 10 | 393 / 169 | 4464 s | 116.1 tok/s |
| 1.0 | 96.97% (1279) | 10 | 424 / 175 | 5393 s | 103.6 tok/s |

Accuracy and truncation differ by three questions at most, which is noise. Speed does not: 1.0 took 21% longer than 0.6, because drafts are accepted less often at a higher temperature. 0.6 is also the temperature of the checkpoint author's GSM8K protocol. GSM8K is easy arithmetic, so this does not show that 0.6 is as good as 1.0 on hard reasoning; we haven't measured that. Clients that care send their own temperature.

*When to choose differently:* if your traffic is hard reasoning, keep the model card's 1.0 and accept the speed cost, or measure on your own tasks.

### Active clock cap: 2200 MHz

While serving, the governor holds the GPU clock at 2200 MHz instead of the full 2.4–2.5 GHz. We measured about 4% less speed for about 40% less GPU power under decode (19–24 W → 12.5 W per node) and a few degrees lower temperature. An 1800 MHz cap saved more but cost about 10% on prose. Table in [ops/gpu-governor](../ops/gpu-governor/README.md).

*When to choose differently:* if you want the last 4%, leave `GOV_ACTIVE_CLOCKS` empty.

### No autostart

Neither the model server nor the dashboards start at boot.

- **Restarts are deliberate.** A two-node start needs both nodes healthy and the link up.
- **Lower risk at boot.** A crash-looping 120 GB process on a unified-memory box is the worst way to find out something changed.
- **Every restart gets checked.** After each restart we run a measurement window ([validation.md](validation.md)).

*When to choose differently:* unattended boxes. Use a systemd unit with a start delay, a health check, and `Restart=no`.

### Updates: NVIDIA's OTA channel only, rarely

We install only what DGX OS pushes officially. No off-channel kernels, drivers, CUDA or firmware. Each update is followed by the kernel warm-up described above and the full gate.

On 2026-11-02 we installed the October firmware and OTA 26.09.3 on both nodes. We held back one item from that channel: kernel 7.0.0-1024, after about ten owners reported idle resets and reboot loops on it in NVIDIA's forum and NVIDIA said it was investigating. We stayed on 7.0.0-1019 with the kernel meta-packages on `apt-mark hold` until a fixed kernel shipped. On 2026-12-06 the channel pushed kernel 7.0.0-1027 with driver 580.196.07; we released the hold, installed both, and the gate passed.

### Engine version: frozen until the next model

We compared each newer SGLang release against our branch (v0.5.22 on 2026-10-19, `main` again on 2026-11-18) and checked FlashInfer 0.7.6 on 2026-11-26. Most new performance work targets SM100 (B200/GB300), large batches, long prefill or other draft models. None of it would speed up TP=2 + NEXTN + single stream on GB10 enough to justify a rebase and a full re-validation. The details are in [dead-ends.md](dead-ends.md). We will move engine, FlashInfer and patches together when we change models.
