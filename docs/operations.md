# Operations: running it for weeks

## Starting and restarting

```bash
scripts/launch_tp2.sh          # on rank 0; starts rank 1 over ssh, then post_boot.sh in the background
curl -s localhost:8000/health  # reuse boots ~3.5-4 min; the first boot builds the PLE table and takes longer
cat $LOG_DIR/post_boot.log     # PLE prewarm on both nodes, then "SANITY OK 3/3"
tools/bench/run_window.sh boot-$(date +%m%d)   # gates 1 + 2 after every restart
```

- **Before you restart, check for in-flight requests.** Ours is a household box with scheduled jobs that call the model. Our launcher first refuses to start if a real request arrived in the last 10 s or a scheduled caller is due within 20 minutes. That check is specific to our services, so it is not in this repo; write your own.
- **Restarts used to be the main source of SSD wear.** Without PLE reuse, each one wrote about 27–29 GB per node; now it is under 100 MB. Still, don't restart on a schedule.
- **After a restart, check `post_boot.log`.** A `BOOT_SANITY_FAILED` marker in `$LOG_DIR` means the server is up but answers wrongly. Don't hand it traffic.
- **The first boot after an engine or flashinfer upgrade JIT-compiles kernels.** Do it with the model *not* loaded and with `MAX_JOBS=4` (see [decisions.md](decisions.md)).
- **After a power loss**, check the following before starting:
  1. The direct link is up on both nodes. `ip -br link` shows NO-CARRIER on one side while the other box is still off or booting.
  2. GPU clocks are healthy. See the latch check below.
  3. `journalctl -b -1 -e` and `/var/lib/systemd/pstore` for what happened.

## Failure modes we have actually hit

| Symptom | Cause | How we found it | Fix |
|---|---|---|---|
| Everything about 1.5× slower; rank 0 spends half its time waiting in NCCL | **GB10 clock latch** on rank 1: stuck at 611 MHz / 5.5 W *under load*, no throttle reason reported, and `nvidia-smi -rgc/-lgc/-rmc` do nothing | Per-rank profile showed every rank-1 kernel 1.5× slower; then `nvidia-smi` under load | Shut down both boxes, unplug for a few minutes, power on. Afterwards: 2377 MHz / 84 W under load. **Check after every boot:** a 15 s fp16 matmul should reach about 80 W and 2.2 GHz or more. The governor below alarms on this automatically. |
| Weight loading stalls at 97% for more than 10 min, with about 39 MB/s of random IO | Rewriting an already-populated PLE file in place (without the reuse patches) | IO pressure in `/proc/pressure/io`, major faults | Use the reuse patches. Without them, delete `ple_table_*.bin` before each boot. |
| Scheduler OOM-killed on the first start after an upgrade | flashinfer JIT with ~20 parallel nvcc jobs while the model held ~90 GB | `dmesg`, journal | Warm kernels with no model loaded; `MAX_JOBS=4` |
| Server dies at start with a device-side assert in `init_lm_head` | `--speculative-token-map` at TP>1 on unpatched SGLang | Traceback | Patch 0002 / [sglang#43249](https://github.com/sgl-project/sglang/pull/43249) |
| Startup fails with deeper drafts (7/8 draft tokens, or `--speculative-adaptive`) | Stock QSA pending ring holds one group, so it requires `num_draft_tokens <= 4` | Startup error | Patch 0009, or stay at fixed 3/1/4 |
| Available memory fell from 43 GB to 26–31 GB after a night of evaluations; flat when idle | Scheduler Python heap grew to 12–13 GB per node. A torch profiler run inside the benchmark window was one contributor. | `/proc/<pid>/smaps_rollup`: large `[heap]`, GPU allocation unchanged | Not a GPU leak. It clears on restart. Keep the profiler out of routine windows. |
| Governor alarm "GPU busy but only 14 W" on a healthy node | Our first latch check used power (< 30 W). Normal decode draws only about 14 W. | Alarm during ordinary traffic | The check now uses the clock (< 1500 MHz while busy) |
| An overnight test chain stopped half way with a shell syntax error | We edited the bash script while it was running. Bash reads a script incrementally. | The runner exited without its final marker | Never edit a running script. Copy it and run the copy. |
| Worker kernel panic (`BUG mm/slub.c`, freeing a network skb in softirq), once | Unknown. At the time the box was also copying from a USB HDD. | `/var/lib/systemd/pstore` | Rebooted. Not reproduced since (as of 2026-11-27). |
| Clock latch again, this time on rank 0 (2026-10-14): busy at 208–305 MHz / 4 W | Same GB10 latch. It can hit either node after a power event. | Slow requests. The governor did not alarm: the busy stretches were too short to count as busy. | Power-drain (unplug) and restart. Now both nodes reach 2,177–2,190 MHz under load. |
| Server healthy, but output is garbage, 24 tok/s and acceptance 0 | A loader change skipped a checkpoint file that also held `ngram_embedding.weight_scale`; the scale stayed at its init value 1.0 | Every gate failed on the first window after the restart | Patch 0011 (skip only pure n-gram files), 0012/0015 (fail the boot when the scale is missing), and `boot_sanity.py` after every start. Lesson: list every key of a file before you decide to skip it. |
| Rank 0 loads weights 2.5× slower than rank 1 (309 s vs 126 s) with identical software | GPU-side page faults on mmapped checkpoint pages | Load diagnostics (patch 0013): rank 0's main thread spent 294 s of CPU time with 1.14 M page faults | Patch 0014; both ranks load in 44–56 s |
| Only rank 0 started after a launcher edit | An apostrophe in a comment inside the worker's `bash -c '...'` block ended the quoted string | The worker log was never created | No single quotes inside that block (the launcher says so) |
| `pkill -f` kills the ssh session that runs it | Over ssh, the remote shell's own command line contains the pattern | The stop step "fails" every time | Write the pattern so it does not match itself: `sglang[.]launch_server` |
| Fresh text prefills at 273–891 tok/s instead of ~3,000 | PLE table only 7–12% in page cache; every missing row is a 4 KiB random read | `tools/bench/prefill_probe.py`: disk reads and scheduler major faults during prefill | Resident table: drop-cache-after-load, prewarm, patch 0010, [ple-guard](../ops/ple-guard) ([decisions.md](decisions.md)) |

## Power: GPU clock governor (optional)

[ops/gpu-governor](../ops/gpu-governor) is a small stdlib-only service. It has run on both of our nodes since 2026-10-09. A Rust port in the same folder reads the GPU through NVML instead of starting `nvidia-smi` every 2 s, which cost about 1.25% of a core per node.

**What it does:**
- After 300 s with no GPU activity, it caps clocks on both nodes (`nvidia-smi -lgc 210,1000`), and lifts the idle cap immediately on activity.
- While active it can hold a second, higher cap. We use 2200 MHz ([decisions.md](decisions.md)).
- It raises an alarm if a busy node stays below 1500 MHz, which is exactly the latch above.

**Measured:**
- Idle: 5.5–6.3 W instead of 11–12 W per node, about 3 °C cooler.
- Decoding at the 2200 MHz cap: 12.5 W instead of 19–24 W per node, about 4% slower.

Start it with `GOV_DRY_RUN=1` and watch at least one of your traffic cycles before letting it touch clocks.

The idle saving is about 0.1 kWh/day per node (about 6 W for about 16 idle hours a day). It is small, but the latch alarm alone justifies running it.

## SSD wear budget

Measure:

```bash
sudo smartctl -A /dev/nvme0 | grep -E "Units Written|Percentage Used|Unsafe|Media"
```

| Source of writes | Per node |
|---|---|
| Qwen restart without reuse | 27–29 GB |
| Qwen restart with reuse (2026-10-08) | 2–3 GB, mostly swap-out during the load |
| Qwen restart now | 40–180 MB |
| hourly DGX Dashboard update check (before our apt fix) | ~7 GB/day |
| journald write amplification (before the journal moved to RAM) | 1–3 GB/day |
| our idle total now | 0.1–0.35 GB/day (mostly other apps on rank 0) |

At these rates a 4 TB drive's rated endurance is many years away. The point is to avoid paying 30 GB for nothing on every restart. [system/README.md](../system/README.md) has the details.

## Logs worth keeping

- **The journal.** We keep it in RAM and archive it at shutdown ([system/](../system), with the trade-off). If you need logs after hard crashes, keep the DGX OS default, a persistent journal under `/var/log/journal`. We turned rsyslog off because it duplicated the same lines.
- **The server logs** (`$LOG_DIR/rank0.log`, `rank1.log`). The `Decode batch` lines include `accept len` and `gen throughput`, the quickest health signal you have.
- **`post_boot.log` and `ple_guard.log`**, a few lines per boot and per half hour.
- **Don't poll the server's HTTP API for liveness.** Our dashboard called `/v1/models` every 10 s and a deprecated info endpoint every 30 s, which made up three quarters of the server log. A TCP connect to the port is enough.

## Profiling production

`/start_profile` or a torch profiler run inside the server leaves several GB of heap in the scheduler until the next restart. Profile only when a restart is planned anyway.

## Track record

- Host uptime 24 days on 2026-11-27, since the 2026-11-02 firmware and OTA update. The current server process has run since 2026-11-22.
- Production configuration unchanged since 2026-10-15, except the GEMM plan rows (2026-11-08), the draft vocabulary (2026-11-12), the default temperature and the reasoning parser (2026-11-14). Each change went through the gates.
- Every reboot since 2026-10-20 was planned (OS updates) and shut down cleanly; the previous host uptime was 13 days. No OOM and no swap to disk. The PLE guard re-read the table once (2026-11-09).
