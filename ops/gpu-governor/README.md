# gpu-governor: dynamic GPU clock cap for the dual DGX Spark (GB10) SGLang cluster

Status: **running in production on both nodes since 2026-10-09**, with `GOV_IDLE_CLOCKS=210,1000`
and `GOV_ACTIVE_CLOCKS=300,2200`. Deploy in dry-run mode first (the env files ship with
`GOV_DRY_RUN=1` and no active cap). Our node names below are `spark1` (master, rank 0) and `spark2`
(worker, rank 1); addresses are the direct-link IPs.

## What it does
- Model stays loaded, SGLang untouched. Only `nvidia-smi -lgc/-rgc` moves.
- Idle (no GPU activity for `GOV_IDLE_AFTER_S`, default 300 s) -> `-lgc GOV_IDLE_CLOCKS` (default `210,1000`).
- Any activity (`utilization.gpu >= 5 %`, or `POST /wake`) -> `-rgc` immediately. Optional thermal cap
  while active via `GOV_ACTIVE_CLOCKS=300,2200` (leave empty unless the cap benchmark says it pays).
- Hysteresis: release is instant, re-cap only after a full idle period; the cap is applied once, not every poll.
- Master (spark1) decides and pushes the mode to the worker (spark2) every 2 s; both nodes switch together.
- Fail-safe: SIGTERM/exception/`nvidia-smi` failures/worker losing the master for 90 s -> `-rgc`.
  The unit also has `ExecStopPost=nvidia-smi -rgc`.
- Self-check / latch detector: when active and busy (util >= 50 % for 3 samples) the clock must reach
  `GOV_BUSY_MIN_CLOCK_MHZ` (1500), else ALARM in the journal, `/status`, `/health` (503) and `GOV_ALERT_CMD`.
  A latched GB10 (spark2 on 2026-10-06: 611 MHz, 5.5 W) trips this. The first version checked power
  (`GOV_POWER_OK_W=30`) and false-alarmed on normal decode, which draws only about 14 W; the power
  check is now off by default (`0`).
- Logs to `/var/log/gpu-governor/samples.csv` (rotated, 20 MB x 5): mode, clock, power, temp, util,
  pstate, event reasons, idle seconds, alarm. Since 2026-10-26 a row is written only when something
  changed (mode, alarm, pstate, event reasons, or clock/power/util/temp beyond a threshold), plus a
  heartbeat row every `GOV_CSV_HEARTBEAT_S` (300 s). An idle day is about 290 rows instead of about 8,000.
  Every append rewrote a 4 KiB page, so the old every-10-s log cost about 10 MB/day of SSD writes per node.
  `GOV_CSV_HEARTBEAT_S=0` restores the old behaviour.
- `GOV_DRY_RUN=1` observes and logs decisions without touching clocks (the env files ship with it on).

## Files
| file | purpose |
|---|---|
| `gpu_governor.py` | the service, stdlib only, both roles |
| `rust/` | Rust port of the same service (see [Rust port](#rust-port) below) |
| `gpu-governor.service` | systemd unit (root, `/opt/gpu-governor`, `/etc/gpu-governor.env`) |
| `gpu-governor.rust.conf` | systemd drop-in that runs the Rust binary instead of the Python script |
| `gpu-governor.env.master/.worker` | per-node config; set the same `GOV_TOKEN` on both |
| `install.sh` | `sudo ./install.sh master|worker [--start] [--rust BIN \| --python]` on each node; idempotent |
| `step0_idle_cap_test.sh` | step 0: idle power/temp uncapped vs capped, one node, needs sudo |
| `cap_bench.sh` | throughput/TTFT/temp under active caps on both nodes, uses `run_window.sh` |
| `test_governor.py` | offline state-machine test (`python3 test_governor.py` -> `ALL OK`) |
| `test_csv_rows.py` | offline test of the change-driven CSV (`python3 test_csv_rows.py` -> `OK`) |
| `dry/` | 2026-10-08 dry-run logs from both nodes |

## HTTP (bind to the 192.168.200.x link only)
- `GET /status` JSON (mode, sample, peers, alarm); `GET /health` 200/503. The Rust port adds `gpu`:
  memory utilization, SM clock and its maximum, power limit (null on GB10) and the GPU processes
  (pid, argv[0], MiB; refreshed every 10 s), so a dashboard can show the GPU without running `nvidia-smi`.
  The master's `/status` carries each peer's `gpu` too.
- `POST /wake` (master; header `X-Gov-Token`) releases clocks and resets the idle timer. A proxy can call
  it before forwarding a request to hide the ramp-up.
- `POST /state` (worker; only from `GOV_MASTER`'s IP) is the heartbeat the master sends.

## Order of operations after maintenance
0. Both nodes: `sudo ./step0_idle_cap_test.sh` with no traffic. Capped idle must draw less power / run
   cooler than uncapped idle. If not, stop here and find what keeps P0.
1. `./cap_bench.sh "none 2200 1800"` from spark1 (both nodes capped together): decode tok/s, TTFT, peak temp.
   Decide `GOV_ACTIVE_CLOCKS` and confirm `GOV_IDLE_CLOCKS` is accepted by the driver. Our result is below.
2. Install with `GOV_DRY_RUN=1` on both, watch `/status` and the CSV through at least one of your regular traffic cycles.
3. Flip `GOV_DRY_RUN=0`, `systemctl restart gpu-governor` on both. Check a request after >5 min idle:
   `/status` goes idle -> active, TTFT acceptable, power rises under load (no ALARM).

## Cap benchmark (2026-10-09, both nodes capped together, fixed 3/1/4 drafts, one boot)
| Active cap | Short JSON | CN prose | JP prose | GPU power while decoding (rank 0 / rank 1) | Peak temp |
|---|---|---|---|---|---|
| none | 78.4 tok/s | 41.7 | 41.7 | 19.1 / 24.0 W | 63 / 62 °C |
| 2200 MHz | 75.5 | 40.1 | 39.7 | 12.5 / 12.7 W | 61 / 56 °C |
| 1800 MHz | 74.8 | 37.3 | 37.6 | 9.6 / 9.8 W | 58 / 53 °C |

We chose 2200: about 4% slower for about 40% less GPU power under decode. Prose numbers vary by a few
percent between runs, so treat the speed column as approximate. Use the wrapper without the torch
profiler for this benchmark: a profiler run left several GB of heap in the SGLang scheduler until restart.

## Known traffic pattern (2026-10-08 master log, 20 h)
126 prefills; median gap 18 s inside bursts, p90 25 min; ~83 % of the day is idle gaps longer than 5 min,
with an hourly request around :51. So the cap would be on ~16 h/day and released about once an hour.

## Rust port
`rust/` is a line-by-line port of `gpu_governor.py`: same `GOV_*` variables, HTTP API, master/worker
protocol, CSV columns and fail-safes. A Rust master works with a Python worker and the reverse, so the
nodes can be switched one at a time.

**Why:** the Python version starts a `nvidia-smi` process every 2 s. Over 4.9 days that cost
5,300 s of CPU per node, about 1.25% of a core, around the clock. The Rust port reads the same six fields
through NVML (`libnvidia-ml.so.1`, opened at runtime), which takes about 20 µs instead of about 28 ms
per sample. Clock changes (`-lgc`/`-rgc`) happen a few times an hour and still go through `nvidia-smi`,
so the path that touches the hardware is unchanged.

**Measured on spark1/spark2 (2026-12-11, dry run next to the Python service):**
| | Python | Rust |
|---|---|---|
| CPU, steady state | 1.25% of a core | 0.02–0.03% of a core |
| Memory (RSS) | 23 MB | 21 MB |
| One sample | ~28 ms (`nvidia-smi` process) | ~20 µs (NVML) |

The memory does not drop: the Rust process itself is 2.4 MB, and NVML initialisation on GB10 maps
`libcuda` and about 13.5 MB of driver memory. With `GOV_SAMPLER=smi` the process stays at 2.4 MB, but
then it pays the `nvidia-smi` CPU cost again. The gain is CPU, not memory.

Through a real request (08:57:41) the dry-run instances switched active and back to idle in the same
second as the Python service, on both nodes.

NVML and `nvidia-smi` agreed on every field (clock, power to 0.01 W, temperature, utilization, pstate,
event reasons) in side-by-side samples: `gpu-governor sample 5 1` prints both.

**Differences from the Python version:**
- Sampling through NVML. `GOV_SAMPLER=auto` (default) falls back to `nvidia-smi` if the library cannot be
  loaded; `nvml` refuses to start without it; `smi` always uses `nvidia-smi`. `GOV_NVML_LIB` overrides
  the library path.
- `/status` adds `impl`, `version` and `sampler`.
- Every rotated CSV file starts with the header (the Python version wrote it only into the first file).
  Rotation also survives a log file that was removed by hand.
- `GOV_DRY_RUN` is case-insensitive (`False` means off; in Python it meant on).
- Clock changes from the poll loop and the HTTP thread are serialised. The idle cap is re-checked
  once that lock is held, so a `/wake` that lands at the same moment is not overridden.
- A sample that hangs in the driver gives up after 10 s, the same limit `nvidia-smi` had, so the
  watchdog and the master's decisions keep running. One failing field reads as unknown, as in
  `nvidia-smi`, instead of failing the whole sample.
- HTTP: one thread per connection with 5 s socket timeouts and size limits, and the accept loop
  keeps going after errors. A stalled client cannot hold up `/status` or the master's heartbeat.
- Fixed in the port, still present in `gpu_governor.py`:
  - A latched GPU re-ran `GOV_ALERT_CMD` every poll, because the alarm text carries live numbers.
    Alarms are now compared without their numbers, so `GOV_ALARM_REPEAT_S` applies.
  - During shutdown, a late heartbeat or `/wake` could cap the clocks again after the final release.
    Only `ExecStopPost` undid it. Mode changes are now refused once shutdown starts.

**Build** on any machine with Rust and `cargo-zigbuild` (the Sparks have no Rust toolchain):
```bash
cd rust
cargo test                     # ports of test_governor.py and test_csv_rows.py, same numbers
cargo zigbuild --release --target aarch64-unknown-linux-gnu.2.35
# -> target/aarch64-unknown-linux-gnu/release/gpu-governor (about 0.9 MB)
```
Use the glibc target, not musl: NVML is loaded with `dlopen`, which a static musl binary cannot do.

**Switch a node** (worker first, then master; both roles interoperate across implementations):
```bash
sudo ./install.sh worker --rust ./gpu-governor && sudo systemctl restart gpu-governor
curl -s http://192.168.200.2:9870/status   # "impl": "rust", "sampler": "nvml (driver ...)"
```
**Roll back:** `sudo ./install.sh worker --python && sudo systemctl restart gpu-governor`.

To compare before switching, run the binary as your own user with `GOV_DRY_RUN=1`, another port
(`GOV_LISTEN=...:9871`, `GOV_PEERS=...:9871`), a separate token and its own `GOV_LOG_CSV`, for example
with `systemd-run --user --unit=gov-rs-dry --setenv=...`. It never touches clocks in dry run.

## Dry-run result (2026-10-08 21:39, no clocks touched)
Master on spark1 with `GOV_IDLE_AFTER_S=20`, worker on spark2: idle after 20 s on both, `/wake` released
both within one poll, wrong token refused, shutdown pushed release to the worker. (Dry-run logs not included.)
