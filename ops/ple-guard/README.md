# PLE residency guard (optional)

Prefill speed on this model depends on the PLE table being in page cache: every prompt token gathers rows from the 23.8 GiB per-rank table, and on GB10 a missing page is a 4 KiB random read that the GPU waits for. `scripts/post_boot.sh` reads the table in after each start ([tools/ple/ple_prewarm.py](../../tools/ple/ple_prewarm.py)). This guard checks every 30 minutes that it is still there.

- `ple_guard.py` runs `mincore()` on one node's table. Below 97% resident, it streams the file back in. Reads only.
- `ple_guard.sh` runs it on rank 0 and, over ssh, on rank 1. It skips while the server is not healthy.
- `ple-guard.service` / `ple-guard.timer` are systemd **user** units: first run 15 min after boot, then every 30 min.

Install on rank 0:

```bash
mkdir -p ~/.config/systemd/user ~/qwen-logs
cp ops/ple-guard/ple-guard.{service,timer} ~/.config/systemd/user/
chmod +x ops/ple-guard/ple_guard.sh
systemctl --user daemon-reload && systemctl --user enable --now ple-guard.timer
loginctl enable-linger "$USER"     # so user timers run without a login session
```

**Has it ever fired?** Once in about 4,000 runs since 2026-10-15. On 2026-11-09 rank 0 dropped to 96.6%; we did not look into why. The re-read took 3 s, and the table stayed at 97.4–97.5% for the rest of that day. Every other run logged 99–100% on both nodes. With `SGLANG_QWEN4_PLE_FILE_POPULATE=1` (patch 0010), the server maps the whole table. With zram swap and `vm.swappiness=100` ([system/](../../system)), the kernel compresses cold anonymous pages before it drops file cache. We keep the guard as a cheap alarm: a line below 97% means something else on the box is competing for memory.
