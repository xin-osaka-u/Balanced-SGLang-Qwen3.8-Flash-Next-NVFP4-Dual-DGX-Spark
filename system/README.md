# Host settings (DGX OS 7.x, both nodes)

Small, reversible changes. Each one is here because we measured a problem first.

| File | Install to | Why | Revert |
|---|---|---|---|
| `99-gb10-stability.conf` | `/etc/sysctl.d/`, then `sysctl --system` | Unified memory: keep 512 MB free for the kernel. During early bring-up the box hung when the model plus JIT compiles exhausted UMA. `swappiness=100` and `page-cluster=0` assume zram swap (next row); with disk swap only, use `swappiness=10`. | delete the file |
| `zram-generator.conf` | `/etc/systemd/` after `apt install systemd-zram-generator`; active from the next boot | 16 GB zstd swap in RAM at priority 100; `/swap.img` stays as a fallback at −1. Swap-outs no longer touch the SSD. One night of evaluations swapped out 5.6 GB, all of it into zram (1.2 GB compressed). | delete the file, reboot |
| `90-ssd-writeback.conf` | `/etc/sysctl.d/` | Batch dirty-page writeback (expire 300 s, flush every 60 s). Small appends from logs and CSVs otherwise rewrite the same metadata blocks in every 30 s window. Up to 5 min of unsynced data can be lost on power loss. | delete the file |
| `99-no-disk-pkgcache` | `/etc/apt/apt.conf.d/` | The DGX Dashboard checks for updates every hour (hardcoded). Each check rewrote ~126 MB of apt `pkgcache.bin`/`srcpkgcache.bin`, about **7 GB/day per node** of pure SSD wear. With this file the caches stay in memory: an 8-min window that included a check went from ~290 MB to 8–20 MB written. | delete the file |
| `journald-volatile.conf` + `journal-archive-on-shutdown.service` | `/etc/systemd/journald.conf.d/90-volatile.conf` and `/etc/systemd/system/`, then `systemctl enable journal-archive-on-shutdown` | **Optional, with a real trade-off.** Keeps the journal in RAM and copies it to `/var/log/journal` at a clean shutdown. See below. | delete both, `systemctl restart systemd-journald` |

Root filesystem mount options, in `/etc/fstab` on both nodes: `errors=remount-ro,noatime,commit=60`. Apply without a reboot with `sudo mount -o remount,noatime,commit=60 /`.
- `commit=60`: ext4 commits its journal every 60 s instead of every 5 s. Together with `90-ssd-writeback.conf`, this cut what the filesystem wrote for a given amount of application data. Before, 187 MB of data became 722 MB on disk over 34 h.
- `noatime`: one full `find / -xdev` walk under the default `relatime` rewrote the access time of about 86,000 directories, 100–250 MB per walk.

## The journal

We first measured why an idle box wrote GB per day. The answer was journald write amplification: any 30 s writeback window that contains even one log line writes about 2 MB, because the journal's index pages are spread over the whole file. 50 lines cost 6–7 MB. Every ssh login alone logs about 6 lines, and on our boxes WirePlumber also re-registered the Bluetooth audio endpoints on every login (14 more lines).

Three ways to deal with it, from least to most invasive:
1. **Find the chatty sources.** `journalctl --since -1h -o cat | sort | uniq -c | sort -rn | head`. For services that don't need debug output, add a drop-in with `LogLevelMax=notice`. On WirePlumber 0.4, `with-logind=false` in `~/.config/wireplumber/bluetooth.lua.d/51-no-seat-monitoring.lua` stopped the per-login re-registration. Keyboards, mice and Bluetooth audio still work.
2. **Reuse ssh connections** from the machine you work from (`ControlMaster auto`, `ControlPersist 10m`), so a burst of commands is one login, not dozens.
3. **Journal in RAM** (`journald-volatile.conf`). The trade-off: after a crash or power loss, that boot's journal is gone. Only a clean shutdown archives it. A kernel panic record still lands in `/var/lib/systemd/pstore`. We accepted this because the server logs live in their own files. If you need post-mortem logs after hard crashes, skip this step.

`SyncIntervalSec=` does not help. The kernel's 30 s dirty-page writeback, not journald's sync, decides when pages hit the disk. We also turned rsyslog off (`systemctl disable --now rsyslog.service syslog.socket`), because it wrote every line a second time to `/var/log/syslog`.

## Result

SSD writes per node, measured with `/proc/diskstats` and SMART:

| Period | Rank 0 | Rank 1 |
|---|---|---|
| 2026-10-08 → 10-16, before the journal and mount changes (SMART weekly average) | 10.5 GB/day | 6.9 GB/day |
| 2026-11-05 → 11-07, all changes in place | 150–340 MB/day | ~95 MB/day |

Rank 0 also runs our other household services. Its remaining writes are their databases plus kernel and ext4 metadata, about 5 GB a month in total. With that, wear is no longer something we track.

Measure yours with:

```bash
awk '$3=="nvme0n1"{print $10*512/1e6 " MB written since boot"}' /proc/diskstats
```

## Display memory (headless boxes)

The UEFI reserves 2 GB of memory for the display by default. Our nodes run headless, so we switched the reservation to Auto: the UEFI variable `NvidiaDispFrmSizeRequest` (vendor GUID `284e19b9-235f-4aab-ae4c-190456d1bd76`, one byte, 0 = Auto), followed by a reboot. `NvidiaDispFrmStatus` then reports Auto/512 MB, and `MemTotal` went from 127.60 to 129.17 GB on both nodes. Only do this if you are comfortable writing EFI variables; the BIOS setup screen is the other way.

## Firmware and OS updates

We install only what NVIDIA pushes through the official DGX OS OTA channel, and rarely. No off-channel drivers, kernels or CUDA. See [docs/operations.md](../docs/operations.md) for what we installed and what we held back.
