"""Run once per node after the server is healthy (scripts/post_boot.sh does this).

1. Drop the checkpoint's leftover page cache. The weights already live in GPU memory,
   and 30+ GB of checkpoint pages otherwise compete with the PLE table for page cache.
2. Read this node's PLE table twice. The second pass moves its pages to the active LRU
   list, so later reclaim takes other pages first.

Reads only, no SSD writes. Why: on GB10 the PLE gather faults pages in one 4 KiB
random read at a time; with the table only 7-12% cached, prefill of new text ran at
273-891 tok/s instead of about 3000 (docs/decisions.md).

usage: python3 -I ple_prewarm.py MODEL_DIR [PLE_GLOB]
       PLE_GLOB defaults to ~/.cache/sglang/ple/*/ple_table_*.bin
"""
import glob
import os
import sys
import time

model_dir = sys.argv[1]
ple_glob = sys.argv[2] if len(sys.argv) > 2 else "~/.cache/sglang/ple/*/ple_table_*.bin"

for f in glob.glob(os.path.join(os.path.expanduser(model_dir), "*.safetensors")):
    fd = os.open(f, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)

tables = glob.glob(os.path.expanduser(ple_glob))
if len(tables) != 1:
    sys.exit(f"expected one PLE table for this node, found {tables}")
for n in range(2):
    t0 = time.time()
    with open(tables[0], "rb", buffering=0) as fh:
        while fh.read(16 << 20):
            pass
    print(f"{os.uname().nodename}: PLE pass {n + 1} {time.time() - t0:.1f}s")
m = dict(line.split(":", 1) for line in open("/proc/meminfo"))
print("  MemFree", m["MemFree"].strip(), "| Active(file)", m["Active(file)"].strip())
