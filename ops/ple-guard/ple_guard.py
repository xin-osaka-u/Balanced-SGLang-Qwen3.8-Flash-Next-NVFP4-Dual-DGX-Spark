"""PLE page-cache residency guard for one node.

mincore() the PLE table; if less than THRESHOLD percent is in page cache, stream the
file back in (reads only). Prints one line either way.

usage: python3 -I ple_guard.py [THRESHOLD=97] [PLE_GLOB]
       PLE_GLOB defaults to ~/.cache/sglang/ple/*/ple_table_*.bin
"""
import ctypes
import glob
import os
import sys
import time

TH = float(sys.argv[1]) if len(sys.argv) > 1 else 97.0
PLE_GLOB = sys.argv[2] if len(sys.argv) > 2 else "~/.cache/sglang/ple/*/ple_table_*.bin"

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_long]
PROT_READ, MAP_SHARED, PAGE = 1, 1, 4096

tables = glob.glob(os.path.expanduser(PLE_GLOB))
if len(tables) != 1:
    sys.exit(f"expected one PLE table for this node, found {tables}")
fd = os.open(tables[0], os.O_RDONLY)
size = os.fstat(fd).st_size
addr = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
npages = (size + PAGE - 1) // PAGE
vec = (ctypes.c_ubyte * npages)()


def resident():
    if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec) != 0:
        raise OSError(ctypes.get_errno(), "mincore")
    return 100.0 * sum(1 for v in vec if v & 1) / npages


pct = resident()
mem = dict(line.split(":", 1) for line in open("/proc/meminfo"))
msg = f"{os.uname().nodename} resident {pct:.1f}% MemFree {int(mem['MemFree'].split()[0]) // 1024} MB"
if pct < TH:
    t0, off = time.time(), 0
    buf = memoryview(bytearray(16 << 20))
    while off < size:
        n = os.preadv(fd, [buf], off)
        if n <= 0:
            break
        off += n
    msg += f" -> re-read in {time.time() - t0:.0f}s, now {resident():.1f}%"
print(msg)
