"""Fresh-text prefill probe.

For each text file: time the first read (cold: the prefix cache has never seen it)
and a re-read with a changed opening (warm: same text, no prefix hit either). Also
reports NVMe reads, disk busy time and scheduler major faults on every node, so you
can tell whether prefill waits on PLE page faults.

Use real text in your languages (encyclopedia articles work well). Random characters
underestimate the problem: in our runs they were only about 40% slower, while real
Chinese/Japanese text was 3-10x slower before the PLE table was resident.

usage: python3 prefill_probe.py TAG FILE [FILE ...]
env:   BASE_URL (http://127.0.0.1:8000), MODEL (qwen3.8-flash-next),
       HOSTS ("local spark2": "local" runs on this box, other names over ssh),
       NVME (nvme0n1)
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8000")
MODEL = os.environ.get("MODEL", "qwen3.8-flash-next")
HOSTS = os.environ.get("HOSTS", "local spark2").split()
NVME = os.environ.get("NVME", "nvme0n1")
tag, files = sys.argv[1], sys.argv[2:]

CMD = (f"pid=$(pgrep -f 'sglang::schedule[r]' | head -1); "
       f"awk '{{print $3, $10}}' /sys/block/{NVME}/stat; awk '{{print $12}}' /proc/$pid/stat")


def stat(host):
    argv = ["bash", "-c", CMD] if host == "local" else ["ssh", host, CMD]
    out = subprocess.run(argv, capture_output=True, text=True).stdout.split()
    return int(out[0]), int(out[1]), int(out[2])  # sectors read, ms busy, majflt


def ask(text, prefix):
    msg = prefix + "下面是一篇文章，请只回答文章的主题是什么，一个词：\n\n" + text
    body = {"model": MODEL, "messages": [{"role": "user", "content": msg}], "max_tokens": 1,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    return d["usage"]["prompt_tokens"], time.time() - t0


for f in files:
    text = open(f, encoding="utf-8").read()[:30000]
    name = os.path.basename(f).rsplit(".", 1)[0]
    for phase, prefix in (("cold", ""), ("warm", "（第二次）")):
        before = [stat(h) for h in HOSTS]
        ntok, dt = ask(text, prefix)
        after = [stat(h) for h in HOSTS]
        io = " | ".join(f"{h}: {(a[0] - b[0]) * 512 / 2**20:.0f} MB read, busy {(a[1] - b[1]) / 1000:.1f}s, "
                        f"majflt {a[2] - b[2]}" for h, b, a in zip(HOSTS, before, after))
        print(f"[{tag} {name} {phase}] {ntok} tok {dt:.1f}s {ntok / dt:.0f} tok/s | {io}", flush=True)
