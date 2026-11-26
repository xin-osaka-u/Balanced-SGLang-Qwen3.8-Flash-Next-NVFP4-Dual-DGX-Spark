"""Post-boot sanity check: three deterministic prompts with known answers.

Waits up to 30 min for /health, then asks the three questions with thinking off and
T=0. Pass -> one log line and the marker file is removed. Fail, or not healthy in
time -> log lines and a marker file you can alert on.

Why: on 2026-10-15 a loader change left one scale tensor at its init value. The
server booted cleanly, reported healthy and produced garbage. A health check does not
catch that; three known answers do (patch 0012 now also fails such a boot).

usage: python3 -I boot_sanity.py [TAG]
env:   BASE_URL (http://127.0.0.1:8000), MODEL (qwen3.8-flash-next),
       MARKER (./BOOT_SANITY_FAILED)
"""
import datetime
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8000")
MODEL = os.environ.get("MODEL", "qwen3.8-flash-next")
MARKER = os.environ.get("MARKER", "BOOT_SANITY_FAILED")
CHECKS = [  # (prompt, substrings the answer must contain)
    ("12+30等于多少？只回答数字。", ["42"]),
    ("请原样重复下面这句话，不要添加任何内容：今天天气很好，我们去公园散步。", ["今天天气很好"]),
    ("把下面的信息整理成JSON，只输出JSON：姓名张三，年龄30。", ["张三", "30"]),
]


def log(msg):
    print(f"{datetime.datetime.now():%F %T} {msg}", flush=True)


def healthy():
    try:
        return urllib.request.urlopen(BASE + "/health", timeout=5).status == 200
    except Exception:
        return False


def ask(prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=120))
    return d["choices"][0]["message"]["content"], d["usage"]["completion_tokens"], time.time() - t0


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "boot"
    log(f"[{tag}] waiting for health")
    for _ in range(180):
        if healthy():
            break
        time.sleep(10)
    else:
        log(f"[{tag}] NOT HEALTHY after 30 min")
        open(MARKER, "w").write("not healthy\n")
        return 2
    time.sleep(5)
    fails, toks, secs = [], 0, 0.0
    for prompt, need in CHECKS:
        try:
            text, n, dt = ask(prompt)
            toks, secs = toks + n, secs + dt
            missing = [s for s in need if s not in text]
            log(f"[{tag}] {'ok  ' if not missing else 'FAIL'} {prompt[:18]}… -> {text[:60]!r} ({n} tok, {dt:.1f}s)")
            if missing:
                fails.append(f"{prompt[:12]}… missing {missing}: {text[:40]!r}")
        except Exception as exc:
            log(f"[{tag}] FAIL {prompt[:18]}… error {exc}")
            fails.append(f"{prompt[:12]}… request failed: {exc}")
    if fails:
        open(MARKER, "w").write("\n".join(fails) + "\n")
        log(f"[{tag}] SANITY FAILED {len(fails)}/{len(CHECKS)}: " + " | ".join(fails))
        return 1
    try:
        os.remove(MARKER)
    except FileNotFoundError:
        pass
    log(f"[{tag}] SANITY OK {len(CHECKS)}/{len(CHECKS)}, {toks / secs if secs else 0:.0f} tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
