"""Build a reduced ("hot") draft vocabulary for NEXTN/MTP: --speculative-token-map.

The MTP draft head multiplies by the full lm_head (248k rows) on every draft step.
Restricting it to the tokens you actually generate makes each draft step cheaper
without changing what the target model accepts: the target still verifies every
token, so output quality is unaffected. A token outside the table simply cannot
be drafted (that step falls back to the target's own token).

score(token) = sum of wordfreq frequencies of the words it appears in (zh, ja, en)
             + structural tokens (digits, JSON punctuation, whitespace)
             + optional: your own corpus (--corpus), weighted heavily
             + optional: code and docs already on the box (--code), same weight
Special tokens are always kept. Under TP the lm_head is vocab-sharded, so we keep
the top PER_RANK ids inside each rank's shard; that keeps the shards balanced
(no padding) and the sliced draft head the same size on every rank.

Our production table (since 2026-11-12) is wordfreq + a private traffic corpus +
--code. Without --code, 17-30% of the tokens in code output fell outside the
table; adding it sped up Python/TypeScript output by about 20% with prose and
JSON unchanged (docs/decisions.md). --code reads open-source files that ship with
Ubuntu (Python stdlib and dist-packages, JS, shell, C headers, READMEs, JSON/YAML),
so the result drifts by a few ids after package upgrades. --docs-glob adds more
Markdown (we also used SGLang's docs/ tree). Measure acceptance length on your
own prompts before and after.

usage: python build_hot_tokens.py --tokenizer MODEL/tokenizer.json --out hot.pt
         [--per-rank 32768] [--tp 2] [--lm-head-rows 248320] [--corpus my.txt]
         [--code [--docs-glob 'path/to/docs/**/*.md']]
"""
import argparse
import collections
import glob
import json
import zlib

import torch
from tokenizers import Tokenizer
from wordfreq import get_frequency_dict

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per-rank", type=int, default=32768)
ap.add_argument("--tp", type=int, default=2)
ap.add_argument("--lm-head-rows", type=int, default=248320,
                help="lm_head rows in the checkpoint (text_config.vocab_size, padded)")
ap.add_argument("--corpus", help="optional text file of your own prompts/outputs")
ap.add_argument("--corpus-weight", type=float, default=5.0)
ap.add_argument("--code", action="store_true",
                help="add a code/docs corpus from files that ship with Ubuntu (see above)")
ap.add_argument("--code-weight", type=float, default=5.0)
ap.add_argument("--docs-glob", action="append", default=[],
                help="extra Markdown/doc files for --code (repeatable glob)")
a = ap.parse_args()

tok = Tokenizer.from_file(a.tokenizer)
V = tok.get_vocab_size(with_added_tokens=True)
specials = [t["id"] for t in json.load(open(a.tokenizer))["added_tokens"]]
PART = a.lm_head_rows // a.tp
score = collections.defaultdict(float)


def add_words(lang, n, variants):
    d = get_frequency_dict(lang)
    for w, f in sorted(d.items(), key=lambda kv: -kv[1])[:n]:
        for v in variants(w):
            for i in tok.encode(v, add_special_tokens=False).ids:
                score[i] += f


add_words("zh", 150000, lambda w: [w])
add_words("ja", 150000, lambda w: [w])
add_words("en", 100000, lambda w: [w, " " + w, " " + w.capitalize()])

if a.corpus:
    cnt = collections.Counter(
        tok.encode(open(a.corpus, errors="ignore").read(), add_special_tokens=False).ids)
    tot = sum(cnt.values()) or 1
    for i, c in cnt.items():
        score[i] += a.corpus_weight * c / tot

structural = list("0123456789{}[]:,\"'()<>=+-*/\\|_#@%&!?;.\n\t ") + \
    [" " * k for k in (2, 4, 8)] + ["\n\n", "```", "json", "```json"]
for s in structural:
    for i in tok.encode(s, add_special_tokens=False).ids:
        score[i] += 1.0
for i in specials:
    score[i] += 100.0


def files(pats, cap):
    out = []
    for p in pats:
        out += glob.glob(p, recursive=True)
    return sorted(set(out))[:cap]


def read(fs, cap):
    text = ""
    for f in fs:
        try:
            s = open(f, errors="ignore").read()
        except Exception:
            continue
        if "\x00" in s[:2000]:  # binary
            continue
        text += s[:60000] + "\n"
        if len(text) > cap:
            break
    return text[:cap]


if a.code:
    groups = {
        "python": files(["/usr/lib/python3/dist-packages/**/*.py", "/usr/lib/python3.12/**/*.py"], 4000),
        "js/ts": files(["/usr/share/**/*.js", "/usr/lib/node_modules/**/*.js",
                        "/usr/lib/node_modules/**/*.ts"], 1500),
        "shell": files(["/usr/bin/*.sh", "/etc/init.d/*", "/usr/share/**/*.sh"], 800),
        "c/c++": files(["/usr/include/**/*.h", "/usr/include/**/*.hpp"], 2500),
        "markdown/docs": files(a.docs_glob + ["/usr/share/doc/**/README*"], 600),
        "json/yaml/toml": files(["/usr/share/**/*.json", "/etc/**/*.yaml", "/etc/**/*.yml",
                                 "/usr/lib/python3/dist-packages/**/*.toml"], 800),
    }
    code = collections.Counter()
    for g, fs in groups.items():
        # Half of the files by path hash; we kept the other half as a held-out check.
        ids = tok.encode(read([f for f in fs if zlib.crc32(f.encode()) % 2 == 0], 1_500_000),
                         add_special_tokens=False).ids
        code.update(ids)
        print(f"code corpus {g}: {len(fs)} files, {len(ids)} tokens")
    ctot = sum(code.values()) or 1
    for i, c in code.items():
        score[i] += a.code_weight * c / ctot

hot = []
for r in range(a.tp):
    lo, hi = r * PART, min((r + 1) * PART, V)
    cand = sorted(range(lo, hi), key=lambda i: -score.get(i, 0.0))
    keep = sorted(cand[: a.per_rank])
    print(f"rank {r}: ids {lo}-{hi - 1}, kept {len(keep)}, "
          f"with nonzero score {sum(1 for i in keep if score.get(i, 0) > 0)}")
    hot += keep
torch.save(hot, a.out)
print("saved", a.out, len(hot))
