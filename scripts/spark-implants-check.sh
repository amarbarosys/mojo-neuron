#!/usr/bin/env bash
# Gate: BARO_IMPLANTS in mojo-baro serve/spark.mojo, on Metis (qwen3, 5 layers). One gpu-wait job, one engine process per
# prompt and arm (BARO_DUMP_LOGITS_DIR names rows by generated index, so a process holds one request). The 20 mtp-prompts
# go in as user turns of Metis's chat template (Metis ends the turn with <|im_end|>, so n = 16000 with stop <|im_end|>
# ends in about 100 tokens); every generated logits row is compared as bytes (sha256), ids as lists.
#  (1) arm, no file            == base (unmodified spark), batched prefill on
#  (2) arm, file + implants:0  == base with BARO_PREFILL_ROWS=0 (a loaded file turns batched prefill off, as engine.mojo)
#  (3) k=1 implant keyed on p01 (capture of x at layer L, real builder src/causal/implants): p01's gap
#      logit(right) - logit(wrong) at the first answer position rises by more than 1; the 19 other prompts stay byte-equal
#  (4) the same implant at tau 0.9999 still fires on p01 (the captured key is the hook's own x row, cos >= 0.9999)
#  (5) mutant build (-D BARO_IMP_MUTANT=1: the set runs one layer early) must FAIL check (3) on p01.
set -euo pipefail
cd "$(dirname "$0")/.."
MB=$HOME/Projects/mojo/mojo-baro; T=${BARO_TREE:-$MB}
BASE=${BASE:-$T/.work/spimp/spark-base}; ARM=${ARM:-$T/.work/spimp/spark-arm}; MUT=${MUT:-$T/.work/spimp/spark-mut}
PACK=${PACK:-$MB/.work/spark-metis/pack}; GGUF=${GGUF:-$MB/.work/proto2/metis-63m-proto2.gguf}; PY=${PY:-$MB/.venv/bin/python}
BUILDER=${BUILDER:-$PWD/.work/implants}; L=${LAYER:-4}; PR=${PROMPTS_DIR:-$MB/bench/mtp-prompts}
O=$PWD/.work/spark-implants-check; rm -rf "$O"; mkdir -p "$O/cap" "$O/req"
for b in "$BASE" "$ARM" "$MUT" "$BUILDER"; do [ -x "$b" ] || { echo "FAIL setup: no binary $b"; exit 1; }; done
sha256sum "$BASE" "$ARM" "$MUT" "$BUILDER" > "$O/binaries.sha"
"$PY" -I - "$PR" "$PACK/tokenizer.json" "$O/req" <<'PYEOF'
import sys, json, glob, os
from tokenizers import Tokenizer
pr, tj, out = sys.argv[1:4]; t = Tokenizer.from_file(tj)
S = "<|im_start|>system\nYou are Metis. Think in <think></think>, then answer.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
fs = sorted(glob.glob(f"{pr}/p*.txt"))
if len(fs) != 20: raise SystemExit(f"FAIL prompts: {len(fs)} files, want 20")
for f in fs:
    p = os.path.basename(f)[:-4]; ids = t.encode(S % open(f).read().strip()).ids
    r = {"id": 1, "prompt": ids, "n": 16000, "stop": [[8169]], "top_logprobs": 1}
    open(f"{out}/{p}.jsonl", "w").write(json.dumps(r) + "\n"); open(f"{out}/{p}.off", "w").write(json.dumps({**r, "implants": 0}) + "\n")
    if p.startswith("p01"):
        open(f"{out}/cap.req", "w").write(json.dumps({**r, "logits_topk": 20, "top_logprobs": 0}) + "\n"); open(f"{out}/p01.n", "w").write(str(len(ids)))
PYEOF
cat > "$O/job.sh" <<EOS
#!/usr/bin/env bash
set -euo pipefail
export PATH='$PATH' HOME='$HOME'
O='$O'; PACK='$PACK'
run() { # run NAME BIN PROMPT REQ [K=V ...]
  local n=\$1 b=\$2 p=\$3 r=\$4; shift 4; local d=\$O/\$n/\$p; mkdir -p \$d
  env BARO_SERVE=1 BARO_PACK=\$PACK BARO_DUMP_LOGITS_DIR=\$d "\$@" \$b < \$r > \$d/out.jsonl 2> \$d/err.txt || { echo "FAIL run \$n \$p: \$(tail -c 300 \$d/err.txt)"; exit 1; }
  (cd \$d && ls row-*.bin | sort -t- -k2 -n | xargs sha256sum > rows.sha && find . -name 'row-*.bin' ! -name row-0.bin -delete)
}
env BARO_SERVE=1 BARO_PACK=\$PACK BARO_CAPTURE=\$O/cap BARO_CAPTURE_LAYERS=$L '$ARM' < \$O/req/cap.req > \$O/cap.out 2> \$O/cap.err
'$PY' -I - \$O <<'PY2'
import sys, json
O = sys.argv[1]; n = int(open(f"{O}/req/p01.n").read())
tk = next(json.loads(l)["logits_topk"] for l in open(f"{O}/cap.out") if '"logits_topk"' in l)
w, r = tk[0], tk[1]
open(f"{O}/pairs.tsv", "w").write(f"{n - 1}\t{r['id']}\t{w['id']}\t{w['logit'] - r['logit']}\n"); open(f"{O}/target.json", "w").write(json.dumps({"right": r["id"], "wrong": w["id"]}))
PY2
'$BUILDER' '$GGUF' \$O/cap $L \$O/pairs.tsv \$O/k1.bin > \$O/build.log
'$BUILDER' '$GGUF' \$O/cap $L \$O/pairs.tsv \$O/k1t.bin tau=0.9999 >> \$O/build.log
for r in \$O/req/p*.jsonl; do
  p=\$(basename \$r .jsonl)
  run base '$BASE' \$p \$r
  run arm '$ARM' \$p \$r
  run base-nopf '$BASE' \$p \$r BARO_PREFILL_ROWS=0
  run off '$ARM' \$p \$O/req/\$p.off BARO_IMPLANTS=\$O/k1.bin
  run k1 '$ARM' \$p \$r BARO_IMPLANTS=\$O/k1.bin
done
r=\$(ls \$O/req/p01*.jsonl); p=\$(basename \$r .jsonl)
run k1t '$ARM' \$p \$r BARO_IMPLANTS=\$O/k1t.bin
run mut '$MUT' \$p \$r BARO_IMPLANTS=\$O/k1.bin
echo JOB-DONE > \$O/job.done
EOS
chmod +x "$O/job.sh"
echo "plan: 5 arms x 20 prompts + 3 runs, one process each (~1 s load + ~0.1 s decode)"
gpu-wait run --shared --vram 3 --mem 6 --timeout 1800 --label spark-implants-check -- "$O/job.sh" || true
[ -f "$O/job.done" ] || { echo "FAIL job: $(tail -c 400 "$O/cap.err" 2>/dev/null) $(ls -t "$O"/*/*/err.txt 2>/dev/null | head -1 | xargs tail -c 300 2>/dev/null)"; exit 1; }
grep -h "BARO_IMPLANTS:" "$O"/k1/*/out.jsonl | sort -u
"$PY" -I - "$O" <<'PYEOF'
import sys, json, os, glob
import numpy as np
O = sys.argv[1]; tg = json.load(open(f"{O}/target.json"))
def arm(n, p):
    d = f"{O}/{n}/{p}"; ids = [json.loads(l)["tok"] for l in open(f"{d}/out.jsonl") if l.startswith('{"id":') and '"tok"' in l]
    if not ids: raise SystemExit(f"FAIL {n} {p}: no tokens")
    return ids, [l.split()[0] for l in open(f"{d}/rows.sha")], np.fromfile(f"{d}/row-0.bin", dtype=np.float32)
ps = sorted(os.path.basename(d) for d in glob.glob(f"{O}/base/p*")); p01 = ps[0]
if len(ps) != 20: raise SystemExit(f"FAIL prompts: {len(ps)} ran")
gen = []
for p in ps:
    b, a, bn, off, k1 = (arm(n, p) for n in ("base", "arm", "base-nopf", "off", "k1"))
    gen.append(len(b[0]))
    if len(b[1]) != len(b[0]): raise SystemExit(f"FAIL rows: {p} has {len(b[1])} logits rows for {len(b[0])} tokens")
    if b[:2] != a[:2]: raise SystemExit(f"FAIL (1) no file: {p} ids or logits rows differ from the unmodified spark")
    if bn[:2] != off[:2]: raise SystemExit(f'FAIL (2) "implants":0: {p} differs from the unmodified spark at BARO_PREFILL_ROWS=0')
    if p != p01 and k1[:2] != bn[:2]: raise SystemExit(f"FAIL (3) specificity: the p01 implant moved {p}")
gap = lambda row: float(row[tg["right"]] - row[tg["wrong"]])
g0 = gap(arm("base-nopf", p01)[2]); res = {n: gap(arm(n, p01)[2]) - g0 for n in ("k1", "k1t", "mut")}
print(f"prompts 20, generated tokens min {min(gen)} max {max(gen)} total {sum(gen)}; p01 gap right-wrong {g0:+.3f}, change: k1 {res['k1']:+.3f}, tau 0.9999 {res['k1t']:+.3f}, mutant {res['mut']:+.3f}")
if res["k1"] <= 1.0: raise SystemExit(f"FAIL (3) implant: p01 gap rose by only {res['k1']:+.3f}")
if res["k1t"] <= 1.0: raise SystemExit(f"FAIL (4) key: at tau 0.9999 the implant moved p01 by only {res['k1t']:+.3f}")
if res["mut"] > 1.0: raise SystemExit(f"FAIL (5) mutant: the one-layer-early hook still moved p01 by {res['mut']:+.3f}; the gate cannot see the layer")
PYEOF
echo "PASS spark-implants-check: no file and implants:0 byte-equal to the unmodified spark on 20 prompts, the k=1 implant moves only its prompt, key cos >= 0.9999, mutant caught"
