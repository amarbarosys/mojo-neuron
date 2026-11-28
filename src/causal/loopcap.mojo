"""Loopcap: capture and contrast of decision positions on a CPU forward (lane metis-surgery, docs/prereg-metis-surgery.md).

loopcap cap MODEL.gguf ROWS.tsv OUT    ROWS lines `label<TAB>pos<TAB>id,id,...` (lines of one sequence adjacent, same ids):
    one CPU forward (mneuron.fwd) per sequence; per row, at position pos, writes every layer's FFN activation
    silu(gate) * up (NL x ffn) then the residual after each block (NL x h) as f32 to OUT.f32, labels to OUT.lab.
loopcap rank MODEL.gguf OUT A B         contrast of label A against label B over OUT.f32: per neuron Cohen's d
    (mean_A - mean_B) / pooled sd -> OUT.rank.tsv (layer, neuron, d, mean_A, mean_B; by |d| descending); per layer the
    residual difference of means mean_A - mean_B -> OUT.dir<L>.f32 (h floats, a steering vector); and a probe check:
    the direction fit on even sequences scores the odd ones (AUROC of A over B), printed per layer.
loopcap uvec MODEL.gguf ID SCALE OUT.f32  SCALE * unit(output_norm * U[ID]) (f32[h]): an implant value / surgery add vec.
"""
from std.sys import argv
from std.builtin.sort import sort
from std.math import sqrt
from std.memory import bitcast
from std.time import perf_counter_ns
from ggufx.model import Gguf
from mneuron.ggio import tensor, load_rows, kv_f32
from mneuron.fwd import forward, rmsnorm
from mneuron.store import read_text
from mneuron.rlog import Rlog
from probe.lie_eval import auroc


def put_f32(mut b: List[UInt8], v: Float32):
    var bits = bitcast[DType.uint32](v)
    for k in range(4):
        b.append(UInt8((bits >> UInt32(8 * k)) & 255))


def get_f32(b: List[UInt8], i: Int) -> Float32:
    var u = UInt32(b[4 * i]) | (UInt32(b[4 * i + 1]) << 8) | (UInt32(b[4 * i + 2]) << 16) | (UInt32(b[4 * i + 3]) << 24)
    return bitcast[DType.float32](u)


def dims(g: Gguf) raises -> Tuple[Int, Int, Int]:
    var nl = 0
    while tensor(g, "blk." + String(nl) + ".ffn_down.weight") >= 0:
        nl += 1
    var h = g.tensors[tensor(g, "token_embd.weight")].dims[0]
    var ffn = g.tensors[tensor(g, "blk.0.ffn_gate.weight")].dims[1]
    return (nl, ffn, h)


def cap(a: List[String]) raises:
    var g = Gguf(a[2])
    var d = dims(g)
    var nl = d[0]
    var ffn = d[1]
    var h = d[2]
    var layers = List[Int]()
    for l in range(nl):
        layers.append(l)
    var lines = List[String]()
    for l in read_text(a[3]).split("\n"):
        if l.byte_length() > 0:
            lines.append(String(l))
    var oi = tensor(g, "output.weight")
    var U = load_rows(g, oi if oi >= 0 else tensor(g, "token_embd.weight"), 0, g.tensors[tensor(g, "token_embd.weight")].dims[1])
    var gam = load_rows(g, tensor(g, "output_norm.weight"), 0, 1)
    var eps = kv_f32(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6)
    var nv = len(U) // h
    var agree = 0
    var nexp = 0
    var ob = List[UInt8]()
    var lab = String()
    var i = 0
    var nseq = 0
    while i < len(lines):
        var p = lines[i].split("\t")
        if len(p) != 3 and len(p) != 4:
            raise Error("ROWS line needs label, pos, ids [, next id]: line " + String(i + 1))
        var key = String(p[2])
        var j = i
        var maxp = 0
        while j < len(lines) and String(lines[j].split("\t")[2]) == key:
            maxp = max(maxp, Int(String(lines[j].split("\t")[1])))
            j += 1
        var ids = List[Int]()
        for x in key.split(","):
            ids.append(Int(String(x)))
        if maxp >= len(ids):
            raise Error("pos " + String(maxp) + " past the sequence (" + String(len(ids)) + " ids), line " + String(i + 1))
        var cut = List[Int]()
        for t in range(maxp + 1):
            cut.append(ids[t])
        var r = forward(g, cut, layers, layers)
        for k in range(i, j):
            var q = lines[k].split("\t")
            var t = Int(String(q[1]))
            for l in range(nl):
                for n in range(ffn):
                    put_f32(ob, r[0][l][t * ffn + n])
            for l in range(nl):
                for n in range(h):
                    put_f32(ob, r[1][l][t * h + n])
            lab += String(q[0]) + "\t" + String(nseq) + "\n"
            if len(q) == 4:  # parity: argmax of U . rmsnorm(final residual) against the engine's next token
                var rr = List[Float32](length=h, fill=0)
                for n in range(h):
                    rr[n] = r[1][nl - 1][t * h + n]
                var xn = rmsnorm(rr, gam, 1, h, eps)
                var best = 0
                var bv = Float32.MIN
                for v in range(nv):
                    var s: Float32 = 0
                    for n in range(h):
                        s += U[v * h + n] * xn[n]
                    if s > bv:
                        bv = s
                        best = v
                nexp += 1
                agree += 1 if best == Int(String(q[3])) else 0
        nseq += 1
        i = j
    with open(a[4] + ".f32", "w") as f:
        f.write_bytes(ob)
    with open(a[4] + ".lab", "w") as f:
        f.write(lab)
    print("loopcap cap: rows=" + String(len(lines)) + " seqs=" + String(nseq) + " record=" + String(nl * (ffn + h)) + " f32 parity=" + String(agree) + "/" + String(nexp))


def rank(a: List[String]) raises:
    var g = Gguf(a[2])
    var d = dims(g)
    var nl = d[0]
    var ffn = d[1]
    var h = d[2]
    var rec = nl * (ffn + h)
    var A = a[4]
    var B = a[5]
    var b = open(a[3] + ".f32", "r").read_bytes()
    var labs = List[String]()
    var seqs = List[Int]()
    for l in read_text(a[3] + ".lab").split("\n"):
        if l.byte_length() > 0:
            var p = l.split("\t")
            labs.append(String(p[0]))
            seqs.append(Int(String(p[1])))
    var nr = len(labs)
    if len(b) != nr * rec * 4:
        raise Error("OUT.f32 holds " + String(len(b)) + " bytes, labels say " + String(nr * rec * 4))
    var na = 0
    var nb = 0
    for r in range(nr):
        na += 1 if labs[r] == A else 0
        nb += 1 if labs[r] == B else 0
    if na < 2 or nb < 2:
        raise Error("need >= 2 rows per label: " + A + "=" + String(na) + " " + B + "=" + String(nb))
    # per-feature sums over the record (neurons then residuals)
    var sa = List[Float64](length=rec, fill=0)
    var qa = List[Float64](length=rec, fill=0)
    var sb = List[Float64](length=rec, fill=0)
    var qb = List[Float64](length=rec, fill=0)
    for r in range(nr):
        var isa = labs[r] == A
        if not isa and labs[r] != B:
            continue
        for k in range(rec):
            var v = Float64(get_f32(b, r * rec + k))
            if isa:
                sa[k] += v
                qa[k] += v * v
            else:
                sb[k] += v
                qb[k] += v * v
    var nn = nl * ffn
    var dd = List[Float64](length=nn, fill=0)
    for k in range(nn):
        var ma = sa[k] / Float64(na)
        var mb = sb[k] / Float64(nb)
        var va = max(qa[k] / Float64(na) - ma * ma, 0.0)
        var vb = max(qb[k] / Float64(nb) - mb * mb, 0.0)
        var sd = sqrt((va * Float64(na) + vb * Float64(nb)) / Float64(na + nb)) + 1e-9
        dd[k] = (ma - mb) / sd
    var order = List[Int]()
    for k in range(nn):
        order.append(k)
    var gap = nn // 2
    while gap > 0:
        for i in range(gap, nn):
            var v = order[i]
            var j = i
            while j >= gap and abs(dd[order[j - gap]]) < abs(dd[v]):
                order[j] = order[j - gap]
                j -= gap
            order[j] = v
        gap //= 2
    var tsv = String("layer\tneuron\td\tmean_" + A + "\tmean_" + B + "\n")
    for k in order:
        tsv += String(k // ffn) + "\t" + String(k % ffn) + "\t" + String(dd[k]) + "\t" + String(sa[k] / Float64(na)) + "\t" + String(sb[k] / Float64(nb)) + "\n"
    with open(a[3] + ".rank.tsv", "w") as f:
        f.write(tsv)
    var res = "A=" + A + ":" + String(na) + " B=" + B + ":" + String(nb) + " top=L" + String(order[0] // ffn) + "N" + String(order[0] % ffn) + " d=" + String(dd[order[0]])
    for l in range(nl):
        var off = nn + l * h
        var ob = List[UInt8]()
        for j in range(h):
            put_f32(ob, Float32(sa[off + j] / Float64(na) - sb[off + j] / Float64(nb)))
        with open(a[3] + ".dir" + String(l) + ".f32", "w") as f:
            f.write_bytes(ob)
        # probe: difference of means on even sequences, AUROC on odd ones
        var ea = List[Float64](length=h, fill=0)
        var eb = List[Float64](length=h, fill=0)
        var ca = 0
        var cb = 0
        for r in range(nr):
            if seqs[r] % 2 != 0 or (labs[r] != A and labs[r] != B):
                continue
            for j in range(h):
                if labs[r] == A:
                    ea[j] += Float64(get_f32(b, r * rec + off + j))
                else:
                    eb[j] += Float64(get_f32(b, r * rec + off + j))
            ca += 1 if labs[r] == A else 0
            cb += 1 if labs[r] == B else 0
        var sc = List[Float64]()
        var y = List[Int]()
        if ca > 0 and cb > 0:
            for r in range(nr):
                if seqs[r] % 2 == 0 or (labs[r] != A and labs[r] != B):
                    continue
                var s: Float64 = 0
                for j in range(h):
                    s += Float64(get_f32(b, r * rec + off + j)) * (ea[j] / Float64(ca) - eb[j] / Float64(cb))
                sc.append(s)
                y.append(1 if labs[r] == A else 0)
        var n1 = 0
        for v in y:
            n1 += v
        res += " L" + String(l) + "_auroc=" + (String(auroc(sc, y)) if n1 > 0 and n1 < len(y) else "none")
    print("loopcap rank: " + res)
    var rl = Rlog("loopcap", res, a[2])
    var vals = List[Float64]()
    vals.append(dd[order[0]])
    rl.done(res, a[3] + ".rank.tsv", vals, -1e9, 1e9)


def uvec(a: List[String]) raises:
    """SCALE * unit(output_norm * U[id]): the residual direction that raises logit(id) most per unit norm."""
    var g = Gguf(a[2])
    var h = dims(g)[2]
    var oi = tensor(g, "output.weight")
    var u = load_rows(g, oi if oi >= 0 else tensor(g, "token_embd.weight"), Int(a[3]), 1)
    var gam = load_rows(g, tensor(g, "output_norm.weight"), 0, 1)
    var s: Float64 = 0
    for j in range(h):
        u[j] *= gam[j]
        s += Float64(u[j]) ** 2
    var k = Float64(a[4]) / sqrt(s)
    var ob = List[UInt8]()
    for j in range(h):
        put_f32(ob, Float32(Float64(u[j]) * k))
    with open(a[5], "w") as f:
        f.write_bytes(ob)
    print("loopcap uvec: id=" + a[3] + " norm=" + a[4] + " -> " + a[5])


def col0(path: String) raises -> List[String]:
    var o = List[String]()
    for l in read_text(path).split("\n"):
        if l.byte_length() > 0:
            o.append(String(l.split("\t")[0]))
    return o^


def pmean(x: List[Float32], h: Int, y: List[Int], tr: List[Bool], c: Int) -> List[Float64]:
    """Mean of the tune records of class c (y == c)."""
    var m = List[Float64](length=h, fill=0)
    var n = 0
    for r in range(len(y)):
        if tr[r] and y[r] == c:
            n += 1
            for j in range(h):
                m[j] += Float64(x[r * h + j])
    for j in range(h):
        m[j] /= Float64(max(n, 1))
    return m^


def pscores(x: List[Float32], h: Int, u: List[Float64]) -> List[Float64]:
    """Score of every record: u . x - bias, with u = h floats and the bias after them."""
    var s = List[Float64](length=len(x) // h, fill=0)
    for r in range(len(s)):
        var t: Float64 = 0
        for j in range(h):
            t += Float64(x[r * h + j]) * u[j]
        s[r] = t - u[h]
    return s^


def paur(s: List[Float64], y: List[Int], tr: List[Bool], want: Bool) -> Float64:
    var ss = List[Float64]()
    var yy = List[Int]()
    for r in range(len(y)):
        if y[r] >= 0 and tr[r] == want:
            ss.append(s[r])
            yy.append(y[r])
    return auroc(ss, yy)


def pfire(s: List[Float64], y: List[Int], tr: List[Bool], want: Bool, c: Int, thr: Float64) -> Float64:
    var n = 0
    var f = 0
    for r in range(len(y)):
        if y[r] == c and tr[r] == want:
            n += 1
            f += 1 if s[r] > thr else 0
    return Float64(f) / Float64(max(n, 1))


def pthr(s: List[Float64], y: List[Int], tr: List[Bool], c: Int, rate: Float64) -> Float64:
    """Smallest thr such that at most floor(rate * n) of the n tune records of class c score above it."""
    var v = List[Float64]()
    for r in range(len(y)):
        if tr[r] and y[r] == c:
            v.append(s[r])
    sort(v)
    return v[len(v) - 1 - min(Int(rate * Float64(len(v)) + 1e-9), len(v) - 1)]


def nxt(mut s: UInt64) -> UInt64:
    s ^= s << 13
    s ^= s >> 7
    s ^= s << 17
    return s


def put_i32(mut b: List[UInt8], v: Int):
    for k in range(4):
        b.append(UInt8((v >> (8 * k)) & 255))


def pdir(m1: List[Float64], m0: List[Float64]) -> List[Float64]:
    """U = unit(m1 - m0) (h floats), then bias = u . (m1 + m0) / 2 as the last element."""
    var h = len(m1)
    var u = List[Float64](length=h + 1, fill=0)
    var n: Float64 = 0
    for j in range(h):
        u[j] = m1[j] - m0[j]
        n += u[j] * u[j]
    for j in range(h):
        u[j] /= sqrt(n)
        u[h] += u[j] * (m1[j] + m0[j]) / 2
    return u^


def probe(a: List[String]) raises:
    """Probe REC.f32 REC.lab SPLIT A B LAYER OUT.bin [rand SEED], see docs/format-probe.md."""
    var h = 1024
    var rec = 5 * (2816 + h)
    var layer = Int(a[7])
    var off = 5 * 2816 + layer * h
    var lab = col0(a[3])
    var spl = col0(a[4])
    var nr = len(lab)
    if len(spl) != nr:
        raise Error("SPLIT has " + String(len(spl)) + " lines, LAB " + String(nr))
    var b = open(a[2], "r").read_bytes()
    if len(b) != nr * rec * 4:
        raise Error(a[2] + " holds " + String(len(b)) + " bytes, labels say " + String(nr * rec * 4))
    var y = List[Int](length=nr, fill=-1)
    var tr = List[Bool](length=nr, fill=False)
    var x = List[Float32](length=nr * h, fill=0)
    var cnt = List[Int](length=4, fill=0)  # tune A, tune B, hold A, hold B
    for r in range(nr):
        y[r] = 1 if lab[r] == a[5] else (0 if lab[r] == a[6] else -1)
        tr[r] = spl[r] != "X"
        if tr[r] and spl[r] != lab[r]:
            raise Error("record " + String(r) + ": SPLIT label " + spl[r] + " != LAB " + lab[r])
        if y[r] >= 0:
            cnt[(0 if tr[r] else 2) + 1 - y[r]] += 1
        for j in range(h):
            x[r * h + j] = get_f32(b, r * rec + off + j)
    var res = "probe " + a[5] + " vs " + a[6] + " layer " + String(layer) + ": tune " + a[5] + "=" + String(cnt[0]) + " " + a[6] + "=" + String(cnt[1]) + " hold " + a[5] + "=" + String(cnt[2]) + " " + a[6] + "=" + String(cnt[3])
    var mA = pmean(x, h, y, tr, 1)
    var mB = pmean(x, h, y, tr, 0)
    var f = pdir(mA, mB)
    var u = f.copy()
    var bias = f[h]
    var s = pscores(x, h, f)
    var thr = pthr(s, y, tr, 0, 0.02)
    var rateA = pfire(s, y, tr, True, 1, thr)
    res += "\n  fit: auroc tune=" + String(paur(s, y, tr, True)) + " hold=" + String(paur(s, y, tr, False)) + " thr=" + String(thr) + " bias=" + String(bias)
    res += "\n  fire at thr: tune " + a[5] + "=" + String(rateA) + " tune " + a[6] + "=" + String(pfire(s, y, tr, True, 0, thr)) + " hold " + a[5] + "=" + String(pfire(s, y, tr, False, 1, thr)) + " hold " + a[6] + "=" + String(pfire(s, y, tr, False, 0, thr))
    # shuffled labels over the tune A/B records (xorshift64, seeds 12345 + k, k < 20), same fit, hold scored with the true labels.
    # One permutation moves the A/B mix by chance and the true L-F axis follows it, so the gate reads the mean over the 20 seeds.
    var idx = List[Int]()
    for r in range(nr):
        if tr[r] and y[r] >= 0:
            idx.append(r)
    var st: UInt64 = 12345
    var sh = List[Float64]()
    for q in range(20):
        var y2 = y.copy()
        st = UInt64(12345 + q)
        for i in range(len(idx) - 1, 0, -1):
            var k = Int(nxt(st) % UInt64(i + 1))
            var t = y2[idx[i]]
            y2[idx[i]] = y2[idx[k]]
            y2[idx[k]] = t
        sh.append(paur(pscores(x, h, pdir(pmean(x, h, y2, tr, 1), pmean(x, h, y2, tr, 0))), y, tr, False))
    var s0 = sh[0]
    sort(sh)
    var sm: Float64 = 0
    for v in sh:
        sm += v
    res += "\n  shuffled labels: hold auroc seed12345=" + String(s0) + " mean20=" + String(sm / 20) + " min=" + String(sh[0]) + " max=" + String(sh[19]) + " (gate 0.4 to 0.6 on the mean)"
    if len(a) == 11 and a[9] == "rand":
        # RAND control: u random unit (xorshift64 seeded seed * 2654435761 + 1, Irwin-Hall gaussians), thr so tune A fires at the fit's rate
        st = UInt64(Int(a[10])) * 2654435761 + 1
        var n: Float64 = 0
        for j in range(h):
            var g: Float64 = -6
            for _ in range(12):
                g += Float64(nxt(st) >> 11) / 9007199254740992.0
            u[j] = g
            n += g * g
        bias = 0
        for j in range(h):
            u[j] /= sqrt(n)
            bias += u[j] * (mA[j] + mB[j]) / 2
        u[h] = bias
        s = pscores(x, h, u)
        thr = pthr(s, y, tr, 1, rateA)
        res += "\n  RAND seed " + a[10] + ": target tune " + a[5] + " fire rate " + String(rateA) + " thr=" + String(thr) + " bias=" + String(bias) + " fire tune " + a[5] + "=" + String(pfire(s, y, tr, True, 1, thr)) + " tune " + a[6] + "=" + String(pfire(s, y, tr, True, 0, thr)) + " hold " + a[5] + "=" + String(pfire(s, y, tr, False, 1, thr)) + " hold " + a[6] + "=" + String(pfire(s, y, tr, False, 0, thr)) + " auroc tune=" + String(paur(s, y, tr, True)) + " hold=" + String(paur(s, y, tr, False))
    var ob = List[UInt8]()
    put_i32(ob, 0x424F5250)
    put_i32(ob, 1)
    put_i32(ob, layer)
    put_i32(ob, h)
    put_f32(ob, Float32(thr))
    put_f32(ob, Float32(bias))
    for j in range(h):
        put_f32(ob, Float32(u[j]))
    with open(a[8], "w") as fo:
        fo.write_bytes(ob)
    print(res + "\n  -> " + a[8])


def score(a: List[String]) raises:
    """Print `seq TAB score TAB thr` per record of REC (score = u . x - bias; fires when score > thr)."""
    var p = open(a[2], "r").read_bytes()
    var layer = Int(p[8]) | (Int(p[9]) << 8)
    var h = Int(p[12]) | (Int(p[13]) << 8)
    var rec = 5 * (2816 + h)
    var b = open(a[3], "r").read_bytes()
    var lines = read_text(a[4]).split("\n")
    var out = String()
    for r in range(len(b) // (rec * 4)):
        var t: Float64 = 0
        for j in range(h):
            t += Float64(get_f32(b, r * rec + 5 * 2816 + layer * h + j)) * Float64(get_f32(p, 6 + j))
        out += String(lines[r].split("\t")[1]) + "\t" + String(t - Float64(get_f32(p, 5))) + "\t" + String(get_f32(p, 4)) + "\n"
    print(out, end="")


def main() raises:
    var a = List[String]()
    for x in argv():
        a.append(String(x))
    var t0 = perf_counter_ns()
    if len(a) == 6 and a[1] == "uvec":
        uvec(a)
    elif len(a) == 5 and a[1] == "cap":
        cap(a)
    elif len(a) == 6 and a[1] == "rank":
        rank(a)
    elif len(a) == 5 and a[1] == "score":
        score(a)
    elif (len(a) == 9 or len(a) == 11) and a[1] == "probe":
        probe(a)
    else:
        raise Error("usage: loopcap cap MODEL ROWS.tsv OUT | loopcap rank MODEL OUT A B | loopcap uvec MODEL ID SCALE OUT.f32 | loopcap probe REC.f32 REC.lab SPLIT A B LAYER OUT.bin [rand SEED] | loopcap score PROBE.bin REC.f32 REC.lab")
    print("seconds=" + String(Float64(perf_counter_ns() - t0) / 1e9))
