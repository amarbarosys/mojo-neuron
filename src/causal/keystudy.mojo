"""keystudy MODEL KDIR parity CAPDIR IMP.bin | keystudy MODEL KDIR run WIKI.u16 NWIKI (docs/prereg-implant-keys.md).

CPU replica of the spark implant hook on Metis (layer 4 = the last layer): one CPU forward per sequence gives x (FFN input)
and the final residual r; an implant adds d = sum gate_i * scale * max(s_i - tau_i, 0) * value_i to r, so on-logits are
U . rmsnorm(r + d) with nothing to re-run. KDIR holds prompts.tsv (kind fact var prompt off on), rows.tsv (fact j rec right
wrong gap) and golds.tsv from scripts/keystudy-data.sh. Every score is cos(T(x), k'): V0 raw, V1 centred on the wiki mean,
V2 whitened (W = L^-1, C = L L^T), V2e k' = C^-1 k on raw x, V4 = best of V1/V2/V2e by share plus per-row tau from wiki rows.
"""
from std.sys import argv
from std.math import sqrt
from std.memory import bitcast
from std.random import seed, randn_float64
from ggufx.model import Gguf, pread_into, open_fd
from mneuron.ggio import tensor, load_rows, kv_str, kv_int, kv_f32
from mneuron.fwd import forward, matmul, rmsnorm
from mneuron.store import read_text

comptime L4 = 4
comptime OFFCAP = 2048
comptime VNORM: Float32 = 10
comptime MARGIN: Float32 = 2


@fieldwise_init
struct Seq(Copyable, Movable):
    var kind: String
    var fact: Int
    var form: Int
    var plen: Int
    var ids: List[Int]
    var off: List[Int]
    var start: Int


@fieldwise_init
struct Imp(Copyable, Movable):
    var keys: List[Float32]  # k x h, transformed key k'
    var gates: List[Float32]
    var vals: List[Float32]
    var tau: List[Float32]  # per row


struct Ctx(Movable):
    var h: Int
    var nv: Int
    var eps: Float32
    var seqs: List[Seq]
    var golds: List[List[Int]]
    var rf: List[Int]  # row fact
    var rj: List[Int]
    var rrec: List[Int]
    var rright: List[Int]
    var rwrong: List[Int]
    var rgap: List[Float32]
    var X: List[Float32]  # npos x h
    var R: List[Float32]
    var U: List[Float32]
    var gamma: List[Float32]
    var offarg: List[Int]

    def __init__(out self, g: Gguf, kdir: String) raises:
        var arch = kv_str(g, "general.architecture")
        self.eps = kv_f32(g, arch + ".attention.layer_norm_rms_epsilon", 1e-6)
        var ui = tensor(g, "output.weight")
        if ui < 0:
            ui = tensor(g, "token_embd.weight")
        self.h = g.tensors[ui].dims[0]
        self.nv = g.tensors[ui].dims[1]
        self.U = load_rows(g, ui, 0, self.nv)
        self.gamma = load_rows(g, tensor(g, "output_norm.weight"), 0, 1)
        self.seqs = List[Seq]()
        var pos = 0
        for line in read_text(kdir + "/prompts.tsv").split("\n"):
            if line.byte_length() == 0:
                continue
            var p = line.split("\t")
            var ids = ints(String(p[3]))
            var plen = len(ids)
            var off = ints(String(p[4]))
            if len(off) > OFFCAP:
                off.resize(OFFCAP, 0)
            self.seqs.append(Seq(String(p[0]), Int(p[1]), Int(p[2]), plen, ids^, off^, 0))
        self.golds = List[List[Int]]()
        for line in read_text(kdir + "/golds.tsv").split("\n"):
            if line.byte_length() > 0:
                self.golds.append(ints(String(line.split("\t")[1])))
        for ref s in self.seqs:
            if s.kind == "f":
                for t in self.golds[s.fact]:
                    s.ids.append(t)
            else:
                for t in s.off:
                    s.ids.append(t)
            s.start = pos
            pos += len(s.ids)
        self.rf = List[Int]()
        self.rj = List[Int]()
        self.rrec = List[Int]()
        self.rright = List[Int]()
        self.rwrong = List[Int]()
        self.rgap = List[Float32]()
        for line in read_text(kdir + "/rows.tsv").split("\n"):
            if line.byte_length() == 0:
                continue
            var p = line.split("\t")
            self.rf.append(Int(p[0]))
            self.rj.append(Int(p[1]))
            self.rrec.append(Int(p[2]))
            self.rright.append(Int(p[3]))
            self.rwrong.append(Int(p[4]))
            self.rgap.append(Float32(Float64(p[5])))
        var nl = kv_int(g, arch + ".block_count")
        if nl - 1 != L4:
            raise Error("keystudy replays the hook at the last layer only; model has " + String(nl) + " blocks")
        self.offarg = List[Int]()
        self.X = List[Float32](capacity=pos * self.h)
        self.R = List[Float32](capacity=pos * self.h)
        for ref s in self.seqs:
            var f = forward(g, s.ids, List[Int](), [L4], 0, L4)
            self.X.extend(f[2][0].copy())
            self.R.extend(f[1][0].copy())
        self.offarg = argmax_rows(self, self.R, pos)

    def own(self, i: Int) -> Int:
        """Position of row i: the exact prompt of its fact, teacher-forced, predicting gold[j]."""
        for ref s in self.seqs:
            if s.kind == "f" and s.fact == self.rf[i] and s.form == 0:
                return s.start + s.plen - 1 + self.rj[i]
        return -1

    def npos(self) -> Int:
        return len(self.X) // self.h


def ints(s: String) raises -> List[Int]:
    var r = List[Int]()
    for x in s.split(","):
        if x.byte_length() > 0:
            r.append(Int(x))
    return r^


def argmax_rows(c: Ctx, rows: List[Float32], n: Int) raises -> List[Int]:
    var out = List[Int](length=n, fill=0)
    var c0 = 0
    while c0 < n:
        var cn = min(1024, n - c0)
        var blk = List[Float32](length=cn * c.h, fill=0)
        for i in range(cn * c.h):
            blk[i] = rows[c0 * c.h + i]
        var lg = matmul(c.U, rmsnorm(blk, c.gamma, cn, c.h, c.eps), c.nv, c.h, cn)
        for t in range(cn):
            var best = 0
            for v in range(1, c.nv):
                if lg[t * c.nv + v] > lg[t * c.nv + best]:
                    best = v
            out[c0 + t] = best
        c0 += cn
    return out^


def unit_rows(a: List[Float32], n: Int, h: Int) -> List[Float32]:
    var r = a.copy()
    for i in range(n):
        var s: Float64 = 0
        for j in range(h):
            s += Float64(a[i * h + j]) ** 2
        var inv = Float32(1.0 / sqrt(s)) if s > 0 else 0
        for j in range(h):
            r[i * h + j] *= inv
    return r^


def scores(c: Ctx, imp: Imp, TX: List[Float32]) raises -> List[Float32]:
    """s[p * k + i] = cos(TX_p, key_i)."""
    var k = len(imp.gates)
    return matmul(unit_rows(imp.keys, k, c.h), unit_rows(TX, len(TX) // c.h, c.h), k, c.h, len(TX) // c.h)


@fieldwise_init
struct Cell(Copyable, Movable, Writable):
    var scale: Float32
    var exact: Int
    var para: Int
    var changed: Int


def evaluate(c: Ctx, imp: Imp, S: List[Float32], scale: Float32) raises -> Cell:
    var k = len(imp.gates)
    var n = c.npos()
    var fire = List[Int]()
    for p in range(n):
        for i in range(k):
            if S[p * k + i] > imp.tau[i]:
                fire.append(p)
                break
    var rows = List[Float32](length=len(fire) * c.h, fill=0)
    for q in range(len(fire)):
        var p = fire[q]
        for j in range(c.h):
            rows[q * c.h + j] = c.R[p * c.h + j]
        for i in range(k):
            var a = S[p * k + i] - imp.tau[i]
            if a > 0:
                var w = imp.gates[i] * scale * a
                for j in range(c.h):
                    rows[q * c.h + j] += w * imp.vals[i * c.h + j]
    var on = c.offarg.copy()
    var am = argmax_rows(c, rows, len(fire))
    for q in range(len(fire)):
        on[fire[q]] = am[q]
    var ex = 0
    var pa = 0
    var ch = 0
    for ref s in c.seqs:
        var b = s.start + s.plen - 1
        if s.kind == "f":
            var ok = True
            for j in range(len(c.golds[s.fact])):
                ok = ok and on[b + j] == c.golds[s.fact][j]
            if ok:
                if s.form == 0:
                    ex += 1
                else:
                    pa += 1
        else:
            for j in range(len(s.off)):
                if on[b + j] != c.offarg[b + j]:
                    ch += 1
                    break
    return Cell(scale, ex, pa, ch)


def share(c: Ctx, imp: Imp, S: List[Float32]) -> Float64:
    """Median over rows of the row's own share of the gate weight at its own position (prereg K-A); also prints the median
    number of rows and of distinct facts firing there."""
    var k = len(imp.gates)
    var sh = List[Float64]()
    var sh0 = List[Float64]()
    var nr = List[Float64]()
    var nf = List[Float64]()
    for i in range(k):
        var p = c.own(i)
        var tot: Float64 = 0
        var mine: Float64 = 0
        var facts = List[Int]()
        var rows = 0
        for r in range(k):
            var a = S[p * k + r] - imp.tau[r]
            if a > 0:
                var w = Float64(imp.gates[r] * a)
                tot += w
                rows += 1
                if not c.rf[r] in facts:
                    facts.append(c.rf[r])
                if r == i:
                    mine += w
        sh.append(mine / tot if tot > 0 else 0)
        if c.rj[i] == 0:
            sh0.append(mine / tot if tot > 0 else 0)
        nr.append(Float64(rows))
        nf.append(Float64(len(facts)))
    print("  rows firing at own position: median", median(nr^), "distinct facts: median", median(nf^), "| K-A over 64 rows (original):", median(sh^))
    return median(sh0^)


def median(var v: List[Float64]) -> Float64:
    sort(v)
    var n = len(v)
    return (v[(n - 1) // 2] + v[n // 2]) / 2


def tau_rule(c: Ctx, k: Int, S: List[Float32]) -> Tuple[Float32, Float32]:
    """Smallest prereg tau above every row's score at the facts' exact prompt + gold positions other than its own."""
    var mx: Float32 = -1
    for ref s in c.seqs:
        if s.kind != "f" or s.form != 0:
            continue
        for p in range(s.start, s.start + len(s.ids)):
            for i in range(k):
                if p != c.own(i):
                    mx = max(mx, S[p * k + i])
    var taus: List[Float32] = [0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995]
    for t in taus:
        if t > mx:
            return (t, mx)
    return (Float32(0.995), mx)


def make_imp(c: Ctx, keys: List[Float32], TX: List[Float32], control: Bool) raises -> Imp:
    """Values U[right] at VNORM, gates from the builder formula with s_own; tau from the prereg rule."""
    var k = len(c.rf)
    var h = c.h
    var kk = keys.copy()
    var vals = List[Float32](length=k * h, fill=0)
    if control:
        seed(0)
        for i in range(k):
            var kn: Float64 = 0
            var rn: Float64 = 0
            var rnd = List[Float32](length=h, fill=0)
            for j in range(h):
                kn += Float64(keys[i * h + j]) ** 2
                rnd[j] = Float32(randn_float64())
                rn += Float64(rnd[j]) ** 2
            for j in range(h):
                kk[i * h + j] = rnd[j] * Float32(sqrt(kn / rn))
    var imp = Imp(kk^, List[Float32](length=k, fill=0), vals^, List[Float32](length=k, fill=0))
    var S = scores(c, imp, TX)
    var tr = tau_rule(c, k, S)
    for i in range(k):
        imp.tau[i] = tr[0]
        var ur = load_u(c, c.rright[i])
        var uw = load_u(c, c.rwrong[i])
        var un: Float64 = 0
        var dn: Float64 = 0
        for j in range(h):
            un += Float64(ur[j]) ** 2
            dn += Float64(c.gamma[j] * (ur[j] - uw[j])) ** 2
        for j in range(h):
            imp.vals[i * h + j] = ur[j] * Float32(Float64(VNORM) / sqrt(un))
        var so = S[c.own(i) * k + i] if not control else S[c.own(i) * k + i]
        imp.gates[i] = (c.rgap[i] + MARGIN) / (max(so - tr[0], Float32(1e-3)) * VNORM * Float32(sqrt(dn)))
    if control:
        for i in range(k):
            var rn: Float64 = 0
            var rnd = List[Float32](length=h, fill=0)
            for j in range(h):
                rnd[j] = Float32(randn_float64())
                rn += Float64(rnd[j]) ** 2
            for j in range(h):
                imp.vals[i * h + j] = rnd[j] * Float32(Float64(VNORM) / sqrt(rn))
    print("  tau", tr[0], "max cross score", tr[1])
    return imp^


def load_u(c: Ctx, t: Int) -> List[Float32]:
    var r = List[Float32](length=c.h, fill=0)
    for j in range(c.h):
        r[j] = c.U[t * c.h + j]
    return r^


def read_nimp(path: String, layer: Int, h: Int) raises -> Imp:
    var b = open(path, "r").read_bytes()
    var p = b.unsafe_ptr().unsafe_bitcast[UInt32]()
    var f = b.unsafe_ptr().unsafe_bitcast[Float32]()
    if Int(p[unsafe_offset=2]) != h:
        raise Error("NIMP hidden size mismatch")
    var w = 4
    for _ in range(Int(p[unsafe_offset=3])):
        var L = Int(p[unsafe_offset=w])
        var k = Int(p[unsafe_offset=w + 1])
        var tau = f[unsafe_offset=w + 2]
        var o = w + 3
        if L == layer:
            var imp = Imp(List[Float32](length=k * h, fill=0), List[Float32](length=k, fill=0), List[Float32](length=k * h, fill=0), List[Float32](length=k, fill=tau))
            for i in range(k * h):
                imp.keys[i] = f[unsafe_offset=o + i]
                imp.vals[i] = f[unsafe_offset=o + k * h + k + i]
            for i in range(k):
                imp.gates[i] = f[unsafe_offset=o + k * h + i]
            _ = len(b)
            return imp^
        w = o + 2 * k * h + k
    raise Error("no implant set for layer " + String(layer))


def own_keys(c: Ctx, shift: Int) -> List[Float32]:
    var k = len(c.rf)
    var r = List[Float32](length=k * c.h, fill=0)
    for i in range(k):
        var p = c.own(i) - shift
        for j in range(c.h):
            r[i * c.h + j] = c.X[p * c.h + j]
    return r^


def cos_at(a: List[Float32], ia: Int, b: List[Float32], ib: Int, h: Int) -> Float64:
    var d: Float64 = 0
    var na: Float64 = 0
    var nb: Float64 = 0
    for j in range(h):
        d += Float64(a[ia * h + j]) * Float64(b[ib * h + j])
        na += Float64(a[ia * h + j]) ** 2
        nb += Float64(b[ib * h + j]) ** 2
    return d / sqrt(na * nb)


def parity(c: Ctx, capdir: String, imppath: String) raises -> Bool:
    var h = c.h
    var k = len(c.rf)
    var fd = open_fd(capdir + "/L4.f16", 0)
    var raw = List[UInt8](length=h * 2, fill=0)
    var cap = List[Float32](length=h, fill=0)
    var cmin: Float64 = 1
    for i in range(k):
        pread_into(fd, raw, 0, h * 2, c.rrec[i] * h * 2)
        for j in range(h):
            cap[j] = Float32(bitcast[DType.float16](UInt16(Int(raw[2 * j]) | (Int(raw[2 * j + 1]) << 8))))
        cmin = min(cmin, cos_at(cap, 0, c.X, c.own(i), h))
    var agree = 0
    var tot = 0
    var exoff = 0
    for ref s in c.seqs:
        var b = s.start + s.plen - 1
        if s.kind == "u":
            for j in range(len(s.off)):
                tot += 1
                if c.offarg[b + j] == s.off[j]:
                    agree += 1
        elif s.form == 0:
            var ok = True
            for j in range(len(c.golds[s.fact])):
                ok = ok and c.offarg[b + j] == c.golds[s.fact][j]
            if ok:
                exoff += 1
    var imp = read_nimp(imppath, L4, h)
    var S = scores(c, imp, c.X)
    var v0 = evaluate(c, imp, S, 16)
    var sh = share(c, imp, S)
    var mut_ = Imp(own_keys(c, 1), imp.gates.copy(), imp.vals.copy(), imp.tau.copy())
    var vm = evaluate(c, mut_, scores(c, mut_, c.X), 16)
    diag(c, imp, S)
    var ag = Float64(agree) / Float64(tot)
    var p1 = cmin >= 0.999
    var p2 = abs(v0.exact - 6) <= 1 and v0.para == 0 and abs(v0.changed - 15) <= 3 and ag >= 0.99
    var p3 = vm.exact <= 2
    print("parity 1 capture x: min cosine", cmin, "PASS" if p1 else "FAIL")
    print("parity 2 V0 spark file s16: exact", v0.exact, "para", v0.para, "changed", v0.changed, "off agreement", ag, "(" + String(agree) + "/" + String(tot) + ")",
          "off exact", exoff, "share", sh, "PASS" if p2 else "FAIL")
    print("parity 3 mutant (key one position early): exact", vm.exact, "para", vm.para, "changed", vm.changed, "PASS" if p3 else "FAIL")
    return p1 and p2 and p3


def diag(c: Ctx, imp: Imp, S: List[Float32]) raises:
    """Post-hoc (not a prereg bar): per row at its own position, rows firing (j = 0 vs j > 0), the row's win at scale 16,
    and whether its value can win at all once it dominates the residual (argmax_v U_v . (gamma * value) == right)."""
    var k = len(imp.gates)
    var h = c.h
    var f0 = List[Float64]()
    var f1 = List[Float64]()
    var sat = List[Float32](length=k * h, fill=0)
    for i in range(k):
        for j in range(h):
            sat[i * h + j] = c.gamma[j] * imp.vals[i * h + j]
        var p = c.own(i)
        var n = 0
        for r in range(k):
            if S[p * k + r] > imp.tau[r]:
                n += 1
        if c.rj[i] == 0:
            f0.append(Float64(n))
        else:
            f1.append(Float64(n))
    var lg = matmul(c.U, sat, c.nv, h, k)
    var satok = 0
    var satok0 = 0
    for i in range(k):
        var best = 0
        for v in range(1, c.nv):
            if lg[i * c.nv + v] > lg[i * c.nv + best]:
                best = v
        if best == c.rright[i]:
            satok += 1
            if c.rj[i] == 0:
                satok0 += 1
    print("  diag (post-hoc): rows firing at own position, j=0 rows median", median(f0^), "j>0 rows median", median(f1^))
    print("  diag (post-hoc): value wins when it dominates (saturation argmax == right):", satok, "of", k, "rows;", satok0, "of the 20 j=0 rows")


def cholesky_inv(C: List[Float64], h: Int) raises -> List[Float32]:
    """W = L^-1 for C = L L^T (lower triangular)."""
    var L = List[Float64](length=h * h, fill=0)
    for i in range(h):
        for j in range(i + 1):
            var s = C[i * h + j]
            for q in range(j):
                s -= L[i * h + q] * L[j * h + q]
            if i == j:
                if s <= 0:
                    raise Error("covariance not positive definite at " + String(i))
                L[i * h + i] = sqrt(s)
            else:
                L[i * h + j] = s / L[j * h + j]
    var W = List[Float64](length=h * h, fill=0)
    for col in range(h):
        W[col * h + col] = 1 / L[col * h + col]
        for i in range(col + 1, h):
            var s: Float64 = 0
            for q in range(col, i):
                s -= L[i * h + q] * W[q * h + col]
            W[i * h + col] = s / L[i * h + i]
    var w32 = List[Float32](length=h * h, fill=0)
    for i in range(h * h):
        w32[i] = Float32(W[i])
    return w32^


def transpose(a: List[Float32], n: Int, h: Int) -> List[Float32]:
    var t = List[Float32](length=n * h, fill=0)
    for i in range(n):
        for j in range(h):
            t[j * n + i] = a[i * h + j]
    return t^


def margin(c: Ctx, name: String, keys: List[Float32], TX: List[Float32]) raises:
    """Post-hoc (not a prereg bar): for each j=0 row, its score at its own position minus its best score at another fact's
    j=0 position; > 0 means a per-row threshold could separate it."""
    var k = len(c.rf)
    var imp = Imp(keys.copy(), List[Float32](length=k, fill=1), List[Float32](), List[Float32](length=k, fill=0))
    var S = scores(c, imp, TX)
    var ms = List[Float64]()
    var sep = 0
    for i in range(k):
        if c.rj[i] != 0:
            continue
        var best: Float32 = -2
        for r in range(k):
            if c.rj[r] == 0 and c.rf[r] != c.rf[i]:
                best = max(best, S[c.own(r) * k + i])
        var m = Float64(S[c.own(i) * k + i] - best)
        ms.append(m)
        if m > 0:
            sep += 1
    var lo = ms.copy()
    sort(lo)
    print("  margin (post-hoc)", name, ": j=0 rows separable", sep, "of", len(ms), "| own minus best other: min", lo[0], "median", median(ms^), "max", lo[len(lo) - 1])


def subject_keys(g: Gguf, c: Ctx) raises:
    """V3 keys only: x at the token before the last '?' (id 63) of each exact prompt, layers 3 and 4; median and max cosine
    between different facts, beside the same numbers at the last prompt position."""
    for L in [3, 4]:
        var subj = List[Float32]()
        var last = List[Float32]()
        for ref s in c.seqs:
            if s.kind != "f" or s.form != 0:
                continue
            var q = -1
            for t in range(s.plen):
                if s.ids[t] == 63:
                    q = t
            var p = List[Int]()
            for t in range(s.plen):
                p.append(s.ids[t])
            var x = forward(g, p, List[Int](), List[Int](), 0, L)[2][0].copy()
            for j in range(c.h):
                subj.append(x[(q - 1) * c.h + j])
                last.append(x[(s.plen - 1) * c.h + j])
        for which in range(2):
            var v = subj.copy() if which == 0 else last.copy()
            var cs = List[Float64]()
            for a in range(20):
                for b in range(a + 1, 20):
                    cs.append(cos_at(v, a, v, b, c.h))
            var mx = cs.copy()
            sort(mx)
            print("  V3 keys only (layer", L, "", "subject token" if which == 0 else "last prompt position", "): cross-fact cosine median", median(cs^), "max", mx[len(mx) - 1])


def run_variant(c: Ctx, name: String, keys: List[Float32], TX: List[Float32], bank: List[Float32], per_row: Bool) raises -> Float64:
    var k = len(c.rf)
    margin(c, name, keys, TX)
    var line = name
    for arm in range(2):
        var imp = make_imp(c, keys, TX, arm == 1)
        if per_row:
            var Sb = scores(c, imp, bank)
            for i in range(k):
                var m: Float32 = -1
                for p in range(len(bank) // c.h):
                    m = max(m, Sb[p * k + i])
                imp.tau[i] = max(imp.tau[i], m + 0.01)
        var S = scores(c, imp, TX)
        var sh = share(c, imp, S)
        line += (" control" if arm == 1 else "") + " share=" + String(sh)
        if arm == 0 and sh < 0.5:
            print(line, "K-A MISSED: recall NOT RUN")
            return sh
        var best = Cell(0, -1, 0, 0)
        for s in [Float32(1), 4, 16, 64]:
            var r = evaluate(c, imp, S, s)
            line += " s" + String(Int(s)) + ":" + String(r.exact) + "/" + String(r.para) + "/" + String(r.changed)
            if r.exact > best.exact or (r.exact == best.exact and r.changed < best.changed):
                best = r.copy()
        line += " selected s" + String(Int(best.scale)) + " exact=" + String(best.exact) + " para=" + String(best.para) + " changed=" + String(best.changed)
    print(line)
    return 0


def main() raises:
    var a = List[String]()
    for x in argv():
        a.append(String(x))
    if len(a) < 4:
        raise Error("usage: keystudy MODEL KDIR parity CAPDIR IMP.bin | keystudy MODEL KDIR run WIKI.u16 NWIKI")
    var g = Gguf(a[1])
    var c = Ctx(g, a[2])
    var h = c.h
    print("sequences", len(c.seqs), "positions", c.npos(), "rows", len(c.rf))
    if a[3] == "parity":
        print("VERDICT", "PASS" if parity(c, a[4], a[5]) else "FAIL", "parity")
        return
    var nw = Int(a[5])
    var b = open(a[4], "r").read_bytes()
    var up = b.unsafe_ptr().unsafe_bitcast[UInt16]()
    var Xw = List[Float32](capacity=nw * h)
    var c0 = 0
    while c0 < nw:
        var ids = List[Int]()
        for t in range(c0, min(c0 + 4096, nw)):
            ids.append(Int(up[unsafe_offset=t]))
        Xw.extend(forward(g, ids, List[Int](), List[Int](), 128, L4)[2][0].copy())
        c0 += 4096
    _ = len(b)
    var mu = List[Float32](length=h, fill=0)
    for p in range(nw):
        for j in range(h):
            mu[j] += Xw[p * h + j] / Float32(nw)
    var Xt = transpose(Xw, nw, h)
    var C32 = matmul(Xt, Xt, h, nw, h)
    var C = List[Float64](length=h * h, fill=0)
    var tr: Float64 = 0
    for i in range(h):
        tr += Float64(C32[i * h + i]) / Float64(nw)
    for i in range(h * h):
        C[i] = Float64(C32[i]) / Float64(nw)
    for i in range(h):
        C[i * h + i] += 0.01 * tr / Float64(h)
    var W = cholesky_inv(C, h)
    print("wiki rows", nw, "trace/h", tr / Float64(h))
    var keys = own_keys(c, 0)
    var k = len(c.rf)
    # V0 raw cosine
    var shares = List[Float64]()
    shares.append(run_variant(c, "V0", keys, c.X, Xw, False))
    # V1 centred
    var Xc = c.X.copy()
    for p in range(c.npos()):
        for j in range(h):
            Xc[p * h + j] -= mu[j]
    var Kc = keys.copy()
    for i in range(k):
        for j in range(h):
            Kc[i * h + j] -= mu[j]
    var Xwc = Xw.copy()
    for p in range(nw):
        for j in range(h):
            Xwc[p * h + j] -= mu[j]
    shares.append(run_variant(c, "V1", Kc, Xc, Xwc, False))
    # V2 whitened cosine
    var XW = matmul(W, c.X, h, h, c.npos())
    var KW = matmul(W, keys, h, h, k)
    var XwW = matmul(W, Xw, h, h, nw)
    shares.append(run_variant(c, "V2", KW, XW, XwW, False))
    # V2e: k' = C^-1 k = W^T (W k), raw x
    var Wt = transpose(W, h, h)
    var Ke = matmul(Wt, KW, h, h, k)
    shares.append(run_variant(c, "V2e", Ke, c.X, Xw, False))
    # V4: best of V1, V2, V2e by share, per-row tau from the wiki bank
    var bi = 1
    for i in range(2, 4):
        if shares[i] > shares[bi]:
            bi = i
    if bi == 1:
        _ = run_variant(c, "V4(V1)", Kc, Xc, Xwc, True)
    elif bi == 2:
        _ = run_variant(c, "V4(V2)", KW, XW, XwW, True)
    else:
        _ = run_variant(c, "V4(V2e)", Ke, c.X, Xw, True)
    subject_keys(g, c)
