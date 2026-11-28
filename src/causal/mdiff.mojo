"""Model diff (lane reflex N2): `nx diff A.gguf B.gguf ROWS.tsv`, ROWS in loopcap's format (`label<TAB>pos<TAB>ids[<TAB>next]`).

Three TSV blocks on stdout, then one summary line:
  # tensors   name, ggml type, elements, changed elements, max abs change (every tensor whose bytes differ; same tensor list,
              types and shapes required, else an error)
  # layers    per block l, over the rows: mean cosine and mean norm ratio |r_B| / |r_A| of the residual after block l
  # ffn_down  per block l: move = mean over rows of |(W_B - W_A) x|^2 with x = A's ffn_down input (silu(gate)*up) at the
              row, summed over the output dims: the definition of mojo-ablate src/cert.mojo `diff` (lane-extras), whose
              good/bad split is dropped (one row set); base = mean |W_A x|^2 and rel = move / base as in cert's `rel`.
"""
from std.math import sqrt
from ggufx.model import Gguf, pread_into
from ggufx.dequant import quant_block
from mneuron.ggio import tensor, load_rows
from mneuron.fwd import forward
from mneuron.store import read_text


def bytes_of(g: Gguf, ti: Int) raises -> List[UInt8]:
    var info = quant_block(g.tensors[ti].ttype)
    var n = 1
    for d in g.tensors[ti].dims:
        n *= d
    var nb = n // info[0] * info[1]
    var b = List[UInt8](length=nb, fill=0)
    pread_into(g.fd, b, 0, nb, g.data_offset + g.tensors[ti].offset)
    return b^


def mdiff(a: List[String]) raises:
    var A = Gguf(a[2])
    var B = Gguf(a[3])
    if len(A.tensors) != len(B.tensors):
        raise Error("diff: tensor count " + String(len(A.tensors)) + " vs " + String(len(B.tensors)))
    var out = String("# tensors\nname\ttype\telements\tchanged\tmax_abs\n")
    var nchg = 0
    for k in range(len(A.tensors)):
        var nm = A.tensors[k].name
        var j = tensor(B, nm)
        if j < 0:
            raise Error("diff: tensor " + nm + " missing in B")
        if A.tensors[k].ttype != B.tensors[j].ttype or len(A.tensors[k].dims) != len(B.tensors[j].dims):
            raise Error("diff: tensor " + nm + " differs in type or rank")
        var n = 1
        for q in range(len(A.tensors[k].dims)):
            if A.tensors[k].dims[q] != B.tensors[j].dims[q]:
                raise Error("diff: tensor " + nm + " differs in shape")
            n *= A.tensors[k].dims[q]
        if bytes_of(A, k) == bytes_of(B, j):
            continue
        var ne0 = A.tensors[k].dims[0]
        var x = load_rows(A, k, 0, n // ne0)
        var y = load_rows(B, j, 0, n // ne0)
        var c = 0
        var mx = 0.0
        for i in range(n):
            var d = abs(Float64(y[i]) - Float64(x[i]))
            if d > 0.0:
                c += 1
                mx = max(mx, d)
        nchg += 1
        out += nm + "\t" + String(A.tensors[k].ttype) + "\t" + String(n) + "\t" + String(c) + "\t" + String(mx) + "\n"
    var nl = 0
    while tensor(A, "blk." + String(nl) + ".ffn_down.weight") >= 0:
        nl += 1
    var h = A.tensors[tensor(A, "token_embd.weight")].dims[0]
    var ffn = A.tensors[tensor(A, "blk.0.ffn_gate.weight")].dims[1]
    var layers = List[Int]()
    for l in range(nl):
        layers.append(l)
    var lines = List[String]()
    for l in read_text(a[4]).split("\n"):
        if l.byte_length() > 0:
            lines.append(String(l))
    var cs = List[Float64](length=nl, fill=0.0)
    var nr = List[Float64](length=nl, fill=0.0)
    var mv = List[Float64](length=nl, fill=0.0)
    var bs = List[Float64](length=nl, fill=0.0)
    var nrow = 0
    var i = 0
    while i < len(lines):
        var key = String(lines[i].split("\t")[2])
        var j = i
        var maxp = 0
        while j < len(lines) and String(lines[j].split("\t")[2]) == key:
            maxp = max(maxp, Int(String(lines[j].split("\t")[1])))
            j += 1
        var ids = List[Int]()
        for x in key.split(","):
            ids.append(Int(String(x)))
        if maxp >= len(ids):
            raise Error("pos " + String(maxp) + " past the sequence, line " + String(i + 1))
        var cut = List[Int]()
        for t in range(maxp + 1):
            cut.append(ids[t])
        var ra = forward(A, cut, layers, layers)
        var rb = forward(B, cut, layers, layers)
        for r in range(i, j):
            var t = Int(String(lines[r].split("\t")[1]))
            for l in range(nl):
                var dot = 0.0
                var na = 0.0
                var nb = 0.0
                for q in range(h):
                    var u = Float64(ra[1][l][t * h + q])
                    var v = Float64(rb[1][l][t * h + q])
                    dot += u * v
                    na += u * u
                    nb += v * v
                cs[l] += dot / (sqrt(na) * sqrt(nb) + 1e-30)
                nr[l] += sqrt(nb) / (sqrt(na) + 1e-30)
            nrow += 1
        for l in range(nl):  # ffn_down move on A's activations of these rows
            var wa = load_rows(A, tensor(A, "blk." + String(l) + ".ffn_down.weight"), 0, h)
            var wb = load_rows(B, tensor(B, "blk." + String(l) + ".ffn_down.weight"), 0, h)
            for r in range(i, j):
                var t = Int(String(lines[r].split("\t")[1]))
                for o in range(h):
                    var d = 0.0
                    var e = 0.0
                    for q in range(ffn):
                        var xv = Float64(ra[0][l][t * ffn + q])
                        d += (Float64(wb[o * ffn + q]) - Float64(wa[o * ffn + q])) * xv
                        e += Float64(wa[o * ffn + q]) * xv
                    mv[l] += d * d
                    bs[l] += e * e
        i = j
    out += "# layers\nlayer\tcosine\tnorm_ratio\n"
    for l in range(nl):
        out += String(l) + "\t" + String(cs[l] / Float64(nrow)) + "\t" + String(nr[l] / Float64(nrow)) + "\n"
    out += "# ffn_down\nlayer\tmove\tbase\trel\n"
    var tot = 0.0
    for l in range(nl):
        tot += mv[l] / Float64(nrow)
        out += String(l) + "\t" + String(mv[l] / Float64(nrow)) + "\t" + String(bs[l] / Float64(nrow)) + "\t" + String(mv[l] / bs[l] if bs[l] > 0.0 else 0.0) + "\n"
    print(out + "diff: changed_tensors=" + String(nchg) + " rows=" + String(nrow) + " layers=" + String(nl) + " ffn_down_move_sum=" + String(tot))
