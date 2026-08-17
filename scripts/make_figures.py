import csv
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from girih import analysis as an
from girih import complexity as cx
from girih import noise as no
from girih.blindrot.auto import (contiguous_S, count_ks, seq_horner,
                                 seq_traversal)
from girih.blindrot.girih import girih_ks
from girih.params import GAUSS, LARGE

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.4,
    "figure.autolayout": True,
    "ps.useafm": True,
    "pdf.use14corefonts": True,
    "text.usetex": False,
})

C = {"ap": "#8c564b", "ginx": "#7f7f7f", "lmk": "#1f77b4", "sgn": "#2ca02c",
     "sp": "#d62728", "gir": "#9467bd", "exact": "#000000"}


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    eps = os.path.join(FIG, name + ".eps")
    fig.savefig(eps, format="eps", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    try:
        subprocess.run(["epstopdf", eps], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    print("wrote", eps)


def read_bench():
    rows = []
    with open(os.path.join(RES, "benchmark.csv")) as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def fig_pareto():
    rows = read_bench()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6))
    singles = [("GINX binary", "v", C["ginx"], "GINX binary"),
               ("GINX* ternary", "^", C["ginx"], "GINX$^{*}$ ternary"),
               ("GINX gaussian", "<", C["ginx"], "GINX gaussian"),
               ("LMKCDEY", "s", C["lmk"], "LMKCDEY [EC'23]"),
               ("Signed keys", "D", C["sgn"], "signed keys [EC'24]")]
    for ax, zoom in ((axes[0], False), (axes[1], True)):
        grp = {"AP": [], "S-param": [], "Girih": []}
        for r in rows:
            m = r["method"]
            x, y = float(r["key_MiB"]), float(r["ntt_meas"])
            if m.startswith("AP"):
                grp["AP"].append((x, y))
            elif m.startswith("S-param"):
                grp["S-param"].append((x, y))
            elif m.startswith("Girih"):
                grp["Girih"].append((x, y))
            else:
                for nm, mk, col, lab in singles:
                    if m == nm:
                        ax.plot(x, y, mk, color=col, mfc="none",
                                label=None if zoom else lab)
        for k, st, col, lab in (("AP", "o--", C["ap"], "AP [C'14/EC'15]"),
                                ("S-param", "o-", C["sp"], "$S$-param [AC'25]"),
                                ("Girih", "o-", C["gir"], "Girih (this work)")):
            pts = sorted(grp[k])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], st, color=col,
                    label=None if zoom else lab)
        ax.axhline(8 * GAUSS.n, color="k", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("blind-rotation key size (MiB)")
        ax.set_ylabel("NTTs per blind rotation")
        if zoom:
            ax.set_xlim(17, 200)
            ax.set_ylim(3650, 5800)
            ax.set_title("detail of the automorphism family", fontsize=8)
            ax.annotate("", xy=(105.4, 3730), xytext=(162.6, 3733),
                        arrowprops=dict(arrowstyle="<->", lw=0.8, color="k"))
            ax.text(96, 3790, r"$1.54\times$ smaller key", fontsize=7)
            ax.text(19, 3690, "$n$ external products", fontsize=6.5)
        else:
            ax.set_yscale("log")
            ax.set_ylim(3.2e3, 3.2e4)
            ax.legend(ncol=2, loc="upper right", framealpha=0.9,
                      handlelength=1.5, columnspacing=0.7, borderpad=0.3,
                      labelspacing=0.25)
    save(fig, "fig_pareto")


def fig_exact():
    N = 1024
    ns = [116, 232, 348, 465, 580, 700, 830, 950]
    rng = np.random.default_rng(3)
    T = 150
    ex_h, ex_t, ex_s, sm_h, sm_t, sm_s = [], [], [], [], [], []
    for n in ns:
        w = 12
        ex_h.append(an.ks_horner(w, n, N))
        ex_t.append(an.ks_traversal_plain(w, n, N))
        ex_s.append(an.ks_signed(w, n, N))
        a, b, c = [], [], []
        for _ in range(T):
            al = (2 * rng.integers(0, N, n) + 1) % (2 * N)
            s1, e1, t1 = seq_horner(al, N)
            a.append(count_ks(s1, e1, t1, {(0, 1)}, w))
            s2, e2, t2 = seq_traversal(al, N)
            b.append(count_ks(s2, e2, t2, {(0, 1)}, w))
            s3, e3, t3 = seq_traversal(al, N, merge_signs=True)
            c.append(count_ks(s3, e3, t3, {(0, 1)}, w))
        sm_h.append(np.mean(a))
        sm_t.append(np.mean(b))
        sm_s.append(np.mean(c))
    fig, ax = plt.subplots(figsize=(3.35, 2.4))
    x = np.array(ns) / N
    ax.plot(x, ex_h, "-", color=C["lmk"], label="Thm. 4.1 (Horner)")
    ax.plot(x, sm_h, "o", color=C["lmk"], mfc="none")
    ax.plot(x, ex_t, "-", color=C["sgn"], label="Thm. 4.2 (traversal)")
    ax.plot(x, sm_t, "s", color=C["sgn"], mfc="none")
    ax.plot(x, ex_s, "-", color=C["sp"], label="Thm. 4.3 (signed)")
    ax.plot(x, sm_s, "^", color=C["sp"], mfc="none")
    ax.set_xlabel("density $n/N$")
    ax.set_ylabel("automorphism key switches")
    ax.legend(loc="upper left", framealpha=0.9, handlelength=1.6)
    save(fig, "fig_exact")


def fig_ksK():
    p = GAUSS
    n, N, w = p.n, p.N, p.window
    Ks = list(range(0, 8))
    ex = [an.ks_traversal_alg(K, w, n, N) for K in Ks]
    rng = np.random.default_rng(9)
    sim, gir, gir2 = [], [], []
    for K in Ks:
        v = []
        for _ in range(150):
            al = (2 * rng.integers(0, N, n) + 1) % (2 * N)
            s, e, t = seq_traversal(al, N)
            v.append(count_ks(s, e, t, contiguous_S(K), w))
        sim.append(np.mean(v))
        g1, g2 = [], []
        for _ in range(200):
            at = rng.uniform(0, 2 * N, n)
            g1.append(girih_ks(at, N, K=K, w=w, rho=1.25)[0])
            g2.append(girih_ks(at, N, K=K, w=w, rho=1.5)[0])
        gir.append(max(np.mean(g1), 5e-3))
        gir2.append(max(np.mean(g2), 5e-3))
    fig, ax = plt.subplots(figsize=(3.35, 2.4))
    ax.semilogy(Ks, ex, "-", color=C["sp"], label="$S$-param, Thm. 4.4")
    ax.semilogy(Ks, sim, "o", color=C["sp"], mfc="none",
                label="$S$-param, measured")
    ax.semilogy(Ks, gir, "s-", color=C["gir"], label=r"Girih, $\rho=1.25$")
    ax.semilogy(Ks, gir2, "^--", color=C["gir"], mfc="none",
                label=r"Girih, $\rho=1.5$")
    ax.set_xlabel("shortcut radius $K$   (key size $(2K{+}3)n$)")
    ax.set_ylabel("automorphism key switches")
    ax.legend(loc="lower left", framealpha=0.9, handlelength=1.8)
    save(fig, "fig_ksK")


def fig_trans():
    p = GAUSS
    n, N = p.n, p.N
    lab, val = [], []
    for d in range(0, 5):
        for s in (1, -1):
            if d == 0 and s == 1:
                continue
            lab.append(("$(%d,%s)$" % (d, "+" if s == 1 else "-")))
            val.append(an.trans_prob(d, s, n, N))
    order = np.argsort(-np.array(val))
    fig, ax = plt.subplots(figsize=(3.35, 2.2))
    ax.bar(range(len(val)), [val[i] for i in order], color=C["sp"], width=0.65)
    ax.set_xticks(range(len(val)))
    ax.set_xticklabels([lab[i] for i in order], rotation=60, fontsize=7)
    ax.set_xlabel(r"transition type $(\delta,\sigma)$, decreasing frequency")
    ax.set_ylabel("expected count")
    for k, i in enumerate(order[:6]):
        ax.text(k, val[i] + 2, "%.0f" % val[i], ha="center", fontsize=6.5)
    save(fig, "fig_trans")


def fig_budget():
    p = GAUSS
    n, N, w = p.n, p.N, p.window
    rhos = [1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5]
    rng = np.random.default_rng(21)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35))
    for K, mk in ((1, "o-"), (2, "s-"), (3, "^-"), (4, "d-")):
        ys, fs = [], []
        for r in rhos:
            v, u = [], []
            for _ in range(40):
                at = rng.uniform(0, 2 * N, n)
                k, us, _, _ = girih_ks(at, N, K=K, w=w, rho=r)
                v.append(k)
                u.append(us)
            ks = max(np.mean(v), 1e-2)
            ys.append(ks)
            f, _, _ = no.method_failure(p, n, ks, 2.0, float(np.mean(u)))
            fs.append(f)
        axes[0].semilogy(rhos, ys, mk, label="$K=%d$" % K)
        axes[1].plot(rhos, fs, mk, label="$K=%d$" % K)
    axes[0].set_xlabel(r"noise budget $\rho$")
    axes[0].set_ylabel("automorphism key switches")
    axes[0].legend(loc="upper right", ncol=2, handlelength=1.6)
    axes[1].axhline(-32, color="k", ls=":", lw=0.9)
    axes[1].text(1.02, -30, "target $2^{-32}$", fontsize=6.5)
    axes[1].set_xlabel(r"noise budget $\rho$")
    axes[1].set_ylabel(r"$\log_2$ gate failure probability")
    axes[1].legend(loc="lower left", ncol=2, handlelength=1.6)
    save(fig, "fig_budget")


def fig_sheets():
    n, Nphi, w = 465, 1024, 12
    budgets = [4, 6, 8, 10, 12, 14, 16]
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    for s, mk in ((1, "o-"), (2, "s-"), (4, "^-"), (8, "d-")):
        ys = []
        for b in budgets:
            K = max(0, b // s - 1)
            ys.append(max(an.sheet_ks(K, w, n, Nphi, s), 1e-2))
        ax.semilogy(budgets, ys, mk, label="$s=%d$" % s)
    ax.set_xlabel(r"shortcut budget $\sharp S$")
    ax.set_ylabel("automorphism key switches")
    ax.legend(title=r"cyclic factors", loc="upper right", handlelength=1.6,
              title_fontsize=7)
    save(fig, "fig_sheets")


def fig_window():
    p = GAUSS
    n, N = p.n, p.N
    ws = list(range(1, 25))
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    for K, mk in ((0, "-"), (2, "--"), (4, "-.")):
        ax.plot(ws, [an.ks_traversal_alg(K, w, n, N) for w in ws], mk,
                color=C["sp"], label="$K=%d$, exact" % K)
    rng = np.random.default_rng(31)
    for K, mk in ((0, "o"), (2, "s"), (4, "^")):
        pts = []
        for w in (1, 2, 4, 8, 12, 16, 20, 24):
            v = []
            for _ in range(60):
                al = (2 * rng.integers(0, N, n) + 1) % (2 * N)
                s, e, t = seq_traversal(al, N)
                v.append(count_ks(s, e, t, contiguous_S(K), w))
            pts.append((w, np.mean(v)))
        ax.plot([x[0] for x in pts], [x[1] for x in pts], mk, mfc="none",
                color=C["gir"])
    ax.set_yscale("log")
    ax.set_xlabel("window size $w$")
    ax.set_ylabel("automorphism key switches")
    ax.legend(loc="upper right", handlelength=2.0)
    save(fig, "fig_window")


def fig_time():
    rows = read_bench()
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    xs = np.array([float(r["ntt_meas"]) for r in rows])
    ys = np.array([float(r["time_ms"]) for r in rows])
    for r in rows:
        m = r["method"]
        col = (C["ap"] if m.startswith("AP") else
               C["ginx"] if m.startswith("GINX") else
               C["sp"] if m.startswith("S-param") else
               C["gir"] if m.startswith("Girih") else
               C["sgn"] if m.startswith("Signed") else C["lmk"])
        ax.plot(float(r["ntt_meas"]), float(r["time_ms"]), "o", color=col)
    cf = np.polyfit(xs, ys, 1)
    xx = np.linspace(xs.min(), xs.max(), 10)
    ax.plot(xx, np.polyval(cf, xx), "k--", lw=0.9,
            label="linear fit, $R^2=%.4f$" %
                  (1 - np.var(ys - np.polyval(cf, xs)) / np.var(ys)))
    ax.set_xlabel("NTTs per blind rotation")
    ax.set_ylabel("wall-clock time (ms)")
    ax.legend(loc="upper left", handlelength=1.8)
    save(fig, "fig_time")


def fig_large():
    p = LARGE
    n, N, w = p.n, p.N, p.window
    Ks = list(range(0, 8))
    ex = [an.ks_traversal_alg(K, w, n, N) for K in Ks]
    rng = np.random.default_rng(77)
    gir = []
    for K in Ks:
        v = []
        for _ in range(25):
            at = rng.uniform(0, 2 * N, n)
            v.append(girih_ks(at, N, K=K, w=w, rho=1.25)[0])
        gir.append(max(np.mean(v), 1e-2))
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    ax.semilogy(Ks, ex, "o-", color=C["sp"], label="$S$-param [AC'25]")
    ax.semilogy(Ks, gir, "s-", color=C["gir"], label=r"Girih, $\rho=1.25$")
    ax.set_xlabel("shortcut radius $K$")
    ax.set_ylabel("automorphism key switches")
    ax.set_title("$n=834$, $N=2048$", fontsize=8)
    ax.legend(loc="lower left", handlelength=1.8)
    save(fig, "fig_large")


if __name__ == "__main__":
    fig_pareto()
    fig_exact()
    fig_ksK()
    fig_trans()
    fig_budget()
    fig_sheets()
    fig_window()
    fig_time()
    fig_large()


def fig_hist():
    p = GAUSS
    n, N, w = p.n, p.N, p.window
    rng = np.random.default_rng(555)
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    for K, col, lab in ((0, C["sp"], "$K=0$"), (2, C["sgn"], "$K=2$")):
        v = []
        for _ in range(4000):
            al = (2 * rng.integers(0, N, n) + 1) % (2 * N)
            s, e, t = seq_traversal(al, N)
            v.append(count_ks(s, e, t, contiguous_S(K), w))
        v = np.array(v, dtype=float)
        m = an.ks_traversal_alg(K, w, n, N)
        ax.hist((v - m), bins=40, density=True, color=col, alpha=0.55,
                label=f"{lab}, s.d.$={v.std():.1f}$")
        ax.axvline(0, color=col, lw=0.9, ls="--")
    ax.set_xlabel("deviation from the closed form")
    ax.set_ylabel("density")
    ax.legend(loc="upper right", handlelength=1.4)
    save(fig, "fig_hist")
