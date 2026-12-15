"""Figure of the YADE piles pushed from below, coarse-grained with PySammos.

    python figure.py [big|small]          (default big)

(a-d) one pile per panel, at the end of the map window (the last 10 injection dumps). Left half: grains, in
bands of initial height, injected (conduit) grains in pink, fixed spheres dark; 3D: the section z = 0.
Right half: friction mu = tau/p of the CG stress averaged over the window, with the CG velocity (arrow
V_p = piston velocity). Dashed: surface of the static pile before the injection.
(e) mu of the deforming zone (shear-rate weighted, above the base, each node in its own principal frame, mean
of the two halves; friction.py Rflow_*) from the CG stress (black line) and the stress-force-fabric
contributions (fabric, normal-force and tangential-force anisotropy), which add up to mu_SFF with its cross term.
Reads analysis/out/<case>_wAA-BB.npz (friction.py) and data/<case>/particles.*.dump.
"""
import glob
import os
import re
import sys

try:
    import figcheck  # optional: checks that no text covers the data
except ImportError:
    figcheck = None
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import EllipseCollection  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/analysis/out"
VP, D = 0.01, 2.0                                    # piston velocity (m/s), mean grain diameter (mm)
BAND, INJ, FIX, INK = ("#e6e1d6", "#a8a294"), "#e24d8b", "#3b3b3b", "#1f1f1f"
PARTS = [("a_c", "fabric", "#6b8fbf"), ("a_n", "normal force", "#c9845a"), ("a_t", "tangential force", "#7fae8a")]
MU_CMAP = ListedColormap(plt.get_cmap("Greens")(np.linspace(0.12, 1.0, 256)))
MU_NORM = Normalize(0.0, 1.0)

SIZE = sys.argv[1] if len(sys.argv) > 1 else "big"
PREFIX = {"big": "big", "small": "pile", "mini": "mini"}[SIZE]
CASES = [(f"{PREFIX}2d_bo0", "2D, Bo = 0", 2), (f"{PREFIX}2d_bo5", "2D, Bo = 5", 2),
         (f"{PREFIX}3d_bo0", "3D, Bo = 0", 3), (f"{PREFIX}3d_bo5", "3D, Bo = 5", 3)]
FIGNAME = f"{ROOT}/analysis/fig_pile_{SIZE}.png"
PHI_EDGE = 0.5          # pile outline: CG solid fraction above half its bulk value (its value at a free surface)


def npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def load(tag, dim):
    """The map window of one run: the 10-dump window that ends last (else the window that ends last)."""
    run = f"{ROOT}/data/{tag}"
    W = []
    for f in glob.glob(f"{OUT}/{tag}_w*.npz"):
        a, b = map(int, re.search(r"_w(\d+)-(\d+)\.npz$", f).groups())
        W.append((b - a == 9, b, a, f))
    if not W or not os.path.isdir(run):
        return None
    _, b, a, f = max(W)
    return dict(run=run, a=a, b=b, R=npz(f), dim=dim)


def bulk(R):
    """Nodes inside the pile outline: in each column, every node up to the highest node where the CG solid fraction
    is above PHI_EDGE x its 90th percentile (largest connected part). Pores inside the pile stay in the map."""
    x, y = np.round(R["x"] * 1e3, 4), np.round(R["y"] * 1e3, 4)
    xs, ys = np.unique(x), np.unique(y)
    I, J = np.searchsorted(ys, y), np.searchsorted(xs, x)
    phib = np.percentile(R["phi"][R["phi"] > 0.05], 90)
    B = np.zeros((len(ys), len(xs)), bool)
    B[I, J] = (R["phi"] > PHI_EDGE * phib) & (y > 0)
    lab, n = ndimage.label(B)
    if n > 1:
        B = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
    top = np.where(B.any(axis=0), len(ys) - 1 - np.argmax(B[::-1], axis=0), -1)
    return (np.arange(len(ys))[:, None] <= top[None, :])[I, J]


def region(R, keys):
    """Deforming zone from friction.py (Rflow_*: right and left half), mean of the two halves."""
    return {k: float(np.nanmean(R[f"Rflow_{k}"])) for k in keys}


def on_grid(R, values, mask):
    x, y = np.round(R["x"] * 1e3, 4), np.round(R["y"] * 1e3, 4)
    xs, ys = np.unique(x), np.unique(y)
    Z = np.full((len(ys), len(xs)), np.nan)
    Z[np.searchsorted(ys, y), np.searchsorted(xs, x)] = np.where(mask, values, np.nan)
    return xs, ys, Z


def grains(run, k, dim):
    P = np.loadtxt(f"{run}/particles.{k:04d}.dump", skiprows=9)
    x, y, z, r = (P[:, j] * 1e3 for j in (1, 2, 3, 8))
    fixed = P[:, 13] == 1
    pile = ~fixed & (y > -0.5)
    half = np.abs(x[pile]).max() + 2 * D                                        # extent of the pile
    rs = r if dim == 2 else np.sqrt(np.clip(r ** 2 - z ** 2, 0.0, None))          # 3D: section by z = 0
    keep = rs > 0.05 * r
    return dict(x=x[keep], y=y[keep], r=rs[keep], fixed=fixed[keep], inj=P[keep, 14] == 1, y0=P[keep, 15] * 1e3,
                half=half, top=(y + r)[~fixed].max())


def surface(run, dim):
    """Top of the static pile (dump 0000) in bins of one grain diameter."""
    P = np.loadtxt(f"{run}/particles.0000.dump", skiprows=9)
    g = (P[:, 13] == 0) & (P[:, 2] > 0)
    if dim == 3:
        g &= np.abs(P[:, 3]) < 2e-3
    x, top = P[g, 1] * 1e3, (P[g, 2] + P[g, 8]) * 1e3
    edges = np.arange(x.min() - 1e-6, x.max() + D, D)
    i = np.digitize(x, edges)
    return np.array([(x[i == k].mean(), top[i == k].max()) for k in np.unique(i)])


def nice(v):
    e = 10 ** np.floor(np.log10(v))
    return min((m * e for m in (1, 2, 5, 10)), key=lambda c: abs(c - v))


def extent(G, S0):
    """Axes limits of one pile panel: half width and top (mm), and the height/width of its axes."""
    half, top = G["half"], max(G["top"], S0[:, 1].max())
    return half, top, (1.12 * top + 3 * D) / (2 * (half + D))


def panel(ax, C, G, S0):
    ax.set_anchor("S")                                        # the bases of the two piles of a row line up
    ax.set_axis_off()
    if C is None:
        return None
    R = C["R"]
    half, top, _ = extent(G, S0)
    ax.set_aspect("equal")
    ax.set_xlim(-half - D, half + D)
    ax.set_ylim(-3 * D, 1.12 * top)
    band = nice(top / 10)
    col = np.array(BAND)[(np.floor(G["y0"] / band) % 2).astype(int)]
    col = np.where(G["inj"], INJ, col)
    g = ~G["fixed"]
    left = EllipseCollection(2 * G["r"][g], 2 * G["r"][g], np.zeros(g.sum()), units="xy",
                             offsets=np.c_[G["x"][g], G["y"][g]], offset_transform=ax.transData,
                             facecolors=col[g], edgecolors="none")
    ax.add_collection(left)
    left.set_clip_path(Rectangle((-10 * half, -10 * half), 10 * half, 20 * half, transform=ax.transData))
    f = G["fixed"]
    ax.add_collection(EllipseCollection(2 * G["r"][f], 2 * G["r"][f], np.zeros(f.sum()), units="xy",
                                        offsets=np.c_[G["x"][f], G["y"][f]], offset_transform=ax.transData,
                                        facecolors=FIX, edgecolors="none"))
    ok = bulk(R) & (R["p"] > 0) & (R["x"] > 0) & (R["y"] > 0)
    xs, ys, Z = on_grid(R, R["mu"], ok)
    ax.pcolormesh(xs, ys, np.ma.masked_invalid(Z), cmap=MU_CMAP, norm=MU_NORM, shading="nearest", rasterized=True)
    _, _, VX = on_grid(R, R["vx"], ok)
    _, _, VY = on_grid(R, R["vy"], ok)
    m = max(1, int(round(half / 14 / (xs[1] - xs[0]))))
    X, Y = np.meshgrid(xs, ys)
    sl = (slice(m // 2, None, m), slice(m // 2, None, m))
    X, Y, VX, VY = X[sl], Y[sl], VX[sl], VY[sl]
    sp = np.hypot(VX, VY)
    show = np.isfinite(sp) & (sp > 0.03 * VP)
    cap = np.minimum(1.0, 1.5 * VP / np.where(sp > 0, sp, 1.0))
    q = ax.quiver(X[show], Y[show], (VX * cap)[show], (VY * cap)[show], angles="xy", scale_units="xy",
                  scale=VP / (half / 10), width=0.0045, headwidth=3.5, headlength=4, color=INK, zorder=4)
    ax.plot(S0[:, 0], S0[:, 1], ls=(0, (3, 2)), lw=0.8, color=INK, zorder=5)
    L = nice(half / 3)
    yb = 1.0 * top
    ax.plot([half - L, half], [yb, yb], color=INK, lw=1.5, solid_capstyle="butt")
    ax.text(half - L / 2, yb + 0.03 * top, f"{L:g} mm", ha="center", va="bottom", fontsize=7.5)
    return q


def main():
    data = [load(tag, dim) for tag, _, dim in CASES]
    geo = [(None, None) if C is None else (grains(C["run"], C["b"], C["dim"]), surface(C["run"], C["dim"]))
           for C in data]
    # row heights (inches) from the shape of the piles, whose axes are equal: no empty band above flat piles
    width, gap, top_m, bot_m = 0.94 * 7.4 / 2.05, 0.42, 0.30, 0.55
    rows = [width * max((extent(G, S)[2] for G, S in geo[r:r + 2] if G is not None), default=0.4) + 0.05
            for r in (0, 2)] + [0.28, 2.1]
    H = sum(rows) + 3 * gap + top_m + bot_m
    fig = plt.figure(figsize=(7.4, H))
    gs = fig.add_gridspec(4, 2, height_ratios=rows, hspace=gap / np.mean(rows), wspace=0.05,
                          left=0.03, right=0.97, top=1 - top_m / H, bottom=bot_m / H)
    quiv = None
    for i, ((tag, label, dim), C) in enumerate(zip(CASES, data)):
        q = panel(fig.add_subplot(gs[i // 2, i % 2]), C, *geo[i])
        bb = gs[i // 2, i % 2].get_position(fig)                   # title at the top of the cell
        fig.text(bb.x0, bb.y1 + 0.04 / H, "$\\mathbf{" + "abcd"[i] + "}$   " + label, ha="left", va="bottom",
                 fontsize=9)
        quiv = quiv or q
    lax = fig.add_subplot(gs[2, :])
    lax.set_axis_off()
    cax = lax.inset_axes([0.03, 0.42, 0.30, 0.22])
    cb = fig.colorbar(ScalarMappable(MU_NORM, MU_CMAP), cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=7.5, length=2)
    cb.set_label("μ = τ/p", fontsize=8, labelpad=1)
    lax.legend(handles=[Patch(color=INJ, label="injected grains"), Patch(color=BAND[1], label="layers"),
                        Line2D([], [], ls=(0, (3, 2)), lw=0.8, color=INK, label="static surface")],
               loc="center left", bbox_to_anchor=(0.40, 0.5), ncol=3, frameon=False, fontsize=8,
               handlelength=1.6, columnspacing=1.2)
    if quiv is not None:
        bb = lax.get_position()                                 # key in the legend row (figure coordinates)
        lax.quiverkey(quiv, bb.x0 + 0.92 * bb.width, bb.y0 + 0.5 * bb.height, VP, "$V_p$", labelpos="E",
                      coordinates="figure", fontproperties={"size": 8})

    sub = gs[3, :].subgridspec(1, 3, width_ratios=[0.08, 0.62, 0.30], wspace=0.0)
    bax = fig.add_subplot(sub[1])
    labels, top = [], 0.0
    for i, ((tag, label, dim), C) in enumerate(zip(CASES, data)):
        labels.append(label.replace(", ", "\n"))
        if C is None:
            continue
        v = region(C["R"], ["mu", "mu_sff"] + [k for k, _, _ in PARTS])
        y0 = 0.0
        for k, _, c in PARTS:
            h = v[k]
            bax.bar(i, h, bottom=y0, width=0.5, color=c, edgecolor="white", linewidth=1.0)
            y0 += h
        bax.hlines(v["mu"], i - 0.34, i + 0.34, color=INK, lw=2.0, zorder=5)
        top = max(top, y0, v["mu"])
        print(f"{tag}: window {C['a']}-{C['b']}  mu {v['mu']:.3f}  mu_SFF {v['mu_sff']:.3f}  " +
              "  ".join(f"{n} {v[k]:.3f}" for k, n, _ in PARTS))
    bax.set_xticks(range(len(CASES)), labels, fontsize=8)
    bax.set_xlim(-0.6, len(CASES) - 0.4)
    bax.set_ylim(0, max(0.8, 1.12 * top))
    bax.set_ylabel("μ of the deforming zone", fontsize=8)
    bax.tick_params(labelsize=7.5)
    bax.yaxis.grid(True, color="#e3e3e3", lw=0.6)
    bax.set_axisbelow(True)
    for sname in ("top", "right"):
        bax.spines[sname].set_visible(False)
    bax.set_title("$\\mathbf{e}$", loc="left", fontsize=9, pad=3)
    leg = bax.legend(handles=[Line2D([], [], color=INK, lw=2.0, label="CG stress")], loc="upper left",
                     bbox_to_anchor=(1.04, 1.0), frameon=False, fontsize=8)
    bax.add_artist(leg)
    bax.legend(handles=[Patch(color=c, label=n) for _, n, c in PARTS[::-1]], loc="lower left",
               bbox_to_anchor=(1.04, 0.0), frameon=False, fontsize=8, title="SFF", title_fontsize=8,
               alignment="left")
    if figcheck is not None:
        figcheck.check(fig)
    fig.savefig(FIGNAME, dpi=300)
    print("wrote", FIGNAME)


if __name__ == "__main__":
    main()
