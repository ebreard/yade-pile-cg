"""Movie of the piles fed from below (the mini volcanoes): grains on the left of each pile, CG friction and CG
velocity on the right, as in figure.py; below the base, the top of the conduit (down to 30% of the pile height).

    python movie.py [small|mini|big] [K0]  frames in analysis/movie_frames_<size>/, movie analysis/mini_volcanoes_<size>.mp4

Needs the CG of every dump 0..ninj without averaging:
    cg_run.py data/<case>:cg/<case>/movie:DIM:0:NINJ
Stress, solid fraction and velocity are averaged over a centred window of up to 5 dumps (0.5 s) before mu = tau/p;
the static pile (dump 0) alone. A pile whose injection ends earlier holds its last dump, and the title says when
it ended. With K0, only the frames from K0 on are drawn again (the earlier ones are kept).
"""
import os
import subprocess
import sys

SIZE = sys.argv[1] if len(sys.argv) > 1 else "small"
sys.argv[1:] = [SIZE]                                  # figure.py reads the size at import
import numpy as np  # noqa: E402
import h5py  # noqa: E402
import figure as F  # noqa: E402
import friction as Fr  # noqa: E402
figcheck = F.figcheck
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import EllipseCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.legend_handler import HandlerPatch  # noqa: E402
from matplotlib.patches import FancyArrow, Patch, Rectangle  # noqa: E402

FPS, HOLD0, HOLD1 = 6, 2.0, 2.0          # dumps per second of movie; hold of the first and the last frame (s)
VP_IN = 0.28                             # on-screen length of a V_p arrow (inches), the same in every panel
LEG_PT = 11                              # legend font size (points)
DPI, SIZE_IN = 160, (12.0, 6.75)         # 1920 x 1080
FRAMES = f"{F.ROOT}/analysis/movie_frames_{SIZE}"
MOVIE = f"{F.ROOT}/analysis/" + {"mini": "mini_volcanoes_static_first.mp4"}.get(SIZE, f"mini_volcanoes_{SIZE}.mp4")
COLS = {"bo0": "no cohesion", "bo5": "cohesive (Bo = 5)"}
ROWS = {2: "2D", 3: "3D section"}


def last_inject(run):
    ks = [int(f[10:14]) for f in os.listdir(run) if f.startswith("particles.") and f[10:14].isdigit()]
    return max(ks) - 1                   # dumps 1..last-1 are the injection, the last one is after the relaxation


def clock(run):
    T = {}
    with open(f"{run}/log.csv") as f:
        next(f)
        for line in f:
            k, t = line.split(",")[:2]
            if k.isdigit():
                T[int(k)] = float(t)
    return {k: t - T[0] for k, t in T.items()}


def conduit_depth(run):
    with open(f"{run}/params.txt") as f:
        return 1e3 * float(next(w for w in f.read().split() if w.startswith("HC="))[3:])


def series(tag, n):
    with h5py.File(f"{F.ROOT}/cg/{tag}/movie/CG_Lucy_Monodisperse.h5", "r") as f:
        pos = f["positions"][()]
        phi, sig, vel = f["volume_fraction"][()], f["total_stress_tensor_xyz"][()], f["velocity"][()]
    pos = pos[0] if pos.ndim == 3 else pos
    assert len(phi) == n + 1, (tag, phi.shape)
    return pos, phi, sig, vel


def fields(S, k, n, dim):
    pos, phi, sig, vel = S
    h = 0 if k == 0 else min(2, k - 1, n - k)
    js = slice(k - h, k + h + 1)
    s = Fr.sym(sig[js].mean(0)[:, :dim, :dim])
    p = np.trace(s, axis1=1, axis2=2) / dim
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = Fr.mag(Fr.dev(s)) / p
    v = vel[js].mean(0)
    return dict(x=pos[:, 0] * 1.0, y=pos[:, 1] * 1.0, phi=phi[js].mean(0), p=p, mu=mu, vx=v[:, 0], vy=v[:, 1])


class VpArrow(HandlerPatch):
    """Legend arrow as long as a V_p arrow in the panels (the handle length is VP_IN), quiver head proportions."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        w = 0.022 * 72                                               # quiver shaft width (points)
        a = FancyArrow(-xdescent, height / 2 - ydescent, width, 0.0, width=w, head_width=3.5 * w,
                       head_length=4 * w, length_includes_head=True, color=F.INK, lw=0)
        a.set_transform(trans)
        return [a]


def grains_layer(ax, G, col, sel, clip):
    c = EllipseCollection(2 * G["r"][sel], 2 * G["r"][sel], np.zeros(sel.sum()), units="xy",
                          offsets=np.c_[G["x"][sel], G["y"][sel]], offset_transform=ax.transData,
                          facecolors=col[sel], edgecolors="none")
    ax.add_collection(c)
    if clip is not None:
        c.set_clip_path(Rectangle(clip[:2], clip[2], clip[3], transform=ax.transData))


def panel(ax, C, k):
    half, top, hc = C["half"], C["top"], C["hc"]
    G, R = C["G"][k], fields(C["S"], k, C["n"], C["dim"])
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(-half - F.D, half + F.D)
    ax.set_ylim(-hc - F.D, 1.12 * top)
    band = F.nice(top / 10)
    col = np.array(F.BAND)[(np.floor(G["y0"] / band) % 2).astype(int)]
    col = np.where(G["inj"], F.INJ, col)
    g = ~G["fixed"]
    big, ylo = 10 * (half + hc + top), -hc - F.D                     # a clip path replaces the axes clip:
    grains_layer(ax, G, col, g, (-big, ylo, big, big - ylo))         # left half: grains, cut at the panel bottom
    grains_layer(ax, G, col, g, (0.0, ylo, big, -ylo))               # right half: grains below the base only
    grains_layer(ax, G, np.full(len(col), F.FIX), G["fixed"], None)
    ok = F.bulk(R) & (R["p"] > 0) & (R["x"] > 0) & (R["y"] > 0)
    xs, ys, Z = F.on_grid(R, R["mu"], ok)
    ax.pcolormesh(xs, ys, np.ma.masked_invalid(Z), cmap=F.MU_CMAP, norm=F.MU_NORM, shading="nearest")
    _, _, VX = F.on_grid(R, R["vx"], ok)
    _, _, VY = F.on_grid(R, R["vy"], ok)
    m = max(1, int(round(half / 14 / (xs[1] - xs[0]))))
    X, Y = np.meshgrid(xs, ys)
    sl = (slice(m // 2, None, m), slice(m // 2, None, m))
    X, Y, VX, VY = X[sl], Y[sl], VX[sl], VY[sl]
    sp = np.hypot(VX, VY)
    show = np.isfinite(sp) & (sp > 0.03 * F.VP)
    cap = np.minimum(1.0, 1.5 * F.VP / np.where(sp > 0, sp, 1.0))
    q = ax.quiver(X[show], Y[show], (VX * cap)[show], (VY * cap)[show], angles="xy", scale_units="inches",
                  scale=F.VP / VP_IN, units="inches", width=0.022, headwidth=3.5, headlength=4, color=F.INK,
                  zorder=4)
    ax.plot(C["S0"][:, 0], C["S0"][:, 1], ls=(0, (3, 2)), lw=1.0, color=F.INK, zorder=5)
    L = F.nice(half / 3)
    ax.plot([half - L, half], [top, top], color=F.INK, lw=2.0, solid_capstyle="butt")
    ax.text(half - L / 2, 1.03 * top, f"{L:g} mm", ha="center", va="bottom", fontsize=10)
    return q


def frame(cases, k, t):
    fig = plt.figure(figsize=SIZE_IN, dpi=DPI)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.17], hspace=0.08, wspace=0.03,
                          left=0.035, right=0.995, top=0.925, bottom=0.02)
    q = None
    for i, C in enumerate(cases):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        q = panel(ax, C, min(k, C["n"]))
        if i < 2:
            ax.set_title(COLS[C["tag"][-3:]], fontsize=12, pad=6)
        if i % 2 == 0:
            bb = gs[i // 2, 0].get_position(fig)
            fig.text(0.012, bb.y0 + 0.5 * bb.height, ROWS[C["dim"]], rotation=90, ha="center", va="center",
                     fontsize=12)
    ended = {C["dim"]: C["T"][C["n"]] for C in cases if k > C["n"]}                # piles that hold their last dump
    title = "static piles, the injection starts" if k == 0 else f"t = {t:.1f} s of injection"
    title += "".join(f" ({d}D: ended at {te:.1f} s)" for d, te in sorted(ended.items()))
    fig.text(0.5, 0.985, title, ha="center", va="top", fontsize=14)
    lax = fig.add_subplot(gs[2, :])
    lax.set_axis_off()
    cax = lax.inset_axes([0.02, 0.55, 0.2, 0.2])
    cb = fig.colorbar(ScalarMappable(F.MU_NORM, F.MU_CMAP), cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=10, length=2)
    cb.set_label("CG friction μ = τ/p", fontsize=11, labelpad=2)
    arrow = Patch(color=F.INK, label="CG velocity, 10 mm/s")
    lax.legend(handles=[Patch(color=F.INJ, label="injected grains, 10 mm/s"),
                        Line2D([], [], ls=(0, (3, 2)), lw=1.0, color=F.INK, label="pile before injection"),
                        Patch(color=F.BAND[1], label="initial layers"), arrow],
               handler_map={arrow: VpArrow()}, loc="center left", bbox_to_anchor=(0.30, 0.5), ncol=2,
               frameon=False, fontsize=LEG_PT, handlelength=VP_IN * 72 / LEG_PT, columnspacing=2.5)
    if figcheck is not None:
        figcheck.check(fig)
    return fig


def main():
    cases = []
    for tag, _, dim in F.CASES:
        run = f"{F.ROOT}/data/{tag}"
        n = last_inject(run)
        G = {k: F.grains(run, k, dim) for k in range(n + 1)}
        S0 = F.surface(run, dim)
        top = max(max(g["top"] for g in G.values()), S0[:, 1].max())
        cases.append(dict(tag=tag, dim=dim, n=n, G=G, S0=S0, S=series(tag, n), T=clock(run), top=top,
                          half=max(g["half"] for g in G.values()), hc=min(conduit_depth(run), 0.3 * top)))
        print(f"{tag}: dumps 0..{n}, t(n) = {cases[-1]['T'][n]:.2f} s", flush=True)
    K = max(C["n"] for C in cases)
    ref = next(C for C in cases if C["n"] == K)["T"]
    for C in cases:                                                  # one clock for all panels
        assert all(abs(C["T"][k] - ref[k]) < 0.02 for k in range(C["n"] + 1)), C["tag"]
    os.makedirs(FRAMES, exist_ok=True)
    k0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for k in range(K + 1):
        if k < k0 and os.path.isfile(f"{FRAMES}/f{k:03d}.png"):
            continue
        fig = frame(cases, k, ref[k])
        fig.savefig(f"{FRAMES}/f{k:03d}.png", dpi=DPI)
        plt.close(fig)
        print(f"frame {k}/{K}", flush=True)
    seq = [(0, HOLD0)] + [(k, 1.0 / FPS) for k in range(1, K)] + [(K, HOLD1)]
    with open(f"{FRAMES}/list.txt", "w") as f:
        for k, dur in seq:
            f.write(f"file 'f{k:03d}.png'\nduration {dur:.6f}\n")
        f.write(f"file 'f{K:03d}.png'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{FRAMES}/list.txt",
                    "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-preset", "slow",
                    "-movflags", "+faststart", MOVIE], check=True)
    print("wrote", MOVIE)


if __name__ == "__main__":
    main()
