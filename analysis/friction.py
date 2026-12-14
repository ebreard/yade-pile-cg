"""Friction of a coarse-grained YADE pile, with all its contributions.

    python friction.py OUT.npz H5 DIM RUN T0 TF

H5 is the PySammos output for dumps T0..TF of RUN (one dump, or time-averaged). Written to OUT.npz, per grid
node of the plane z = 0:

  x, y, phi, vx, vy, gdot     position, volume fraction, velocity, shear-rate magnitude (PySammos)
  p, mu                       pressure and friction of the symmetric part of the total stress
                              (contact + kinetic); 2D: in-plane invariants (Dxy/Pxy), 3D: Dxyz/Pxyz
  mu_ps                       PySammos friction of the same definition (uses sigma_xy only)
  asym                        |sigma_xy - sigma_yx| / (2 tau): antisymmetric part (contact moments)
  pk                          kinetic share of the pressure
From the contacts, kernel-weighted at the contact points (Lucy, cut-off c), summed over T0..TF:
  mu_c                        friction of the contact stress, sum of w l F (x) n
  mu_n, mu_t                  parts of mu_c carried by the normal and the tangential forces (they add up)
  ten                         share of the contact pressure carried by tensile (bond) forces, < 0
  mu_sff, mu_lin              stress-force-fabric friction with and without the cross terms
  a_c, a_n, a_t               fabric, normal-force and tangential-force contributions to mu_lin, each the
                              projection on the measured deviator direction (they add up to mu_lin)
2D SFF (normals on a circle): p(n) = (1 + A_c:nn)/2pi, g_n = g0 (1 + A_n:nn), g_t = g0 (I - nn) A_t n give
sigma_c ~ I (1 + A_c:A_n/4) + (A_c + A_n + A_t)/2, so mu = |A_c + A_n + A_t| / 2 / (1 + A_c:A_n/4) with
|X| = sqrt(X:X/2); A_c = 4 dev<nn>; A_n and A_t from least-squares fits (as PySammos does in 3D).
3D SFF: PySammos fields (Rothenburg and Bathurst 1989; cross terms, sff.py); linear weights 2/5, 2/5, 3/5.
Rflow_<q>, Rall_<q> (q = mu, mu_c, mu_n, mu_t, ten, mu_sff, a_c, a_n, a_t): the same quantities for the
deforming zone (shear-rate weights) and for the whole pile (uniform weights) above the base, for the right
and the left half of the pile, each node in its own principal frame (see region()); there mu_SFF =
a_c + a_n + a_t exactly, with the cross term in the pressure, and nodes where bonds make the mean normal
force small do not blow up.
"""
import sys
import numpy as np
import h5py
from scipy.spatial import cKDTree


def lucy(r, c):
    q = r / c
    return np.where(q < 1, (1 + 3 * q) * (1 - q) ** 3, 0.0)    # normalisation cancels in every ratio


def mag(X):
    """sqrt(X:X/2) for (..., d, d) symmetric traceless tensors."""
    return np.sqrt(0.5 * np.einsum("...ij,...ij->...", X, X))


def dev(X):
    d = X.shape[-1]
    return X - np.trace(X, axis1=-2, axis2=-1)[..., None, None] * np.eye(d) / d


def sym(X):
    return 0.5 * (X + np.swapaxes(X, -1, -2))


def contacts(run, t, dim):
    """Contact points, unit branch normals (id1 -> id2) and g = l F, F the force on id2 (> 0 along n in
    compression)."""
    P = np.loadtxt(f"{run}/particles.{t:04d}.dump", skiprows=9)
    C = np.loadtxt(f"{run}/contacts.{t:04d}.dump", skiprows=9)
    pos = np.zeros((int(P[:, 0].max()) + 1, 3))
    pos[P[:, 0].astype(int)] = P[:, 1:4]
    i1, i2 = C[:, 0].astype(int), C[:, 1].astype(int)
    b = (pos[i2] - pos[i1])[:, :dim]
    ell = np.linalg.norm(b, axis=1)
    n = b / ell[:, None]
    g = -ell[:, None] * C[:, 2:2 + dim]
    return C[:, 5:5 + dim], n, g


def features(n, g):
    """Per-contact quantities whose kernel-weighted sums give every moment used below."""
    dim = n.shape[1]
    gn = np.einsum("ci,ci->c", g, n)
    gt = g - gn[:, None] * n
    cols = [np.ones(len(n)),
            np.einsum("ci,cj->cij", n, n).reshape(len(n), -1),          # fabric
            np.einsum("ci,cj->cij", g, n).reshape(len(n), -1),          # contact stress
            (gn[:, None, None] * np.einsum("ci,cj->cij", n, n)).reshape(len(n), -1),   # normal part
            np.einsum("ci,cj->cij", gt, n).reshape(len(n), -1),         # tangential part
            np.minimum(gn, 0.0)]                                        # tensile normal forces
    if dim == 2:                                                        # 2D SFF fits, basis cos 2a, sin 2a
        c2, s2 = n[:, 0] ** 2 - n[:, 1] ** 2, 2 * n[:, 0] * n[:, 1]
        gts = -gt[:, 0] * n[:, 1] + gt[:, 1] * n[:, 0]                  # g_t along t = (-ny, nx)
        cols += [c2, s2, c2 * c2, c2 * s2, s2 * s2, gn, gn * c2, gn * s2, -gts * s2, gts * c2]
    return np.hstack([k[:, None] if k.ndim == 1 else k for k in cols])


def moments(run, steps, dim, nodes, c):
    M = 0.0
    tree_n = cKDTree(nodes)
    for t in steps:
        cp, n, g = contacts(run, t, dim)
        pairs = tree_n.sparse_distance_matrix(cKDTree(cp), c, output_type="ndarray")
        F = features(n, g)
        w = lucy(pairs["v"], c)
        Mt = np.zeros((len(nodes), F.shape[1]))
        np.add.at(Mt, pairs["i"], w[:, None] * F[pairs["j"]])
        M = M + Mt
    return M


def split(M, dim):
    k = 0
    out = {"w0": M[:, k]}; k += 1
    for name in ("nn", "S", "Sn", "St"):
        out[name] = M[:, k:k + dim * dim].reshape(-1, dim, dim); k += dim * dim
    out["ten"] = M[:, k]; k += 1
    out["sff"] = M[:, k:]
    return out


QR = ("mu", "mu_c", "mu_n", "mu_t", "ten", "mu_sff", "a_c", "a_n", "a_t")


def proj(X, E):
    """Projection of X on the unit deviator direction E: sqrt(X:X/2) if X is parallel to E."""
    return np.einsum("...ij,...ij->...", X, E) / np.sqrt(2)


def contact_parts(m, D):
    """Per node: unit deviator direction E of the contact stress, contact pressure pc, shear stress tc and its
    normal-force and tangential-force parts (tn + tt = tc), tensile part of the pressure tp."""
    with np.errstate(divide="ignore", invalid="ignore"):
        Sc = sym(m["S"])
        pc = np.trace(Sc, axis1=1, axis2=2) / D
        Dc = dev(Sc)
        E = Dc / np.sqrt(np.einsum("nij,nij->n", Dc, Dc))[:, None, None]
        return dict(E=E, pc=pc, tc=mag(Dc), tn=proj(dev(m["Sn"]), E), tt=proj(dev(sym(m["St"])), E),
                    tp=m["ten"] / D)


def sff2d(m, E):
    """2D stress-force-fabric fits on the circle at each node. p0 = w0 <g_n> / 2 is the contact pressure without
    the cross term (p_c = p0 (1 + A_c:A_n/4) exactly); a_k are the projections of A_k / 2 on E."""
    w0 = m["w0"]
    ok = w0 > 0
    c2, s2, c22, c2s2, s22, gn, gnc2, gns2, rt1, rt2 = m["sff"].T
    with np.errstate(divide="ignore", invalid="ignore"):
        Ac = 4 * dev(m["nn"] / w0[:, None, None])
        Gn = np.stack([np.stack([w0, c2, s2], -1), np.stack([c2, c22, c2s2], -1),
                       np.stack([s2, c2s2, s22], -1)], -2)
        Gt = np.stack([np.stack([s22, -c2s2], -1), np.stack([-c2s2, c22], -1)], -2)
        good = (ok & (np.linalg.cond(np.where(ok[:, None, None], Gn, np.eye(3))) < 1e8)
                & (np.linalg.cond(np.where(ok[:, None, None], Gt, np.eye(2))) < 1e8))
        bn = np.full((len(w0), 3), np.nan)
        bt = np.full((len(w0), 2), np.nan)
        bn[good] = np.linalg.solve(Gn[good], np.stack([gn, gnc2, gns2], -1)[good][..., None])[..., 0]
        bt[good] = np.linalg.solve(Gt[good], np.stack([rt1, rt2], -1)[good][..., None])[..., 0]
        tens = lambda a, b_: np.stack([np.stack([a, b_], -1), np.stack([b_, -a], -1)], -2)
        An = tens(bn[:, 1], bn[:, 2]) / bn[:, 0, None, None]
        At = tens(bt[:, 0], bt[:, 1]) / bn[:, 0, None, None]
        L = (Ac + An + At) / 2
        return dict(p0=w0 * bn[:, 0] / 2, mu_lin=mag(L), mu_sff=mag(L) / (1 + np.einsum("nij,nij->n", Ac, An) / 4),
                    a_c=proj(Ac / 2, E), a_n=proj(An / 2, E), a_t=proj(At / 2, E))


def region(w, N):
    """Weighted sums over a region, each node in its own principal frame (shear stresses are projections on the
    node's deviator direction, so rotating principal axes do not cancel). The SFF parts are p0 a_k summed over
    the contact pressure: they add up to mu_SFF, cross term included, and stay finite where bonds make the mean
    normal force (and p0) small."""
    S = lambda a: np.sum(w * a)
    pc = S(N["pc"])
    r = dict(mu=S(N["tau"]) / S(N["p"]), mu_c=S(N["tc"]) / pc, mu_n=S(N["tn"]) / pc, mu_t=S(N["tt"]) / pc,
             ten=S(N["tp"]) / pc)
    for k in ("a_c", "a_n", "a_t"):
        r[k] = S(N["p0"] * N[k]) / pc
    r["mu_sff"] = r["a_c"] + r["a_n"] + r["a_t"]
    return {k: float(v) for k, v in r.items()}


def main():
    out, h5, dim, run, t0, tf = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    with h5py.File(h5, "r") as f:
        H = {k: f[k][()] for k in f.keys()}
        d43 = f.attrs["phases_diameter_density"][0, 0]
    first = lambda a: a[0] if a.ndim > 1 or a.shape[0] == 1 else a
    xyz = H["positions"]
    phi = first(H["volume_fraction"])
    sig = first(H["total_stress_tensor_xyz"])
    kin = first(H["kinetic_tensor"])
    D = 2 if dim == 2 else 3
    s = sym(sig[:, :D, :D])
    p = np.trace(s, axis1=1, axis2=2) / D
    tau = mag(dev(s))
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = tau / p
        asym = np.abs(sig[:, 0, 1] - sig[:, 1, 0]) / (2 * tau)
        pk = np.trace(kin[:, :D, :D], axis1=1, axis2=2) / D / p
    mu_ps = first(H["frictional_coefficient_Dxy_Pxy" if dim == 2 else "frictional_coefficient_Dxyz_Pxyz"])
    v = first(H["velocity"])
    res = dict(x=xyz[:, 0], y=xyz[:, 1], phi=phi, vx=v[:, 0], vy=v[:, 1],
               gdot=first(H["shear_rate_tensor_xy_mag"]), p=p, mu=mu, mu_ps=mu_ps, asym=asym, pk=pk)

    c = 1.5 * d43                                               # PySammos cut-off for w = 0.75 d43
    nodes = xyz if dim == 3 else xyz[:, :2]
    m = split(moments(run, range(t0, tf + 1), D, nodes, c), D)
    ok = m["w0"] > 0
    cpn = contact_parts(m, D)
    E = cpn["E"]
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, q in (("mu_c", "tc"), ("mu_n", "tn"), ("mu_t", "tt"), ("ten", "tp")):
            res[k] = cpn[q] / cpn["pc"]
        if dim == 2:
            sf = sff2d(m, E)
        else:                                                   # PySammos anisotropy tensors, linear weights
            Ac, An, At = (first(H[k]) for k in ("fabric_anisotropy_tensor", "normal_force_anisotropy_tensor",
                                                 "tangential_force_anisotropy_tensor"))
            sf = dict(p0=cpn["pc"] / (1 + 2 / 15 * np.einsum("nij,nij->n", Ac, An)),   # p_c = p0 (1 + 2/15 A_c:A_n)
                      mu_lin=mag(0.4 * (Ac + An) + 0.6 * At),
                      a_c=proj(0.4 * Ac, E), a_n=proj(0.4 * An, E), a_t=proj(0.6 * At, E))
            if "contact_stress_tensor_SFF" in H:                # PySammos SFF stress with its cross terms
                Ss = sym(first(H["contact_stress_tensor_SFF"]))
                sf["mu_sff"] = mag(dev(Ss)) / (np.trace(Ss, axis1=1, axis2=2) / 3)
            else:
                sf["mu_sff"] = first(H["frictional_coefficient_SFF_Dxyz_Pxyz"])
    res.update({k: sf[k] for k in ("mu_lin", "mu_sff", "a_c", "a_n", "a_t")})

    N = dict(tau=tau, p=p, pc=cpn["pc"], tc=cpn["tc"], tn=cpn["tn"], tt=cpn["tt"], tp=cpn["tp"], p0=sf["p0"],
             a_c=sf["a_c"], a_n=sf["a_n"], a_t=sf["a_t"])
    valid = np.all([np.isfinite(a) for a in N.values()], axis=0)
    phib = np.percentile(phi[phi > 0.05], 90)
    base = ok & valid & (phi > 0.75 * phib) & (xyz[:, 1] > 2e-3) & (p > 0)
    N = {k: np.where(base, a, 0.0) for k, a in N.items()}
    for kind, wt in (("flow", np.nan_to_num(res["gdot"])), ("all", np.ones(len(p)))):
        vals = [region(np.where(base & side, wt, 0.0), N) for side in (xyz[:, 0] > 0, xyz[:, 0] < 0)]
        for q in QR:
            res[f"R{kind}_{q}"] = np.array([r[q] for r in vals])
    res["c"], res["d43"], res["dim"], res["t0"], res["tf"] = c, d43, dim, t0, tf
    np.savez_compressed(out, **res)

    print(f"{out}: nodes {base.sum()}")
    for kind in ("flow", "all"):
        print(f"  {kind:4s} right/left: " + "  ".join(f"{q} {res[f'R{kind}_{q}'][0]:.3f}/{res[f'R{kind}_{q}'][1]:.3f}"
                                                for q in QR))


if __name__ == "__main__":
    main()
