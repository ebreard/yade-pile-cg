"""Granular pile poured on a rough base, then pushed from below through a central conduit.

    yade -n -x -j THREADS pile.py DIM BOND OUTDIR [SIZE [RESTART]]

DIM 2: spheres moving in the x-y plane (z blocked); DIM 3: spheres in 3D. Gravity along -y.
BOND: Bond number Bo = F_c / (m g) of a mean grain (d = 2 mm); 0 = cohesionless.
SIZE: small (default; 2D base half-width 60 d, 3D base radius 25 d, the pile reaches the base edge and keeps
spilling over it: not static) or big (pile of NPOUR grains on a base of half-width 400 d or radius 80 d, wide
enough for the slumped pile; conduit 20 d and 14 d; the pile spans many CG widths c = 1.5 d) or mini (the small
pile and conduit on a base wide enough to hold it static: half-width 160 d, radius 50 d; used to restart the
small runs).
RESTART: a saved pile (pile_static.yade.gz or pile_settling.yade.gz of an earlier run): load it, widen the base
to the SIZE geometry (grains falling past the old edge that overlap an added base sphere are removed), settle
until static, then inject as below (no pour).

Contacts (CohFrictMat): linear springs kn = E R*, ks = 0.3 kn, Coulomb friction 0.5, rolling and
twisting resistance 0.1 (elastic-plastic moments). With Bo > 0 every new grain-grain contact becomes
a bond of tensile and shear strength F_c = Bo m g (fragile: once broken it stays broken until the
two grains separate). Grains never bond to the fixed spheres. Cundall damping 0.3 on the total force
(YADE default dampGravity = True): with dampGravity = False a resting grain's contact force is damped by
0.7 and the packing carries weight/0.7 (found in the first runs). Fixed spheres do not interact with
each other (groupMask 3, collider avoidSelfInteractionMask 2).

Phases: pour NPOUR grains from a source that follows the apex (grains falling off the base are
removed); settle at least 1 s and until static: 99 % of the grains below 0.1 mm/s and the fixed spheres
carrying the weight to 0.5 % (checkpoint pile_settling.yade.gz every 2 s; after 20 s the run stops there);
a piston of fixed spheres rises at VP through the conduit and pushes the conduit grains into the pile;
relax 0.5 s.

Dumps for PySammos (LAMMPS format, read by its lammps reader):
  particles.NNNN.dump  id x y z vx vy vz diameter radius mass v_pvol v_pdens c_Z v_fixed v_inj y0
  contacts.NNNN.dump   id1 id2 fx fy fz cx cy cz fn bond mx my mz
fx..fz is the force on id1 from id2 (phys force, checked against O.forces at every dump), cx..cz
the contact point, fn the signed normal force (> 0 compression), bond = 1 for an intact bond,
mx..mz the contact moment on id1. Positions are at the time of the forces (x - v dt after the step).
"""
import sys, os, math, time, random
import numpy as np
from yade import *
from yade import utils

DIM, BOND, OUT = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
SIZE = sys.argv[4] if len(sys.argv) > 4 else "small"
RESTART = sys.argv[5] if len(sys.argv) > 5 else ""             # saved pile (.yade.gz) to settle on, then inject
QUICK = os.environ.get("QUICK") == "1"
os.makedirs(OUT, exist_ok=True)
random.seed(1)

d, rho, E, g, VP = 2e-3, 2500.0, 5e5, 9.81, 0.01
rmin, rmax = (0.8e-3, 1.2e-3) if DIM == 2 else (0.9e-3, 1.1e-3)
mg = rho * 4 / 3 * math.pi * (d / 2) ** 3 * g                  # weight of a mean grain
coh = BOND * mg / (d / 2) ** 2                                  # YADE bond strength = coh * R_min^2
# base half-width (2D) or radius (3D), conduit width or diameter, conduit depth (= piston travel),
# grains poured, pour rate (1/s), source half-width, dump interval during the injection (s)
GEOM = {(2, "small"): (60 * d, 8 * d, 24 * d, 6000, 400.0, 3 * d, 0.1),
        (2, "big"): (400 * d, 20 * d, 40 * d, 30000, 2500.0, 12 * d, 0.2),
        (3, "small"): (25 * d, 8 * d, 20 * d, 26000, 2600.0, 4 * d, 0.1),
        (3, "big"): (80 * d, 14 * d, 30 * d, 83000, 7000.0, 7 * d, 0.2),
        (2, "mini"): (160 * d, 8 * d, 24 * d, 6000, 400.0, 3 * d, 0.1),
        (3, "mini"): (50 * d, 8 * d, 20 * d, 26000, 2600.0, 4 * d, 0.1)}
HALF, WC, HC, NPOUR, RATE, RSRC, DT_DUMP = GEOM[(DIM, SIZE)]
# static = 99 % of the grains slower than VSTOP and the fixed spheres carry the weight to BW_TOL; the poured
# piles are steep and slump for many seconds (big2d_bo5, 13 Dec: base/weight 0.94 after a 4 s settle)
T_SETTLE, T_SETTLE_MAX, VSTOP, BW_TOL, T_RELAX = 1.0, 20.0, 1e-4, 0.005, 0.5
if QUICK:
    NPOUR, T_SETTLE, T_RELAX, HC_RUN = 300, 0.2, 0.1, 2 * d
else:
    HC_RUN = HC
DT_INS = 0.008

grain = O.materials.append(CohFrictMat(young=E, poisson=0.3, frictionAngle=math.atan(0.5), density=rho,
                                       isCohesive=BOND > 0, normalCohesion=coh, shearCohesion=coh,
                                       momentRotationLaw=True, etaRoll=0.1, etaTwist=0.1, label="grain"))
wall = O.materials.append(CohFrictMat(young=E, poisson=0.3, frictionAngle=math.atan(0.5), density=rho,
                                      isCohesive=False, momentRotationLaw=True, etaRoll=0.1, etaTwist=0.1,
                                      label="wall"))

# ---- fixed spheres: base, conduit wall, piston ----
FIXED, PISTON = set(), []
def add_fixed(p, piston=False):
    i = O.bodies.append(utils.sphere(p, d / 2, material=wall, fixed=True, mask=3))
    FIXED.add(i)
    if piston:
        PISTON.append(i)

if RESTART:
    O.load(RESTART)                                             # bodies, bonds, engines, time of the saved pile
    labels = [m.label for m in O.materials]
    grain, wall = labels.index("grain"), labels.index("wall")
    for b in O.bodies:
        if b is not None and not b.dynamic:
            FIXED.add(b.id)
            x, y, z = b.state.pos
            if abs(y + HC) < d / 4 and (abs(x) if DIM == 2 else math.hypot(x, z)) < WC / 2:
                PISTON.append(b.id)
    edge = max(abs(b.state.pos[0]) if DIM == 2 else math.hypot(b.state.pos[0], b.state.pos[2])
               for b in O.bodies if b is not None and b.id in FIXED and abs(b.state.pos[1]) < d / 4)
    nfix = len(FIXED)
    new = []                                                    # widen the base to HALF, same lattice
    if DIM == 2:
        x = edge + d
        while x <= HALF + 1e-9:
            new += [(x, 0, 0), (-x, 0, 0)]; x += d
    else:
        m = int(math.ceil(HALF / d)) + 1
        for i in range(-m, m):
            for j in range(-m, m):
                x, z = (i + 0.5) * d, (j + 0.5) * d
                if edge + 1e-9 < math.hypot(x, z) <= HALF:
                    new.append((x, 0, z))
    gone = []                                                   # grains falling past the old edge, in the way
    if new:
        Q = np.array(new)
        for b in O.bodies:
            if b is not None and b.id not in FIXED and b.state.pos[1] < 2 * d:
                if np.linalg.norm(Q - np.array(tuple(b.state.pos)), axis=1).min() < b.shape.radius + d / 2:
                    gone.append(b.id)
    for i in gone:
        O.bodies.erase(i)
    for p in new:
        add_fixed(p)
    print(f"restart from {RESTART} at t={O.time:.3f} s: base edge {edge:.3f} -> {HALF:.3f} m "
          f"({len(FIXED) - nfix} spheres added, {len(gone)} overlapping grains removed), "
          f"{len(PISTON)} piston spheres", flush=True)
elif DIM == 2:
    xw = WC / 2 + d / 2                                         # wall columns, flush with the base row
    x = xw
    while x <= HALF + 1e-9:
        add_fixed((x, 0, 0)); add_fixed((-x, 0, 0)); x += d
    for k in range(1, int(round(HC / d)) + 2):
        add_fixed((xw, -k * d, 0)); add_fixed((-xw, -k * d, 0))
    for k in range(int(round(WC / d))):
        add_fixed((-WC / 2 + d / 2 + k * d, -HC, 0), True)
else:
    rw = WC / 2 + d / 2                                         # wall rings, staggered
    n = int(math.ceil(2 * math.pi * rw / d))
    for k in range(int(round(HC / d)) + 2):
        for j in range(n):
            a = 2 * math.pi * (j + 0.5 * (k % 2)) / n
            add_fixed((rw * math.cos(a), -k * d, rw * math.sin(a)))
    m = int(math.ceil(HALF / d)) + 1                            # square lattice base outside the wall
    for i in range(-m, m):
        for j in range(-m, m):
            x, z = (i + 0.5) * d, (j + 0.5) * d
            if rw <= math.hypot(x, z) <= HALF:
                add_fixed((x, 0, z))
    add_fixed((0, -HC, 0), True)                                # piston: centre + rings of touching spheres
    for rp in [k * d for k in range(1, int(round(WC / 2 / d)))] + [WC / 2 - d / 2]:
        n = int(math.ceil(2 * math.pi * rp / (0.95 * d)))
        for j in range(n):
            a = 2 * math.pi * j / n
            add_fixed((rp * math.cos(a), -HC, rp * math.sin(a)), True)

if not RESTART:                                                 # a restart keeps the saved engines and dt
    O.engines = [
        ForceResetter(),
        InsertionSortCollider([Bo1_Sphere_Aabb()], avoidSelfInteractionMask=2),
        InteractionLoop([Ig2_Sphere_Sphere_ScGeom6D()],
                        [Ip2_CohFrictMat_CohFrictMat_CohFrictPhys(setCohesionOnNewContacts=BOND > 0)],
                        [Law2_ScGeom6D_CohFrictPhys_CohesionMoment(always_use_moment_law=True, useIncrementalForm=True)]),
        NewtonIntegrator(damping=0.3, dampGravity=True, gravity=(0, -g, 0)),
        PyRunner(command="pour()", virtPeriod=DT_INS, label="pourer"),
        PyRunner(command="cleanup()", virtPeriod=0.05),
        PyRunner(command="control()", virtPeriod=0.01),
    ]
    O.dt = 0.3 * rmin * math.sqrt(rho / E)

S = dict(phase="pour", n=0, ysrc=4 * d, recent=[], t0=0.0, k=0, next_dump=0.0, removed=0,
         inj=set(), y0={}, wall0=time.time(), next_print=0.0, next_pour_dump=0.0, kp=0,
         next_check=0.0, next_sprint=0.0, next_ckpt=0.0)
if RESTART:
    S.update(phase="settle", n=NPOUR, t0=O.time, next_print=O.time, next_pour_dump=1e30)
log = open(os.path.join(OUT, "log.csv"), "w")
log.write("k,time,iter,phase,n_grains,n_contacts,n_bonds,n_tensile,err_force,err_torque,"
          "base_over_weight,piston_y,vmax,unbalanced\n")
with open(os.path.join(OUT, "params.txt"), "w") as f:
    f.write(f"DIM={DIM} BOND={BOND} coh={coh} d={d} rho={rho} E={E} kn~E*R ks/kn=0.3 mu=0.5 eta_roll=0.1 "
            f"eta_twist=0.1 damping=0.3 dampGravity=True dt={O.dt} rmin={rmin} rmax={rmax} HALF={HALF} "
            f"WC={WC} HC={HC} NPOUR={NPOUR} RATE={RATE} RSRC={RSRC} DT_DUMP={DT_DUMP} SIZE={SIZE} VP={VP} "
            f"F_c(mean)={BOND * mg} mg={mg} settle: p99(|v|)<{VSTOP} |base/weight-1|<{BW_TOL} "
            f"max {T_SETTLE_MAX} s RESTART={RESTART}\n")


def grain_ids():
    return [b.id for b in O.bodies if b is not None and b.id not in FIXED]


def pour():
    """Drop a batch of grains at the source, without overlap with the batches still near it."""
    if S["phase"] != "pour" or S["n"] >= NPOUR:
        return
    near = []
    for i in S["recent"]:
        try:
            b = O.bodies[i]
        except IndexError:
            continue
        if b is not None and b.state.pos[1] > S["ysrc"] - 3 * d:
            near.append((b.state.pos, b.shape.radius))
    S["recent"] = S["recent"][-400:]
    nb = max(1, int(round(RATE * DT_INS)))
    placed = []
    for _ in range(20 * nb):
        if len(placed) == nb or S["n"] + len(placed) >= NPOUR:
            break
        r = random.uniform(rmin, rmax)
        if DIM == 2:
            p = Vector3(random.uniform(-RSRC, RSRC), S["ysrc"], 0)
        else:
            a, s = 2 * math.pi * random.random(), RSRC * math.sqrt(random.random())
            p = Vector3(s * math.cos(a), S["ysrc"], s * math.sin(a))
        if all((p - q).norm() > r + rq + 0.1 * d for q, rq in near + placed):
            placed.append((p, r))
    for p, r in placed:
        b = utils.sphere(p, r, material=grain, mask=1)
        b.state.vel = Vector3(0, -0.3, 0)
        if DIM == 2:
            b.state.blockedDOFs = "zXY"
        S["recent"].append(O.bodies.append(b))
    S["n"] += len(placed)


def cleanup():
    """Remove grains that fell off the base; move the source to 4 d above the resting apex."""
    top, gone = -1e9, []
    for b in O.bodies:
        if b is None or b.id in FIXED:
            continue
        x, y, z = b.state.pos
        rho_h = abs(x) if DIM == 2 else math.hypot(x, z)
        if (y < -3 * d and rho_h > WC / 2 + 2 * d) or y < -HC - 4 * d:
            gone.append(b.id)
        elif rho_h < RSRC + 2 * d and b.state.vel.norm() < 0.05:
            top = max(top, y)
    for i in gone:
        O.bodies.erase(i)
    S["removed"] += len(gone)
    if S["phase"] == "pour":
        S["ysrc"] = max(S["ysrc"], top + 4 * d)


def control():
    t = O.time
    if t >= S["next_print"]:
        S["next_print"] += 0.5
        print(f"t={t:.2f} s iter={O.iter} phase={S['phase']} poured={S['n']} removed={S['removed']} "
              f"wall={time.time() - S['wall0']:.0f} s", flush=True)
    if S["phase"] == "pour":
        if t >= S["next_pour_dump"]:
            S["next_pour_dump"] += 1.0
            dump(f"pour.{S['kp']:04d}", contacts=False); S["kp"] += 1
        if S["n"] >= NPOUR:
            S["phase"], S["t0"] = "settle", t
    elif S["phase"] == "settle" and t - S["t0"] >= T_SETTLE:
        if t < S["next_check"]:
            return
        S["next_check"] = t + 0.1
        free = [b for b in O.bodies if b is not None and b.id not in FIXED]
        v = np.array([b.state.vel.norm() for b in free])
        bw = -sum(O.forces.f(i)[1] for i in FIXED) / (g * sum(b.state.mass for b in free))
        p99 = float(np.percentile(v, 99))
        msg = f"p99 {p99:.2e} vmax {v.max():.2e} m/s, base/weight {bw:.4f}"
        if p99 > VSTOP or abs(bw - 1) > BW_TOL:
            if t - S["t0"] < T_SETTLE_MAX:
                if t >= S["next_sprint"]:
                    S["next_sprint"] = t + 0.5
                    print(f"settling t={t:.2f} s: {msg}", flush=True)
                if t >= S["next_ckpt"]:
                    S["next_ckpt"] = t + 2.0
                    O.save(os.path.join(OUT, "pile_settling.yade.gz"))
                return
            print(f"NOT STATIC after {t - S['t0']:.2f} s: {msg}; restart from pile_settling.yade.gz", flush=True)
            O.save(os.path.join(OUT, "pile_settling.yade.gz"))
            S["phase"] = "done"
            O.pause()
            return
        print(f"settled after {t - S['t0']:.2f} s: {msg}", flush=True)
        for b in O.bodies:                                     # tag the conduit grains and the heights
            if b is None:
                continue
            x, y, z = b.state.pos
            S["y0"][b.id] = y
            rho_h = abs(x) if DIM == 2 else math.hypot(x, z)
            if b.id not in FIXED and y < 0 and rho_h < WC / 2:
                S["inj"].add(b.id)
        dump(f"{S['k']:04d}"); S["k"] += 1
        O.save(os.path.join(OUT, "pile_static.yade.gz"))
        for i in PISTON:
            O.bodies[i].state.vel = Vector3(0, VP, 0)
        S["phase"], S["t0"], S["next_dump"] = "inject", t, t + DT_DUMP
    elif S["phase"] == "inject":
        if t >= S["next_dump"] - 0.5 * O.dt:
            S["next_dump"] += DT_DUMP
            dump(f"{S['k']:04d}"); S["k"] += 1
        if t - S["t0"] >= HC_RUN / VP:
            for i in PISTON:
                O.bodies[i].state.vel = Vector3(0, 0, 0)
            S["phase"], S["t0"] = "relax", t
    elif S["phase"] == "relax" and t - S["t0"] >= T_RELAX:
        dump(f"{S['k']:04d}"); S["k"] += 1
        O.save(os.path.join(OUT, "pile_final.yade.gz"))
        S["phase"] = "done"
        O.pause()


def write_dump(path, kind, header, rows, fmt, bounds):
    with open(path, "w") as f:
        f.write(f"ITEM: TIMESTEP\n{O.iter}\nITEM: NUMBER OF {kind}\n{len(rows)}\nITEM: BOX BOUNDS ff ff ff\n")
        for lo, hi in bounds:
            f.write(f"{lo:.6g} {hi:.6g}\n")
        f.write(f"ITEM: {'ATOMS' if kind == 'ATOMS' else 'ENTRIES'} {header}\n")
        np.savetxt(f, rows, fmt=fmt)


def dump(tag, contacts=True):
    bodies = [b for b in O.bodies if b is not None]
    ids = np.array([b.id for b in bodies])
    vel = np.array([tuple(b.state.vel) for b in bodies])
    pos = np.array([tuple(b.state.pos) for b in bodies]) - vel * O.dt   # positions at the time of the forces
    rad = np.array([b.shape.radius for b in bodies])
    mass = np.array([b.state.mass for b in bodies])
    fixed = np.array([b.id in FIXED for b in bodies], dtype=int)
    inj = np.array([b.id in S["inj"] for b in bodies], dtype=int)
    y0 = np.array([S["y0"].get(b.id, b.state.pos[1]) for b in bodies])
    bounds = [(pos[:, a].min() - d, pos[:, a].max() + d) for a in range(3)]
    Z = np.zeros(ids.max() + 1, dtype=int)
    stats = dict(nc=0, nb=0, nt=0, eF=np.nan, eT=np.nan, bw=np.nan)
    if contacts:
        rows = []
        for i in O.interactions:
            if not i.isReal or (i.id1 in FIXED and i.id2 in FIXED):
                continue
            f = -(i.phys.normalForce + i.phys.shearForce)
            mom = -(i.phys.moment_twist + i.phys.moment_bending)
            rows.append((i.id1, i.id2, *f, *i.geom.contactPoint, i.phys.normalForce.dot(i.geom.normal),
                         0 if i.phys.cohesionBroken else 1, *mom))
        C = np.array(rows).reshape(-1, 13)
        i1, i2 = C[:, 0].astype(int), C[:, 1].astype(int)
        f, cp, mom = C[:, 2:5], C[:, 5:8], C[:, 10:13]
        np.add.at(Z, i1, 1); np.add.at(Z, i2, 1)
        n = ids.max() + 1
        P = np.zeros((n, 3)); P[ids] = pos
        F = np.zeros((n, 3)); T = np.zeros((n, 3))
        np.add.at(F, i1, f); np.add.at(F, i2, -f)
        np.add.at(T, i1, np.cross(cp - P[i1], f) + mom); np.add.at(T, i2, np.cross(cp - P[i2], -f) - mom)
        dyn = ids[fixed == 0]
        Fy = np.array([tuple(O.forces.f(int(j))) for j in dyn]).reshape(-1, 3)
        Ty = np.array([tuple(O.forces.t(int(j))) for j in dyn]).reshape(-1, 3)
        stats = dict(nc=len(C), nb=int(C[:, 9].sum()), nt=int((C[:, 8] < 0).sum()),
                     eF=np.abs(F[dyn] - Fy).max() / max(np.abs(Fy).max(), 1e-30),
                     eT=np.abs(T[dyn] - Ty).max() / max(np.abs(Ty).max(), 1e-30),
                     bw=-F[list(FIXED)].sum(axis=0)[1] / (mass[fixed == 0].sum() * g))
        write_dump(os.path.join(OUT, f"contacts.{tag}.dump"), "ENTRIES",
                   "id1 id2 fx fy fz cx cy cz fn bond mx my mz", C,
                   ["%d", "%d"] + ["%.10g"] * 7 + ["%d"] + ["%.10g"] * 3, bounds)
    vol = 4 / 3 * math.pi * rad ** 3
    P = np.column_stack([ids, pos, vel, 2 * rad, rad, mass, vol, np.full(len(ids), rho), Z[ids], fixed, inj, y0])
    write_dump(os.path.join(OUT, f"particles.{tag}.dump"), "ATOMS",
               "id x y z vx vy vz diameter radius mass v_pvol v_pdens c_Z v_fixed v_inj y0", P,
               ["%d"] + ["%.10g"] * 11 + ["%d", "%d", "%d", "%.10g"], bounds)
    py = O.bodies[PISTON[0]].state.pos[1] if PISTON else np.nan
    vmax = np.linalg.norm(vel[fixed == 0], axis=1).max() if (fixed == 0).any() else 0.0
    log.write(f"{tag},{O.time:.6f},{O.iter},{S['phase']},{int((fixed == 0).sum())},{stats['nc']},{stats['nb']},"
              f"{stats['nt']},{stats['eF']:.3e},{stats['eT']:.3e},{stats['bw']:.5f},{py:.6f},{vmax:.4e},"
              f"{utils.unbalancedForce():.4e}\n")
    log.flush()
    print(f"dump {tag}: grains={int((fixed == 0).sum())} contacts={stats['nc']} bonds={stats['nb']} "
          f"tensile={stats['nt']} errF={stats['eF']:.2e} errT={stats['eT']:.2e} base/weight={stats['bw']:.4f}",
          flush=True)


O.run()
O.wait()
print("done", O.time, O.iter, f"wall {time.time() - S['wall0']:.0f} s", flush=True)
