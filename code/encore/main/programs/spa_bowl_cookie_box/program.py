import numpy as np

PROVENANCE = {
    "DEMO_GRASP_XYZ": {"source": "pack.json demos[0..2].keyframes: mean EEF at "
                                 "the gripper_cmd=+1 (close) keyframe",
                       "allowed": True},
    "DEMO_RELEASE_XYZ": {"source": "pack.json demos[0..2].keyframes: mean EEF "
                                   "at the first gripper_cmd=-1 (release) "
                                   "keyframe", "allowed": True},
    "TIP_OFF": {"source": "debug-seed measurement (fs_..._v2 ep51/53/55/57 "
                          "TIPCAL): open gripper driven into the table stops "
                          "with EEF z = table + 0.0120", "allowed": True},
    "CELL_M": {"source": "footprint-clustering grid (1.2 cm), generic",
               "allowed": True},
    "OBJ_MIN_H": {"source": "debug-seed depth: 0.020 m above the measured table "
                            "plane separates props from surface noise",
                  "allowed": True},
    "RIM_BAND_M": {"source": "debug-seed depth: cells within 10 mm of a "
                             "cluster's top form its rim ring", "allowed": True},
    "GRASP_Z": {"source": "pack.json demo close-keyframe mean EEF z; the table "
                          "plane is identical (0.9010) on every debug seed",
                "allowed": True},
    "RELEASE_Z": {"source": "pack.json demo release-keyframe mean EEF z",
                  "allowed": True},
    "PINCH_SIDE": {"source": "pack.json: the three demo close-keyframe EEF y "
                             "(-0.033,-0.055,-0.029) span only 26 mm, i.e. one "
                             "side of the rim; debug-seed bowl centres sit at "
                             "y=-0.070..-0.084, so the demo EEF is on the +y "
                             "side of the centre by ~one wall radius",
                   "allowed": True},
    "HOLD_W": {"source": "measured finger gaps on debug seeds: 0.0043-0.0049 "
                         "after a lift that carried the bowl (fs_..._v3 "
                         "ep51/53 succeeded at 0.0049) vs 0.0010-0.0037 for a "
                         "close on air (fs_..._v1/v2)", "allowed": True},
    "PINCH_Z": {"source": "debug seeds: descents to the pack's 0.9267 were "
                          "blocked at EEF z 0.932-0.937 (fs_..._v3) = the bowl's "
                          "inner floor under the inner finger; 0.940 still "
                          "clipped it on 2/9 seeds (fs_..._v6), so 0.945",
                "allowed": True},
    "WALL_HALF_T": {"source": "debug-seed gripper caliper: the equilibrium "
                              "finger gap on the pinched wall is ~0.005 m, so "
                              "the wall's mid-thickness is 0.0025 m inside the "
                              "silhouette radius", "allowed": True},
    "LIFT_M": {"source": "generic manipulation clearance", "allowed": True},
    "CARRY_Z": {"source": "RELEASE_Z + 0.09: high enough that the carried bowl "
                          "(its base sits ~0.026 m below the EEF, measured on "
                          "debug seeds) clears the plate top measured at "
                          "table+0.019, low enough that the release descent "
                          "finishes inside its step cap", "allowed": True},
}

DEMO_GRASP_XYZ = np.array([0.13950, -0.03903, 0.92667])
DEMO_RELEASE_XYZ = np.array([0.07513, 0.23920, 0.93347])

CELL_M = 0.012
OBJ_MIN_H = 0.020
RIM_BAND_M = 0.010
TIP_OFF = 0.0120
GRASP_Z = 0.92667
RELEASE_Z = 0.93347
HOLD_W = (0.0040, 0.030)
LIFT_M = 0.12
PINCH_SIDE = 1.0
PINCH_Z = 0.945
CARRY_Z = 1.0235
WALL_HALF_T = 0.0025


def _cloud(frame):
    d = np.asarray(frame.depth, float)
    h, w = d.shape[:2]
    K = np.asarray(frame.intrinsics, float)
    T = np.asarray(frame.t_base_cam, float)
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    x = (us - K[0, 2]) * d / K[0, 0]
    y = (vs - K[1, 2]) * d / K[1, 1]
    pc = np.stack([x, y, d, np.ones_like(d)], axis=-1).reshape(-1, 4)
    pts = (T @ pc.T).T[:, :3]
    good = np.isfinite(d).reshape(-1) & (d.reshape(-1) > 0.05) & (d.reshape(-1) < 6.0)
    return pts, good


def _table_z(pts, good):
    z = pts[good, 2]
    z = z[(z > 0.70) & (z < 1.05)]
    if z.size == 0:
        return None
    hist, edges = np.histogram(z, bins=np.arange(0.70, 1.05, 0.004))
    i = int(np.argmax(hist))
    return float(np.median(z[(z >= edges[i]) & (z < edges[i + 1])]))


def _components(cells):
    seen, out = set(), []
    for c in cells:
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            k = stack.pop()
            comp.append(k)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    n = (k[0] + di, k[1] + dj)
                    if n in cells and n not in seen:
                        seen.add(n)
                        stack.append(n)
        out.append(comp)
    return out


def scene(api, tag=""):
    f = api.capture("cam_high")
    pts, good = _cloud(f)
    tz = _table_z(pts, good)
    if tz is None:
        return None, []
    m = good.copy()
    m &= (pts[:, 0] > -0.30) & (pts[:, 0] < 0.45)
    m &= (pts[:, 1] > -0.45) & (pts[:, 1] < 0.45)
    m &= (pts[:, 2] > tz + 0.004) & (pts[:, 2] < tz + 0.45)
    P = pts[m]
    api.log("%s: table_z=%.4f above-table pts=%d" % (tag, tz, P.shape[0]))
    if P.shape[0] < 50:
        return tz, []
    ij = np.floor(P[:, :2] / CELL_M).astype(int)
    key = ij[:, 0] * 100000 + ij[:, 1]
    order = np.argsort(key)
    P, ij, key = P[order], ij[order], key[order]
    bnd = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate([[0], bnd])
    ends = np.concatenate([bnd, [key.size]])
    cells = {}
    for s, e in zip(starts, ends):
        cells[(int(ij[s, 0]), int(ij[s, 1]))] = {
            "zmax": float(P[s:e, 2].max()), "s": int(s), "e": int(e)}
    tall = {c: v for c, v in cells.items() if v["zmax"] > tz + OBJ_MIN_H}
    flat = {c: v for c, v in cells.items() if tz + 0.004 < v["zmax"] <= tz + OBJ_MIN_H}
    out = []
    for name, cs in (("tall", tall), ("flat", flat)):
        for comp in _components(cs):
            idx = np.concatenate([np.arange(cs[c]["s"], cs[c]["e"]) for c in comp])
            if idx.size < 30:
                continue
            q = P[idx]
            cx = np.array([c[0] for c in comp]) * CELL_M + CELL_M / 2
            cy = np.array([c[1] for c in comp]) * CELL_M + CELL_M / 2
            zc = np.array([cs[c]["zmax"] for c in comp])
            out.append({"kind": name, "cells": len(comp),
                        "mid": np.array([0.5 * (cx.min() + cx.max()),
                                         0.5 * (cy.min() + cy.max())]),
                        "ext": np.array([cx.max() - cx.min() + CELL_M,
                                         cy.max() - cy.min() + CELL_M]),
                        "ztop": float(zc.max()), "pts": q,
                        "cellxy": np.stack([cx, cy], axis=1), "zc": zc})
    out.sort(key=lambda c: -c["cells"])
    for i, c in enumerate(out):
        api.log("%s cl%d %s cells=%d mid=(%.3f,%.3f) ext=(%.3f,%.3f) ztop=%.3f "
                "d_grasp=%.3f d_rel=%.3f"
                % (tag, i, c["kind"], c["cells"], c["mid"][0], c["mid"][1],
                   c["ext"][0], c["ext"][1], c["ztop"],
                   float(np.linalg.norm(c["mid"] - DEMO_GRASP_XYZ[:2])),
                   float(np.linalg.norm(c["mid"] - DEMO_RELEASE_XYZ[:2]))))
    return tz, out


def fit_circle(xy):
    x, y = xy[:, 0], xy[:, 1]
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    c = np.array([sol[0] / 2, sol[1] / 2])
    r = float(np.sqrt(max(sol[2] + c @ c, 1e-9)))
    rms = float(np.sqrt(np.mean((np.linalg.norm(xy - c, axis=1) - r) ** 2)))
    return c, r, rms


def wall_radius(api, cl, centre, tz, z_query, tag):
    q = cl["pts"]
    r = np.linalg.norm(q[:, :2] - centre, axis=1)
    edges = np.arange(tz, cl["ztop"] + 0.006, 0.005)
    zs, rs, rows = [], [], []
    for i in range(len(edges) - 1):
        sel = (q[:, 2] >= edges[i]) & (q[:, 2] < edges[i + 1])
        if int(sel.sum()) < 15:
            continue
        zs.append(edges[i] + 0.0025)
        rs.append(float(np.percentile(r[sel], 95)))
        rows.append("%.3f:%.3f" % (zs[-1], rs[-1]))
    api.log("%s wall profile %s" % (tag, " ".join(rows)))
    if len(zs) < 2:
        return None
    return float(np.interp(z_query, np.array(zs), np.array(rs)))


def move_to(api, xyz, seconds=1.5, tol=0.004, refine=0, tag=""):
    xyz = np.asarray(xyz, float)
    api.move(xyz, seconds=seconds)
    e = api.eef()
    api.log("%s -> eef=(%.4f,%.4f,%.4f) err=%.4f dy=%+.4f"
            % (tag, e[0], e[1], e[2], float(np.linalg.norm(xyz - e)), xyz[1] - e[1]))
    prev = abs(float(xyz[1] - e[1]))
    for k in range(refine):
        if prev < tol:
            break
        api.move(xyz + (xyz - e), seconds=0.4)
        e = api.eef()
        dy = abs(float(xyz[1] - e[1]))
        api.log("%s refine%d -> eef=(%.4f,%.4f,%.4f) dy=%+.4f"
                % (tag, k, e[0], e[1], e[2], xyz[1] - e[1]))
        if dy > prev - 0.001:
            break
        prev = dy
    return api.eef()


def ground_target(api, cl, tz, tag, tgt=None):
    if tgt is None:
        cand = [c for c in cl if c["kind"] == "tall" and c["cells"] >= 4]
        tgt = min(cand or cl,
                  key=lambda c: float(np.linalg.norm(c["mid"] - DEMO_GRASP_XYZ[:2])))
    rim = tgt["cellxy"][tgt["zc"] > tgt["ztop"] - RIM_BAND_M]
    if rim.shape[0] >= 6:
        c_rim, r_rim, rms = fit_circle(rim)
    else:
        c_rim, r_rim, rms = tgt["mid"], 0.053, -1.0
    if float(np.linalg.norm(c_rim - tgt["mid"])) > 0.02 or not (0.03 < r_rim < 0.08):
        api.log("%s rim fit implausible (r=%.3f); using bbox mid" % (tag, r_rim))
        c_rim, r_rim = tgt["mid"], 0.053
    tip_z = PINCH_Z - TIP_OFF
    r_out = wall_radius(api, tgt, c_rim, tz, tip_z, tag)
    if r_out is None or not (0.025 < r_out < 0.070):
        r_out = r_rim - 0.008
    api.log("%s c=(%.4f,%.4f) r_rim=%.4f rms=%.4f ztop=%.4f tip_z=%.4f "
            "r_out=%.4f" % (tag, c_rim[0], c_rim[1], r_rim, rms, tgt["ztop"],
                            tip_z, r_out))
    return tgt, c_rim, r_out


def attempt_grasp(api, c_rim, r_out, bias, tag):
    d = r_out - WALL_HALF_T + bias
    gxy = c_rim + np.array([0.0, PINCH_SIDE * d])
    api.log("%s pinch radius d=%.4f (r_out=%.4f bias=%+.4f) at (%.4f,%.4f)"
            % (tag, d, r_out, bias, gxy[0], gxy[1]))
    api.grip(0.08)
    move_to(api, [gxy[0], gxy[1], PINCH_Z + 0.045], seconds=1.6, tol=0.003,
            refine=2, tag=tag + "/approach")
    e = api.eef()
    api.move([e[0], e[1], PINCH_Z], seconds=0.7)
    e = api.eef()
    api.log("%s at pinch: eef=(%.4f,%.4f,%.4f) dy=%+.4f"
            % (tag, e[0], e[1], e[2], gxy[1] - e[1]))
    api.grip(0.0)
    api.settle(0.3)
    g = api.gripper()
    api.log("%s closed: width=%.4f" % (tag, g["width_m"]))
    move_to(api, [e[0], e[1], PINCH_Z + LIFT_M], seconds=1.0, tag=tag + "/lift")
    g = api.gripper()
    api.log("%s post-lift width=%.4f effort=%.2f" % (tag, g["width_m"], g["effort"]))
    return e, float(g["width_m"])


def bowl_like(c, tz):
    return (c["kind"] == "tall" and 15 <= c["cells"] <= 150
            and max(c["ext"]) < 0.20
            and tz + 0.030 < c["ztop"] < tz + 0.075)


def bowl_on_table(cl, c_rim, tz, radius=0.12):
    hits = [c for c in cl
            if bowl_like(c, tz) and float(np.linalg.norm(c["mid"] - c_rim)) < radius]
    if not hits:
        return None
    return min(hits, key=lambda c: float(np.linalg.norm(c["mid"] - c_rim)))


def run(api):
    api.log("instruction: %s" % api.instruction())
    tz, cl = scene(api, "s0")
    if not cl:
        return "no clusters"
    tgt, c_rim, r_out = ground_target(api, cl, tz, "TARGET")
    c_rim0 = c_rim.copy()

    plates = [c for c in cl if c["kind"] == "flat" and c["cells"] >= 6]
    if plates:
        pl = min(plates, key=lambda c: float(np.linalg.norm(c["mid"] - DEMO_RELEASE_XYZ[:2])))
        plate_xy = pl["mid"].copy()
        api.log("PLATE mid=(%.4f,%.4f) ext=(%.3f,%.3f) ztop=%.4f"
                % (plate_xy[0], plate_xy[1], pl["ext"][0], pl["ext"][1], pl["ztop"]))
    else:
        plate_xy = DEMO_RELEASE_XYZ[:2].copy()
        api.log("PLATE: none found; using demo release anchor")

    d_used = r_out - WALL_HALF_T
    rxy = plate_xy + np.array([0.0, PINCH_SIDE * d_used])
    for att, bias in enumerate([0.0, 0.003]):
        e, gap = attempt_grasp(api, c_rim, r_out, bias, "g%d" % att)
        d_used = r_out - WALL_HALF_T + bias
        rxy = plate_xy + np.array([0.0, PINCH_SIDE * d_used])
        move_to(api, [rxy[0], rxy[1], CARRY_Z], seconds=1.6,
                tag="g%d/over_plate" % att)
        g = api.gripper()
        tz2, cl2 = scene(api, "chk%d" % att)
        left = bowl_on_table(cl2, c_rim0, tz2 or tz)
        api.log("g%d verdict: gap=%.4f width_now=%.4f still_on_table=%s"
                % (att, gap, g["width_m"],
                   None if left is None else "(%.3f,%.3f)cells=%d ztop=%.3f"
                   % (left["mid"][0], left["mid"][1], left["cells"], left["ztop"])))
        if left is None:
            break
        api.grip(0.08)
        try:
            tgt, c_rim, r_out = ground_target(api, cl2, tz2 or tz,
                                              "RETARGET%d" % att, tgt=left)
        except Exception as ex:
            api.log("reground failed: %s" % ex)
    else:
        api.log("all grasp attempts exhausted")

    g = api.gripper()
    e = api.eef()
    api.log("carrying: width=%.4f effort=%.2f eef=(%.4f,%.4f,%.4f)"
            % (g["width_m"], g["effort"], e[0], e[1], e[2]))
    api.move([e[0], e[1], RELEASE_Z + 0.006], seconds=1.0)
    e = api.eef()
    api.log("at release eef=(%.4f,%.4f,%.4f) bowl centre ~(%.4f,%.4f) "
            "plate (%.4f,%.4f)" % (e[0], e[1], e[2], e[0],
                                   e[1] - PINCH_SIDE * d_used,
                                   plate_xy[0], plate_xy[1]))
    api.grip(0.08)
    api.settle(0.3)
    api.move([e[0], e[1], CARRY_Z], seconds=0.8)
    scene(api, "s1")
    return "placed"
