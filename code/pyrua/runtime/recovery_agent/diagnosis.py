from pathlib import Path
"""Standalone world-diagnosis module imported by policy programs.

Layer contract (mirrors the CaP-X sensor_runtime/stage split): this module
owns every judgment that READS the world -- table plane, clusters, target
signature, basket, gripper hold state, target-in-basket, lost-target
localisation. The policy module owns action sequencing only and calls into
here at each phase boundary: before/after grasp, after every transport hop,
and after release. No ground-truth, env, or sim access of any kind: inputs
are FairApi sensors only, same as the program itself.
"""
import os

import os

import numpy as np

CFG = {
    "WS_X": (-0.32, 0.22), "WS_Y": (-0.45, 0.45),
    "TABLE_MARGIN": 0.014, "CELL": 0.012, "CELL_Z": 0.025, "ARM_H_MAX": 0.30,
    "MIN_CLUSTER_PX": 25,
    "TGT_H_RANGE": (0.050, 0.120), "TGT_FOOT_RANGE": (0.040, 0.100),
    "TGT_BLUE_MIN": 4.0,
    "PRIOR_XY": (-0.118, -0.245),
    "BASKET_IN_RADIUS": 0.085,
}


def configure(**params):
    CFG.update(params)



def _deproject_all(frame):
    rgb = np.asarray(frame.rgb)
    d = np.asarray(frame.depth, dtype=float)
    if d.ndim == 3:
        d = d[..., 0]
    H, W = d.shape[:2]
    K = np.asarray(frame.intrinsics, float)
    T = np.asarray(frame.t_base_cam, float)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    vs, us = np.mgrid[0:H, 0:W]
    valid = np.isfinite(d) & (d > 0.05) & (d < 12.0)
    z = np.where(valid, d, 1.0)
    P = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z, np.ones_like(z)], axis=-1)
    B = P @ T.T
    return rgb, valid, B[..., 0], B[..., 1], B[..., 2]


def clusters_from_frame(frame, tag="frame", viz=None, z_cap=None):
    






    rgb, valid, bx, by, bz = _deproject_all(frame)
    rgb, valid, bx, by, bz = _deproject_all(frame)
    inbox = valid & (bx > CFG["WS_X"][0]) & (bx < CFG["WS_X"][1]) \
                  & (by > CFG["WS_Y"][0]) & (by < CFG["WS_Y"][1])
    if not inbox.any():
        return None, []
    edges = np.arange(-0.60, 1.60, 0.005)
    hist, _ = np.histogram(bz[inbox], bins=edges)
    table_z = float(edges[int(np.argmax(hist))] + 0.0025)
    obj = inbox & (bz > table_z + CFG["TABLE_MARGIN"]) & (bz < table_z + 0.45)
    if z_cap is not None:
        obj &= bz < table_z + z_cap
    if int(obj.sum()) < CFG["MIN_CLUSTER_PX"]:
        return table_z, []
    pts = np.stack([bx[obj], by[obj], bz[obj]], axis=-1)
    cols = rgb[obj].astype(float)
    
    
    
    zl = CFG["CELL_Z"]
    ij = np.floor(pts[:, :2] / CFG["CELL"]).astype(int)
    zi = np.floor(pts[:, 2] / zl).astype(int)
    cells = {}
    for n in range(ij.shape[0]):
        cells.setdefault((int(ij[n, 0]), int(ij[n, 1]), int(zi[n])), []).append(n)
    seen, out = set(), []
    for key in list(cells):
        if key in seen:
            continue
        stack, members = [key], []
        seen.add(key)
        while stack:
            c = stack.pop()
            members.extend(cells[c])
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        nb = (c[0] + di, c[1] + dj, c[2] + dk)
                        if nb in cells and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
        m = np.asarray(members, dtype=int)
        if m.size < CFG["MIN_CLUSTER_PX"]:
            continue
        p, c = pts[m], cols[m]
        
        
        
        
        
        
        foot = float(max(p[:, 0].max() - p[:, 0].min(),
                         p[:, 1].max() - p[:, 1].min()))
        pieces = [np.arange(p.shape[0])]
        if foot > 0.12:
            pieces = _brightness_split(c)
            if len(pieces) > 1:
                print("[diag] SPLIT cluster foot=%.3f n=%d -> %d pieces %s"
                      % (foot, p.shape[0], len(pieces),
                         [(int(g.shape[0]),
                           round(float(p[g][:, 0].mean()), 3),
                           round(float(p[g][:, 1].mean()), 3),
                           round(float(p[g][:, 2].max() - table_z), 3))
                          for g in pieces]))
        for g in pieces:
            pp, cc = p[g], c[g]
            if pp.shape[0] < CFG["MIN_CLUSTER_PX"]:
                continue
            top = float(pp[:, 2].max())
            cap = pp[pp[:, 2] > top - 0.015]
            out.append({
                "n": int(pp.shape[0]),
                "cx": float(pp[:, 0].mean()), "cy": float(pp[:, 1].mean()),
                "top": top, "h": top - table_z,
                "dx": float(pp[:, 0].max() - pp[:, 0].min()),
                "dy": float(pp[:, 1].max() - pp[:, 1].min()),
                "tx": float(np.median(cap[:, 0])), "ty": float(np.median(cap[:, 1])),
                "blue": float(cc[:, 2].mean() - cc[:, 0].mean()),
            })
    out.sort(key=lambda c: -c["n"])
    return table_z, out


def _brightness_split(cols):
    


    all_idx = np.arange(cols.shape[0])
    try:
        lum = cols.mean(axis=1)
        lo, hi = float(lum.min()), float(lum.max())
        if hi - lo < 60.0:
            return [all_idx]
        c1, c2 = lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75
        g1 = None
        for _ in range(10):
            g1 = np.abs(lum - c1) <= np.abs(lum - c2)
            if int(g1.sum()) < 5 or int((~g1).sum()) < 5:
                return [all_idx]
            c1, c2 = float(lum[g1].mean()), float(lum[~g1].mean())
        if abs(c1 - c2) < 80.0:
            return [all_idx]
        return [np.nonzero(g1)[0], np.nonzero(~g1)[0]]
    except Exception:
        return [all_idx]


def clusters(api, tag="diag", camera="cam_high"):
    frame = api.capture(camera)
    table_z, out = clusters_from_frame(frame, tag)
    import os as _os
    if _os.environ.get("DIAG_VIZ_DIR"):
        _viz_save(frame, tag, camera, table_z, out)
    return table_z, out





_VIZ_STATE = {"n": 0}


def _viz_save(frame, tag, camera, table_z, out, prefix=""):
    
    import os
    from PIL import Image, ImageDraw, ImageFont
    d = os.environ.get("DIAG_VIZ_DIR")
    if not d:
        return
    global _VIZ_N
    _VIZ_N += 1
    rgb, valid, bx, by, bz = _deproject_all(frame)
    img = np.asarray(frame.rgb).astype(float)
    tmask = np.abs(bz - table_z) < 0.008 if table_z is not None else np.zeros(bz.shape, bool)
    img[tmask] = 0.82 * img[tmask] + 0.18 * np.array([40, 160, 60])
    for c in out or []:
        sel = (np.hypot(bx - c["cx"], by - c["cy"]) < max(c["dx"], c["dy"]) * 0.75) & \
              (bz > (table_z or 0) + 0.01)
        if _geom_ok(c) and c["blue"] >= CFG["TGT_BLUE_MIN"]:
            color = [220, 40, 40]
        elif c["cy"] > 0.10 and max(c["dx"], c["dy"]) > 0.10:
            color = [230, 200, 30]
        elif c["blue"] >= CFG["TGT_BLUE_MIN"]:
            color = [240, 140, 30]
        else:
            color = [120, 120, 150]
        img[sel] = 0.6 * img[sel] + 0.4 * np.array(color)
    im = Image.fromarray(img.astype(np.uint8))
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for c in out or []:
        cls = "TARGET" if (_geom_ok(c) and c["blue"] >= CFG["TGT_BLUE_MIN"]) else \
              ("BASKET" if c["cy"] > 0.10 and max(c["dx"], c["dy"]) > 0.10 else
               ("LOOSE-BLUE" if c["blue"] >= CFG["TGT_BLUE_MIN"] else "obj"))
        dr.text((8, 10 + 17 * min(9, out.index(c))), "%s h=%.2f blue=%.0f n=%d" %
                (cls, c["h"], c["blue"], c["n"]), fill=(255, 255, 60), font=font)
    dr.rectangle([0, 486, 512, 512], fill=(0, 0, 0))
    dr.text((6, 491), "%03d [%s] %s table_z=%.3f clusters=%d" %
            (_VIZ_N, camera, tag, table_z or -1, len(out or [])), fill=(255, 255, 255), font=font)
    Path(d).mkdir(parents=True, exist_ok=True)
    im.save("%s/%s%05d_%s.png" % (d, prefix, _VIZ_N, tag.replace(".", "-")[:40]))


_VIZ_N = 0


def _geom_ok(c):
    foot = max(c["dx"], c["dy"])
    return (c["n"] >= 40 and c["h"] <= CFG["ARM_H_MAX"]
            and CFG["TGT_H_RANGE"][0] <= c["h"] <= CFG["TGT_H_RANGE"][1]
            and CFG["TGT_FOOT_RANGE"][0] <= foot <= CFG["TGT_FOOT_RANGE"][1])


def _prior_dist(c):
    px, py = CFG["PRIOR_XY"]
    return float(np.hypot(c["tx"] - px, c["ty"] - py))


def strict_target(api, tag="diag", camera="cam_high"):
    

    _, cands = clusters(api, tag, camera)
    sig = [c for c in cands if _geom_ok(c) and c["blue"] >= CFG["TGT_BLUE_MIN"]]
    if not sig:
        return None
    sig.sort(key=_prior_dist)
    return sig[0]


def find_basket(api, tag="diag"):
    _, cands = clusters(api, tag)
    ok = [c for c in cands if c["cy"] > 0.10 and max(c["dx"], c["dy"]) > 0.10
          and c["h"] <= CFG["ARM_H_MAX"]]
    if not ok:
        return None
    ok.sort(key=lambda c: -(c["dx"] * c["dy"]))
    b = ok[0]
    return {"xy": np.array([b["cx"], b["cy"]]), "top": b["top"]}


def holding(api):
    
    g = api.gripper()
    return g["effort"] > 1.0, g


def target_in_basket(api, tag="verify"):
    



    bsk = find_basket(api, tag + ".b")
    tgt = strict_target(api, tag + ".t")
    if tgt is not None:
        if bsk is None:
            return False, "target visible, basket not found"
        d = float(np.hypot(tgt["tx"] - bsk["xy"][0], tgt["ty"] - bsk["xy"][1]))
        return d < CFG["BASKET_IN_RADIUS"], "strict target-basket dist %.3f" % d
    _, cands = clusters(api, tag + ".loose")
    loose = [c for c in cands
             if c["n"] >= 40 and c["h"] <= CFG["ARM_H_MAX"]
             and c["blue"] >= CFG["TGT_BLUE_MIN"]]
    if loose:
        if bsk is not None:
            inside = [c for c in loose
                      if float(np.hypot(c["cx"] - bsk["xy"][0], c["cy"] - bsk["xy"][1]))
                      < CFG["BASKET_IN_RADIUS"] + 0.03]
            if inside and len(inside) == len(loose):
                return True, "loose bluish visible INSIDE basket footprint"
        return False, "target on table in non-graspable form (%d loose bluish)" % len(loose)
    
    
    _, wc = clusters(api, tag + ".wrist", "cam_arm_wrist")
    wloose = [c for c in wc
              if c["n"] >= 40 and c["h"] <= CFG["ARM_H_MAX"]
              and c["blue"] >= CFG["TGT_BLUE_MIN"]]
    if wloose:
        return False, "target occluded from cam_high, visible to wrist (%d)" % len(wloose)
    return True, "no bluish cluster in either view -> in basket"


def locate_lost(api, tag, near_xy, radius=0.12):
    


    _, cands = clusters(api, tag)
    strict = [c for c in cands if _geom_ok(c) and c["blue"] >= CFG["TGT_BLUE_MIN"]]
    loose = [c for c in cands
             if c not in strict and c["n"] >= 40 and c["h"] <= CFG["ARM_H_MAX"]
             and c["blue"] >= CFG["TGT_BLUE_MIN"]]

    def nearest(pool):
        if not pool:
            return None
        near = [c for c in pool if float(np.hypot(c["tx"] - near_xy[0], c["ty"] - near_xy[1])) < radius]
        if near:
            near.sort(key=lambda c: np.hypot(c["tx"] - near_xy[0], c["ty"] - near_xy[1]))
            return near[0]
        pool.sort(key=_prior_dist)
        return pool[0]

    hit = nearest(strict) or nearest(loose)
    if hit is not None:
        return hit
    
    
    
    
    _, wc = clusters(api, tag + ".wrist", "cam_arm_wrist")
    wstrict = [c for c in wc if _geom_ok(c) and c["blue"] >= CFG["TGT_BLUE_MIN"]]
    wloose = [c for c in wc
              if c not in wstrict and c["n"] >= 40 and c["h"] <= CFG["ARM_H_MAX"]
              and c["blue"] >= CFG["TGT_BLUE_MIN"]]
    api.log("[%s] cam_high blind -> wrist candidates (strict %d, loose %d)" % (tag, len(wstrict), len(wloose)))
    cand = nearest(wstrict) or nearest(wloose)
    if cand is None:
        return None
    _, hc = clusters(api, tag + ".confirm", "cam_high")
    near_h = [c for c in hc
              if float(np.hypot(c["cx"] - cand["cx"], c["cy"] - cand["cy"])) < 0.08]
    if near_h and near_h[0]["blue"] >= CFG["TGT_BLUE_MIN"]:
        api.log("[%s] wrist candidate CONFIRMED by cam_high at (%.3f,%.3f)"
                % (tag, cand["cx"], cand["cy"]))
        return cand
    api.log("[%s] wrist candidate REJECTED: cam_high sees %s at that position"
            % (tag, "a NON-bluish cluster" if near_h else "nothing (occluded)"))
    return None
