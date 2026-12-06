import numpy as np
import sensor_frontend as diag
import json
from diagnostic_core import Context, ObjectEvidence, GenericDiagnoser
from generic_release import adjust_release


def axis_rotation(axis, angle):
    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle) * skew + (1. - np.cos(angle)) * (skew @ skew)


def shape_from_points(points, support_z):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 30:
        return None
    p = p[np.all(np.isfinite(p), axis=1)]
    if len(p) < 30:
        return None
    xy = p[:, :2]
    eig, vec = np.linalg.eigh(np.cov(xy.T))
    long = vec[:, -1]
    short = np.array([-long[1], long[0]])
    uv = np.column_stack((xy @ long, xy @ short))
    lo = np.quantile(uv, .015, axis=0)
    hi = np.quantile(uv, .985, axis=0)
    length, width = hi - lo
    top = float(np.quantile(p[:, 2], .99))
    height = top - float(support_z)
    center_xy = .5 * (lo + hi) @ np.vstack((long, short))
    center = np.r_[center_xy, float(support_z) + .5 * height]
    corners = np.array([np.r_[u * long + v * short, z]
                        for u in (lo[0], hi[0]) for v in (lo[1], hi[1])
                        for z in (float(support_z), top)])
    return dict(center=center, top=top, support=float(support_z),
                length=float(length), width=float(width), height=float(height),
                long=np.r_[long, 0.], corners=corners)


def yaw_for_grasp(rotation, long_axis):
    r = np.asarray(rotation, float)
    desired = np.array([-long_axis[1], long_axis[0]])
    current = r[:2, 1]
    a = np.arctan2(current[0] * desired[1] - current[1] * desired[0],
                   float(current @ desired))
    a = (a + np.pi / 2) % np.pi - np.pi / 2
    return axis_rotation([0., 0., 1.], a) @ r


class PoseSupport:
    def _pose_init(self):
        self._pose_anchor = None
        self._pose_active = False
        self._pose_open = True
        self._pose_shape = None
        self._pose_fit_at_close = None
        self._pose_grasp_eef = None
        self._pose_grasp_rotation = None
        self._pose_retries = 0
        self._pose_released = False
        self._pose_last_query_step = -100
        self._diagnoser = GenericDiagnoser()
        self._pose_clean_observation = None

    def _diagnose(self, phase, **measurements):
        context = Context(consumed=int(self.api.steps()), horizon=self.HORIZON,
                          phase=phase, **measurements)
        verdict = self._diagnoser.diagnose(context)
        self._log("[diagnostic] " + json.dumps(verdict.as_dict(),sort_keys=True))
        return verdict

    def _pose_observe(self,refine=False):
        frame = self.api.capture("cam_high")
        if refine:
            try:
                table, clusters = diag.clusters_from_frame(frame, "pose",cell_xy=.006,cell_z=.0125)
            except TypeError:
                table, clusters = diag.clusters_from_frame(frame, "pose")
        else:
            table, clusters = diag.clusters_from_frame(frame, "pose")
        rgb, valid, x, y, z = diag._deproject_all(frame)
        return frame, table, clusters, (rgb, valid, x, y, z)

    def _pose_fit(self,refine=False):
        if self._pose_anchor is None:
            return None
        _, table, cs, arrays = self._pose_observe(refine=refine)
        prior = self._pose_anchor
        candidates = []
        selector=getattr(self,"_select_target_component",None)
        selected=selector(cs) if selector is not None else None
        for c in cs:
            distance = float(np.hypot(c["cx"] - prior["cx"], c["cy"] - prior["cy"]))
            accepted=(c is selected if selector is not None else
                      distance <= .085 and abs(c["blue"] - prior["blue"]) <= 45.)
            if accepted:
                if max(c["dx"], c["dy"]) <= .22 and c["h"] <= .23:
                    candidates.append((distance, c))
        candidates.sort(key=lambda q: q[0])
        if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .018):
            if len(candidates)>1 and not refine:
                self._diagnose("GRASP",geometry_resolved=False)
                return self._pose_fit(refine=True)
            self._diagnose("GRASP",target_ambiguous=len(candidates)>1,
                           target_now=ObjectEvidence([0.,0.,0.],[0.,0.,0.],observed=False))
            self._log("[gd] POSE-FIT: unavailable/ambiguous anchor=%s candidates=%s"
                      % ([round(prior["cx"],3),round(prior["cy"],3)],
                         [(round(d,3),round(c["cx"],3),round(c["cy"],3),round(c["h"],3))
                          for d,c in candidates[:3]]))
            return None
        c = candidates[0][1]
        rgb, valid, x, y, z = arrays
        mask = (valid & (np.abs(x - c["cx"]) <= c["dx"] / 2 + .012)
                & (np.abs(y - c["cy"]) <= c["dy"] / 2 + .012)
                & (z > table + .012) & (z <= c["top"] + .003))
        p = np.asarray(c["points"],float) if "points" in c else np.column_stack((x[mask], y[mask], z[mask]))
        support = float(c["top"] - c["h"])
        shape = shape_from_points(p, support)
        if shape is None or shape["width"] > .071 or shape["height"] < .012:
            self._diagnose("GRASP",geometry_resolved=False)
            if not refine:
                return self._pose_fit(refine=True)
            self._log("[gd] POSE-FIT: rejected shape=%s" %
                      (None if shape is None else (shape["length"],shape["width"],shape["height"]),))
            return None
        shape["blob"] = c
        shape["color"] = (np.asarray(c["colors"],float).mean(0) if "colors" in c
                          else np.asarray(rgb[mask],float).mean(0))
        self._pose_shape = shape
        return shape

    def _pose_adjust_descent(self, xyz, rotation, seconds):
        xyz = np.asarray(xyz, float).copy()
        if self._origin != "PROGRAM" or self.state != "IDLE" or not self._pose_open:
            return xyz, rotation, seconds
        self._maybe_t0_early()
        if self._pose_clean_observation is None:
            self._pose_clean_observation = self._pose_observe()
        t0 = self._t0_early or self._t0_clusters or []
        if self._pose_anchor is None:
            near = [c for c in t0 if np.hypot(c["cx"] - xyz[0], c["cy"] - xyz[1]) < .065
                    and max(c["dx"], c["dy"]) < .18 and .012 < c["h"] < .20]
            near.sort(key=lambda c: np.hypot(c["cx"] - xyz[0], c["cy"] - xyz[1]))
            if near:
                self._pose_anchor = dict(near[0])
                self._log("[gd] POSE-ANCHOR: (%.3f,%.3f) h=%.3f blue=%.0f"
                          % (near[0]["cx"],near[0]["cy"],near[0]["h"],near[0]["blue"]))
        if self._pose_anchor is None:
            return xyz, rotation, seconds
        prior = self._pose_anchor
        current=getattr(getattr(self,"_target",None),"current",None) or prior
        if min(np.hypot(xyz[0]-prior["cx"],xyz[1]-prior["cy"]),
               np.hypot(xyz[0]-current["cx"],xyz[1]-current["cy"])) > .10:
            return xyz, rotation, seconds
        if xyz[2] > prior["top"] + .04:
            return xyz, rotation, seconds
        fit = self._pose_fit()
        if fit is None:
            if self._pose_active and self._pose_shape is not None and getattr(self,"_actions_enabled",True):
                e = np.asarray(self.api.eef(), float)
                previous = self._pose_shape
                if (np.linalg.norm(e[:2] - previous["center"][:2]) < .04
                        and previous["support"] + .008 <= e[2] <= previous["top"] + .03):
                    self._log("[gd] POSE-DESCENT: target occluded at contact; hold attained pose")
                    return e, self.api.tool_rotation(), min(seconds, .5)
            return xyz, rotation, seconds
        ratio = fit["height"] / max(float(prior["h"]), .012)
        verdict = self._diagnose("GRASP",
            target_before=ObjectEvidence([prior["cx"],prior["cy"],prior["top"]-prior["h"]/2],
                                         [prior["dx"],prior["dy"],prior["h"]]),
            target_now=ObjectEvidence(fit["center"].tolist(),
                                      [fit["length"],fit["width"],fit["height"]]))
        changed = verdict.code == "GRASP_GEOMETRY_CHANGED"
        if getattr(self,"_ablation_layer","")=="l1":
            return xyz, rotation, seconds
        if not self._pose_active and not changed:
            return xyz, rotation, seconds
        self._pose_active = True
        self._empty_grace = 0
        if not getattr(self,"_actions_enabled",True):
            return xyz,rotation,seconds
        target_z = max(fit["support"] + .018, fit["top"] - .55 * fit["height"])
        target = np.r_[fit["center"][:2], target_z]
        r = yaw_for_grasp(self.api.tool_rotation(), fit["long"])
        self._log("[gd] POSE-DESCENT: old=%s new=%s shape=(%.3f,%.3f,%.3f) ratio=%.2f"
                  % (np.round(xyz, 4).tolist(), np.round(target, 4).tolist(),
                     fit["length"], fit["width"], fit["height"], ratio))
        e = np.asarray(self.api.eef(), float)
        hover = max(e[2], fit["top"] + .09)
        if np.linalg.norm(r - self.api.tool_rotation()) > .08:
            residual = self.api.move([target[0], target[1], hover], rotation=r, seconds=.7)
            if residual > .035:
                self._log("[gd] POSE-DESCENT: hover unreachable; residual=%.3f" % residual)
                return xyz, rotation, min(seconds, .5)
        return target, r, min(seconds, .7)

    def _pose_before_close(self):
        if not self._pose_active:
            return
        fit = self._pose_shape
        if fit is not None:
            self._pose_fit_at_close = fit
            self._pose_grasp_eef = np.asarray(self.api.eef(), float)
            self._pose_grasp_rotation = np.asarray(self.api.tool_rotation(), float)
            b = fit["blob"]
            self._bound = dict(blue=b["blue"], h=b["h"], foot=max(b["dx"], b["dy"]))

    def _pose_retry_grasp(self):
        if self._pose_retries >= 1 or self._budget_left() < 300:
            return False
        self._pose_retries += 1
        e = np.asarray(self.api.eef(), float)
        self.api.grip(.08)
        self.api.move([e[0], e[1], e[2] + .10], seconds=.6)
        fit = self._pose_fit()
        if fit is None:
            return False
        r = yaw_for_grasp(self.api.tool_rotation(), fit["long"])
        xy = fit["center"][:2]
        hover = fit["top"] + .10
        if self.api.move([*xy, hover], rotation=r, seconds=.7) > .035:
            return False
        z = max(fit["support"] + .018, fit["top"] - .60 * fit["height"])
        if self.api.move([*xy, z], rotation=r, seconds=.6) > .025:
            return False
        self._pose_shape = fit
        self._pose_before_close()
        self.api.grip(0.)
        self.api.move([*xy, hover], rotation=r, seconds=.7)
        gap = float(self.api.gripper()["width_m"])
        if not .004 < gap < .070:
            return False
        verdict = self._pose_hold_feedback()
        if verdict is None or verdict.code != "HOLD_VERIFIED":
            self._log("[gd] POSE-GRASP: attachment not verified -> no positive hold verdict")
            return False
        self._holding_evidence = True
        self._ever_held = True
        self._pose_open = False
        self.sig = dict(self._bound)
        self._log("[gd] POSE-GRASP: supported target departed; gap=%.3f" % gap)
        return True

    def _pose_hold_feedback(self):
        fit=self._pose_fit_at_close
        if fit is None or self._pose_grasp_rotation is None:
            return None
        gap=float(self.api.gripper()["width_m"])
        if not .003<gap<.070:
            return self._diagnose("TRANSPORT",gripper_closed_command=True,finger_gap=gap)
        _, _, _, arrays=self._pose_observe()
        rgb,valid,x,y,z=arrays
        e=np.asarray(self.api.eef(),float)
        r=np.asarray(self.api.tool_rotation(),float)
        offsets=(fit["corners"]-self._pose_grasp_eef)@self._pose_grasp_rotation@r.T
        expected=offsets+e
        lo,hi=expected.min(0),expected.max(0)
        color=np.asarray(fit.get("color",[0.,0.,0.]),float)
        mask=(valid & (x>=lo[0]-.012)&(x<=hi[0]+.012)
              &(y>=lo[1]-.012)&(y<=hi[1]+.012)
              &(z>=lo[2]-.006)&(z<=hi[2]+.010)
              &(np.linalg.norm(np.asarray(rgb,float)-color,axis=-1)<80.))
        if int(mask.sum())<100:
            return self._diagnose("TRANSPORT",gripper_closed_command=True,finger_gap=gap,
                target_now=ObjectEvidence([0.,0.,0.],[0.,0.,0.],observed=False))
        points=np.column_stack((x[mask],y[mask],z[mask]))
        a,b=np.quantile(points,[.02,.98],axis=0)
        visible_extent=b-a
        if any(visible_extent[i]<.40*(hi[i]-lo[i]) for i in [0,1]):
            return self._diagnose("TRANSPORT",gripper_closed_command=True,finger_gap=gap)
        center=(a+b)/2
        center[2]=float(np.quantile(points[:,2],.99))-(hi[2]-lo[2])/2
        original=np.asarray(fit["center"],float)
        tool_delta=e-self._pose_grasp_eef
        object_delta=center-original
        supported=bool(center[2]-(hi[2]-lo[2])/2<=fit["support"]+.015)
        follows=None
        if np.linalg.norm(tool_delta)>.025:
            follows=bool(np.linalg.norm(object_delta-tool_delta)<.035 and not supported)
        return self._diagnose("TRANSPORT",gripper_closed_command=True,finger_gap=gap,
            target_now=ObjectEvidence(center.tolist(),(hi-lo).tolist(),confidence=.75,
                                      supported=supported,follows_tool=follows))

    def _pose_before_open(self):
        return adjust_release(self)
