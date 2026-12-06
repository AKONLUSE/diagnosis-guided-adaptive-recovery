import re
import numpy as np
from diagnostic_core import Region


def relation_from_intent(text):
    matches = re.findall(r"\b(?:place|put|lay)\b.*?\b(in|into|on|onto)\b",text.lower())
    if not matches:
        return None
    return "IN" if matches[-1] in ("in","into") else "ON"


def observed_region(clean_observation, intended_xy, relation):
    if clean_observation is None:
        return None
    _, table, clusters, arrays = clean_observation
    if table is None:
        return None
    xy = np.asarray(intended_xy,float)
    regions = [c for c in clusters if .05 < min(c["dx"],c["dy"]) < .40
               and .02 < c["h"] < .40
               and np.linalg.norm(np.array([c["cx"],c["cy"]])-xy) < .14]
    if not regions:
        return None
    c = min(regions,key=lambda c:np.linalg.norm(np.array([c["cx"],c["cy"]])-xy))
    _, valid,x,y,z = arrays
    roi = (valid & (np.abs(x-c["cx"])<c["dx"]/2+.035)
           & (np.abs(y-c["cy"])<c["dy"]/2+.035)
           & (z>float(table)+.014) & (z<float(c["top"])+.005))
    if int(roi.sum())<60:
        return None
    members=c.get('points')
    points=(np.asarray(members,float)[:,:2] if members is not None
            else np.column_stack((x[roi],y[roi])))
    lo,hi=np.quantile(points,[.005,.995],axis=0)
    center=(lo+hi)/2
    size=hi-lo-(.025 if relation=="IN" else .0)
    if np.min(size)<.035:
        return None
    return Region(center.tolist(),size.tolist(),float(c["top"]),relation,.8)


def release_plan(offsets, region, long_direction, margin=.004):
    p=np.asarray(offsets,float)
    footprint=np.ptp(p[:,:2],axis=0)
    size=np.asarray(region.size,float)
    offset_center=(p[:,:2].min(0)+p[:,:2].max(0))/2
    shift=np.zeros(2)
    mode="CENTERED_RELEASE"
    if np.any(footprint+2*margin>size):
        if region.relation!="IN":
            return None
        direction=np.asarray(long_direction,float)[:2]
        if np.linalg.norm(direction)<.8:
            return None
        direction/=np.linalg.norm(direction)
        side=np.array([-direction[1],direction[0]])
        proj=(p[:,:2]-offset_center)@direction
        width=float(np.ptp((p[:,:2]-offset_center)@side))
        half=np.asarray(size)/2-margin-width*np.abs(side)/2
        limits=[half[i]/abs(direction[i]) for i in range(2) if abs(direction[i])>.01]
        if not limits or min(half)<=0:
            return None
        interior_half=min(limits)
        distance=max(.020,float(np.ptp(proj))/2-interior_half+.012)
        if distance > interior_half-.015:
            return None
        shift=direction*distance
        mode="END_FIRST_RELEASE"
    xy=np.asarray(region.center)+shift-offset_center
    z=float(region.surface_z)+.008-float(p[:,2].min())
    return dict(xyz=np.r_[xy,z],mode=mode,footprint=footprint,shift=shift)


def adjust_release(g):
    if (g._pose_released or g._pose_fit_at_close is None
            or not g._holding_evidence or g._budget_left()<120):
        return
    e=np.asarray(g.api.eef(),float)
    if np.linalg.norm(e[:2]-g._pose_grasp_eef[:2])<.08:
        return
    relation=relation_from_intent(g._instruction)
    if relation is None:
        return
    goal_cmd=next((c["xyz"] for c in reversed(g._cycle_cmds) if "xyz" in c),e)
    refresh=getattr(g,"_refresh_goal",None)
    region=(refresh(goal_cmd) if refresh is not None else
            observed_region(g._pose_clean_observation,np.asarray(goal_cmd)[:2],relation))
    if region is None:
        g._diagnose("PLACE",goal=Region(e[:2].tolist(),[0.,0.],e[2],relation,0.))
        return
    fit=g._pose_fit_at_close
    r0=g._pose_grasp_rotation
    r=np.asarray(g.api.tool_rotation(),float)
    relative=(fit["corners"]-g._pose_grasp_eef)@r0
    offsets=relative@r.T
    footprint=np.ptp(offsets[:,:2],axis=0)
    verdict=g._diagnose("PLACE",goal=region,predicted_footprint=footprint.tolist(),
                        attachment_recalibrated=getattr(g,'_attachment_recovered',False))
    if getattr(g,'_ablation_layer','')=='l1':
        return
    if verdict.code not in ("PLACEMENT_GEOMETRY_MISMATCH","PLACEMENT_ATTACHMENT_RECALIBRATED"):
        return
    plan=release_plan(offsets,region,r@r0.T@fit["long"])
    if plan is None:
        g._log("[gd] REGION-RELEASE: no admitted geometric release; retain observation")
        return
    xyz=plan["xyz"]
    g._log("[gd] REGION-RELEASE: mode=%s region=%s shift=%s target=%s"
           %(plan["mode"],np.round(region.size,3).tolist(),
             np.round(plan["shift"],3).tolist(),np.round(xyz,3).tolist()))
    cruise=max(e[2],xyz[2]+.07)
    if g.api.move([e[0],e[1],cruise],seconds=.5)>.035:
        return
    if g.api.move([xyz[0],xyz[1],cruise],seconds=.5)>.035:
        return
    residual=g.api.move(xyz,seconds=.5)
    g._diagnose("PLACE",goal=region,desired_xyz=xyz.tolist(),
                achieved_xyz=np.asarray(g.api.eef()).tolist(),movement_attempted=True)
    if residual<=.025:
        g._pose_released=True
