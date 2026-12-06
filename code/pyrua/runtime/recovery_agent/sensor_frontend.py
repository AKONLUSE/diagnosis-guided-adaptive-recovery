






import numpy as np


def _deproject_all(frame):
    rgb=np.asarray(frame.rgb)
    depth=np.asarray(frame.depth,float)
    if depth.ndim==3:depth=depth[...,0]
    h,w=depth.shape
    k=np.asarray(frame.intrinsics,float)
    t=np.asarray(frame.t_base_cam,float)
    v,u=np.mgrid[:h,:w]
    valid=np.isfinite(depth)&(depth>.05)&(depth<12.)
    z=np.where(valid,depth,1.)
    points=np.stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z,np.ones_like(z)),axis=-1)@t.T
    return rgb,valid,points[...,0],points[...,1],points[...,2]


def clusters_from_frame(frame,tag="frame",cell_xy=.012,cell_z=.025):
    rgb,valid,x,y,z=_deproject_all(frame)
    workspace=valid&(x>-.32)&(x<.22)&(y>-.45)&(y<.45)
    if not workspace.any():return None,[]
    edges=np.arange(-.60,1.60,.005)
    hist,_=np.histogram(z[workspace],bins=edges)
    support=float(edges[int(np.argmax(hist))]+.0025)
    select=workspace&(z>support+.014)&(z<support+.45)
    points=np.column_stack((x[select],y[select],z[select]))
    colors=rgb[select].astype(float)
    voxel=np.floor(points/np.array([cell_xy,cell_xy,cell_z])).astype(int)
    cells={}
    for n,ijk in enumerate(voxel):cells.setdefault(tuple(ijk),[]).append(n)
    seen=set();out=[]
    for key in cells:
        if key in seen:continue
        seen.add(key);stack=[key];members=[]
        while stack:
            a=stack.pop();members.extend(cells[a])
            for i in (-1,0,1):
                for j in (-1,0,1):
                    for k in (-1,0,1):
                        neighbor=(a[0]+i,a[1]+j,a[2]+k)
                        if neighbor in cells and neighbor not in seen:
                            seen.add(neighbor);stack.append(neighbor)
        if len(members)<25:continue
        p=points[members];c=colors[members]
        top=float(p[:,2].max())
        cap=p[p[:,2]>top-.015]
        out.append(dict(n=len(p),cx=float(p[:,0].mean()),cy=float(p[:,1].mean()),
            top=top,h=top-support,dx=float(np.ptp(p[:,0])),dy=float(np.ptp(p[:,1])),
            tx=float(np.median(cap[:,0])),ty=float(np.median(cap[:,1])),
            blue=float((c[:,2]-c[:,0]).mean()),points=p,colors=c,
            bounds_lo=p.min(0),bounds_hi=p.max(0)))
    out.sort(key=lambda c:-c['n'])
    return support,out


def clusters(api,tag="frame",camera="cam_high"):
    return clusters_from_frame(api.capture(camera),tag)
