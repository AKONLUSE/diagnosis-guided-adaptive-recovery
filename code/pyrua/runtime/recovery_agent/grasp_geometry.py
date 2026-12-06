
import numpy as np


def top_down_pinch(points,table,reference_rotation):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<40:return None
    p=p[np.isfinite(p).all(1)]
    if len(p)<40:return None
    eigen,axes=np.linalg.eigh(np.cov(p[:,:2].T));long=axes[:,-1]
    short=np.array([-long[1],long[0]])
    u=p[:,:2]@long;v=p[:,:2]@short
    ulo,uhi=np.quantile(u,[.02,.98]);vlo,vhi=np.quantile(v,[.02,.98])
    zlo,zhi=np.quantile(p[:,2],[.02,.98]);length=uhi-ulo;width=vhi-vlo
    
    
    if not (.055<length<.24 and .015<width<.065 and length>1.8*width
            and .014<zhi-zlo<.08 and zlo<float(table)+.045):return None
    mid=(u>ulo+.25*length)&(u<uhi-.25*length)
    if mid.sum()<30:return None
    vv=np.quantile(v[mid],[.05,.95]);zz=np.quantile(p[mid,2],[.05,.95])
    center=long*(ulo+uhi)/2+short*float(vv.mean())
    
    
    
    y=np.r_[short,0.]
    if np.dot(y,np.asarray(reference_rotation)[:,1])<0:y=-y
    z=np.array([0.,0.,-1.]);x=np.cross(y,z)
    rotation=np.column_stack((x,y,z))
    tcp_z=max(float(table)+.022,float(zz.mean())+.004)
    xyz=[float(center[0]),float(center[1]),tcp_z]
    return dict(xyz=xyz,rotation=rotation.tolist(),
                approach_xyz=[xyz[0],xyz[1],max(float(zhi)+.12,tcp_z+.12)],
                measured_closing_span_m=float(vv[1]-vv[0]),
                source='current horizontal elongated cross-section; observed hand-frame Y jaw axis, local Z downward',
                limitation='Partial RGB-D pinch proposal; arrival and object motion still require verification.')
