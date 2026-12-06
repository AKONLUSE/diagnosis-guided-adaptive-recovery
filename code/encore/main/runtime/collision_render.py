import numpy as np


def decode_segmentation(rgb, scene):
    colors = np.asarray(rgb, dtype=np.uint32)
    encoded = colors[:, :, 0] + (colors[:, :, 1] << 8) + (colors[:, :, 2] << 16)
    encoded[encoded >= scene.ngeom + 1] = 0
    identities = np.full((scene.ngeom + 1, 2), -1, dtype=np.int32)
    for index in range(scene.ngeom):
        geom = scene.geoms[index]
        if geom.segid != -1:
            identities[geom.segid + 1] = (geom.objtype, geom.objid)
    return identities[encoded]


def render_segmentation(sim, *, width, height, camera_name):
    from robosuite.utils.binding_utils import _MjSim_render_lock
    context = sim._render_context_offscreen
    if context is None:
        raise RuntimeError('collision segmentation requires an initialized offscreen renderer')
    camera_id = sim.model.camera_name2id(camera_name)
    with _MjSim_render_lock:
        context.render(width=width, height=height, camera_id=camera_id, segmentation=True)
        rgb = context.read_pixels(width, height, depth=False, segmentation=False)
        return decode_segmentation(rgb, context.scn)
