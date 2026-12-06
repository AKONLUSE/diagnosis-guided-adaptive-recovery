


def install():
    






    from . import pose_endpoint, held_obb, fresh_observation, local_recovery

    pose_endpoint.install()
    held_obb.install()
    fresh_observation.install()
    local_recovery.install()
