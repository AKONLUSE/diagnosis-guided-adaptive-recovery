




from .budget import RecoveryFailed


class OnlineRecoveryHandoff(RecoveryFailed):
    pass


def handoff_required(*, enabled, already_called, physical_stopped, remaining,
                     verified_hold, fault_code, release_code, attempts,stalled_moves=0,recovery_boundary=True):
    if not enabled or already_called or physical_stopped:
        return False
    if not 80 <= remaining <= 400:
        return False
    if stalled_moves>=2:
        return True
    if not recovery_boundary:
        return False
    if verified_hold:
        return False
    if release_code == 'PLACEMENT_GEOMETRY_CONSISTENT':
        return False
    grasp_fault = fault_code in {
        'EMPTY_GRASP', 'OBJECT_SLIPPED', 'CONTACT_WITHOUT_LIFT',
        'TARGET_IDENTITY_DRIFT', 'HOLD_LOST_AFTER_VERIFIED', 'GRASP_CONTACT_LOST'}
    placement_fault = release_code in {'PLACED_OUTSIDE_REGION', 'RELEASE_NOT_COMPLETED'}
    return (grasp_fault and attempts >= 3) or placement_fault
