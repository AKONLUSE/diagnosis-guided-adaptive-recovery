

from avoidance.vendor.collision_instance_planning import InstancePlanningScene
from avoidance.vendor.collision_scene_3d import SceneState

ENVELOPE_POLICY = 'fixed-original-tool-ignore-holding-v1'


def fixed_tool_signature():
    return dict(holding=False, cargo_geometry_available=False,
                envelope=dict(radius=.05, xy_padding=.082, down=.02, up=.07),
                source=ENVELOPE_POLICY)


def fixed_tool_envelope():
    from .obb_endpoint import ToolEnvelope
    return ToolEnvelope.from_planning_signature(fixed_tool_signature())


class FixedToolPlanningScene(InstancePlanningScene):
    def __init__(self, frames, bounds, signature, start, goal, table_z=0., **kwargs):
        
        kwargs['state'] = SceneState()
        super().__init__(frames, bounds, fixed_tool_signature(), start, goal, table_z, **kwargs)

    def planning_request(self, mode, feedback):
        request = super().planning_request(mode, feedback)
        request['hard_constraints']['gripper_policy'] = 'preserve_original_state'
        request['hard_constraints']['envelope_policy'] = ENVELOPE_POLICY
        request['hard_constraints']['holding_policy'] = 'ignored'
        return request

    def metadata(self, mode):
        return dict(super().metadata(mode), envelope_policy=ENVELOPE_POLICY,
                    holding_policy='ignored', payload_geometry_used=False)
