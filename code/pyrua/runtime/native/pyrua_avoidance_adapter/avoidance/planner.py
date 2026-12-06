
import json
import os
import urllib.request
import numpy as np

from .vendor.collision_instance_planning import instance_waypoint_prompt
from collision_guardian.conservative_envelope import (
    FixedToolPlanningScene as InstancePlanningScene, fixed_tool_signature,
)
from .vendor.collision_scene_3d import SceneState
from collision_guardian.target_binding import frames_from_capture


class Planner:
    def __init__(self, prim, out, query=None):
        self.prim, self.out = prim, out
        self.query = query or self._query
        self.state = SceneState()
        self.cached = None
        self.last_scene = None
        self.last_mode = None

    def _query(self, prompt):
        collision_base = os.environ.get('COLLISION_API_BASE')
        collision_key = os.environ.get('COLLISION_API_KEY')
        if bool(collision_base) != bool(collision_key):
            raise RuntimeError('dedicated collision planner credentials require both COLLISION_API_BASE and COLLISION_API_KEY')
        base = (collision_base or os.environ.get('OPENAI_BASE_URL', '')).rstrip('/')
        key = collision_key or os.environ.get('OPENAI_API_KEY')
        if not base or not key:
            raise RuntimeError('baseline planner credentials are unavailable')
        model = (os.environ.get('COLLISION_PLANNER_MODEL') or
                 os.environ.get('AVOIDANCE_PLANNER_MODEL') or
                 os.environ.get('MODEL', 'deepseek-v4.1-flash'))
        model = model.removeprefix('openai-chat:')
        glm_53 = model.startswith('glm-5.3')
        deepseek = model.startswith('deepseek')
        body = dict(model=model, messages=[dict(role='user', content=prompt)],
                    max_tokens=(8192 if glm_53 else 2048), temperature=0, response_format={'type':'json_object'},
                    reasoning_effort=('low' if glm_53 else 'none'))
        if deepseek:
            mode = os.environ.get('RPENT_DEEPSEEK_THINKING', 'disabled')
            body.update(max_tokens=8192,
                        reasoning_effort='none' if mode == 'disabled' else os.environ.get('RPENT_MODEL_REASONING_EFFORT', 'low'),
                        thinking=dict(type=mode))
        request = urllib.request.Request(base+'/chat/completions', data=json.dumps(body).encode(),
                    headers={'Content-Type':'application/json', 'Authorization':'Bearer '+key})
        if glm_53:
            from collision_guardian.glm_transport import post_json
            folder = getattr(self, 'out', None)
            result = post_json(request, out=folder/'glm_http.jsonl' if folder else None)
        elif deepseek:
            from collision_guardian.deepseek_transport import post_json
            folder = getattr(self, 'out', None)
            result = post_json(request, out=folder/'deepseek_http.jsonl' if folder else None)
        else:
            with urllib.request.urlopen(request, timeout=50) as response:
                result = json.load(response)
        content = result['choices'][0]['message']['content']
        return json.loads(content)

    def propose(self, mode, goal, feedback, holding):
        if os.environ.get('AVOIDANCE_GEOMETRY_SOURCE', 'rgbd') != 'rgbd':
            raise ValueError('AVOIDANCE_GEOMETRY_SOURCE_MUST_BE_RGBD')
        before = self.prim.env._client.call('env.avoidance_state', timeout_s=30)
        state = (
            int(before['native_step']),
            tuple(np.asarray(self.prim._last_obs_eef_pos, float)),
            False,  
            before.get('session'),
            tuple(np.asarray(goal, float)),
        )
        if self.cached is None or self.cached[0] != state:
            raw = self.prim.env._client.call('env.avoidance_capture', timeout_s=120)
            after = self.prim.env._client.call('env.avoidance_state', timeout_s=30)
            if (before.get('session') != after.get('session')
                    or int(after['native_step']) != state[0]):
                raise RuntimeError('CAPTURE_CHANGED_PHYSICS_STATE')
            frames = frames_from_capture(raw)
            bounds = tuple(np.asarray(x, float) for x in raw['workspace'])
            pose = np.asarray(raw['tool_pose'], float)
            scene = InstancePlanningScene(
                frames, bounds, fixed_tool_signature(),
                pose[:3, 3], goal, table_z=float(raw['table_z']),
                tool_pose=pose, state=self.state,
            )
            self.cached = state, scene, raw
        scene = self.cached[1]
        self.last_scene, self.last_mode = scene, mode
        request = scene.planning_request(mode, feedback)
        folder = self.out/('%s_%04d' % (mode, state[0]))
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'request.json').write_text(json.dumps(request, indent=2))
        (folder/'geometry.json').write_text(json.dumps(scene.metadata(mode), indent=2))
        (folder/'payload_binding.json').write_text(json.dumps(dict(
            available=False, reason='FIXED_TOOL_ENVELOPE_PAYLOAD_IGNORED'), indent=2))
        from PIL import Image
        for i, frame in enumerate(scene.frames):
            prefix = folder / f'{i:02d}_{frame.camera}'
            Image.fromarray(np.asarray(frame.rgb, np.uint8)).save(str(prefix) + '.png')
            np.savez_compressed(str(prefix) + '.npz', depth=frame.depth,
                robot_self_mask=frame.robot_self_mask, intrinsics=frame.intrinsics,
                t_base_cam=frame.t_base_cam)
        prompt = instance_waypoint_prompt(request)
        (folder/'prompt.txt').write_text(prompt)
        response = self.query(prompt)
        (folder/'strategy.json').write_text(json.dumps(dict(
            source='model', waypoint_repair=False,
            geometry_role='read-only constraints and scalar clearance hints',
        ), indent=2))
        (folder/'response.json').write_text(json.dumps(response, indent=2))
        points, checks = scene.validate(response, mode)
        (folder/'route_check.json').write_text(json.dumps(scene.last_route_check, indent=2))
        return [np.asarray(p, float) for p in points]
