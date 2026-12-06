
import subprocess
from pathlib import Path

from .common import write_json
from .jobs import process_identity, terminate_identity
from .live_runner import live_child_environment


def memory(gpu):
    values = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
        '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits'], text=True)
    return tuple(int(x) for x in values.strip().split(','))


def measure(services, root, slots, manifest, requested_per_arm, reserve_mib=2048):
    from .launcher import port
    root = Path(root) / 'capacity'
    root.mkdir()
    examples = [next(s for s in slots if s['kind'] == 'collision' and s['suite'] == suite and s['task'] == 0)
                for suite in ('libero_spatial', 'libero_object')]
    processes, samples = [], []
    total, base = memory(services.args.gpu)
    largest_environment = 768
    try:
        for i in range(2 * requested_per_arm):
            _, before = memory(services.args.gpu)
            if total - before < reserve_mib + largest_environment:
                break
            slot = examples[(i // 2) % len(examples)]
            out = root / f'env{i:02d}'
            out.mkdir()
            cfg = dict(slot['config'], unified_disturbance=slot['disturbance'])
            write_json(out / 'config.json', cfg)
            cfg['_avoidance_calibration'] = manifest['bindings']['object' if slot['suite'] == 'libero_object' else 'spatial_goal']['path']
            env = live_child_environment(services.env, cfg, guardian_recovery=False, all_guardians=bool(i % 2))
            number = port()
            cmd = [services.args.python, '-B', '-m', 'collision_guardian.env_server',
                   '--config', str(out / 'config.json'), '--out', str(out / 'evidence'),
                   '--gpu', str(services.args.gpu), '--port', str(number),
                   '--injection-mode', 'live-step-v1', '--injection-config', manifest['bindings']['board']['path']]
            proc = services.spawn(f'capacity_env{i:02d}', cmd, env=env)
            processes.append(proc)
            services.wait(f'http://127.0.0.1:{number}', proc)
            if i % 2:
                from .rpc import make_rpc_client
                from .target_binding import frames_from_capture
                raw = make_rpc_client(f'http://127.0.0.1:{number}').call(
                    'env.avoidance_capture', timeout_s=120)
                frames = frames_from_capture(raw)
                profile = [(f.camera, list(f.depth.shape)) for f in frames]
                if len(frames) != 4 or any(f.depth.shape != (512, 512) for f in frames):
                    raise RuntimeError('ENCORE_RGBD_CAPTURE_PROFILE_MISMATCH')
                write_json(out / 'rgbd_capture_probe.json', dict(
                    status='PASS', cameras=profile, provenance=raw.get('provenance')))
                if i < 4:
                    import numpy as np
                    from avoidance.vendor.collision_instance_planning import InstancePlanningScene, instance_waypoint_prompt
                    from .obb_endpoint import planning_signature
                    pose = np.asarray(raw['tool_pose'], float)
                    scene = InstancePlanningScene(frames, raw['workspace'], planning_signature(holding=False),
                        pose[:3, 3], pose[:3, 3] + [.1, 0, 0],
                        table_z=float(raw['table_z']), tool_pose=pose)
                    request = scene.planning_request('over', [])
                    write_json(out / 'observed_scene_probe.json', scene.metadata('over'))
                    write_json(out / 'observed_request_probe.json', request)
                    (out / 'observed_prompt_probe.txt').write_text(instance_waypoint_prompt(request))
            _, used = memory(services.args.gpu)
            largest_environment = max(largest_environment, used - before)
            samples.append(dict(environments=i + 1, used_mib=used, free_mib=total - used,
                                suite=slot['suite'], guardian=bool(i % 2)))
        if samples and total - samples[-1]['used_mib'] >= reserve_mib:
            
            services.probe()
            _, used = memory(services.args.gpu)
            samples.append(dict(environments=len(processes), used_mib=used,
                                free_mib=total - used, inference_probe=True))
        peak = max([base] + [s['used_mib'] for s in samples])
        per_arm = requested_per_arm if len(processes) == 2 * requested_per_arm and total - peak >= reserve_mib else min(2, len(processes) // 2)
        if per_arm < 1:
            raise RuntimeError('INSUFFICIENT_GPU_MEMORY_FOR_ONE_MATCHED_PAIR')
        result = dict(physical_gpu=services.args.gpu, total_mib=total, model_services_mib=base,
                      observed_peak_mib=peak, reserve_mib=reserve_mib,
                      requested_workers_per_arm=requested_per_arm, selected_workers_per_arm=per_arm,
                      native_environment_samples=samples,
                      inference_concurrency='one request per shared model service via existing RPC dispatch lock')
        write_json(root / 'RESULT.json', result)
        return result
    finally:
        for proc in processes:
            ident = process_identity(proc.pid)
            if ident:
                terminate_identity(ident, grace_s=2)
            proc.wait(timeout=10)
