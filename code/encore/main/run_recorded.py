from pathlib import Path
import importlib.util
import json
import sys
import os
import numpy as np

ENCORE=Path(os.environ['DIMURE_ENCORE_ROOT'])
sys.path.insert(0,str(ENCORE));sys.path.insert(0,str(ENCORE/'tools'))
runtime=Path(os.environ['UNIFIED_RUNTIME_SOURCE'])
sys.path.insert(0,str(runtime))
spec=importlib.util.spec_from_file_location('native_fair_run',runtime/'fair_run.py')
fair=importlib.util.module_from_spec(spec);spec.loader.exec_module(fair)
native_make=fair.make_robot


def make_robot(args,episode):
    import imageio.v2 as imageio
    robot=native_make(args,episode)
    telemetry=getattr(args,'_pilot_telemetry',None)
    if telemetry is not None:robot._pilot_telemetry=telemetry
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    video=out/('ep%d.mp4'%episode)
    writer=imageio.get_writer(str(video),fps=20,codec='libx264',quality=7,
                             macro_block_size=1,ffmpeg_log_level='error')
    steps=[];closed=[False]
    step0=robot._step_env;shutdown0=robot.shutdown
    def record():
        started=telemetry.capture_started() if telemetry is not None else None
        try:
            writer.append_data(np.asarray(robot.capture('cam_high').rgb,np.uint8))
            steps.append(int(robot.sim_steps))
        finally:
            if telemetry is not None:telemetry.capture_finished(started)
    def step(*a,**kw):
        before=int(robot.sim_steps)
        before_terminated=bool(getattr(robot,'terminated',False))
        try:
            return step0(*a,**kw)
        finally:
            advanced=int(robot.sim_steps)>before
            newly_terminated=(not before_terminated and bool(getattr(robot,'terminated',False)))
            if telemetry is not None and (advanced or newly_terminated):
                telemetry.observe_native_state(robot)
            if advanced:
                record()
    def shutdown():
        if not closed[0]:
            closed[0]=True
            if telemetry is not None:telemetry.media_started('video_finalize')
            try:writer.close()
            finally:
                if telemetry is not None:telemetry.media_finished('video_finalize')
            inner=getattr(robot.env,'env',robot.env)
            try:official=bool(inner._check_success())
            except Exception:official=None
            meta=dict(episode=episode,video=video.name,frame_count=len(steps),
                      captured_steps=steps,capture_start_step=steps[0] if steps else None,
                      capture_end_step=int(robot.sim_steps),native_control_hz=20,
                      capture_stride=1,encoded_fps=20,official_final_check_success=official,
                      benchmark_success=bool(robot.task_success))
            (out/('video_ep%d.json'%episode)).write_text(json.dumps(meta,indent=2))
        return shutdown0()
    record();robot._step_env=step;robot.shutdown=shutdown
    return robot


fair.make_robot=make_robot
if __name__=='__main__':raise SystemExit(fair.main())
