
import os,sys,json
from pathlib import Path
WORK=Path(__file__).resolve().parents[1];sys.path[:0]=[str(WORK),str(WORK.parent/'rpent'),str(WORK.parent/'vendor')]
from collision_guardian.common import read_json
from collision_guardian.object_trajectory import candidates,BOARD_SIZE
import numpy as np

def main():
 from collision_guardian.native import NativeConfig,NativeRobot
 from collision_guardian.vendor.encore.tools.collision_scenarios import restore_snapshot
 from collision_guardian.vendor.encore.tools.floating_board_scenarios import GeometryValidator,PARK
 root=Path('/disk/shepherd/experiments/pyrua_guardian_collision_port/trajectory_board_bank_v2_20261031_r2')
 for key in sys.argv[1:]:
  ref=read_json(root/'cases'/key/'reference.json');meta=ref['source'];rows=ref['W'];payload=ref['A']['body']
  robot=NativeRobot(NativeConfig.load(meta['config']))
  try:
   restore_snapshot(robot,meta['snapshot']);v=GeometryValidator(robot);v.resize(BOARD_SIZE)
   with np.load(Path(meta['reference'])/'private_reference_states.npz',allow_pickle=False) as arrays:
    for proposal in candidates(ref)[0]:
     counts={};examples={}
     for a in proposal['activation_indices']:
      v.pin(PARK,[1,0,0,0]);v.restore_step(arrays,a);v.pin(proposal['center'],proposal['quat_wxyz'])
      overlap=v.overlaps(clearance=.01)
      target=np.asarray(ref['B']['placement_pose'])[:3,3]
      relative=np.asarray(rows[a]['eef_pose'])[:3,3]-np.asarray(rows[a]['object_poses'][payload])[:3,3]
      goal=v.goal_overlaps(target+relative,np.asarray(rows[a]['eef_pose'])[:3,3],[payload])
      reason='ACTIVATION_OVERLAP' if overlap else 'GOAL_OVERLAP' if goal else 'OK'
      counts[reason]=counts.get(reason,0)+1
      if reason not in examples:examples[reason]=(overlap or goal)[:4]
     print(json.dumps(dict(case=key,fraction=proposal['fraction'],counts=counts,examples=examples)),flush=True)
  finally:robot.shutdown()
if __name__=='__main__':main()
