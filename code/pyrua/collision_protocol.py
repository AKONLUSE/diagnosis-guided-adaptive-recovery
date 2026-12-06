




from functools import wraps
import json
from pathlib import Path

PROTOCOL = 'unified-live-step-v1-board-15x1.2x20cm'


def board_configuration(root):
    path=Path(root)/'runtime/native/pyrua_avoidance_adapter/collision_guardian/configs/live_step_v1.json'
    config=json.loads(path.read_text())
    
    config['board_size_m']=[.15,.012,.20]
    return path,config


class _ParserModule:
    
    def __init__(self, original, kinds):
        self.original=original
        class ArgumentParser(original.ArgumentParser):
            def add_argument(self,*flags,**kwargs):
                if '--disturbance-kind' in flags:
                    kwargs['choices']=tuple(kinds)
                return super().add_argument(*flags,**kwargs)
        self.ArgumentParser=ArgumentParser

    def __getattr__(self,name):
        return getattr(self.original,name)


def install_launcher(launcher,root):
    
    if getattr(launcher,'_pyrua_unified_protocol_installed',False):
        return
    from collision_guardian.unified_disturbances import KINDS
    original=launcher.prepare_case
    launcher.argparse=_ParserModule(launcher.argparse,KINDS)

    @wraps(original)
    def prepare_case(args,task,case):
        config,options=original(args,task,case)
        if getattr(args,'board_policy',None)!='unified' or getattr(args,'disturbance_kind',None)!='collision':
            return config,options
        if any(flag in options for flag in ('--board-policy','--scenario','--injection-mode','--injection-config')):
            raise ValueError('COLLISION_PROTOCOL_CONFLICTING_INJECTION')
        source,value=board_configuration(root)
        board=Path(case)/'collision_injection_config.json'
        
        with board.open('x') as stream:
            json.dump(value,stream,indent=2);stream.write('\n')
        binding=dict(protocol=PROTOCOL,source=str(source),
            source_override='unified_experiment.plan: board_size_m=[0.15,0.012,0.20]',
            config=value,config_file=str(board),
            evidence='evidence/live_step_summary.json',
            fired_field='placed',realized_status='ACTUAL_BLOCK_VERIFIED',
            removed_field='removed_after_crossing',
            distinct_from='ab-midpoint-v1')
        with (Path(case)/'collision_protocol.json').open('x') as stream:
            json.dump(binding,stream,indent=2);stream.write('\n')
        return config,[*options,'--injection-mode','live-step-v1','--injection-config',str(board)]

    launcher.prepare_case=prepare_case
    launcher._pyrua_unified_protocol_installed=True


def exposure(evidence):
    
    path=Path(evidence)/'live_step_summary.json'
    summary=json.loads(path.read_text()) if path.exists() else {}
    removal=summary.get('removal') or {}
    return dict(kind='collision',protocol=PROTOCOL,
        fired=bool(summary.get('placed')),
        realized=summary.get('status')=='ACTUAL_BLOCK_VERIFIED',
        removed=bool(summary.get('removed_after_crossing')),
        first_step=summary.get('insertion_step'),
        removal_step=removal.get('native_step'),
        passage_kind=removal.get('passage_kind'),
        reason=summary.get('status'),summary_present=path.exists())
