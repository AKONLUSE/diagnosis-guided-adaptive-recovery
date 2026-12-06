
from __future__ import annotations

from .grasp_context import resolve_skill_command
from .recovery_feedback import complete_result


def source_description(prompt: str | None) -> str | None:
    
    command = resolve_skill_command("pi0_pick", prompt)
    return command.source_description if command.supported else None


class _CompletedPrimitives:
    






    def __init__(self, native, name, toolkit, legacy, original_wrap):
        self._native = native
        self._name = name
        self._toolkit = toolkit
        self._legacy = legacy
        self._original_wrap = original_wrap
        self.guardian_events = None

    def __getattr__(self, name):
        return self._invoke if name == self._name else getattr(self._native, name)

    def _invoke(self, **kwargs):
        def primitive_step(name, **parameters):
            result = getattr(self._native, name)(**parameters)
            return result if isinstance(result, dict) else {"value": result}

        event_count = len(self._legacy.events)
        result = self._original_wrap(
            primitive_step, self._toolkit, self._name, **kwargs
        )
        result = complete_result(self._legacy, self._name, kwargs, result,
                                 self._legacy.events[event_count:])
        self.guardian_events = result.get("guardian_events")
        return result


def install(legacy):
    
    if legacy is None or getattr(legacy, "_semantic_snapshot_adapter", False):
        return legacy
    original_wrap = legacy.wrap_step

    def segment_prompt():
        
        
        return source_description(legacy.pick_prompt)

    def wrap_step(original_toolkit_step, toolkit, name, **kwargs):
        if not hasattr(toolkit, "_next_step"):
            
            
            return original_wrap(original_toolkit_step, toolkit, name, **kwargs)
        native = toolkit._primitives
        legacy.prim = native
        completed = _CompletedPrimitives(native, name, toolkit, legacy, original_wrap)
        toolkit._primitives = completed
        try:
            result = original_toolkit_step(name, **kwargs)
        finally:
            toolkit._primitives = native
        if completed.guardian_events is not None:
            result = dict(result, guardian_events=completed.guardian_events)
        return result

    legacy._seg_prompt = segment_prompt
    legacy.wrap_step = wrap_step
    legacy._semantic_snapshot_adapter = True
    return legacy
