
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from weakref import WeakKeyDictionary

import numpy as np


class VLAChunkInterrupted(RuntimeError):
    def __init__(self, interruption: dict):
        self.interruption = dict(interruption or {})
        super().__init__(
            "VLA_CHUNK_INTERRUPTED:"
            + str(self.interruption.get("kind") or "UNKNOWN")
        )


class _ZeroFrameInterruption(VLAChunkInterrupted):
    pass


@dataclass
class ChunkBoundary:
    prim: object
    native_vlm_chunk: object
    native_env_chunk: object
    chunk_invocations: int = 0


_BOUNDARIES = WeakKeyDictionary()
_INSTALLED = False
_NATIVE_VLM_CHUNK = None


def boundary_for(prim, *, create=False) -> ChunkBoundary | None:
    boundary = _BOUNDARIES.get(prim)
    if (
        boundary is None
        and create
        and _INSTALLED
        and _NATIVE_VLM_CHUNK is not None
    ):
        boundary = ChunkBoundary(
            prim,
            _NATIVE_VLM_CHUNK,
            prim.env.chunk_step,
        )
        _BOUNDARIES[prim] = boundary
    return boundary


def install(primitive_class=None):
    
    global _INSTALLED, _NATIVE_VLM_CHUNK
    if _INSTALLED:
        return _BOUNDARIES
    if primitive_class is None:
        from robots.libero.tools import LiberoPrimitives

        primitive_class = LiberoPrimitives
    native_vlm_chunk = primitive_class._vlm_chunk
    _NATIVE_VLM_CHUNK = native_vlm_chunk

    @wraps(native_vlm_chunk)
    def patched_vlm_chunk(self, instruction):
        env = self.env
        native_env_chunk = getattr(
            env,
            "_pyrua_native_chunk_step",
            env.chunk_step,
        )
        if not hasattr(env, "_pyrua_native_chunk_step"):
            env._pyrua_native_chunk_step = native_env_chunk

            @wraps(native_env_chunk)
            def chunk_step(actions, *, return_all_frames=None):
                action_array = np.asarray(actions, dtype=float)
                limit = getattr(env, "_pyrua_max_chunk_actions", None)
                remaining_steps = getattr(env, '_bridge_collision_remaining_steps', None)
                if callable(remaining_steps):
                    remaining = remaining_steps()
                    if remaining is not None:
                        limit = min(int(remaining), int(limit)) if limit is not None else int(remaining)
                if limit is not None:
                    action_array = action_array[: max(0, int(limit))]
                    if not len(action_array):
                        raise RuntimeError("RECOVERY_PHYSICAL_BUDGET_EXHAUSTED")
                if action_array.ndim == 2 and len(action_array):
                    self._bridge_last_action = action_array[-1].copy()
                    self._bridge_last_gripper_command = float(
                        action_array[-1, -1]
                    )
                env._pyrua_chunk_interruption = None
                try:
                    result = native_env_chunk(
                        action_array,
                        return_all_frames=return_all_frames,
                    )
                except BaseException:
                    raise
                info = result[4] if len(result) >= 5 else {}
                interruption = (
                    info.get("bridge_interruption")
                    if isinstance(info, dict)
                    else None
                )
                if interruption:
                    env._pyrua_chunk_interruption = dict(interruption)
                    current = interruption.get("current_observation")
                    if (
                        int(interruption.get("executed_count", 0)) == 0
                        and current
                    ):
                        self.set_obs(current)
                    if int(interruption.get("executed_count", 0)) == 0:
                        raise _ZeroFrameInterruption(interruption)
                return result

            env.chunk_step = chunk_step

        boundary = _BOUNDARIES.get(self)
        if boundary is None:
            boundary = ChunkBoundary(
                self,
                native_vlm_chunk,
                native_env_chunk,
            )
            _BOUNDARIES[self] = boundary
        boundary.chunk_invocations += 1
        env._pyrua_chunk_interruption = None
        original_task_descriptions = self._last_obs.get("task_descriptions")
        try:
            if getattr(self, '_bridge_collision_live_resume', False):
                from .tape import ProgramTape
                with ProgramTape.recovery():
                    result = native_vlm_chunk(self, instruction)
            else:
                result = native_vlm_chunk(self, instruction)
        except _ZeroFrameInterruption as exc:
            handler = getattr(self, '_bridge_collision_handler', None)
            if callable(handler):
                handler(exc.interruption)
                return None
            raise VLAChunkInterrupted(exc.interruption) from None
        finally:
            
            
            if original_task_descriptions is not None:
                self._last_obs["task_descriptions"] = original_task_descriptions
        interruption = getattr(env, "_pyrua_chunk_interruption", None)
        env._pyrua_chunk_interruption = None
        if interruption:
            handler = getattr(self, '_bridge_collision_handler', None)
            if callable(handler):
                handler(interruption)
                return result
            raise VLAChunkInterrupted(interruption)
        return result

    primitive_class._vlm_chunk = patched_vlm_chunk
    _INSTALLED = True
    return _BOUNDARIES
