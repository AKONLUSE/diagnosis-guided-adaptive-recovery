
from dataclasses import dataclass, field
from pathlib import Path
import os
import math

from .retreat import RetreatConfig

DEFAULT_GMO_THRESHOLD = 0.8


def gmo_threshold():
    
    value = float(os.environ.get('AVOIDANCE_GMO_THRESHOLD', str(DEFAULT_GMO_THRESHOLD)))
    if not math.isfinite(value) or value <= 0:
        raise ValueError('AVOIDANCE_GMO_THRESHOLD must be finite and positive')
    return value


@dataclass(frozen=True)
class Config:
    detector: str = 'gmo-v2'
    passive: bool = False
    horizon: int = 10000
    completion_reserve: int = 150
    recovery_cap: int = 1000
    max_events: int = 2
    move_max_steps: int = 80
    move_max_continuations: int = 2
    tolerance: float = .012
    stall_window: int = 10
    stall_progress_m: float = .002
    out: Path = Path('results')
    retreat: RetreatConfig = field(default_factory=RetreatConfig)

    def __post_init__(self):
        if self.detector not in ('gmo-v2', 'motion', 'collect', 'off'):
            raise ValueError('explicit detector must be gmo-v2, motion, collect, or off')
        if self.horizon <= self.completion_reserve or self.recovery_cap < 1 or self.max_events < 1:
            raise ValueError('invalid shared physical budget')
        if self.move_max_steps < 1 or self.move_max_continuations < 0:
            raise ValueError('invalid recovery move budget')

    @classmethod
    def from_env(cls):
        return cls(detector=os.environ.get('AVOIDANCE_DETECTOR', 'gmo-v2'),
                   passive=os.environ.get('AVOIDANCE_PASSIVE', '0') == '1',
                   horizon=int(os.environ.get('AVOIDANCE_HORIZON', '10000')),
                   recovery_cap=int(os.environ.get('AVOIDANCE_RECOVERY_CAP', '1000')),
                   out=Path(os.environ.get('AVOIDANCE_OUT', os.environ.get('DISTURB_OUT', 'results'))))
