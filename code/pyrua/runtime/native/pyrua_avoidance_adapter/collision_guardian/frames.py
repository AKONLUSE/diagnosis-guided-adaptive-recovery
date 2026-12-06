
from dataclasses import dataclass
import numpy as np
from avoidance.frames import Frame as NativeFrame, reprojection_error, triangulate

@dataclass
class Frame(NativeFrame):
    robot_self_mask: np.ndarray | None = None
    t: float = 0.
