import json
import math
import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class FitConfig:
    alignment_steps: int = 80
    shape_steps: int = 150
    nose_steps: int = 70
    learning_rate: float = 0.015
    shape_prior: float = 1e-5
    expression_prior: float = 1e-5
    pose_prior: float = 1e-6
    camera_prior: float = 1e-5
    nose_weight: float = 4.0
    face_nme_budget: float = 0.005
    coefficient_bound: float = 3.0
    seed: int = 20261205
    geometry_min_ratio: float = 0.05
    geometry_barrier_weight: float = 0.001
    geometry_backtracking_steps: int = 12

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("fit config must contain numeric values")
            if not math.isfinite(value):
                raise ValueError("fit config values must be finite")
            if field.name.endswith("steps") or field.name == "seed":
                if not isinstance(value, int) or value < 0:
                    raise ValueError("steps/seed must be nonnegative integers")
            elif field.name in ("learning_rate", "nose_weight", "coefficient_bound"):
                if not value > 0:
                    raise ValueError("fit rate/weight/bound must be positive")
            elif field.name == "geometry_min_ratio":
                if not 0 < value < 1:
                    raise ValueError("geometry_min_ratio must lie strictly between zero and one")
            elif value < 0:
                raise ValueError("fit priors and budgets must be nonnegative")

    @classmethod
    def from_env(cls):
        value = json.loads(os.getenv("FLAME_FIT_CONFIG", "{}"))
        if not isinstance(value, dict):
            raise ValueError("FLAME_FIT_CONFIG must be a JSON object")
        return cls(**value)
