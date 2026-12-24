"""Articulation, terrain and SI geometry for Study 04."""

from .solver import (
    DEFAULT_PARAMS,
    SCENE_SCALE,
    build_scarab_rig_si,
    solve_world_physics,
    terrain_height,
    terrain_normal,
)

__all__ = [
    "SCENE_SCALE",
    "DEFAULT_PARAMS",
    "terrain_height",
    "terrain_normal",
    "build_scarab_rig_si",
    "solve_world_physics",
]
