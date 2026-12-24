"""Fracture and contact in SI, independent of Blender."""

from .solver import DEFAULT_PARAMS, SCENE_SCALE, build_bowl_shards_si, solve_world_physics

__all__ = ["DEFAULT_PARAMS", "SCENE_SCALE", "build_bowl_shards_si", "solve_world_physics"]
