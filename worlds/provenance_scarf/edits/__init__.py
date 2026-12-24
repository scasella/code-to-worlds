"""The edits, stages and cameras of Provenance Scarf, as `engine.edit_stack` reads them.

Run `python3 worlds/provenance_scarf/edits/__init__.py` after changing an edit
to refresh world.json.
"""

from pathlib import Path
import sys

EDITS_DIR = Path(__file__).resolve().parent
WORLD = EDITS_DIR.parent
ROOT = WORLD.parents[1]
if str(ROOT) not in sys.path:  # when run as a script
    sys.path.insert(0, str(ROOT))

from engine.edit_stack import Edit, EditRegistry  # noqa: E402, F401

DEFAULT_EDIT = "01_alpine_dusk"
STAGES = [
    {
        "id": "scene",
        "label": "Scene",
        "description": "Matte clay under the solver's own 42 x 10 grid. Topology and physics only.",
    },
    {
        "id": "materials",
        "label": "Materials",
        "description": "Charcoal studio. Silk, keratin and bronze in isolation.",
    },
    {
        "id": "film",
        "label": "Film",
        "description": "Full mountain light, aerial haze, drifting motes, shallow focus and AgX.",
    },
]
CAMERAS = [
    {
        "id": "hero",
        "label": "Hero",
        "lens_mm": 60,
        "held_out": False,
        "description": "Tracking move: trucks beside the scarf at wind speed, then settles as the horn takes it.",
    },
    {
        "id": "top_iso",
        "label": "Top Iso",
        "lens_mm": None,
        "held_out": True,
        "description": "Orthographic, 40 degrees down. The whole wrap around the horn, with no perspective.",
    },
    {
        "id": "close_snag",
        "label": "Close Snag",
        "lens_mm": 100,
        "held_out": True,
        "description": "Locked close-up on the ribbed horn, the riveted collar and the silk pressed between them.",
    },
]

REGISTRY = EditRegistry(
    world_dir=WORLD,
    title="Provenance Scarf",
    tagline="A silk scarf crosses a ridge and a horn catches it. 3 s of verified physics, in real time.",
    default_edit=DEFAULT_EDIT,
    stages=STAGES,
    cameras=CAMERAS,
)
load_edits = REGISTRY.load_edits
get_edit = REGISTRY.get_edit
build_manifest = REGISTRY.build_manifest
sync_manifest = REGISTRY.sync_manifest


if __name__ == "__main__":
    sync_manifest()
