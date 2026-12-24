"""The edits, stages and cameras of Brass Scarab, as `engine.edit_stack` reads them.

Run `python3 worlds/brass_scarab/edits/__init__.py` after changing an edit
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

DEFAULT_EDIT = "01_emerald_chitin"
STAGES = [
    {
        "id": "scene",
        "label": "Scene",
        "description": "Matte clay and wire on a 10 mm grid. Amber climbs each shin with its certified load.",
    },
    {
        "id": "materials",
        "label": "Materials",
        "description": "Charcoal studio. Carapace, limbs and jewels in isolation on a plain bench.",
    },
    {
        "id": "film",
        "label": "Film",
        "description": "Full light, mist, wet slate, macro depth of field and AgX.",
    },
]
CAMERAS = [
    {
        "id": "hero",
        "label": "Hero",
        "lens_mm": 85,
        "held_out": False,
        "description": "Low tracking dolly, cruising at 0.65 of the beetle's mean speed so it always gains on the frame.",
    },
    {
        "id": "side90_gait",
        "label": "Side 90 Gait",
        "lens_mm": None,
        "held_out": True,
        "description": "Locked orthographic profile of the whole walk. Foot contact, swing lift and the 6 mm climb.",
    },
    {
        "id": "top_tripod",
        "label": "Top Tripod",
        "lens_mm": None,
        "held_out": True,
        "description": "Locked orthographic, straight down. Alternating support triangles, horn fork and step edge.",
    },
]

REGISTRY = EditRegistry(
    world_dir=WORLD,
    title="Brass Scarab",
    tagline=(
        "An 18-joint rhinoceros beetle walks and climbs a 6 mm slate step under 3D friction-cone contact. "
        "3.0 s of first-principles articulated dynamics, in real time."
    ),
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
