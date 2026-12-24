"""The edits, stages and cameras of Celadon Shatter, as `engine.edit_stack` reads them.

Run `python3 worlds/celadon_shatter/edits/__init__.py` after changing an edit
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

DEFAULT_EDIT = "01_celadon_slate"
STAGES = [
    {
        "id": "scene",
        "label": "Scene",
        "description": "Matte clay with every Voronoi seam inked, on a metric grid. Topology and physics only.",
    },
    {
        "id": "materials",
        "label": "Materials",
        "description": "Charcoal studio. Glaze, break faces and brass in isolation.",
    },
    {
        "id": "film",
        "label": "Film",
        "description": "Full gallery light, wet reflections, drifting dust, shallow focus and AgX.",
    },
]
CAMERAS = [
    {
        "id": "hero",
        "label": "Hero",
        "lens_mm": 80,
        "held_out": False,
        "description": "Telephoto drift: one slow move that lets the sphere lead, widening as the debris opens.",
    },
    {
        "id": "slab_ortho",
        "label": "Slab Ortho",
        "lens_mm": None,
        "held_out": True,
        "description": "Orthographic, edge-on to the slate. Anything sunk or floating shows against one straight line.",
    },
    {
        "id": "top_ortho",
        "label": "Top Ortho",
        "lens_mm": None,
        "held_out": True,
        "description": "Orthographic, straight down. The whole fracture pattern and debris fan, nothing hidden.",
    },
]

REGISTRY = EditRegistry(
    world_dir=WORLD,
    title="Celadon Shatter",
    tagline=(
        "A brass sphere strikes a fluted celadon bowl, splitting it into 42 colliding shards. "
        "0.60 s of verified brittle fracture and 3D contact, slowed 5×."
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
