"""The edits, stages and cameras of Flume Buoy, as `engine.edit_stack` reads them.

Run `python3 worlds/flume_buoy/edits/__init__.py` after changing an edit
to refresh world.json.
"""

import json
from pathlib import Path
import sys

EDITS_DIR = Path(__file__).resolve().parent
WORLD = EDITS_DIR.parent
ROOT = WORLD.parents[1]
if str(ROOT) not in sys.path:  # when run as a script
    sys.path.insert(0, str(ROOT))

from engine.edit_stack import Edit, EditRegistry  # noqa: E402, F401

DEFAULT_EDIT = "01_marine_glass"
STAGES = [
    {
        "id": "scene",
        "label": "Scene",
        "description": (
            "Matte clay, a wire on the free surface and all 3,328 certified particles, coloured by speed. "
            "Amber marks the level at which still water would carry the buoy."
        ),
    },
    {
        "id": "materials",
        "label": "Materials",
        "description": "Charcoal studio. Liquid, borosilicate, timber and brass in isolation under neutral panels.",
    },
    {
        "id": "film",
        "label": "Film",
        "description": "Full light, a glowing wall behind the water, macro depth of field and AgX.",
    },
]
CAMERAS = [
    {
        "id": "hero",
        "label": "Hero",
        "lens_mm": 85,
        "held_out": False,
        "description": (
            "Tracking dolly along the glass, cruising below the slowest step of the bore so that wave and buoy "
            "always gain on the frame."
        ),
    },
    {
        "id": "side90_flume",
        "label": "Side 90 Flume",
        "lens_mm": None,
        "held_out": True,
        "description": "Locked orthographic, square to the front glass. Wave profile, draft and the etched millimetre scale.",
    },
    {
        "id": "top_ortho",
        "label": "Top Ortho",
        "lens_mm": None,
        "held_out": True,
        "description": "Locked orthographic, straight down the open channel. Cross-channel slosh, roll and wall clearance.",
    },
]


class FlumeRegistry(EditRegistry):
    """This certificate keeps the clock in the trace's parameters, not in its own summary."""

    def build_manifest(self):
        physics = self.world_dir / "physics"
        cert = json.loads((physics / "physics_cert.json").read_text(encoding="utf-8"))
        params = json.loads((physics / "physics_trace.json").read_text(encoding="utf-8"))["params"]
        checks = cert["checks"].values()
        here = self.world_dir.relative_to(ROOT).as_posix()
        edits = [
            {
                "id": edit.id,
                "label": edit.label,
                "prompt": edit.prompt,
                "description": edit.description,
                "source": edit.path,
                "featured_lines": list(edit.featured_lines),
            }
            for edit in self.load_edits().values()
        ]
        return {
            "id": self.world_dir.name,
            "title": self.title,
            "tagline": self.tagline,
            "runner": f"{here}/build_world.py",
            "film": {"frames": [0, params["n_frames"] - 1], "fps": params["fps"]},
            "physics": {
                "certificate": f"{here}/physics/physics_cert.json",
                "all_passed": cert["all_passed"],
                "checks_passed": sum(check["passed"] for check in checks),
                "checks_total": len(checks),
                "summary": cert["summary"],
            },
            "cameras": self.cameras,
            "stages": self.stages,
            "default_edit": self.default_edit,
            "edits": edits,
        }


REGISTRY = FlumeRegistry(
    world_dir=WORLD,
    title="Flume Buoy",
    tagline=(
        "A rising brass sluice unleashes a 3D bore wave that lifts, pitches, and surges past a free-floating "
        "cedar-and-brass buoy inside a narrow optical wave flume. 0.30 s of two-way particle fluid–solid "
        "coupling, slowed 10×."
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
