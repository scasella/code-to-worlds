"""Registry of conversational edits, and the manifest the showcase reads.

Metadata and line ranges come from source with `ast`, so the showcase always
quotes the file that actually rendered. Plain Python: no Blender, no numpy.

Run `python3 worlds/celadon_shatter/edits/__init__.py` after changing an edit
to refresh world.json.
"""

import ast
from dataclasses import dataclass
import importlib
import json
from pathlib import Path

EDITS_DIR = Path(__file__).resolve().parent
WORLD = EDITS_DIR.parent
ROOT = WORLD.parents[1]
DEFAULT_EDIT = "01_celadon_slate"


@dataclass(frozen=True)
class Edit:
    id: str
    label: str
    prompt: str
    description: str
    source: Path
    featured_lines: tuple  # inclusive, 1-based range of `apply`

    def apply(self, ctx):
        """Import the module inside Blender and layer it over the base world."""
        # A module name may not start with a digit in an import statement.
        importlib.import_module(f"worlds.{WORLD.name}.edits.{self.id}").apply(ctx)


def _read(path):
    meta, span = {}, None
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("LABEL", "PROMPT", "DESCRIPTION"):
            meta[node.targets[0].id.lower()] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "apply":
            span = (node.lineno, node.end_lineno)
    return Edit(id=path.stem, source=path, featured_lines=span, **meta)


def load_edits():
    return {path.stem: _read(path) for path in sorted(EDITS_DIR.glob("[0-9][0-9]_*.py"))}


def get_edit(edit_id):
    edits = load_edits()
    if edit_id not in edits:
        raise ValueError(f"Unknown edit {edit_id!r}. Choose from {list(edits)}")
    return edits[edit_id]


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
        "description": "Telephoto dolly: follows the sphere in, pushes for the strike, falls back as the debris opens.",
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


def build_manifest():
    """Everything the showcase UI needs, derived from source and the certificate."""
    cert = json.loads((WORLD / "physics" / "physics_cert.json").read_text())
    checks = cert["checks"].values()
    here = WORLD.relative_to(ROOT).as_posix()
    edits = [
        {
            "id": edit.id,
            "label": edit.label,
            "prompt": edit.prompt,
            "description": edit.description,
            "source": edit.source.relative_to(ROOT).as_posix(),
            "featured_lines": list(edit.featured_lines),
        }
        for edit in load_edits().values()
    ]
    return {
        "id": WORLD.name,
        "title": "Celadon Shatter",
        "tagline": (
            "A brass sphere strikes a fluted celadon bowl, splitting it into 42 colliding shards. "
            "0.60 s of verified brittle fracture and 3D contact, slowed 5×."
        ),
        "runner": f"{here}/build_world.py",
        "film": {"frames": [0, cert["summary"]["n_frames"] - 1], "fps": cert["summary"]["fps"]},
        "physics": {
            "certificate": f"{here}/physics/physics_cert.json",
            "all_passed": cert["all_passed"],
            "checks_passed": sum(check["passed"] for check in checks),
            "checks_total": len(checks),
            "summary": cert["summary"],
        },
        "cameras": CAMERAS,
        "stages": STAGES,
        "default_edit": DEFAULT_EDIT,
        "edits": edits,
    }


def sync_manifest():
    target = WORLD / "world.json"
    target.write_text(json.dumps(build_manifest(), indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    sync_manifest()
