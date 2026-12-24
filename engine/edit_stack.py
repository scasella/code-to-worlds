"""Registry of conversational edits, and the manifest the showcase reads.

Metadata and code excerpts are read from source with `ast`, so the showcase
always quotes the file that actually rendered. `apply` is imported on demand.
Plain Python: no Blender, no numpy.

Each world describes itself once with an `EditRegistry`. The module-level names
below are the registry of Study 01, whose `edits` package needs numpy.

Run `python3 engine/edit_stack.py` after changing an edit to refresh world.json.
"""

import ast
from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Edit:
    id: str
    label: str
    prompt: str
    description: str
    source: Path
    excerpt_lines: tuple  # inclusive, 1-based range of `apply`
    excerpt: str = field(default="", repr=False)

    @property
    def featured_lines(self):
        """The name Studies 02 and 03, and every manifest, use for `excerpt_lines`."""
        return self.excerpt_lines

    @property
    def path(self):
        return self.source.relative_to(ROOT).as_posix()

    def apply(self, ctx):
        """Import the module inside Blender and layer it over the base world."""
        # A module name may not start with a digit in an import statement.
        module = ".".join(self.source.relative_to(ROOT).with_suffix("").parts)
        return importlib.import_module(module).apply(ctx)


def _read(path):
    text = path.read_text(encoding="utf-8")
    meta, span = {}, None
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("LABEL", "PROMPT", "DESCRIPTION"):
            meta[node.targets[0].id.lower()] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "apply":
            span = (node.lineno, node.end_lineno)
    excerpt = "\n".join(text.splitlines()[span[0] - 1 : span[1]])
    return Edit(id=path.stem, source=path, excerpt_lines=span, excerpt=excerpt, **meta)


@dataclass(frozen=True)
class EditRegistry:
    """The edits of one world: `worlds/<id>/edits/NN_name.py`, in order."""

    world_dir: Path
    title: str
    tagline: str
    default_edit: str
    stages: list
    cameras: list

    def load_edits(self):
        paths = sorted((self.world_dir / "edits").glob("[0-9][0-9]_*.py"))
        return {path.stem: _read(path) for path in paths}

    def get_edit(self, edit_id):
        edits = self.load_edits()
        if edit_id not in edits:
            raise ValueError(f"Unknown edit {edit_id!r}. Choose from {list(edits)}")
        return edits[edit_id]

    def build_manifest(self):
        """Everything the showcase UI needs, derived from source and the certificate."""
        cert = json.loads((self.world_dir / "physics" / "physics_cert.json").read_text(encoding="utf-8"))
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
            "film": {"frames": [0, cert["summary"]["n_frames"] - 1], "fps": cert["summary"]["fps"]},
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

    def sync_manifest(self):
        target = self.world_dir / "world.json"
        # Unescaped, so a tagline such as `slowed 5×` stays readable in the file.
        text = json.dumps(self.build_manifest(), indent=2, ensure_ascii=False)
        target.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {target.relative_to(ROOT)}")


EDITS_DIR = ROOT / "worlds" / "votive_dew" / "edits"
DEFAULT_EDIT = "01_dawn_mist"
STAGES = [
    {
        "id": "scene",
        "label": "Scene",
        "description": "Matte clay and wireframe. Topology and physics only.",
    },
    {
        "id": "materials",
        "label": "Materials",
        "description": "Charcoal studio. Shaders and optics in isolation.",
    },
    {
        "id": "film",
        "label": "Film",
        "description": "Full light, mist, bokeh, macro depth of field and AgX.",
    },
]
CAMERAS = [
    {
        "id": "hero",
        "label": "Hero",
        "lens_mm": 100,
        "held_out": False,
        "description": "Macro move: a creep-in on the neck, then a led tilt and pullback with the fall.",
    },
    {
        "id": "side90",
        "label": "Side 90",
        "lens_mm": None,
        "held_out": True,
        "description": "Orthographic profile of the whole arch and the full fall. No depth of field.",
    },
    {
        "id": "macro34",
        "label": "Macro 3/4",
        "lens_mm": 135,
        "held_out": True,
        "description": "Locked close-up on the drip tip, meniscus collar and micro dew.",
    },
]

VOTIVE_DEW = EditRegistry(
    world_dir=ROOT / "worlds" / "votive_dew",
    title="Votive Dew",
    tagline="One drop leaves one leaf. 0.24 s of verified physics, seen over 3 s.",
    default_edit=DEFAULT_EDIT,
    stages=STAGES,
    cameras=CAMERAS,
)
load_edits = VOTIVE_DEW.load_edits
get_edit = VOTIVE_DEW.get_edit
build_manifest = VOTIVE_DEW.build_manifest


if __name__ == "__main__":
    VOTIVE_DEW.sync_manifest()
