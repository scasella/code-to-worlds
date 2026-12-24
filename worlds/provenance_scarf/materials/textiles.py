"""Woven and dyed designs, evaluated in metres on the cloth. Needs only numpy.

Each design returns an (rows, columns, 4) mask image over `UVMap`, one channel
per dye: R gold, G ivory, B dark. Cloth outside every mask keeps the field
colour. Palettes live in the shader, so an edit re-dyes without redrawing.
"""

import numpy as np

LENGTH, WIDTH = 1.65, 0.28
COLUMNS, ROWS = 4096, 704


def _cloth():
    """Distance along the warp and across the weft (m) at every texel centre."""
    along = (np.arange(COLUMNS) + 0.5) / COLUMNS * LENGTH
    across = (np.arange(ROWS) + 0.5) / ROWS * WIDTH
    return np.meshgrid(along, across)


def _step(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _band(x, lo, hi, soft):
    return _step(x, lo - soft, lo + soft) * (1 - _step(x, hi - soft, hi + soft))


def _wave(x, period):
    """Triangle wave from 0 at the lattice points to 1 halfway between them."""
    return 1 - abs(2 * ((x / period) % 1.0) - 1)


def _image(gold, ivory, dark):
    """Later dyes sit on top: dark outlines cover ivory, ivory covers gold."""
    ivory = ivory * (1 - dark)
    gold = gold * (1 - ivory) * (1 - dark)
    return np.dstack((gold, ivory, dark, np.ones_like(dark))).clip(0, 1).astype(np.float32)


def _end_bands(along, across, masks, soft=0.0006):
    """Brocaded ends, u < 0.14 and u > 0.86: thrown in the weft, so crisp."""
    end = np.minimum(along, LENGTH - along)
    inside = 1 - _step(end, 0.2305, 0.2315)
    gold, ivory, dark = np.zeros((3, *end.shape))
    stripes = [
        (gold, 0.012, 0.030),
        (ivory, 0.036, 0.058),
        (gold, 0.064, 0.108),
        (ivory, 0.114, 0.146),
        (gold, 0.206, 0.221),
    ]
    for layer, lo, hi in stripes:
        layer += _band(end, lo, hi, soft)
    for lo, hi in ((0.030, 0.036), (0.058, 0.064), (0.108, 0.114), (0.146, 0.152), (0.200, 0.206)):
        dark += _band(end, lo, hi, soft)
    # Running chevrons on the gold, stepped lozenges on the ivory and the field.
    chevron = abs((end - 0.086) + 0.016 * (_wave(across, 0.035) - 0.5) * 2)
    dark += _band(end, 0.066, 0.106, soft) * (1 - _step(chevron, 0.0034, 0.0044))
    tooth = _wave(across, 0.028)
    lozenge = abs(end - 0.130) / 0.013 + tooth
    dark += _band(end, 0.115, 0.145, soft) * (1 - _step(lozenge, 0.86, 0.96))
    diamond = abs(end - 0.176) / 0.022 + _wave(across, 0.040)
    gold += _band(end, 0.152, 0.200, soft) * (1 - _step(diamond, 0.78, 0.84)) * _step(diamond, 0.36, 0.42)
    ivory += _band(end, 0.152, 0.200, soft) * (1 - _step(diamond, 0.22, 0.28))
    small = abs(end - 0.047) / 0.009 + _wave(across + 0.007, 0.0175)
    dark += _band(end, 0.037, 0.057, soft) * (1 - _step(small, 0.62, 0.74))
    return [mask * (1 - inside) + layer * inside for mask, layer in zip(masks, (gold, ivory, dark))]


def _tied_warp(rng, bundle, slip):
    """Slide (m) of every texel row along the warp.

    Ikat warps are bound and dyed in bundles, then strung by hand. Each bundle
    lands a little off and each thread a little more, which feathers every
    motif along the warp and never across it.
    """
    rows = np.arange(ROWS)
    thread = rows * WIDTH / ROWS // 0.0011
    ties = (rows * WIDTH / ROWS // bundle).astype(int)
    return (rng.normal(0, slip, ties.max() + 1)[ties] + rng.normal(0, 0.55 * slip, 400)[thread.astype(int)])[
        :, None
    ]


def ikat(seed=5):
    """Central Asian ogee lattice: nested medallions with hooked gold borders."""
    rng = np.random.default_rng(seed)
    along, across = _cloth()
    repeat = 0.72 * LENGTH / 6
    a = along - 0.14 * LENGTH + _tied_warp(rng, 0.0055, 0.0021)
    # Dye creeps further along some threads than others.
    soft = 0.030 + 0.045 * rng.random((ROWS, 1))
    v = abs(across / WIDTH - 0.5) * 2
    radius = _wave(a, repeat)  # 1 on a medallion's axis, 0 on the lattice
    lozenge = (1 - radius) + 0.92 * v
    lozenge += 0.055 * np.sign(np.sin(2 * np.pi * across / 0.0233)) * _band(lozenge, 0.45, 1.05, 0.1)
    dark = (
        _band(lozenge, -1, 0.13, soft) + _band(lozenge, 0.35, 0.44, soft) + _band(lozenge, 0.90, 1.00, soft)
    )
    ivory = _band(lozenge, 0.13, 0.35, soft)
    gold = _band(lozenge, 0.72, 0.90, soft)
    # The half-drop medallion that fills the spandrels between the big ones.
    corner = radius + 0.92 * (1 - v)
    gold += _band(corner, -1, 0.20, soft)
    dark += _band(corner, 0.20, 0.29, soft)
    ivory += _band(corner, 0.29, 0.40, soft)
    dark += _band(corner, 0.40, 0.45, soft)
    return _image(*_end_bands(along, across, (gold, ivory, dark)))


def batik(seed=8):
    """Wax-resist seigaiha: overlapping wave scales, dotted, on a dyed ground."""
    rng = np.random.default_rng(seed)
    along, across = _cloth()
    pitch, soft = 0.112, 0.0010
    # A tjanting pours an uneven line, so wobble the whole drawing slightly.
    wobble = sum(
        rng.normal(0, 0.0007) * np.sin(2 * np.pi * (along * fx + across * fy) + rng.uniform(0, 7))
        for fx, fy in rng.uniform(-22, 22, (9, 2))
    )
    ivory, dark, covered = np.zeros((3, *along.shape))
    # Nearest scale first. Each hides the ones behind it, like roof tiles.
    base = np.floor(along / (pitch / 4))
    for k in range(-1, 5):
        course = base - k + 3
        centre = course * pitch / 4
        shift = (course % 2) * pitch / 2
        lateral = (across - shift + pitch / 2) % pitch - pitch / 2
        r = np.hypot(along - centre, lateral) + wobble
        disc = (1 - _step(r, pitch / 2 - soft, pitch / 2 + soft)) * (1 - covered)
        lines = sum(_band(r, q * pitch, (q + 0.034) * pitch, soft) for q in (0.10, 0.235, 0.37))
        ivory += disc * lines
        dark += disc * _step(r, 0.475 * pitch, 0.5 * pitch)
        covered += disc
    gold, ivory, dark = _end_bands(along, across, (np.zeros_like(ivory), ivory, dark))
    return _image(gold, ivory.clip(0, 1), dark.clip(0, 1))


def _heather(rng, fleck=0.009, thread=0.0011):
    """0 to 1 mottle of carded wool: soft flecks drawn out along each yarn."""
    lengths = np.linspace(0, LENGTH / fleck, COLUMNS)
    knots = rng.random((int(WIDTH / thread) + 1, int(LENGTH / fleck) + 3))
    lengths = lengths + 0.999 * rng.random((len(knots), 1))  # no two yarns start together
    i = lengths.astype(int)
    t = _step(lengths - i, 0.0, 1.0)
    yarn = np.take_along_axis(knots, i, 1) * (1 - t) + np.take_along_axis(knots, i + 1, 1) * t
    return yarn[(np.arange(ROWS) * WIDTH / ROWS / thread).astype(int)]


def herringbone(seed=13):
    """2/2 twill that reverses every 28 mm across the weft, in two heathered wools."""
    rng = np.random.default_rng(seed)
    along, across = _cloth()
    along = along + rng.normal(0, 0.00025, (ROWS, 1))
    zig = _wave(across, 0.056) * 0.028
    twill = _wave(along + zig, 0.0165)
    ivory = _step(twill, 0.44, 0.56)
    end = np.minimum(along, LENGTH - along)
    stripe = (
        _band(end, 0.050, 0.092, 0.001) + _band(end, 0.106, 0.116, 0.001) + _band(end, 0.130, 0.140, 0.001)
    )
    # Tweed border: a broad and a fine stripe follow each selvage. Nothing
    # crosses the open field, where a check line would read as a seam.
    side = np.minimum(across, WIDTH - across)
    border = 0.50 * _band(side, 0.030, 0.040, 0.0015) + 0.35 * _band(side, 0.046, 0.049, 0.0010)
    heather = _heather(rng)
    ivory = ivory * (1 - 0.35 * stripe) * (1 - 0.30 * heather)
    dark = 0.8 * stripe + border * (1 - stripe) * (0.75 + 0.5 * heather) + 0.10 * (1 - heather)
    return _image(np.zeros_like(ivory), ivory, dark.clip(0, 1))


def chainmail(size=512, rings=2):
    """One tile of European 4-in-1 mail: (height, cover, row, 1).

    A tile holds `rings` x `rings` cells. Rows lean alternately, so each link
    passes over two neighbours and under two. Height is the upper envelope.
    """
    axis = (np.arange(size) + 0.5) / size * rings
    x, y = np.meshgrid(axis, axis)
    height, row = np.full_like(x, -1.0), np.zeros_like(x)
    big, wire = 0.50, 0.105
    for j in range(-1, 2 * rings + 2):
        for i in range(-1, rings + 1):
            cx, cy, lean = i + 0.5 * (j % 2) + 0.25, 0.5 * j + 0.25, 1 if j % 2 else -1
            dx, dy = x - cx, y - cy
            r = np.hypot(dx, dy)
            tube = np.sqrt(np.maximum(wire**2 - (r - big) ** 2, 0.0))
            z = np.where(tube > 0, tube + 0.24 * lean * dy / big, -1.0)
            top = z > height
            height, row = np.where(top, z, height), np.where(top, j % 2, row)
    cover = (height > -0.99).astype(float)
    level = np.where(cover > 0, (height + 0.25) / 0.6, 0.0).clip(0, 1)
    return np.dstack((level, cover, row, np.ones_like(level))).astype(np.float32)


def texture(name, design):
    """A packed Blender image for `design()`, evaluated once per session."""
    import bpy

    image = bpy.data.images.get(name)
    if image is None:
        pixels = design()
        image = bpy.data.images.new(name, pixels.shape[1], pixels.shape[0], is_data=True)
        image.pixels.foreach_set(pixels.ravel())
        image.pack()  # keep the design when the scene is saved for inspection
    return image
