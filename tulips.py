#!/usr/bin/env python3
"""
Tulip bouquet made purely of code.

An original generative-art recreation inspired by the idea of a bouquet
assembled from thousands of tiny diamonds: polynomial stem curves
(np.polyfit), petal silhouettes shaped by equations, and zero 3D models,
zero stock images.

Usage:
    python tulips.py                     # writes output/tulips.png
    python tulips.py --gif               # also writes output/tulips.gif
    python tulips.py --seed 7 --gif      # a different bouquet
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH, HEIGHT = 1080, 1350


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def mix(c1, c2, t: float):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp01((x - edge0) / (edge1 - edge0))
    return t * t * (3 - 2 * t)


@dataclass
class Particle:
    """One tiny diamond of the artwork, with the moment it appears."""

    x: float
    y: float
    size: float
    colour: tuple
    birth: float  # 0..1 along the assembly timeline
    drift_x: float = 0.0
    drift_y: float = 0.0


# --------------------------------------------------------------------------
# Shapes — everything below is equations, no models
# --------------------------------------------------------------------------

def stem_curve(top, bottom, bend: float, samples: int = 220):
    """A stem as a polynomial x(y) fitted through control points."""
    ys = np.linspace(top[1], bottom[1], samples)
    control_y = np.array([top[1], lerp(top[1], bottom[1], 0.45), bottom[1]])
    control_x = np.array([top[0], lerp(top[0], bottom[0], 0.45) + bend, bottom[0]])
    coeffs = np.polyfit(control_y, control_x, deg=2)
    xs = np.polyval(coeffs, ys)
    return list(zip(xs, ys))


def inside_tulip(x: float, y: float) -> bool:
    """
    Tulip-cup silhouette in normalised coordinates.
    x in [-1, 1] across, y in [-1, 1] from base (-1) to petal tips (1).
    """
    if y < -1 or y > 1:
        return False
    # Cup width: narrow base, full belly, slightly narrower rim.
    t = (y + 1) / 2
    half_width = 0.30 + 0.72 * math.sin(math.pi * (0.12 + 0.76 * t)) ** 0.8
    if abs(x) > half_width:
        return False
    # Three petal peaks (centre + two sides) with valleys between them.
    peaks = (
        0.34 * math.exp(-((abs(x) - 0.58) / 0.30) ** 2)
        + 0.30 * math.exp(-(x / 0.24) ** 2)
    )
    return y <= 0.62 + peaks


def point_in_polygon(x: float, y: float, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


# --------------------------------------------------------------------------
# Bouquet construction
# --------------------------------------------------------------------------

# (centre_x, centre_y, width, height, tilt_degrees, base_colour, tip_colour)
TULIPS = [
    (392, 392, 150, 196, -13, (196, 44, 92), (255, 150, 178)),
    (688, 386, 154, 202, 12, (205, 52, 98), (255, 164, 190)),
    (540, 318, 172, 224, 0, (214, 60, 108), (255, 182, 205)),
    (452, 512, 138, 182, -8, (226, 82, 122), (255, 196, 214)),
    (634, 518, 140, 186, 9, (220, 72, 116), (255, 188, 208)),
    (540, 548, 150, 196, -2, (232, 96, 136), (255, 210, 224)),
    (330, 540, 112, 150, -20, (190, 40, 88), (250, 140, 170)),
    (752, 546, 114, 152, 20, (196, 46, 94), (252, 148, 176)),
]

BUNDLE = (540, 768)  # where every stem gathers, inside the wrap


def build_particles(seed: int) -> list[Particle]:
    rng = np.random.default_rng(seed)
    particles: list[Particle] = []

    def scatter(x, y, size, colour, birth):
        particles.append(
            Particle(
                x + rng.normal(0, 1.6),
                y + rng.normal(0, 1.6),
                max(2.2, size * rng.uniform(0.75, 1.3)),
                colour,
                clamp01(birth + rng.normal(0, 0.02)),
                rng.normal(0, 46),
                rng.normal(0, 46),
            )
        )

    # ---- wrapping paper (assembles first) -------------------------------
    wrap = [(318, 742), (762, 742), (652, 1216), (428, 1216)]
    inner_wrap = [(356, 742), (724, 742), (540, 1010)]
    placed = 0
    while placed < 9500:
        x = rng.uniform(318, 762)
        y = rng.uniform(742, 1216)
        if not point_in_polygon(x, y, wrap):
            continue
        depth = (y - 742) / 474
        facet = abs(x - 540) / 222
        colour = mix((196, 150, 104), (112, 78, 52), clamp01(depth * 0.75 + facet * 0.35))
        if point_in_polygon(x, y, inner_wrap):
            colour = mix(colour, (226, 188, 142), 0.45)
        # Fold lines running down the wrap.
        for fold_x in (452, 540, 628):
            if abs(x - lerp(fold_x, 540 + (fold_x - 540) * 0.45, depth)) < 4:
                colour = mix(colour, (74, 50, 34), 0.55)
        scatter(x, y, 7.0, colour, 0.02 + depth * 0.16)
        placed += 1

    # ---- stems and leaves (grow second) ---------------------------------
    for cx, cy, w, h, tilt, _base, _tip in TULIPS:
        base = (cx + math.sin(math.radians(tilt)) * h * 0.42, cy + h * 0.46)
        bend = (cx - 540) * 0.16
        curve = stem_curve(base, BUNDLE, bend)
        for i, (x, y) in enumerate(curve):
            if i % 2:
                continue
            t = i / len(curve)
            colour = mix((86, 150, 84), (38, 92, 52), t)
            for offset in (-3.2, 0, 3.2):
                scatter(x + offset, y, 4.6, colour, 0.20 + t * 0.26)
        # One leaf per stem, an equation-shaped blade.
        leaf_t = rng.uniform(0.38, 0.58)
        lx, ly = curve[int(leaf_t * len(curve))]
        side = -1 if cx < 540 else 1
        length = rng.uniform(120, 175)
        for _ in range(420):
            s = rng.random()  # along the leaf
            width = math.sin(math.pi * s) ** 0.75 * 26
            across = rng.uniform(-width, width)
            x = lx + side * s * length + across * 0.35
            y = ly - math.sin(s * math.pi * 0.62) * 74 + across
            colour = mix((104, 172, 96), (44, 104, 58), s)
            scatter(x, y, 5.0, colour, 0.34 + s * 0.14)

    # ---- tulip heads (bloom third) --------------------------------------
    for cx, cy, w, h, tilt, base_colour, tip_colour in TULIPS:
        angle = math.radians(tilt)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        placed = 0
        target = int(w * h / 7.2)
        while placed < target:
            nx = rng.uniform(-1, 1)
            ny = rng.uniform(-1, 1)
            if not inside_tulip(nx, ny):
                continue
            local_x = nx * w / 2
            local_y = -ny * h / 2
            x = cx + local_x * cos_a - local_y * sin_a
            y = cy + local_x * sin_a + local_y * cos_a
            # Petal striping + rim shading give the cup its form.
            stripe = 0.5 + 0.5 * math.sin(nx * math.pi * 3.1)
            light = clamp01(0.18 + (ny + 1) / 2 * 0.62 + stripe * 0.20)
            colour = mix(base_colour, tip_colour, light)
            if abs(nx) > 0.82:
                colour = mix(colour, (140, 26, 66), 0.35)
            scatter(x, y, 6.0, colour, 0.50 + (ny + 1) / 2 * 0.30)
            placed += 1

    # ---- ribbon (ties it together) --------------------------------------
    for side in (-1, 1):  # bow loops
        placed = 0
        while placed < 650:
            s = rng.random()
            width = math.sin(math.pi * s) ** 0.7 * 33
            across = rng.uniform(-width, width)
            x = 540 + side * (24 + s * 80)
            y = 1018 + across - s * 16
            colour = mix((244, 120, 164), (206, 62, 116), s)
            scatter(x, y, 5.6, colour, 0.86 + s * 0.06)
            placed += 1
    for side in (-1, 1):  # ribbon tails
        for i in range(90):
            t = i / 90
            x = 540 + side * (18 + t * 44) + math.sin(t * 5) * 5
            y = 1032 + t * 118
            for offset in (-7, 0, 7):
                scatter(x + offset, y, 5.4, mix((238, 104, 152), (196, 54, 108), t),
                        0.88 + t * 0.08)
    for _ in range(260):  # knot
        a = rng.uniform(0, 2 * math.pi)
        r = math.sqrt(rng.random())
        scatter(540 + math.cos(a) * r * 27, 1018 + math.sin(a) * r * 21,
                5.8, (250, 140, 182), 0.90)

    # ---- floating petals -------------------------------------------------
    for _ in range(150):
        x = rng.normal(540, 300)
        y = rng.normal(560, 330)
        if not (30 < x < WIDTH - 30 and 30 < y < HEIGHT - 120):
            continue
        scatter(x, y, rng.uniform(2.4, 5.2), mix((255, 170, 196), (214, 84, 130), rng.random()),
                rng.uniform(0.1, 0.95))

    return particles


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def background() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (8, 7, 12))
    glow = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(glow)
    # Soft light rays from the top-left.
    for i, alpha in enumerate((46, 34, 24, 15)):
        offset = i * 130
        draw.polygon(
            [(-80, -40), (240 + offset, -40), (980, HEIGHT), (620 - offset // 2, HEIGHT)],
            fill=(alpha, int(alpha * 0.82), int(alpha * 0.72)),
        )
    glow = glow.filter(ImageFilter.GaussianBlur(90))
    img = Image.blend(img, Image.blend(img, glow, 0.85), 0.9)
    # Warm halo behind the bouquet.
    halo = Image.new("L", (WIDTH, HEIGHT), 0)
    ImageDraw.Draw(halo).ellipse((190, 90, 890, 1010), fill=42)
    halo = halo.filter(ImageFilter.GaussianBlur(130))
    warm = Image.new("RGB", (WIDTH, HEIGHT), (58, 34, 40))
    return Image.composite(warm, img, halo)


CODE_LINES = [
    "import numpy as np",
    "for petal in range(2, 6):",
    "    curve = np.polyfit(y, x, deg=2)",
    "    bloom(petal, curve)",
]


def draw_code_strip(img: Image.Image, progress: float) -> None:
    """Faint scrolling-code strip along the bottom, like a terminal echo."""
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 25)
    except OSError:
        font = ImageFont.load_default()
    visible = int(progress * len(CODE_LINES) * 2)
    for i, line in enumerate(CODE_LINES):
        if i * 2 >= visible:
            break
        draw.text((56, HEIGHT - 132 + i * 32), line, font=font,
                  fill=(150, 210, 170, 105))


def render(particles: list[Particle], progress: float = 1.0) -> Image.Image:
    img = background()
    draw = ImageDraw.Draw(img, "RGBA")
    for p in particles:
        local = smoothstep(p.birth, p.birth + 0.14, progress)
        if local <= 0:
            continue
        # Particles drift in from scattered positions as they are born.
        x = p.x + p.drift_x * (1 - local)
        y = p.y + p.drift_y * (1 - local) - 26 * (1 - local)
        size = p.size * (0.35 + 0.65 * local)
        alpha = int(255 * local)
        draw.polygon(
            [(x, y - size), (x + size, y), (x, y + size), (x - size, y)],
            fill=(*p.colour, alpha),
        )
    draw_code_strip(img, progress)
    return img


def render_svg(particles: list[Particle], path: Path, step: int = 4) -> None:
    """A lightweight SVG preview (every `step`-th diamond) for READMEs."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#08070c"/>',
    ]
    for p in particles[::step]:
        r, g, b = p.colour
        s = p.size * 1.15
        parts.append(
            f'<polygon points="{p.x:.0f},{p.y - s:.0f} {p.x + s:.0f},{p.y:.0f} '
            f'{p.x:.0f},{p.y + s:.0f} {p.x - s:.0f},{p.y:.0f}" '
            f'fill="rgb({r},{g},{b})"/>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--output", type=Path, default=Path("output/tulips.png"))
    parser.add_argument("--gif", action="store_true", help="also render the assembly GIF")
    parser.add_argument("--frames", type=int, default=36)
    parser.add_argument("--svg", action="store_true", help="also write an SVG preview")
    args = parser.parse_args()

    particles = build_particles(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(particles, 1.0).save(args.output)
    print(f"wrote {args.output} from {len(particles):,} particles")
    if args.svg:
        svg_path = args.output.with_suffix(".svg")
        render_svg(particles, svg_path)
        print(f"wrote {svg_path}")

    if args.gif:
        frames = []
        for i in range(args.frames):
            t = i / (args.frames - 1)
            eased = t * t * (3 - 2 * t)
            frame = render(particles, eased).resize((540, 675), Image.LANCZOS)
            frames.append(frame.convert("P", palette=Image.ADAPTIVE, colors=128))
        gif_path = args.output.with_suffix(".gif")
        frames[0].save(
            gif_path, save_all=True, append_images=frames[1:] + [frames[-1]] * 6,
            duration=90, loop=0,
        )
        print(f"wrote {gif_path}")


if __name__ == "__main__":
    main()
