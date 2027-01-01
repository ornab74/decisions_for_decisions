"""Draw the app's road and distant-grid mark from the same desktop colors."""

from pathlib import Path

from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent.parent / "docs"
root.mkdir(exist_ok=True)
scale = 4
im = Image.new("RGBA", (256 * scale,) * 2)
d = ImageDraw.Draw(im)


def points(seq):
    return [tuple(scale * x for x in p) for p in seq]


def line(seq, color, width):
    d.line(points(seq), fill=color, width=width * scale, joint="curve")


def dot(x, y, r, color):
    d.ellipse(points([(x - r, y - r), (x + r, y + r)]), fill=color)


d.rounded_rectangle(
    points([(5, 5), (251, 251)]),
    radius=58 * scale,
    fill="#0D1925",
    outline="#22555D",
    width=4 * scale,
)
for i in range(4):
    y = 42 + i * 25
    line([(36, y), (220, y)], "#1B3848", 2)
    x = 49 + i * 53
    line([(x, 29), (x, 134)], "#1B3848", 2)
for a, b in [
    ((49, 67), (102, 42)),
    ((102, 42), (155, 92)),
    ((155, 92), (208, 42)),
    ((49, 67), (208, 42)),
]:
    line([a, b], "#428D8B", 3)
for x, y in [(49, 67), (155, 92), (208, 42), (102, 42)]:
    dot(x, y, 7, "#6BE6C2")
dot(102, 42, 4, "#FEF6D9")
d.polygon(points([(47, 209), (100, 105), (156, 105), (209, 209)]), fill="#143A40")
for side in [-1, 1]:
    line([(128 + side * 28, 105), (128 + side * 81, 209)], "#6BE6C2", 10)
for y, l in [(110, 9), (133, 15), (166, 32)]:
    line([(128, y), (128, y + l)], "#EAFBFF", 8)
im = im.resize((256, 256), Image.Resampling.LANCZOS)
im.save(root / "road-review.png", optimize=True)
im.save(
    root / "road-review.ico",
    sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
)
