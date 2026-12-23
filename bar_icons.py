"""The icons of the top bars, drawn as shapes. The same file in every Actorsmith Studio program: the characters for them
look different from one toolkit to the next, and some come out as colour emoji.

png(kind, size, colour) gives the picture as PNG bytes, clear around the lines. The shapes are on a 24 x 24 grid.
"""
import functools
import struct
import zlib

import numpy as np

LINE = 1.9  # width of the lines on the grid


def _line(*points, width=LINE, closed=False):
    """A line through the points, with round ends and corners."""
    points = points + points[:1] if closed else points

    def distance(x, y):
        d = np.inf
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            dx, dy = bx - ax, by - ay
            t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
            d = np.minimum(d, np.hypot(x - ax - t * dx, y - ay - t * dy))
        return d - width / 2
    return distance


def _arc(cx, cy, r, start, end, width=LINE):
    """Part of a circle, counterclockwise from start to end (degrees, 0 = right, 90 = up)."""
    def distance(x, y):
        angle = np.degrees(np.arctan2(cy - y, x - cx))
        inside = (angle - start) % 360 <= end - start
        tips = [np.hypot(x - cx - r * np.cos(np.radians(a)), y - cy + r * np.sin(np.radians(a))) for a in (start, end)]
        return np.where(inside, np.abs(np.hypot(x - cx, y - cy) - r), np.minimum(*tips)) - width / 2
    return distance


def _solid(*points, round_by=0.9):
    """A filled convex shape, its points clockwise as seen on the screen."""
    def distance(x, y):
        edges, outline = -np.inf, _line(*points, width=0, closed=True)(x, y)
        for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
            edges = np.maximum(edges, ((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / np.hypot(bx - ax, by - ay))
        return np.where(edges <= 0, -outline, outline) - round_by
    return distance


def _dot(cx, cy, r):
    return lambda x, y: np.hypot(x - cx, y - cy) - r


def _mirror(shapes):
    return [lambda x, y, s=s: s(24 - x, y) for s in shapes]


_turn = [_arc(12, 12.4, 7.6, 22, 332), _line((19.8, 4.2), (19.8, 9.6), (14.4, 9.6))]
_spokes = [(np.cos(a), np.sin(a)) for a in np.radians(np.arange(8) * 45 + 22.5)]
SHAPES = {
    "open": [_line((3.2, 19), (3.2, 5.6), (9, 5.6), (11.2, 8), (18.6, 8), (18.6, 11)),
             _line((3.2, 19), (6.4, 11), (21.6, 11), (18.4, 19), closed=True)],
    "folder": [_line((3.2, 19), (3.2, 5.6), (9.4, 5.6), (11.6, 8.2), (20.8, 8.2), (20.8, 19), closed=True)],
    "play": [_solid((8, 5.4), (18.6, 12), (8, 18.6))],
    "stop": [_solid((7, 7), (17, 7), (17, 17), (7, 17))],
    "confirm": [_line((4.4, 12.8), (9.6, 18), (19.8, 6.6), width=2.3)],
    "export": [_line((4, 14.6), (4, 19.4), (20, 19.4), (20, 14.6)), _line((12, 14.8), (12, 4.4)), _line((7.6, 8.6), (12, 4.2), (16.4, 8.6))],
    "again": _turn,
    "reset": _mirror(_turn),
    "swap": [_line((4, 8), (20, 8)), _line((16.6, 4.6), (20, 8), (16.6, 11.4)),
             _line((20, 16.4), (4, 16.4)), _line((7.4, 13), (4, 16.4), (7.4, 19.8))],
    "compare": [_line((3.4, 5.4), (9.8, 5.4), (9.8, 18.6), (3.4, 18.6), closed=True),
                _line((14.2, 5.4), (20.6, 5.4), (20.6, 18.6), (14.2, 18.6), closed=True)],
    "joints": [_arc(12, 12, 7.8, 0, 360), _dot(12, 12, 2.9)],
    "add": [_line((12, 4.8), (12, 19.2)), _line((4.8, 12), (19.2, 12))],
    "list": [_line((4, y), (20, y)) for y in (6.4, 12, 17.6)],
    "gear": [_arc(12, 12, 6.2, 0, 360), _dot(12, 12, 1.9),
             *(_line((12 + 6.6 * c, 12 + 6.6 * s), (12 + 9 * c, 12 + 9 * s), width=2.6) for c, s in _spokes)],
}


@functools.lru_cache(maxsize=None)
def png(kind: str, size: int, colour: str, gap: int = 0) -> bytes:
    """The icon, size x size pixels, in a colour like "#d8d8d8". gap: clear pixels added on its right."""
    unit = 24 / size
    x, y = np.meshgrid((np.arange(size + gap) + .5) * unit, (np.arange(size) + .5) * unit - 1)  # 1 lower: level with the text beside it
    distance = functools.reduce(np.minimum, (shape(x, y) for shape in SHAPES[kind]))
    pixels = np.empty((size, size + gap, 4))
    pixels[..., :3] = _rgb(colour)
    pixels[..., 3] = 255 * np.clip(.5 - distance / unit, 0, 1)
    return _bytes(pixels)


@functools.lru_cache(maxsize=None)
def box(width: int, height: int, radius: float, fill: str, edge: str = "", line: float = 1, margin: int = 0) -> bytes:
    """A rounded box, in pixels: the handle of a scroll bar, the frame of a field. edge: the colour of its outline.
    Clear outside, and in the margin around it."""
    x, y = np.meshgrid(np.arange(width) + .5 - width / 2, np.arange(height) + .5 - height / 2)
    dx, dy = np.abs(x) - (width / 2 - margin - radius), np.abs(y) - (height / 2 - margin - radius)
    distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
    inner = np.clip(.5 - distance - line, 0, 1)[..., None] if edge else 1
    pixels = np.empty((height, width, 4))
    pixels[..., :3] = np.array(_rgb(fill)) * inner + np.array(_rgb(edge or fill)) * (1 - inner)
    pixels[..., 3] = 255 * np.clip(.5 - distance, 0, 1)
    return _bytes(pixels)


def _rgb(colour):
    return [int(colour[i:i + 2], 16) for i in (1, 3, 5)]


def _bytes(pixels):
    """Red, green, blue and opacity, 0 to 255, as a PNG file."""
    height, width = pixels.shape[:2]
    rows = np.zeros((height, 1 + width * 4), np.uint8)  # each row starts with its filter type, 0
    rows[:, 1:] = np.round(pixels).reshape(height, -1)
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes())) + chunk(b"IEND", b""))
