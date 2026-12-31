"""Compare computed sheet geometry and air velocities on a common camera and clock."""

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from examples.recipes.physics._aero_video import encode, font
else:
    from _aero_video import encode, font

TITLES = {"gust": "Pinned sheet in a gust", "jet": "Lift from an upward jet", "landing": "Sheet landing on a plane"}
WHITE = (237, 245, 255)
MUTED = (158, 187, 211)
MINT = (99, 236, 208)
GOLD = (255, 191, 109)


def frame(data, case, i):
    dt = float(data["dt"])
    times = (np.arange(len(data["strong_stats"])) + 1) * dt
    image = Image.new("RGB", (1920, 1080), (6, 16, 29))
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=28, color=WHITE, anchor="lm"):
        draw.text((x, y), s, font=font(size), fill=color, anchor=anchor)

    text(74, 45, "EDEN   /   MOCHI + AERO", 23, MINT)
    text(74, 106, TITLES[case], 53)
    text(1846, 57, f"{times[i] * 1000:.0f} ms", 42, WHITE, "rm")
    slow = 1.0 / (25.0 * dt)
    text(1846, 111, f"{dt * 1000:g} ms per step    /    {slow:g}x slow motion", 26, MUTED, "rm")
    origin = np.asarray(data.get("origin", (-0.18, -0.12, -0.12)), dtype=float)
    spacing = float(data.get("spacing", 0.015))
    for j, (mode, tint) in enumerate((("split", GOLD), ("strong", MINT))):
        cx = 510 + 900 * j
        bottom = 574 if case == "landing" else 653
        draw.rounded_rectangle((cx - 436, 165, cx + 436, 796), radius=18, fill=(12, 30, 49))
        text(cx - 405, 211, mode.capitalize() + " coupling", 34, tint)
        stats = data[mode + "_stats"]
        text(cx + 405, 211, "Velocity correction" if not j else f"{int(stats[i, 3])} solver sweeps", 25, MUTED, "rm")

        def project(x, y, z, cx=cx, bottom=bottom):
            return (cx + 2630 * (0.94 * x - 0.32 * y), bottom - 2630 * (0.88 * z + 0.15 * x + 0.42 * y))

        def polygon(points, color, edge):
            draw.polygon([project(*p) for p in points], fill=color, outline=edge, width=2)

        if case == "landing":
            polygon(
                [(-0.115, -0.092, 0), (0.115, -0.092, 0), (0.115, 0.092, 0), (-0.115, 0.092, 0)],
                (26, 52, 75),
                (57, 99, 131),
            )
            for a in np.linspace(-0.09, 0.09, 7):
                draw.line([project(a, -0.092, 0), project(a, 0.092, 0)], fill=(41, 77, 102), width=2)
                draw.line([project(-0.115, a, 0), project(0.115, a, 0)], fill=(41, 77, 102), width=2)
        elif case == "jet":
            x, y = project(0, 0, -0.045)
            draw.ellipse((x - 119, y - 50, x + 119, y + 50), fill=(6, 19, 32), outline=(120, 169, 206), width=5)
        # Midplane arrows are sampled at cell centers. Clip the field to the camera.
        field = data[mode + "_air"][i]
        nx, nz = field.shape[1], field.shape[2]
        for ix in range(2, max(2, nx - 1), 2):
            for iz in range(4, max(4, nz - 7), 2):
                start = np.array(project(origin[0] + (ix + 0.5) * spacing, 0, origin[2] + (iz + 0.5) * spacing))
                if not 295 < start[1] < 756:
                    continue
                vx, vz = field[:, ix, iz]
                vec = np.array([0.94 * vx, -0.88 * vz - 0.15 * vx])
                speed = np.linalg.norm(vec)
                if speed < 0.008:
                    continue
                vec /= speed
                end = start + vec * (9 + min(45, 38 * speed))
                wing = np.array([-vec[1], vec[0]]) * 4
                draw.line([tuple(start), tuple(end)], fill=(69, 139, 175), width=3)
                draw.polygon(
                    [tuple(end), tuple(end - 8 * vec + wing), tuple(end - 8 * vec - wing)], fill=(138, 211, 244)
                )
        vertices = data[mode + "_vertices"][i]
        side = round(len(vertices) ** 0.5)
        rows = vertices.reshape(side, side, 3)
        quads = []
        for r in range(side - 1):
            for c in range(side - 1):
                q = rows[[r, r + 1, r + 1, r], [c, c, c + 1, c + 1]]
                quads.append(q)
        for q in sorted(quads, key=lambda q: q.mean(0) @ np.array([0.3, 0.85, -0.45]), reverse=True):
            normal = np.cross(q[1] - q[0], q[3] - q[0])
            norm = float(np.linalg.norm(normal))
            light = 0.63 + (0.37 * abs(normal @ np.array([0.38, 0.17, 0.9])) / norm if norm > 0 else 0.0)
            polygon(q, tuple(int(k * light) for k in tint), tuple(int(k * 0.52) for k in tint))
        if case == "gust":
            for p in rows[0]:
                draw.circle(project(*p), 6, fill=(252, 113, 107))
        text(cx - 435, 848, "Mean sheet height", 26, MUTED)
        text(cx + 435, 848, f"{vertices[:, 2].mean() * 1000:.2f} mm", 31, tint, "rm")
        text(cx - 435, 903, "Step velocity mismatch", 26, MUTED)
        text(cx + 435, 903, f"{stats[i, 0] * 1000:.3f} mm/s", 31, tint, "rm")
    diff = np.linalg.norm(data["strong_vertices"][i] - data["split_vertices"][i], axis=1).max()
    text(74, 1008, "Maximum distance between matching vertices", 29)
    text(1846, 1008, f"{diff * 1000:.3f} mm", 37, WHITE, "rm")
    draw.line((74, 958, 1846, 958), fill=(39, 65, 86), width=4)
    draw.line((74, 958, 74 + 1772 * (i + 1) / len(times), 958), fill=MINT, width=4)
    return image


def render(path, case):
    with np.load(path) as archive:
        data = dict(archive)
    encode(path, (frame(data, case, i) for i in range(len(data["strong_stats"]))))
