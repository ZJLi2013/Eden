"""Advect passive dye on the measured midplane. No cyclic texture shifts."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from examples.recipes.physics._aero_video import encode, font
else:
    from _aero_video import encode, font

VIEWS = {
    "tunnel": ("Open wind tunnel", "1.30 m/s inlet    /    fixed inclined plate", "Inlet", "Outlet"),
    "fan": ("Disk fan", "2.80 m/s target    /    18 cm disk", "Open", "Open"),
    "jet": ("Sweeping jet", "3.20 m/s nozzle    /    9 cm diameter", "Open", "Open"),
    "suction": ("Suction port", "3.00 m/s intake    /    17 cm diameter", "Inlet", "Open"),
}
TEAL = (94, 235, 215)
GOLD = (255, 182, 94)
WHITE = (236, 246, 255)
MUTED = (163, 187, 208)


def frames(data, case):
    title, subtitle, left, right = VIEWS[case]
    dt = float(data["dt"])
    width, height = 960, 480
    y, x = np.mgrid[:height, :width].astype(np.float32)
    scale = width / (float(data["dx"]) * data["air"].shape[2])
    rng = np.random.default_rng(4)
    smoke = np.zeros_like(x)
    texture = np.zeros_like(x)
    for nx, ny in ((40, 45), (90, 90), (240, 150)):
        noise = rng.standard_normal((ny, nx), dtype=np.float32)
        texture += cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    bands = np.exp(-(((y % 48 - 24 + texture * 2) / 8) ** 2)) * np.clip(0.62 + 0.16 * texture, 0, 1)
    if case != "jet":
        smoke = bands.copy()
    for i, field in enumerate(data["air"]):
        vx, vz = field.transpose(0, 2, 1)[:, ::-1]
        ux, uz = (cv2.resize(v, (width, height)) for v in (vx, vz))
        smoke = cv2.remap(smoke, x - dt * scale * ux, y + dt * scale * uz, cv2.INTER_LINEAR) * 0.998
        if case != "jet":
            # Noise modulates the dye feed only.
            stripe = bands[:, (-i * 3) % width, None]
            smoke[:, :9] = stripe
            if case == "suction":
                smoke[:, -9:] = stripe
        if case != "tunnel":
            px, _, pz, ax, _, az, radius, _ = data["poses"][i]
            sx, sy = width / 2 + px * scale, height / 2 - pz * scale
            along = (x - sx) * ax - (y - sy) * az
            across = (x - sx) * az + (y - sy) * ax
            mask = (np.abs(along) < 10) & (np.abs(across) < radius * scale)
            if case == "suction":
                smoke[mask] = 0
            elif case == "jet":
                smoke[mask] = np.clip(0.73 + texture[:, (i * 4) % width, None] * 0.21, 0, 1).repeat(width, 1)[mask]
        # Cyan velocity glow under a white smoke layer.
        glow = np.clip(np.hypot(ux, uz) / 3, 0, 1)
        rgb = np.stack([a + b * glow + c * smoke for a, b, c in [(11, 9, 221), (26, 59, 186), (46, 74, 150)]], axis=-1)
        image = Image.new("RGB", (1920, 1080), (6, 16, 29))
        image.paste(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((1536, 768)), (192, 156))
        draw = ImageDraw.Draw(image)

        def label(x, y, msg, size=28, color=WHITE, anchor="lm", draw=draw):
            draw.text((x, y), msg, fill=color, font=font(size), anchor=anchor)

        label(192, 44, "EDEN    /    AERO     +     FLOW LAB", 22, TEAL)
        label(192, 100, title, 51)
        label(1728, 50, f"{(i + 1) * dt:.3f} s", 36, WHITE, "rm")
        label(1728, 104, subtitle, 28, MUTED, "rm")
        label(95, 540, left, 26, TEAL, "mm")
        label(1822, 540, right, 26, TEAL, "mm")
        ny, nx = vx.shape
        cell_w, cell_h = 1536 / nx, 768 / ny
        for row in range(2, ny, 4):
            for col in range(2, nx, 4):
                v = np.array((vx[row, col], -vz[row, col]))
                speed = np.linalg.norm(v)
                if speed < 0.035:
                    continue
                v /= speed
                center = np.array([192 + (col + 0.5) * cell_w, 156 + (row + 0.5) * cell_h])
                delta = v * (6 + min(22, 8 * speed))
                tip = center + delta
                perp = np.array([-v[1], v[0]])
                draw.line([tuple(center - delta), tuple(tip)], fill=(36, 153, 166), width=3)
                draw.polygon([tuple(tip), tuple(tip - 9 * v + 5 * perp), tuple(tip - 9 * v - 5 * perp)], fill=TEAL)
        display_scale = 1.6 * scale
        if case == "tunnel":
            cx, cy = 192 + 1.6 * (width / 2), 156 + 1.6 * (height / 2)
            dx_plate, dz_plate = 0.09 * display_scale, 0.045 * display_scale
            draw.line((cx - dx_plate, cy - dz_plate, cx + dx_plate, cy + dz_plate), fill=(8, 20, 32), width=25)
            draw.line((cx - dx_plate, cy - dz_plate, cx + dx_plate, cy + dz_plate), fill=GOLD, width=13)
        else:
            center = np.array((192 + 1.6 * sx, 156 + 1.6 * sy))
            span = np.array((az, ax)) * radius * display_scale
            for color, thickness in [((6, 16, 29), 24), (GOLD, 9)]:
                draw.line([tuple(center - span), tuple(center + span)], fill=color, width=thickness)
            for sign in (-1, 1):
                a, b = center + sign * span
                draw.ellipse((a - 10, b - 10, a + 10, b + 10), fill=GOLD)
        label(192, 974, "MIDPLANE    /    PASSIVE SMOKE", 21, TEAL)
        label(192, 1022, "Velocity arrows    ·    10x slow motion", 28)
        label(905, 974, "PEAK AIR SPEED IN SLICE", 21, MUTED)
        label(905, 1022, f"{np.hypot(vx, vz).max():.2f} m/s", 32)
        flux = data["stats"][i, 1] * 1000
        label(1728, 974, "NET OUTFLOW", 21, MUTED, "rm")
        label(1728, 1022, f"{flux if abs(flux) > 0.005 else 0:.2f} L/s", 32, GOLD, "rm")
        draw.line((192, 922, 192 + 1536 * (i + 1) / len(data["air"]), 922), fill=TEAL, width=4)
        yield image


def render(path, case):
    with np.load(path) as archive:
        encode(path, frames(dict(archive), case))
