"""Offline AERO replay. Each movie frame represents one saved physics sample."""

import subprocess
from functools import lru_cache

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

# Title, caption, height of view center, pixels per meter (body and air), air speed limit.
VIEWS = {
    "launch": (
        "A shell pushes air into a plate",
        "The flexible sheet starts at 0.52 m/s. The free plate starts at rest.",
        0,
        1890,
        1100,
        0.2,
    ),
    "flag": (
        "A robot bends a pinned sheet",
        "Two powered joints move the air beneath a sheet fixed along its left edge.",
        0,
        1790,
        1100,
        1.1,
    ),
    "stack": (
        "One air grid, three bodies",
        "The robot, flexible sheet and free plate exchange momentum through the same air.",
        -0.015,
        1380,
        1100,
        1.1,
    ),
    "plates": (
        "Two free plates",
        "The lower plate starts at 0.85 m/s. Air sets the upper plate in motion.",
        0,
        1950,
        1100,
        0.25,
    ),
    "paddle": (
        "A robot moves a free plate",
        "A two-joint arm sweeps through still air beneath an unpowered plate.",
        0,
        2000,
        1100,
        1.1,
    ),
    "arms": (
        "Two articulated arms",
        "The lower arm is driven at 4 Hz. The upper arm responds against joint springs.",
        0,
        2000,
        1100,
        1.1,
    ),
    "plate": ("Falling plate", "Gravity pulls a 0.9 g plate down through initially still air.", 0.09, 1950, 1350, 0.7),
    "card": ("Tumbling card", "The card starts at 85 rad/s. Air alters both its spin and its path.", 0, 1070, 880, 4.0),
    "turbine": (
        "Wind turbine",
        "A 2.5 m/s initial wind spins three pitched blades on a passive hinge.",
        0,
        1450,
        1280,
        3.2,
    ),
    "piston": (
        "Driven piston",
        "A 5 Hz drive moves the piston against air resistance along a vertical slide.",
        0,
        1600,
        1350,
        2.5,
    ),
}
NAVY, RULE, MINT, WHITE, GREY = "#091421", "#233a50", "#5be4c4", "#f2f6ff", "#afc3d8"


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def frame(case, data, i):
    title, caption, height, zoom, scale, limit = VIEWS[case]
    image = Image.new("RGB", (1920, 1080), NAVY)
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=26, color=WHITE, right=False):
        draw.text((x, y), value, font=font(size), fill=color, anchor="rm" if right else "lm")

    def line(points, color=RULE, width=2):
        draw.line([tuple(p) for p in points], fill=color, width=width, joint="curve")

    mixed = "vertices" in data
    header = "EDEN    /    AERO     +     GENESIS RIGID"
    text(80, 57, header + ("     +     MOCHI" if mixed else ""), 24, MINT)
    text(80, 133, title, 60)
    text(80, 201, caption, 29, GREY)
    text(1840, 133, f"{data['time'][i] * 1000:.0f} ms", 49, WHITE, True)
    line([(80, 250), (1840, 250)])
    shared = mixed or case in ("plates", "paddle", "arms")
    driver_count = 1 if case == "plates" else 2
    if mixed:
        driver_count = 0 if case == "launch" else 2
        text(80, 302, "Mochi shell", 30, MINT)
        if driver_count:
            text(320, 302, "Robot", 30, "#ffbe71")
        if case != "flag":
            text(510, 302, "Free plate", 30, "#89c5ff")
    elif shared:
        text(80, 302, "Driver", 30, "#ffbe71")
        text(235, 302, "Receiver", 30, "#89c5ff")
    else:
        text(80, 302, "Rigid body", 32)
    text(1040, 302, "Air velocity", 32)
    text(1840, 302, "Vertical slice at y = 0", 24, GREY, True)
    pos = data["position"][i]
    rotation = Rotation.from_quat(data["quat"][i], scalar_first=True).as_matrix()
    panels = data["corners"] @ rotation.swapaxes(-1, -2) + pos[..., None, :]
    rotor = case == "turbine"
    # Orthographic camera. The rotor turns about x, the card about y.
    view = Rotation.from_euler("xz", [70, -73 if rotor else 24], degrees=True).inv().as_matrix()
    if mixed:
        view = Rotation.from_euler("xz", [82 if case == "flag" else 75, 15], degrees=True).inv().as_matrix()
    elif shared:
        view = Rotation.from_euler("xz", [82, 18], degrees=True).inv().as_matrix()
    center = np.array([-0.035 if case == "card" else 0, 0, height])

    def screen(p):
        return (np.asarray(p) - center) @ view[:2].T * [zoom * 1.5, -zoom * 1.5] + [495, 634]

    # The faint grid is a reference plane, never a collider.
    for k in range(-5, 6) if not mixed else ():
        for axis in (0, 1):
            grid = np.array([[k, -5, 0], [k, 5, 0]]) * (0.012 if rotor else 0.016)
            if axis:
                grid = grid[:, [1, 0, 2]]
            line(screen(grid + center + [0, 0, -0.1 / (zoom / 1450)]), "#1c3247")
    if case == "piston":
        line(screen([[0, 0, -0.11], pos]), "#577997", 25)
        line(screen([[0, 0, -0.11], pos]), "#afc8dd", 9)
    if mixed:
        vertices = data["vertices"][i]
        faces = data["faces"]
        screen_vertices = screen(vertices)
        for tri in faces[np.argsort(vertices[faces].mean(1) @ view[2])]:
            projected = screen_vertices[tri]
            draw.polygon([tuple(v) for v in projected], fill=MINT, outline="#247a75", width=2)
        for pin in data["pins"]:
            draw.circle(tuple(screen_vertices[pin]), 7, fill="#ff6767", outline=WHITE)
    if rotor:
        for panel in panels:
            line(screen([pos, panel.mean(0)]), "#86a1b8", 13)
    elif shared:
        for j, origin in enumerate(pos):
            if case == "arms" or (case in ("paddle", "stack", "flag") and j < 2):
                # The near side of each hinge lies along the world y axis.
                line(screen([origin - [0, 0.066, 0], origin + [0, 0.066, 0]]), "#8296ad", 12)
    elif i and case != "piston":
        line(screen(data["position"][: i + 1]), MINT, 3)
    for index in np.argsort(panels.mean(1) @ view[2]):
        panel = panels[index]
        projected = screen(panel)
        front = np.cross(panel[1] - panel[0], panel[2] - panel[0]) @ view[2] > 0
        tint = "#ffbd70" if front else "#89c5ff"
        if rotor and index != 0:
            tint = "#ffdfac"
        if shared:
            front = index < driver_count
            tint = "#ffbe71" if front else "#89c5ff"
        draw.polygon([tuple(p) for p in projected], fill=tint)
        line(projected[[0, 1, 2, 3, 0]], "#fff0ce", 3)
        for fraction in (0.1, 0.14):
            line(
                (1 - fraction) * projected[[0, 1]] + fraction * projected[[3, 2]], "#b97243" if front else "#336597", 4
            )
    if case in ("arms", "paddle", "stack", "flag"):
        for origin in pos[: 4 if case == "arms" else 2]:
            point = tuple(screen(origin - [0, 0.066, 0]))
            draw.circle(point, 13, fill=RULE, outline=GREY, width=3)
            draw.circle(point, 4, fill=WHITE)
    if rotor:
        draw.circle((495, 634), 33, fill="#89a2b9", outline=WHITE, width=3)
        draw.circle((495, 634), 15, fill=RULE)

    # Cell centers in the x-z plane. Use the same physical scale along both axes.
    vx, vz = data["air"][i, [0, 2]]
    speed = np.hypot(vx, vz)
    palette = np.array([[14, 31, 54], [22, 77, 117], [19, 147, 162], [85, 219, 179], [255, 233, 145]])
    colors = np.stack([np.interp(np.linspace(0, 4, 256), range(5), ch) for ch in palette.T], 1).astype("uint8")
    pixels = colors[np.clip(speed.T[::-1] * 255 / limit, 0, 255).astype(int)]
    dx = data["dx"]
    nx, nz = speed.shape
    pitch = scale * 1.5 * dx
    width, h = round(nx * pitch), round(nz * pitch)
    left, top = 1440 - width // 2, round(634 + (height - data["origin"][2] - nz * dx) * scale * 1.5)
    field = Image.fromarray(pixels).resize((width, h), Image.Resampling.BILINEAR)
    image.paste(field.crop((0, 347 - top, width, 921 - top)), (left, 347))
    for j in range(1, nx, 2):
        for k in range(1, nz, 2):
            start = np.array([left + (j + 0.5) * pitch, top + (nz - k - 0.5) * pitch])
            mag = speed[j, k] / limit
            if mag < 0.015 or not 367 <= start[1] <= 901:
                continue
            direction = np.array([vx[j, k], -vz[j, k]]) / speed[j, k]
            tip = start + direction * (4 + 14 * min(mag, 1))
            wing = np.array([-direction[1], direction[0]]) * 4
            line([2 * start - tip, tip], "#ddfaff")
            line([tip - 6 * direction + wing, tip, tip - 6 * direction - wing], "#ddfaff")
    # Intersect the actual moving rectangles with the slice, including pitched blades.
    for index, panel in enumerate(panels):
        hits = []
        for a, b in zip(panel, np.roll(panel, 1, axis=0)):
            if (a[1] < 0) != (b[1] < 0):
                x, _, z = a + (b - a) * a[1] / (a[1] - b[1])
                hits.append([1440 + x * scale * 1.5, 634 + (height - z) * scale * 1.5])
        if len(hits) == 2:
            line(hits, NAVY, 13)
            line(hits, "#89c5ff" if shared and index >= driver_count else "#ffbe71", 6)
    if mixed:
        # Intersect each deformed triangle with y=0. The material center row
        # can move out of the slice even when its reference position was y=0.
        segments = []
        for tri in vertices[faces]:
            hits = []
            for a, b in zip(tri, np.roll(tri, 1, axis=0)):
                if (a[1] < 0) != (b[1] < 0):
                    x, _, z = a + (b - a) * a[1] / (a[1] - b[1])
                    hits.append([1440 + x * scale * 1.5, 634 + (height - z) * scale * 1.5])
            if len(hits) == 2:
                segments.append(hits)
        for color, weight in [(NAVY, 12), (MINT, 6)]:
            for segment in segments:
                line(segment, color, weight)
    text(1040, 963, "0", 24, GREY)
    image.paste(Image.fromarray(colors[None]).resize((610, 13)), (1080, 956))
    text(1840, 963, f"{limit:g} m/s", 24, GREY, True)
    velocity = data["velocity"][i]
    if mixed:
        delta = vertices[:, 2] - data["vertices"][0, :, 2]
        if case == "flag":
            edge = data["vertices"][0, :, 0] > 0.079
            metric = f"Free edge    {delta[edge].mean() * 1000:+.1f} mm"
        else:
            rise = pos[-1, 2] - data["position"][0, -1, 2]
            metric = f"Mean shell height change   {delta.mean() * 1000:+.1f} mm       Plate   {rise * 1000:+.1f} mm"
    elif shared:
        location = "tip" if case == "arms" else "center"
        z = panels[-1, 1:3, 2].mean() if case == "arms" else pos[-1, 2]
        change = z - data["position"][0, -1, 2]
        metric = f"Receiver {location}     {change * 1000:+.1f} mm vertically"
    elif rotor:
        metric = f"Rotor speed     {velocity[0] * 30 / np.pi:.1f} rpm"
    elif case == "card":
        metric = f"Angular velocity     {velocity[4]:+.1f} rad/s"
    elif case == "plate":
        metric = f"Descent     {(data['position'][0, 2] - pos[2]) * 1000:.1f} mm"
    else:
        metric = f"Piston position     {pos[2] * 1000:+.1f} mm"
    text(80, 963, metric, 29)
    line([(80, 1003), (1840, 1003)])
    line([(80, 1003), (80 + 1760 * i / (len(data["time"]) - 1), 1003)], MINT, 4)
    text(80, 1040, "2 ms per frame     /     20x slow motion", 22, GREY)
    text(1840, 1040, "Color shows in-plane speed", 22, GREY, True)
    return image


@njit(boundscheck=True)
def _optical_depth(points, depth):
    """Splat visible markers onto a half-resolution optical depth buffer."""
    h, w = depth.shape
    density = np.zeros((h // 2, w // 2), dtype=np.float32)
    for x, y, z in points:
        if not (0 <= x < w - 2 and 0 <= y < h - 2) or z < depth[int(y), int(x)]:
            continue
        u, v = int(x / 2), int(y / 2)
        a, b = x / 2 - u, y / 2 - v
        density[v, u] += (1 - a) * (1 - b)
        density[v, u + 1] += a * (1 - b)
        density[v + 1, u] += (1 - a) * b
        density[v + 1, u + 1] += a * b
    return density


def smoke_layer(pixels, points, depth, strength):
    """Combine a fine core and diffuse halo, saturating as optical depth increases."""
    import cv2

    density = _optical_depth(points, depth)
    fine = cv2.GaussianBlur(density, (0, 0), 2.1)
    soft = cv2.GaussianBlur(density, (0, 0), 4.5)
    halo = cv2.GaussianBlur(density, (0, 0), 12)
    tau = cv2.resize(strength * (0.32 * fine + 0.46 * soft + 0.22 * halo), depth.shape[::-1])
    alpha = 1 - np.exp(-tau)
    alpha[np.isfinite(depth)] *= 0.48
    for k, color in enumerate((205, 235, 248)):
        pixels[..., k] = pixels[..., k] * (1 - alpha) + color * alpha


def tracer_paths(data):
    """Advect markers in the midspan plane of each symmetric experiment."""
    from scipy.ndimage import map_coordinates

    air = data["air"]
    steps, batch, _, nx, nz = air.shape
    # Seed the full periodic section in seven thin bands. The recorded
    # velocity slices carry these markers without modifying the simulation.
    rng = np.random.default_rng(31)
    x = rng.uniform(-0.5, nx - 0.5, (7, 3200))
    z = np.linspace(6.5, nz - 7.5, 7)[:, None] + rng.normal(0, 0.37, x.shape)
    for row, height in zip(x, z):
        height += np.interp(row, np.arange(nx), rng.normal(0, 0.17, nx), period=nx)
    paths = np.empty((steps, batch, *x.shape, 2), dtype=np.float32)
    paths[0] = np.stack((x, z), axis=-1)
    for i, dt in enumerate(np.diff(data["time"])):
        for j in range(batch):
            xy = paths[i, j]
            field = (air[i, j] + air[i + 1, j]) * 0.5
            v = [map_coordinates(c, xy.transpose(2, 0, 1), order=1, mode="grid-wrap") for c in field]
            paths[i + 1, j] = (xy + np.stack(v, axis=-1) * dt / data["dx"]) % [nx, nz]
    return paths


def tunnel_frame(data, paths, i):
    image = Image.new("RGB", (1920, 1080), NAVY)
    draw = ImageDraw.Draw(image)
    gold = "#ffb765"

    def label(x, y, value, size=26, color=WHITE):
        draw.text((x, y), value, font=font(size), fill=color, anchor="lm")

    label(68, 44, "EDEN    /    AERO      /      WIND TUNNEL", 22, MINT)
    label(68, 105, "How angle of attack changes plate loads", 51)
    label(1390, 56, f"Target   {data['speed']:.1f} m/s", 28)
    label(1670, 56, f"{data['time'][i] * 1000:.0f} ms", 28)
    label(1390, 110, "Flow from left to right", 25, GREY)
    label(68, 171, "Midspan air speed    /    m/s", 23, GREY)
    palette = np.array([[12, 25, 49], [26, 57, 105], [14, 103, 137], [18, 183, 173], [255, 218, 126]])
    lut = np.stack([np.interp(np.linspace(0, 4, 256), range(5), p) for p in palette.T], 1).astype(np.uint8)
    limit = 1.6 * data["speed"]
    label(418, 171, "0", 22)
    image.paste(Image.fromarray(lut[None]).resize((320, 12)), (450, 165))
    label(785, 171, f"{limit:g}", 22)
    label(1280, 171, "Lift   (+z)", 26, MINT)
    label(1575, 171, "Drag   (+x)", 26, gold)
    forces = data["force"] * 1000
    scale = max(1, np.abs(forces).max())
    for j, angle in enumerate(data["angles"]):
        y = 205 + 270 * j
        u = data["air"][i, j]
        nx, nz = u.shape[1:]
        speed = np.linalg.norm(u, axis=0).T[::-1]
        field = Image.fromarray(lut[np.clip(speed * 255 / limit, 0, 255).astype(np.uint8)])
        field = field.resize((nx * 12, nz * 12), Image.Resampling.BILINEAR)
        pixels = np.array(field)
        xy = paths[i, j].reshape(-1, 2) * [12, -12] + [6, nz * 12 - 6]
        smoke_layer(pixels, np.column_stack((xy, np.zeros(len(xy)))), np.full(pixels.shape[:2], -np.inf), 1.35)
        field = Image.fromarray(pixels)
        d = ImageDraw.Draw(field)
        a = np.deg2rad(angle)
        half = 6 * data["chord"] / data["dx"] * np.array([np.cos(a), np.sin(a)])
        ends = np.array([nx, nz]) * 6 + np.stack([-half, half])
        for color, width in [(NAVY, 16), ("#ffd38b", 9)]:
            d.line(list(map(tuple, ends)), fill=color, width=width)
        mid = nz * 6
        image.paste(field.crop((0, mid - 122, nx * 12, mid + 122)), (68, y))
        draw.rounded_rectangle((84, y + 15, 186, y + 75), 10, fill=NAVY)
        label(105, y + 45, f"{angle}°", 36)
        for k, x, color in [(2, 1280, MINT), (0, 1575, gold)]:
            label(x, y + 45, f"{forces[i, j, k]:.1f} mN", 38, color)
        for level in (0, 0.5, 1):
            h = y + 219 - 120 * level
            draw.line((1280, h, 1850, h), fill=RULE, width=2)
        for k, color in [(2, MINT), (0, gold)]:
            values = forces[: i + 1, j, k]
            points = [(1280 + 570 * t / (len(forces) - 1), y + 219 - 120 * f / scale) for t, f in enumerate(values)]
            draw.line(points, fill=color, width=4)
            x, h = points[-1]
            draw.ellipse((x - 5, h - 5, x + 5, h + 5), fill=color)
    label(68, 1038, "Fixed plates    /    Periodic air    /    Free slip    /    20x slow motion", 23, GREY)
    label(1280, 1038, f"History     0 to {data['time'][-1] * 1000:.0f} ms     /     0 to {scale:.1f} mN", 22, GREY)
    return image


@njit(boundscheck=True)
def draw_tunnel_mesh(pixels, triangles, colors, uv, texture, diffuse, shine):
    """Return the opaque depth buffer for smoke occlusion."""
    h, w = pixels.shape[:2]
    depth = np.full((h, w), -np.inf)
    for t, face in enumerate(triangles):
        (x, y, z), (ax, ay, az), (bx, by, bz) = face
        det = (ax - x) * (by - y) - (bx - x) * (ay - y)
        if abs(det) < 1e-8:
            continue
        for v in range(max(0, int(min(y, ay, by))), min(h, int(max(y, ay, by)) + 1)):
            for u in range(max(0, int(min(x, ax, bx))), min(w, int(max(x, ax, bx)) + 1)):
                a = ((u - x) * (by - y) - (v - y) * (bx - x)) / det
                b = ((v - y) * (ax - x) - (u - x) * (ay - y)) / det
                if a >= 0 and b >= 0 and a + b <= 1:
                    distance = z + a * (az - z) + b * (bz - z)
                    if distance > depth[v, u]:
                        depth[v, u] = distance
                        if len(uv):
                            # Orthographic camera: screen-space barycentric weights
                            # interpolate OBJ texture coordinates directly.
                            fx = (1 - a - b) * uv[t, 0, 0] + a * uv[t, 1, 0] + b * uv[t, 2, 0]
                            fy = (1 - a - b) * uv[t, 0, 1] + a * uv[t, 1, 1] + b * uv[t, 2, 1]
                            col = min(max(round(fx * (texture.shape[1] - 1)), 0), texture.shape[1] - 1)
                            row = min(max(round((1 - fy) * (texture.shape[0] - 1)), 0), texture.shape[0] - 1)
                            for channel in range(3):
                                value = texture[row, col, channel] * diffuse[t] + shine[t]
                                pixels[v, u, channel] = min(255, value)
                        else:
                            pixels[v, u] = colors[t]
    return depth


def model_frame(data, i):
    image = Image.new("RGB", (1920, 1080), NAVY)
    draw = ImageDraw.Draw(image)
    gold = "#ffb765"
    progress = i / (len(data["time"]) - 1)

    def label(x, y, value, size=26, color=WHITE):
        draw.text((x, y), value, font=font(size), fill=color, anchor="lm")

    model = str(data["model"])
    title = {
        "plane": "Swept-wing aircraft",
        "airplane": "Genesis airplane",
        "dragon": "Genesis dragon",
        "duck": "Genesis duck",
    }.get(model, model.title())
    label(70, 46, "EDEN    /    AERO    /    VIRTUAL WIND TUNNEL", 23, MINT)
    label(68, 113, title, 61)
    label(1180, 50, "Target speed", 23, GREY)
    label(1180, 108, f"{data['speed']:.1f} m/s", 40)
    label(1430, 50, "Surface samples", 23, GREY)
    label(1430, 108, str(len(data["points"])), 40)
    label(1700, 50, "Time", 23, GREY)
    label(1700, 108, f"{1000 * data['time'][i]:.0f} ms", 40)

    yaw = np.deg2rad(48 - 34 * progress)
    aircraft = model in ("plane", "airplane")
    pitch = np.deg2rad((35 if aircraft else 18) + 7 * np.sin(progress * np.pi))
    right = np.array([np.cos(yaw), -np.sin(yaw), 0])
    eye = np.array([-np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    scale = 1650 if aircraft or model in ("duck", "dragon") else 1920
    camera = np.stack((right, np.cross(right, eye), eye), axis=1) * scale
    offset = [960, 310, 0]
    triangles = data["triangles"]
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-14)
    light = np.array([-0.45, -0.42, 0.78])
    halfway = (light + eye) / np.linalg.norm(light + eye)
    diffuse = 0.48 + 0.62 * np.maximum(0, normal @ light)
    shine = 52 * np.maximum(0, normal @ halfway) ** 28
    uv = data.get("uv", np.empty((0, 3, 2)))
    texture = data.get("texture", np.empty((0, 0, 3), dtype=np.uint8))
    colors = np.empty((0, 3), dtype=np.uint8)
    if not len(uv):
        colors = np.clip(data["colors"] * diffuse[:, None] + shine[:, None], 0, 255).astype(np.uint8)
    view = Image.new("RGB", (1920, 630), "#102236")
    floor = ImageDraw.Draw(view)
    for t in np.arange(-0.8, 0.81, 0.05):
        for ends in ([[t, -1, -0.17], [t, 1, -0.17]], [[-1, t, -0.17], [1, t, -0.17]]):
            floor.line(list(map(tuple, (ends @ camera + offset)[:, :2])), fill="#1a3248")
    pixels = np.array(view)
    depth = draw_tunnel_mesh(pixels, triangles @ camera + offset, colors, uv, texture, diffuse, shine)
    if "smoke" in data:
        markers = data["smoke"][i].astype(np.float32)
        markers = markers[markers[:, 0] > -0.46]
        strength = 1.85
    else:
        # Older recordings contain sparse streaklines. Fill in their segments.
        groups = data["tracers"][i, : i // 4 + 1]
        weights = np.linspace(0, 1, 12, endpoint=False)[:, None, None, None]
        markers = (groups[:-1] + weights * np.diff(groups, axis=0)).reshape(-1, 3)
        strength = 1.8
    smoke_layer(pixels, markers @ camera + offset, depth, strength)
    image.paste(Image.fromarray(pixels), (0, 170))
    forces = data["force"][:, 0] * 1000
    for k, x, name, color in [(0, 68, "Drag   /   +x", gold), (2, 650, "Lift   /   +z", MINT)]:
        label(x, 854, name, 25, color)
        label(x + 230, 854, f"{forces[i, k]:+.2f} mN", 34)
        scale = max(0.1, np.abs(forces[:, k]).max())
        draw.line((x, 978, x + 506, 978), fill=RULE, width=2)
        points = [(x + 506 * t / (len(forces) - 1), 978 - 72 * f / scale) for t, f in enumerate(forces[: i + 1, k])]
        draw.line(points, fill=color, width=4)
        u, v = points[-1]
        draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=color)
    label(1260, 860, "Smoke visualization", 30, MINT)
    label(1260, 915, "Air flows from left to right", 25, GREY)
    label(1260, 962, "Fixed model   /   Free slip   /   Periodic grid", 24, GREY)
    label(1260, 1009, "20x slow motion", 24, GREY)
    return image


def render(path, case):
    with np.load(path) as archive:
        data = dict(archive)
    paths = tracer_paths(data) if case == "wind_tunnel" else None

    def frames():
        for i in range(len(data["time"])):
            if "smoke" in data or "tracers" in data:
                image = model_frame(data, i)
            elif paths is not None:
                image = tunnel_frame(data, paths, i)
            else:
                image = frame(case, data, i)
            yield image

    encode(path, frames())


def encode(path, frames):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path.with_suffix(".mp4")),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for image in frames:
            process.stdin.write(image.tobytes())
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
