"""Draw the measured shell and its centre trajectory from a saved run."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

if __package__:
    from examples.recipes.physics._aero_video import encode, font
    from examples.recipes.physics.aero_benchmarks import measure, pitch_history, plane_pitch, trajectory
else:
    from _aero_video import encode, font
    from aero_benchmarks import measure, pitch_history, plane_pitch, trajectory

VIEWS = {
    "plane": ("01", "Paper airplane", "2.8 m/s launch   /   5 deg nose up", 1800),
    "card": ("02", "Falling card", "50 x 50 mm   /   10 deg release", 9400),
    "flutter": (
        "03",
        "Flutter test",
        "50 x 125 mm   /   10 deg release",
        5900,
    ),
    "landing": ("04", "A4 landing", "80 g/m²   /   200 mm drop", 2050),
}
WHITE = "#eef6f9"
MUTED = "#99b8cd"
CYAN = "#56e3ce"
GOLD = "#ffbb67"


def frames(case, data):
    number, title, subtitle, scale = VIEWS[case]
    t, x = data["time"], data["vertices"]
    center, velocity = trajectory(data)
    stats = measure(case, data)
    string = stats["string"]
    if case == "plane":
        label, signal, unit = "Nose pitch", plane_pitch(x), "deg"
        subtitle += f"   /   Range {stats['range_m']:.2f} m"
        value = stats["glide_ratio"]
        reference = f"E1   Glide ratio   {string['glide_ratio']}"
        result = f"Glide ratio   {value:.3f}" if value is not None else "Flight incomplete"
    elif case == "landing":
        label, signal, unit = "Minimum gap", x[:, :, 2].min(1) * 1000, "mm"
        subtitle += f"   /   Minimum gap {signal.min():+.3f} mm"
        value = stats["first_contact_s"]
        reference = f"V6a   First pair   {string['first_contact_s']} s"
        result = f"First contact   {value:.4f} s" if value is not None else "No contact recorded"
    else:
        label, signal, unit = "Chord pitch", pitch_history(x), "deg"
        value = stats["release_ratio"]
        reference = f"V5   Release   {string['release_ratio']}    /    {string['regime']}"
        result = f"Release   {value:.4f}    /    {stats['regime'] or 'partial'}" if value is not None else "Partial run"

    if "extended" in stats:
        subtitle = f"At 0.50 s    /    Pitch span {stats['pitch_span_deg']:.1f} deg    /    Net {stats['net_pitch_deg']:+.1f} deg"
        if stats["release_ratio"] is not None:
            result = (
                f"Release {stats['release_ratio']:.4f}    /    "
                f"0.50 s {stats['regime']}    /    {t[-1]:.2f} s {stats['extended']['regime']}"
            )
        else:
            result = f"0.50 s   {stats['regime']}    /    {t[-1]:.2f} s   {stats['extended']['regime']}"

    view = Rotation.from_euler("zx", [28, 24], degrees=True).as_matrix()
    points = center[:, [0, 2]] * [1, -1]
    midpoint = (points.min(0) + points.max(0)) / 2
    trail = (points - midpoint) * min([470, 280] / np.maximum(np.ptp(points, axis=0), 0.001)) + [1520, 410]
    graph = np.column_stack(
        [1270 + 510 * t / max(float(t[-1]), 1e-12), 815 - 130 * (signal - signal.min()) / max(np.ptp(signal), 1e-6)]
    )
    for i in np.linspace(0, len(t) - 1, min(len(t), 300), dtype=int):
        image = Image.new("RGB", (1920, 1080), "#0b1929")
        draw = ImageDraw.Draw(image)

        def text(px, py, s, size=28, color=WHITE):
            draw.text((px, py), s, font=font(size), fill=color, anchor="lm")

        def line(p, color, width=2):
            draw.line(list(map(tuple, p)), fill=color, width=width, joint="curve")

        text(72, 60, "EDEN    /    MOCHI + AERO       " + number, 25, CYAN)
        if "sweeps" in data:
            text(680, 60, "STRONG COUPLING", 25, CYAN)
            if i:
                end = i * len(data["sweeps"]) // (len(t) - 1)
                sweeps = data["sweeps"][end - 1]
                text(
                    1190,
                    930,
                    f"Step {end}    /    {sweeps} sweep{'s' if sweeps != 1 else ''}    /    Residual {1000 * data['residuals'][end - 1]:.2f} mm/s",
                    24,
                    MUTED,
                )
        if case == "landing" and data["contact"][i]:
            text(915, 60, "CONTACT", 25, GOLD)
        text(72, 132, title, 60)
        text(74, 202, subtitle, 30, MUTED)
        text(925, 135, f"{t[i]:.4f} s", 38, GOLD)
        focus = center[i] if case != "landing" else np.array([0, 0, 0.1])

        def project(p):
            local = (p - focus) @ view.T
            return local[..., [0, 2]] * [scale, -scale] + [605, 562]

        if case == "landing":
            for f in np.linspace(-0.2, 0.2, 9):
                line(project([[f, -0.2, 0], [f, 0.2, 0]]), "#30506a")
                line(project([[-0.2, f, 0], [0.2, f, 0]]), "#30506a")
        else:
            spacing = 0.05 if case == "plane" else 0.01
            for level in range(round(focus[2] / spacing) - 2, round(focus[2] / spacing) + 3):
                y = project([focus[0], focus[1], level * spacing])[1]
                line([(80, y), (1130, y)], "#183248")
                text(74, y - 19, f"{level * spacing:.2f} m", 20, MUTED)
        vertices = project(x[i])
        triangles = data["faces"]
        a, b, c = (x[i] @ view.T)[triangles].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0)
        for k in np.argsort((a + b + c)[:, 1])[::-1]:
            n = normals[k]
            base = np.array([112, 235, 218] if n[1] < 0 else [255, 190, 109])
            color = tuple((base * (0.55 + 0.45 * abs(n @ [0.25, -0.55, 0.79]))).astype(int))
            draw.polygon(list(map(tuple, vertices[triangles[k]])), fill=color, outline="#366375")
        text(74, 926, f"Height    {center[i, 2]:.3f} m", 32)
        text(520, 926, f"Vertical speed    {velocity[i, 2]:+.3f} m/s", 32)
        draw.rounded_rectangle((1190, 54, 1850, 880), 28, fill="#122940")
        text(1250, 118, "Side view   /   centre of mass", 31)
        text(1250, 177, "Horizontal and vertical axes at equal scale", 23, MUTED)
        line(trail[: i + 1], CYAN, 5)
        u, v = trail[i]
        draw.ellipse((u - 9, v - 9, u + 9, v + 9), fill=GOLD)
        text(1250, 615, f"{label}    {signal[i]:+.2f} {unit}", 31)
        line([(1270, 830), (1780, 830)], MUTED)
        if "extended" in stats:
            boundary = 1270 + 510 * 0.5 / t[-1]
            line([(boundary, 674), (boundary, 829)], MUTED)
            text(boundary - 24, 855, "0.5 s", 21, MUTED)
        line(graph[: i + 1], GOLD, 4)
        text(1250, 855, "0 s", 21, MUTED)
        text(1720, 855, f"{t[-1]:.2f} s", 21, MUTED)
        text(74, 1018, "EDEN   /   RUN SUMMARY      " + result, 27, CYAN)
        text(1035, 1018, "STRING   /   PUBLISHED      " + reference, 27, GOLD)
        yield image


def render(path, case, data):
    encode(path, frames(case, data))
