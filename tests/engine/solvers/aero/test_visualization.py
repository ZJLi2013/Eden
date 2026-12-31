"""Exercise the headless animation without initializing a viewer or a GPU."""

import numpy as np
from PIL import Image, ImageChops

from eden.engine.solvers.aero import AeroOptions
from examples.recipes.physics.aero_sheet import save_animation


def test_air_and_sheet_animation(tmp_path):
    options = AeroOptions()
    rest = np.array([(x, y, 0.4) for y in (-0.05, 0, 0.05) for x in (-0.05, 0, 0.05)])
    raised = rest.copy()
    raised[:, 2] += 0.5 * (rest[:, 0] + 0.05)
    air = np.zeros((2, 3, options.resolution[0], options.resolution[2]))
    air[1, 2] = 1.2
    path = tmp_path / "gust.webp"
    save_animation(path, [rest, raised], air, np.array([0, 3, 6]), options, 0.002)
    with Image.open(path) as animation:
        assert animation.n_frames == 2
        before = animation.convert("RGB")
        animation.seek(1)
        diff = ImageChops.difference(before, animation.convert("RGB"))
        # Exclude labels. The shell should move and the air field should change away from it.
        assert diff.crop((80, 100, 310, 290)).getextrema()[0][1] > 100
        assert diff.crop((430, 100, 500, 290)).getextrema()[1][1] > 50
