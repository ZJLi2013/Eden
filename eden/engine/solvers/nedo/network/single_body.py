"""Float32 matrix-vector evaluation for one rigid body and one environment."""

import torch
import torch.nn.functional as F

from eden.engine.solvers.nedo.network.common import LAYER_NORM_EPS, transposed_weights


class SingleBodyNetwork:
    """One self-loop makes the neighbour mean equal to the normalized row. Pooling is the identity."""

    def __init__(self, checkpoint, device):
        self.response = checkpoint.settings["scale_response"]
        self.width = checkpoint.settings["width"]
        self.weights = {k: torch.as_tensor(v, device=device) for k, v in transposed_weights(checkpoint).items()}

    def forward(self, features, log_scale, direction, new_log_scale):
        w = self.weights

        def affine(name, x):
            return torch.addmv(w[name + "_b"], w[name + "_wt"].T, x)

        def norm(name, x):
            return F.layer_norm(x, (self.width,), w[name + "_g"], w[name + "_b"], LAYER_NORM_EPS)

        h = affine("enc2", F.silu(affine("enc1", features.flatten())))
        h = h + affine("proj", norm("norm1", h))
        h = h + affine("mlp2", F.gelu(affine("mlp1", norm("norm2", h))))
        z = norm("out", h)
        direction.view(-1).copy_(affine("dir2", F.silu(affine("dir1", z))).tanh())
        c = affine("sc2", F.silu(affine("sc1", z)))
        if self.response == "log_reciprocal":
            change = c.sign() * c.abs().log1p().log1p()
        else:
            change = 2 * (c * 0.5).tanh() - 1
        new_log_scale.copy_(log_scale + change)
        return direction, new_log_scale
