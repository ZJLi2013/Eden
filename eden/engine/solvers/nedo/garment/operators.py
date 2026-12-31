# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
import math

from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.body import GarmentBodyQuery
from eden.engine.solvers.nedo.garment.compat import launch_qd
from eden.engine.solvers.nedo.garment.contact import DATWorkspace
from eden.engine.solvers.nedo.garment.counting import Detector
from eden.engine.solvers.nedo.garment.energy import Energy
from eden.engine.solvers.nedo.garment.state import ContactSnapshot
from eden.engine.solvers.nedo.network.garment import MeshGraph
from eden.engine.solvers.nedo.network.garment_triton import FusedOptimizer
from eden.engine.solvers.nedo.network.triton import pack_weights

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


class ClothOperators:
    """Immutable mesh operators and scratch storage for an Eden motion stepper."""

    def __init__(self, model, checkpoint, body_faces, config):
        self.model, self.config = model, config
        self.energy = Energy(model, config)
        self.stitch = None
        self.detector = Detector(model, config)
        self.body_query = GarmentBodyQuery(body_faces)
        self.graph = MeshGraph.build(model.edges, len(model.rest))
        weights = pack_weights(checkpoint, model.rest.device, "fp16", garment=True)
        self.fused = FusedOptimizer(weights, self.graph)
        self.dat = DATWorkspace(model, query_radius=config.query_radius, gamma=config.dat_gamma)
        self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)

    def detect(self, reference):
        return ContactSnapshot(reference.clone(), self.detector.detect(reference, self.config.query_radius))

    def predict(self, positions, velocity, prev_vel, inertial_out, target_out):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        launch_qd(
            garment.predict,
            len(positions),
            [
                positions,
                velocity,
                prev_vel,
                float(dt * damping),
                float(dt),
                float(gravity_step),
                int(mode),
                inertial_out,
                target_out,
                self.graph.neighbors,
                self.graph.row_ptr,
                self.model.rest,
                self.model.vertex_mass,
                self.config.predictor_stretch or 0.0,
            ],
        )
