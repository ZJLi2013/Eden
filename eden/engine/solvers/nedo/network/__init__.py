"""NeDO graph networks. Importing a garment model does not load the simulation backends."""

from typing import TYPE_CHECKING

from eden.engine.solvers.nedo.network.common import NetworkTopology

if TYPE_CHECKING:
    from eden.engine.solvers.nedo.network.quadrants import NedoNetwork

__all__ = ["NedoNetwork", "NetworkTopology"]


def __getattr__(name: str):
    if name == "NedoNetwork":
        from eden.engine.solvers.nedo.network.quadrants import NedoNetwork

        return NedoNetwork
    raise AttributeError(name)
