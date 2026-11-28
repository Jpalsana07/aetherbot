"""AetherBot: language-commanded rover in MuJoCo simulation."""

from aetherbot.sim import World, WHEEL_RADIUS, HALF_TRACK

# Perception (FastSAM/torch) is imported explicitly via aetherbot.perception —
# keeping it out of the package root so sim-only scripts start fast.

__all__ = ["World", "WHEEL_RADIUS", "HALF_TRACK"]
