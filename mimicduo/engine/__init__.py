"""Thin adapter package forwarding MimicDuo engine APIs to `motrixgrad.g1` binary wheels."""
from __future__ import annotations

from mimicduo.engine.capsule_sc import (
    DEFAULT_CAPSULE_BIN,
    MAX_STEP_REWARD,
    NativeCapsuleLegSeparator,
    NativeCapsuleSelfCollisionCost,
)
from mimicduo.engine.sim import (
    DEFAULT_BAKED,
    G1_FLAG_CON_OVERFLOW,
    G1_FLAG_FAILED,
    G1_FLAG_NONCONV,
    G1_MAX_CONTACTS,
    G1_NB,
    G1_NQ,
    G1_NU,
    G1_NUM_LINKS,
    G1_NV,
    G1_TAPE_BYTES,
    G1CudaSim,
    G1ForwardResult,
    G1Kinematics,
)
from mimicduo.engine.task_ops import (
    DEFAULT_G1_Q0,
    DEFAULT_NABLA_BAKED,
    G1TaskEngine,
)

__all__ = [
    "DEFAULT_BAKED",
    "DEFAULT_CAPSULE_BIN",
    "DEFAULT_G1_Q0",
    "DEFAULT_NABLA_BAKED",
    "G1_FLAG_CON_OVERFLOW",
    "G1_FLAG_FAILED",
    "G1_FLAG_NONCONV",
    "G1_MAX_CONTACTS",
    "G1_NB",
    "G1_NQ",
    "G1_NU",
    "G1_NUM_LINKS",
    "G1_NV",
    "G1_TAPE_BYTES",
    "G1CudaSim",
    "G1ForwardResult",
    "G1Kinematics",
    "G1TaskEngine",
    "MAX_STEP_REWARD",
    "NativeCapsuleLegSeparator",
    "NativeCapsuleSelfCollisionCost",
]
