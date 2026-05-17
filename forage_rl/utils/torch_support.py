"""Torch helpers for neural agents."""

from __future__ import annotations

from types import ModuleType

import torch


def require_torch() -> ModuleType:
    """Return the required Torch module."""
    return torch
