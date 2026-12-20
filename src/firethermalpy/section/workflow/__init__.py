"""Integration surface for the fixed-section research workflow."""

from .material import sampled_material
from .output import accepted_frames
from .preparation import discover, prepare_section, start_session

__all__ = ["accepted_frames", "discover", "prepare_section", "sampled_material", "start_session"]
