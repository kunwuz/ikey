"""Identifiable Key: align the hidden states of two language models with no paired data."""
from .align import Alignment, align
from .shared_space import shared_space

__version__ = "0.1.0"
__all__ = ["Alignment", "align", "shared_space"]
