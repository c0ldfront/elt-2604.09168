"""Sampling surface: any-time inference + MaskGIT iterative decoding + CFG."""

from __future__ import annotations

from elt.sampling.anytime import AnytimeResult, any_time_forward
from elt.sampling.cfg import cfg_forward, combine_logits
from elt.sampling.maskgit_sampler import SampleResult, sample_maskgit

__all__ = [
    "AnytimeResult",
    "SampleResult",
    "any_time_forward",
    "cfg_forward",
    "combine_logits",
    "sample_maskgit",
]
