"""Data loading surface: protocols + reference implementations.

The trainer's ``batch_fn(step) -> (inputs, targets, mask, [labels])`` is the
single contract every loader must satisfy. We ship:

* ``SyntheticMaskGITBatch`` — pure-Python synthetic source (used by tests).
* ``webdataset_maskgit_loader`` — adapter around WebDataset that applies a
  ``VQTokenizer`` on the fly and emits MaskGIT-style masked batches with
  class labels.

"""

from __future__ import annotations

from elt.data.masking import apply_maskgit_mask, maskgit_schedule
from elt.data.protocols import TokenizedBatch
from elt.data.webdataset_loader import webdataset_maskgit_loader

__all__ = [
    "TokenizedBatch",
    "apply_maskgit_mask",
    "maskgit_schedule",
    "webdataset_maskgit_loader",
]
