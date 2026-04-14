"""WebDataset adapter for ImageNet-style tokenized training.

WebDataset ships data in tar shards (one sample = one ``.jpg`` + one ``.cls``
file sharing a key). Consumers provide a tokenizer; we yield ready-to-train
``TokenizedBatch`` instances with MaskGIT-style masking applied.

The import of ``webdataset`` is deferred so that modules downstream can be
imported even when the library is not installed. Install with
``pip install webdataset`` on the training host.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor

from elt.data.masking import apply_maskgit_mask
from elt.data.protocols import TokenizedBatch

if TYPE_CHECKING:
    from elt.tokenizers.protocols import VQTokenizer


class _Transform(Protocol):
    def __call__(self, image: Tensor) -> Tensor: ...


def webdataset_maskgit_loader(
    *,
    urls: list[str] | str,
    tokenizer: VQTokenizer,
    mask_token_id: int,
    batch_size: int,
    transform: _Transform | None = None,
    mask_ratio_range: tuple[float, float] = (0.2, 0.8),
    shuffle_buffer: int = 4096,
    shard_world_size: int | None = None,
    shard_rank: int | None = None,
    generator: torch.Generator | None = None,
) -> Iterator[TokenizedBatch]:
    """Yield ``TokenizedBatch`` instances from a WebDataset URL pattern.

    ``urls`` accepts either a brace-expanded spec (``"pipe:cat shard-{0..99}.tar"``)
    or a list of paths. ``shard_world_size`` / ``shard_rank`` shard the dataset
    deterministically across DDP/FSDP workers.
    """
    try:
        # Deferred: webdataset is optional; imported only when the loader runs.
        import webdataset as wds  # type: ignore[import-not-found]  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        msg = "webdataset is not installed; pip install webdataset"
        raise RuntimeError(msg) from exc

    dataset = wds.WebDataset(urls, shardshuffle=shard_world_size is None)
    if shard_world_size is not None and shard_rank is not None:
        dataset = dataset.with_epoch(1).shard(shard_world_size, shard_rank)
    dataset = (
        dataset.decode("torchrgb")
        .to_tuple("jpg;png", "cls")
        .shuffle(shuffle_buffer)
    )

    batch_images: list[Tensor] = []
    batch_labels: list[int] = []
    gen = generator or torch.Generator().manual_seed(0)

    for raw_image, cls in dataset:
        image = transform(raw_image) if transform is not None else raw_image
        batch_images.append(image)
        batch_labels.append(int(cls))
        if len(batch_images) < batch_size:
            continue

        images = torch.stack(batch_images, dim=0)
        labels = torch.tensor(batch_labels, dtype=torch.int64)
        result = tokenizer.encode(images)
        targets = result.tokens

        low, high = mask_ratio_range
        if not 0.0 < low <= high <= 1.0:
            msg = f"invalid mask_ratio_range {mask_ratio_range}"
            raise ValueError(msg)
        ratio = float(torch.rand(1, generator=gen).item() * (high - low) + low)
        inputs, mask = apply_maskgit_mask(
            targets, mask_token_id=mask_token_id, mask_ratio=ratio, generator=gen
        )

        yield TokenizedBatch(inputs=inputs, targets=targets, mask=mask, labels=labels)
        batch_images.clear()
        batch_labels.clear()
