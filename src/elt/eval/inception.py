"""Feature extractors for FID / IS.

We define a narrow protocol — ``features_of(images) -> Tensor`` and
``logits_of(images) -> Tensor`` — so the math in :mod:`elt.eval.fid` and
:mod:`elt.eval.is_score` does not depend on any particular Inception
checkpoint. Two reference adapters are shipped:

* ``LocalFeatureExtractor``: pure identity-like extractor backed by an
  ``nn.Module`` you provide. Useful for CI and for plugging in your own
  audited weights.
* ``InceptionV3FeatureExtractor``: torchvision Inception-V3 at the
  2048-D pool3 activation (the standard FID reference). Weights are
  downloaded lazily from torchvision on first use; set ``weights_path``
  to a local ``.safetensors`` file for air-gapped use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn


@runtime_checkable
class FeatureExtractor(Protocol):
    """Minimal interface the metric functions consume."""

    def features_of(self, images: Tensor) -> Tensor:  # (B, D)
        ...

    def logits_of(self, images: Tensor) -> Tensor:  # (B, classes)
        ...


class LocalFeatureExtractor:
    """Wrap any ``nn.Module`` with ``features`` and ``logits`` heads.

    Useful for test doubles and for bring-your-own weights. Expects
    ``module.features(x)`` -> ``(B, D)`` and ``module.logits(x)`` ->
    ``(B, K)``.
    """

    def __init__(self, module: nn.Module, device: torch.device | None = None) -> None:
        self.module = module.eval()
        self.device = device or torch.device("cpu")
        self.module.to(self.device)

    @torch.no_grad()
    def features_of(self, images: Tensor) -> Tensor:
        feats: Tensor = self.module.features(images.to(self.device))  # type: ignore[operator]
        return feats.detach().cpu()

    @torch.no_grad()
    def logits_of(self, images: Tensor) -> Tensor:
        logits: Tensor = self.module.logits(images.to(self.device))  # type: ignore[operator]
        return logits.detach().cpu()


class InceptionV3FeatureExtractor:
    """torchvision Inception-V3 adapter — 2048-D pool3 features + 1000 logits.

    Construction does NOT touch the network unless ``weights_path`` is None
    (in which case torchvision fetches the default weights). Supply a local
    safetensors path for reproducibility and air-gapped hosts.
    """

    def __init__(
        self,
        *,
        weights_path: Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        try:
            from torchvision.models import inception_v3  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            msg = "torchvision is required for InceptionV3FeatureExtractor"
            raise RuntimeError(msg) from exc

        self.device = device or torch.device("cpu")
        if weights_path is not None:
            from safetensors.torch import load_file  # noqa: PLC0415

            model = inception_v3(weights=None, aux_logits=True)
            state = load_file(str(weights_path), device=str(self.device))
            model.load_state_dict(state, strict=False)
        else:
            model = inception_v3(weights="DEFAULT", aux_logits=True)
        # Attach a feature-extraction head via torchvision's return_nodes.
        from torchvision.models.feature_extraction import create_feature_extractor  # noqa: PLC0415

        self._pool_extractor = create_feature_extractor(model, return_nodes={"avgpool": "feats"})
        self._logit_model = model.eval().to(self.device)
        self._pool_extractor.eval().to(self.device)

    @torch.no_grad()
    def features_of(self, images: Tensor) -> Tensor:
        out = self._pool_extractor(images.to(self.device))
        feats: Tensor = out["feats"].flatten(1)
        return feats.detach().cpu()

    @torch.no_grad()
    def logits_of(self, images: Tensor) -> Tensor:
        raw = self._logit_model(images.to(self.device))
        logits: Tensor = raw[0] if isinstance(raw, tuple) else raw
        return logits.detach().cpu()
