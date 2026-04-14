"""Fréchet Inception Distance.

``FID(P_r, P_g) = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2 * (Sigma_r Sigma_g)^{1/2})``

The reference implementations use the Frobenius-matrix square root computed
via eigendecomposition (Sigma is symmetric PSD, so eigh is both faster and
numerically more stable than SVD).
"""

from __future__ import annotations

import torch
from torch import Tensor


def _matrix_sqrt_psd(mat: Tensor, *, eps: float = 1e-10) -> Tensor:
    """Symmetric positive-semidefinite matrix square root via eigendecomposition."""
    # Symmetrize to kill numerical asymmetry from finite precision.
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym)
    eigvals = torch.clamp(eigvals, min=0.0).sqrt()
    root: Tensor = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    return root + eps * torch.eye(sym.shape[-1], dtype=sym.dtype, device=sym.device)


def gaussian_frechet_distance(
    mu1: Tensor, sigma1: Tensor, mu2: Tensor, sigma2: Tensor
) -> Tensor:
    """Fréchet distance between two multivariate Gaussians — the FID formula.

    Input shapes: ``mu`` is ``(D,)``, ``sigma`` is ``(D, D)``.
    """
    diff = mu1 - mu2
    covmean = _matrix_sqrt_psd(sigma1 @ sigma2)
    if torch.is_complex(covmean):
        covmean = covmean.real
    result: Tensor = diff @ diff + torch.trace(sigma1 + sigma2 - 2 * covmean)
    return result


def fid_from_features(real: Tensor, fake: Tensor) -> Tensor:
    """FID from two feature batches of shape ``(N, D)``.

    A common minimum for stable FID is N >= 10_000; smaller N underestimates
    the covariance and yields noisy values. This function does no subsampling
    — caller is responsible for supplying enough features.
    """
    expected_rank = 2
    if real.dim() != expected_rank or fake.dim() != expected_rank:
        msg = "real and fake feature tensors must be rank-2 (N, D)"
        raise ValueError(msg)
    if real.shape[1] != fake.shape[1]:
        msg = f"feature dim mismatch: {real.shape[1]} vs {fake.shape[1]}"
        raise ValueError(msg)
    mu_r = real.mean(dim=0)
    mu_f = fake.mean(dim=0)
    sigma_r = torch.cov(real.t())
    sigma_f = torch.cov(fake.t())
    return gaussian_frechet_distance(mu_r, sigma_r, mu_f, sigma_f)
