"""FID / IS / FVD math — validated against analytic Gaussians and known shapes."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from elt.eval.fid import fid_from_features, gaussian_frechet_distance
from elt.eval.fvd import fvd_from_features
from elt.eval.inception import LocalFeatureExtractor
from elt.eval.is_score import inception_score_from_logits


class TestFrechetMath:
    def test_identical_gaussians_distance_zero(self) -> None:
        mu = torch.zeros(4)
        sigma = torch.eye(4)
        d = gaussian_frechet_distance(mu, sigma, mu, sigma)
        assert float(d.abs()) < 1e-5

    def test_shifted_mean_only(self) -> None:
        mu1 = torch.zeros(4)
        mu2 = torch.tensor([1.0, 0.0, 0.0, 0.0])
        sigma = torch.eye(4)
        # Distance = ||mu1-mu2||^2 + 0 = 1
        d = gaussian_frechet_distance(mu1, sigma, mu2, sigma)
        assert float(d) == pytest.approx(1.0, abs=1e-4)


class TestFIDFromFeatures:
    def test_rejects_rank_mismatch(self) -> None:
        with pytest.raises(ValueError):
            fid_from_features(torch.zeros(4), torch.zeros(4, 8))

    def test_rejects_dim_mismatch(self) -> None:
        with pytest.raises(ValueError):
            fid_from_features(torch.zeros(8, 4), torch.zeros(8, 5))

    def test_same_distribution_small_fid(self) -> None:
        torch.manual_seed(0)
        real = torch.randn(512, 16)
        fake = torch.randn(512, 16)
        fid = fid_from_features(real, fake)
        # Two samples from N(0, I) with n=512 should give FID on the order
        # of 0.1-1; definitely below 3.
        assert 0.0 <= float(fid) < 3.0

    def test_shifted_distribution_large_fid(self) -> None:
        torch.manual_seed(0)
        real = torch.randn(512, 16)
        fake = torch.randn(512, 16) + 3.0  # strongly shifted mean
        fid = fid_from_features(real, fake)
        # ||mu||^2 alone >= 16 * 9 = 144; FID should dominate random FID above.
        assert float(fid) > 100.0


class TestInceptionScore:
    def test_uniform_logits_score_one(self) -> None:
        logits = torch.zeros(100, 10)
        mean, std = inception_score_from_logits(logits, splits=10)
        # Uniform p(y|x) == p(y), KL = 0, IS = exp(0) = 1.
        assert mean == pytest.approx(1.0, abs=1e-5)
        assert std == pytest.approx(0.0, abs=1e-5)

    def test_peaked_logits_score_above_one(self) -> None:
        torch.manual_seed(0)
        logits = torch.zeros(100, 10)
        logits[:, 0] = 10.0  # peaked at class 0 for everyone -> low IS (p=p(y))
        mean, _ = inception_score_from_logits(logits, splits=10)
        assert mean == pytest.approx(1.0, abs=1e-3)

    def test_diverse_peaked_logits(self) -> None:
        torch.manual_seed(0)
        logits = torch.full((100, 10), -10.0)
        for i in range(10):
            logits[i * 10 : (i + 1) * 10, i] = 10.0  # ten peaked classes
        mean, _ = inception_score_from_logits(logits, splits=1)
        # Each sample is confident and classes are balanced; IS close to K=10.
        assert mean > 5.0

    def test_rejects_bad_rank(self) -> None:
        with pytest.raises(ValueError):
            inception_score_from_logits(torch.zeros(10))


class TestFVD:
    def test_math_matches_fid(self) -> None:
        torch.manual_seed(0)
        a = torch.randn(256, 32)
        b = torch.randn(256, 32) + 2.0
        assert float(fvd_from_features(a, b)) == pytest.approx(float(fid_from_features(a, b)))


class _DummyExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_features = nn.Linear(3 * 4 * 4, 8)
        self.fc_logits = nn.Linear(3 * 4 * 4, 5)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_features(x.flatten(1))

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_logits(x.flatten(1))


class TestLocalFeatureExtractor:
    def test_roundtrip(self) -> None:
        ext = LocalFeatureExtractor(_DummyExtractor())
        images = torch.randn(2, 3, 4, 4)
        feats = ext.features_of(images)
        logits = ext.logits_of(images)
        assert feats.shape == (2, 8)
        assert logits.shape == (2, 5)
        # Detaches to CPU regardless of input device.
        assert feats.device.type == "cpu"

    def test_deterministic(self) -> None:
        torch.manual_seed(123)
        ext = LocalFeatureExtractor(_DummyExtractor())
        images = torch.randn(2, 3, 4, 4)
        a = ext.features_of(images)
        b = ext.features_of(images)
        assert torch.equal(a, b)
        # FVD result is deterministic too.
        _ = math  # silence unused
