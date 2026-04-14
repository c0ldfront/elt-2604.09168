"""Paper anchors — Tier-1 invariants we can gate without full training.

Every test in this file encodes a claim from arXiv:2604.09168 that holds
structurally (no optimization required). See ``docs/reproduction.md`` for
the Tier-2 / Tier-3 anchors that require real data.
"""

from __future__ import annotations

import pytest
import torch

from elt.config import ELTConfig, ILSDConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.models.looped import LoopedTransformer
from elt.training.losses import lambda_schedule, sample_student_loops


def _paper_cfg(n: int, loops_max: int, dim: int = 1024, heads: int = 16) -> ELTConfig:
    """Table 1 geometry. Default dim=1024/heads=16 matches MaskGIT-XL-class sizing,
    which reproduces the reported parameter counts for ``ELT (8N x 3L)`` and
    ``ELT-L (12N x 2L)`` within 2%. The ``ELT-XL (7N x 4L)`` row needs dim=1152.
    """
    return ELTConfig(
        transformer=TransformerConfig(dim=dim, num_heads=heads, mlp_ratio=4.0),
        loop=LoopConfig(num_layers=n, loops_max=loops_max, loops_min=1),
        ilsd=ILSDConfig(curriculum_steps=500_000),
        head=MaskGITConfig(vocab_size=1024, num_tokens=256, mask_token_id=1023),
    )


@pytest.mark.integration
class TestTable1ParameterScaling:
    """Table 1 claim: param count scales with N and dim, not with L (weight tying)."""

    @pytest.mark.parametrize(
        ("n", "loops_max", "dim", "heads", "paper_m", "tolerance_pct"),
        [
            (8, 3, 1024, 16, 101, 5.0),
            (12, 2, 1024, 16, 152, 5.0),
            (7, 4, 1152, 16, 111, 5.0),
        ],
        ids=["ELT_8N3L@d1024", "ELT-L_12N2L@d1024", "ELT-XL_7N4L@d1152"],
    )
    def test_table1_param_count_within_tolerance(
        self, n: int, loops_max: int, dim: int, heads: int, paper_m: int, tolerance_pct: float
    ) -> None:
        """Paper anchor: Table 1 parameter counts within 5% for the geometry we infer."""
        m = LoopedTransformer(_paper_cfg(n, loops_max, dim=dim, heads=heads))
        our_m = m.parameter_count() / 1e6
        delta_pct = abs(our_m - paper_m) / paper_m * 100
        assert delta_pct <= tolerance_pct, (
            f"{n}N{loops_max}L @ dim={dim}: our {our_m:.1f}M vs paper {paper_m}M "
            f"(delta {delta_pct:.1f}% > {tolerance_pct}%)"
        )

    def test_loop_count_is_not_a_parameter_axis(self) -> None:
        """Adding loops must never increase parameter count (Table 1 core claim)."""
        baseline = LoopedTransformer(_paper_cfg(n=7, loops_max=1)).parameter_count()
        for loops in (2, 3, 4):
            scaled = LoopedTransformer(_paper_cfg(n=7, loops_max=loops)).parameter_count()
            assert scaled == baseline, f"loops={loops} changed params {baseline} -> {scaled}"

    def test_width_is_a_parameter_axis(self) -> None:
        """Doubling layers at fixed dim must strictly grow parameters."""
        small = LoopedTransformer(_paper_cfg(n=7, loops_max=4)).parameter_count()
        big = LoopedTransformer(_paper_cfg(n=14, loops_max=4)).parameter_count()
        assert big > small

    def test_shared_block_fraction_matches_claim(self) -> None:
        """Paper claims the shared block dominates the parameter budget."""
        m = LoopedTransformer(_paper_cfg(n=7, loops_max=4))
        assert m.shared_parameter_count() / m.parameter_count() > 0.80


@pytest.mark.integration
class TestLambdaCurriculum:
    """Paper: lambda(k) is a linear curriculum from lambda_max at k=0 to lambda_min at k=K."""

    def test_endpoints(self) -> None:
        assert lambda_schedule(0, 500_000, 1.0, 0.0) == 1.0
        assert lambda_schedule(500_000, 500_000, 1.0, 0.0) == 0.0

    def test_midpoint(self) -> None:
        mid = lambda_schedule(250_000, 500_000, 1.0, 0.0)
        assert abs(mid - 0.5) < 1e-9

    def test_clamps_beyond_end(self) -> None:
        assert lambda_schedule(10_000_000, 500_000, 1.0, 0.0) == 0.0


@pytest.mark.integration
class TestStudentLoopDistribution:
    """Paper: l_ss ~ U[L_min, L_max). We check that every value in range is drawn."""

    def test_support_covers_full_range(self) -> None:
        g = torch.Generator().manual_seed(0)
        draws = {
            sample_student_loops(loops_min=1, loops_max=4, generator=g) for _ in range(200)
        }
        assert draws == {1, 2, 3}

    def test_never_draws_loops_max(self) -> None:
        """Strict upper bound: the teacher path owns L_max; the student must not."""
        g = torch.Generator().manual_seed(1)
        for _ in range(500):
            assert sample_student_loops(loops_min=1, loops_max=4, generator=g) < 4


@pytest.mark.integration
class TestAnyTimeValidity:
    """Paper: a single trained model yields a valid output at every l in [L_min, L_max]."""

    def test_finite_output_at_every_loop_count(self) -> None:
        cfg = _paper_cfg(n=4, loops_max=4)  # compact: 4N4L for CI speed
        model = LoopedTransformer(cfg)
        head = cfg.head
        assert isinstance(head, MaskGITConfig)
        x = torch.randint(0, head.vocab_size, (2, head.num_tokens))
        for loops in range(cfg.loop.loops_min, cfg.loop.loops_max + 1):
            out = model(x, loops=loops)
            assert out.logits.shape == (2, head.num_tokens, head.vocab_size)
            assert torch.isfinite(out.logits).all()
