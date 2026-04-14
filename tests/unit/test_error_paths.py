"""Error-path coverage — exercises every defensive rejection path not covered
by the happy-path tests. Keeps these explicit so future refactors can't
silently drop input validation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from elt.config import MAX_TOKENS, ELTConfig, LoopConfig, MaskGITConfig, TransformerConfig
from elt.io.checkpoints import load_checkpoint
from elt.io.config_io import load_config
from elt.models.block import sinusoidal_positions
from elt.models.looped import LoopedTransformer
from elt.sampling.cfg import cfg_forward
from elt.sampling.maskgit_sampler import sample_maskgit
from elt.security.bounds import check_loops, check_sequence_shape
from elt.tokenizers.random import RandomVQTokenizer
from elt.tokenizers.safetensors_vq import SafetensorsVQTokenizer
from elt.training.ema import ExponentialMovingAverage
from elt.training.ilsd import ILSDLoss, ilsd_step
from elt.training.losses import (
    diffusion_distillation,
    diffusion_mse,
    kl_distillation,
    masked_cross_entropy,
)
from elt.training.schedules import cosine_decay, linear_warmup

# --------------------------------------------------------------------------- losses


class TestLossErrorPaths:
    def test_masked_ce_rejects_mask_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="share shape"):
            masked_cross_entropy(
                torch.randn(2, 4, 8),
                torch.zeros(2, 4, dtype=torch.long),
                torch.ones(2, 3, dtype=torch.bool),
            )

    def test_kl_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="match in shape"):
            kl_distillation(
                torch.randn(2, 4, 8), torch.randn(2, 4, 7), torch.ones(2, 4, dtype=torch.bool)
            )

    def test_diffusion_mse_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="share shape"):
            diffusion_mse(torch.zeros(2, 4, 3), torch.zeros(2, 4, 2), torch.ones(2))

    def test_diffusion_mse_weight_shape(self) -> None:
        with pytest.raises(ValueError, match="weight"):
            diffusion_mse(torch.zeros(2, 4, 3), torch.zeros(2, 4, 3), torch.ones(2, 2))

    def test_diffusion_distillation_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="share shape"):
            diffusion_distillation(torch.zeros(2, 4, 3), torch.zeros(2, 3, 3), torch.ones(2))


# --------------------------------------------------------------------------- bounds


class TestBoundsErrorPaths:
    def test_check_sequence_shape_max_tokens_ceiling(self) -> None:
        with pytest.raises(ValueError, match="ceiling"):
            check_sequence_shape(
                torch.zeros(2, 16, dtype=torch.int64),
                expected_rank=2,
                max_tokens=MAX_TOKENS + 1,
            )

    def test_check_loops_rejects_float(self) -> None:
        with pytest.raises(TypeError):
            check_loops(2.5, loops_min=1, loops_max=4)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- io


class TestIOErrorPaths:
    def test_load_config_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "missing.json", ELTConfig)

    def test_load_checkpoint_strict_rejects_unknown(self, tmp_path: Path) -> None:
        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        m = LoopedTransformer(cfg)
        bogus = tmp_path / "bogus.safetensors"
        save_file({"not_a_key": torch.zeros(2)}, str(bogus))
        # torch's own message mentions Missing key(s); the load_checkpoint
        # wrapper's custom message fires only when torch itself doesn't raise,
        # so torch's error is what bubbles out in this case.
        with pytest.raises(RuntimeError, match=r"Missing key|strict"):
            load_checkpoint(m, bogus, strict=True)


# --------------------------------------------------------------------------- models


class TestModelErrorPaths:
    def test_sinusoidal_positions_rejects_negative_dim(self) -> None:
        with pytest.raises(ValueError):
            sinusoidal_positions(16, 0)

    def test_looped_requires_class_labels_of_correct_shape(self) -> None:
        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(
                vocab_size=16, num_tokens=8, mask_token_id=15, num_classes=5
            ),
        )
        m = LoopedTransformer(cfg)
        x = torch.randint(0, 16, (2, 8))
        with pytest.raises(ValueError, match="class_labels"):
            m(x, class_labels=torch.zeros(3, dtype=torch.long))  # wrong batch size


# --------------------------------------------------------------------------- tokenizers


class TestTokenizerErrorPaths:
    def test_random_tokenizer_rejects_zero_vocab(self) -> None:
        with pytest.raises(ValueError):
            RandomVQTokenizer(vocab_size=0, num_tokens=16)

    def test_random_tokenizer_decode_rejects_rank(self) -> None:
        tok = RandomVQTokenizer(vocab_size=16, num_tokens=8)
        with pytest.raises(ValueError):
            tok.decode(torch.zeros(2, 4, 2, dtype=torch.int64))

    def test_safetensors_vq_rejects_bad_rank_encode(self, tmp_path: Path) -> None:
        enc = nn.Linear(3, 4)
        dec = nn.Linear(4, 3)
        save_file(enc.state_dict(), str(tmp_path / "encoder.safetensors"))
        save_file(dec.state_dict(), str(tmp_path / "decoder.safetensors"))
        save_file({"embedding": torch.randn(16, 4)}, str(tmp_path / "codebook.safetensors"))
        tok = SafetensorsVQTokenizer(
            vocab_size=16, num_tokens=4, weights_dir=tmp_path,
            encoder_factory=lambda: nn.Linear(3, 4),
            decoder_factory=lambda: nn.Linear(4, 3),
        )
        with pytest.raises(ValueError, match="expected"):
            tok.encode(torch.zeros(3, 4, 4))  # rank 3, not 4

    def test_safetensors_vq_rejects_codebook_missing_key(self, tmp_path: Path) -> None:
        enc = nn.Linear(3, 4)
        dec = nn.Linear(4, 3)
        save_file(enc.state_dict(), str(tmp_path / "encoder.safetensors"))
        save_file(dec.state_dict(), str(tmp_path / "decoder.safetensors"))
        save_file(
            {"wrong_key": torch.randn(16, 4)}, str(tmp_path / "codebook.safetensors")
        )
        with pytest.raises(KeyError, match="embedding"):
            SafetensorsVQTokenizer(
                vocab_size=16, num_tokens=4, weights_dir=tmp_path,
                encoder_factory=lambda: nn.Linear(3, 4),
                decoder_factory=lambda: nn.Linear(4, 3),
            )


# --------------------------------------------------------------------------- sampling


class TestSamplerErrorPaths:
    def test_sample_maskgit_rejects_temperature(self) -> None:
        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        m = LoopedTransformer(cfg)
        with pytest.raises(ValueError, match="temperature"):
            sample_maskgit(m, batch_size=1, steps=2, temperature=0.0)

    def test_sample_maskgit_requires_maskgit_head(self) -> None:
        from elt.config import DiffusionConfig  # noqa: PLC0415

        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=DiffusionConfig(num_tokens=8, latent_dim=2, timesteps=10),
        )
        m = LoopedTransformer(cfg)
        with pytest.raises(TypeError, match="MaskGIT"):
            sample_maskgit(m, batch_size=1, steps=2)

    def test_cfg_forward_requires_maskgit_head(self) -> None:
        from elt.config import DiffusionConfig  # noqa: PLC0415

        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=DiffusionConfig(num_tokens=8, latent_dim=2, timesteps=10),
        )
        m = LoopedTransformer(cfg)
        with pytest.raises(TypeError, match="MaskGIT"):
            cfg_forward(
                m,
                torch.randn(2, 8, 2),
                torch.zeros(2, dtype=torch.long),
                guidance_scale=1.0,
            )


# --------------------------------------------------------------------------- schedules


class TestScheduleEdgeCases:
    def test_linear_warmup_zero_warmup_returns_base(self) -> None:
        assert linear_warmup(0, 0, 1e-3) == 1e-3

    def test_cosine_decay_total_le_start_returns_min(self) -> None:
        # Edge: total == start.
        assert cosine_decay(5, 5, 5, 1e-3, 1e-5) == 1e-5


# --------------------------------------------------------------------------- ILSD


class TestILSDErrorPaths:
    def test_ilsd_loss_rejects_bad_lambda(self) -> None:
        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        loss_fn = ILSDLoss(cfg)
        logits = torch.randn(2, 8, 16)
        with pytest.raises(ValueError, match="lambda"):
            loss_fn(
                teacher_logits=logits, student_logits=logits,
                targets=torch.zeros(2, 8, dtype=torch.long),
                mask=torch.ones(2, 8, dtype=torch.bool),
                lambda_value=1.5, teacher_loops=2, student_loops=1,
            )

    def test_ilsd_step_diffusion_requires_weight(self) -> None:
        from elt.config import DiffusionConfig  # noqa: PLC0415

        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=DiffusionConfig(num_tokens=8, latent_dim=2, timesteps=10),
        )
        m = LoopedTransformer(cfg)
        loss_fn = ILSDLoss(cfg)
        with pytest.raises(ValueError, match="Diffusion"):
            ilsd_step(
                m, loss_fn, torch.randn(2, 8, 2), step=0,
                targets=torch.randn(2, 8, 2), weight=None,
            )


# --------------------------------------------------------------------------- EMA


class TestEMAErrorPaths:
    def test_apply_to_restores_after_exception(self) -> None:
        model = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2.0)
        ema = ExponentialMovingAverage(model, decay=0.5)
        with torch.no_grad():
            model.weight.fill_(10.0)
        with pytest.raises(RuntimeError), ema.apply_to(model):
            raise RuntimeError("inside context")
        # Even after the exception, weights must be restored.
        assert model.weight.mean().item() == pytest.approx(10.0)

    def test_update_adds_new_param_on_the_fly(self) -> None:
        """If a new parameter appears mid-training, EMA tracks it from that point."""
        model = nn.Linear(2, 2, bias=False)
        ema = ExponentialMovingAverage(model, decay=0.5)
        # Swap in a fresh parameter name.
        model.extra = nn.Parameter(torch.ones(3))  # type: ignore[assignment]
        ema.update(model)
        assert "extra" in ema._shadow


# --------------------------------------------------------------------------- log


class TestLogEdgeCases:
    def test_configure_idempotent_without_reset(self) -> None:
        from elt.log import _State, configure  # noqa: PLC0415

        _State.configured = True
        # reset=False should no-op.
        configure(reset=False)  # does not raise, does not replace handler
        assert _State.configured is True

    def test_configure_stdout_stream(self) -> None:
        from elt.log import configure, get_logger  # noqa: PLC0415

        configure(level="INFO", json_output=True, stream="stdout", reset=True)
        log = get_logger("elt.test")
        log.info("hi")  # no-op check; just exercises the stdout branch


class TestISEdgeCases:
    def test_rejects_zero_splits(self) -> None:
        from elt.eval.is_score import inception_score_from_logits  # noqa: PLC0415

        with pytest.raises(ValueError, match="splits"):
            inception_score_from_logits(torch.zeros(10, 3), splits=0)


class TestFIDNumericBranch:
    def test_complex_covmean_real_path(self) -> None:
        """``_matrix_sqrt_psd`` symmetrises first, so complex is rare; path still handled."""
        from elt.eval.fid import _matrix_sqrt_psd  # noqa: PLC0415

        # Near-singular PSD input; square root must be real and finite.
        mat = torch.tensor([[4.0, 0.0], [0.0, 1e-30]])
        root = _matrix_sqrt_psd(mat)
        assert not torch.is_complex(root)
        assert torch.isfinite(root).all()


class TestTrainerAuditPath:
    def test_train_loop_emits_audit_lines(self, tmp_path: Path) -> None:
        from elt.training.trainer import SyntheticMaskGITBatch, train_loop  # noqa: PLC0415

        cfg = ELTConfig(
            transformer=TransformerConfig(dim=32, num_heads=4, mlp_ratio=2.0),
            loop=LoopConfig(num_layers=2, loops_max=2, loops_min=1),
            head=MaskGITConfig(vocab_size=16, num_tokens=8, mask_token_id=15),
        )
        tc = cfg.train.model_copy(
            update={"total_steps": 3, "warmup_steps": 1, "micro_batch": 4, "precision": "fp32"}
        )
        cfg = cfg.model_copy(update={"train": tc})
        source = SyntheticMaskGITBatch(cfg, batch_size=4)

        def batch_fn(_step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return source.draw()

        audit = tmp_path / "audit.jsonl"
        ckpt = tmp_path / "ckpt"
        hist = train_loop(
            cfg,
            batch_fn,
            device=torch.device("cpu"),
            audit_path=audit,
            checkpoint_every=2,
            checkpoint_path=ckpt,
        )
        assert len(hist) == 3
        assert audit.exists()
        # checkpoint_every=2 writes at step 2; files must exist.
        assert (Path(str(ckpt) + ".safetensors")).exists()
