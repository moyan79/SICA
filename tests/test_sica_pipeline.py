"""Comprehensive offline unit & integration tests for SICA reproduction."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sica.analysis.robustness import apply_perturbation, sample_balanced_subset
from sica.analysis.sd_lodo import build_sd_lodo_summary, format_sd_lodo_markdown
from sica.analysis.spectral import (
    analyze_checkpoint_spectrum,
    compute_layer_spectral_metrics,
    extract_attention_deltas_from_sica_state,
)
from sica.data.manifest import filter_samples_by_domain_mode, load_manifest
from sica.engine.evaluator import aggregate_predictions, dump_predictions
from sica.engine.lr_scheduler import compute_cosine_lr
from sica.engine.trainer import TrainConfig, run_training
from sica.models.clip_backbone import build_clip_model, load_clip_backbone
from sica.models.sica_model import CLIP_LORA_PURE
from sica.models.molr import MoLRBranch, MoLRRoutingState
from scripts.evaluate import load_model_from_checkpoint
from scripts.verify_checkpoint import verify_checkpoint


class TestSICAModelAndLoRA(unittest.TestCase):
    def test_molr_threshold_update_reduces_per_adapter_rank_counts(self):
        routing = MoLRRoutingState(max_steps=2, threshold_lr=0.06)
        routing.configure_routes(2)
        # Initial thresholds start at 0.5 (center of sigmoid)
        self.assertTrue(torch.allclose(routing.thresholds, torch.full((2, 2), 0.5)))
        device = torch.device("cpu")

        routing.record_step(0, 0, 4, torch.tensor(4), device)
        routing.record_step(0, 1, 4, torch.tensor(2), device)
        routing.record_final_depth(0, 2, device)
        routing.record_step(1, 0, 4, torch.tensor(0), device)

        remote_counts = torch.zeros_like(routing._routing_counts)
        remote_depths = torch.zeros_like(routing._depth_counts)
        remote_counts[0, 0] = torch.tensor([4.0, 0.0])
        remote_depths[0, 0] = 4.0
        remote_counts[1, 0] = torch.tensor([4.0, 4.0])
        remote_counts[1, 1] = torch.tensor([4.0, 4.0])
        remote_depths[1, 2] = 4.0

        reduction_inputs = iter((remote_counts, remote_depths))

        def add_remote_counts(value, op=None):
            value.add_(next(reduction_inputs))

        with patch("sica.models.molr.dist.all_reduce", side_effect=add_remote_counts):
            summary = routing.update_thresholds(distributed=True)

        # Target continue fractions for T=2: step 0 -> 2/3, step 1 -> 1/2
        # Route 0: obs=[4/8=0.5, 2/4=0.5] -> delta = 0.06 * [0.5 - 2/3, 0.5 - 0.5] = [-0.01, 0.0]
        # Route 1: obs=[4/8=0.5, 4/4=1.0] -> delta = 0.06 * [0.5 - 2/3, 1.0 - 0.5] = [-0.01, +0.03]
        expected_thresh = torch.tensor([[0.49, 0.50], [0.49, 0.53]])
        self.assertTrue(torch.allclose(routing.thresholds, expected_thresh, atol=1e-6))
        self.assertAlmostEqual(summary["mean_depth"], 0.875, places=6)
        self.assertEqual(summary["depth_fractions"], [0.5, 0.125, 0.375])
        self.assertEqual(summary["continue_fractions"], [0.5, 0.75])

    def test_vit_l14_exact_parameter_counts(self):
        """Verify exact parameter count parity with official SICA CLIP_LORA_PURE (ViT-L/14, r=8)."""
        model = CLIP_LORA_PURE(
            name="ViT-L/14",
            num_classes=1,
            lora_r=8,
            lora_alpha=16.0,
            lora_qkv="qkv",
            lora_apply_out_proj=True,
            tune_mode="lora",
            pretrained=False,
        )
        stats = model.parameter_summary()
        self.assertEqual(stats["num_lora_modules"], 48)
        self.assertEqual(stats["trainable"], 1_180_417)
        self.assertEqual(stats["total"], 428_796_930)
        self.assertEqual(stats["frozen"], 427_616_513)

    def test_lora_freeze_and_update_dynamics(self):
        """Verify W_0 stays frozen while LoRA A/B & fc update, and lora_disabled() restores W_0."""
        torch.manual_seed(0)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_qkv="qkv",
            lora_apply_out_proj=True,
            tune_mode="lora",
            pretrained=False,
        )
        # Snapshot frozen W0
        blk0 = model.model.visual.transformer.resblocks[0]
        w0_before = blk0.attn.parametrizations.in_proj_weight.original.detach().clone()

        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])

        # Initially B=0 so LoRA enabled == LoRA disabled
        model.eval()
        with torch.no_grad():
            p_en = model(x)["logit"]
            with model.lora_disabled():
                p_dis = model(x)["logit"]
        self.assertTrue(torch.allclose(p_en, p_dis, atol=1e-6))

        # Two optimizer steps (step 1 moves B, step 2 moves both A and B)
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            loss = model(x, y)["backward_loss"]
            loss.backward()
            opt.step()

        w0_after = blk0.attn.parametrizations.in_proj_weight.original.detach()
        self.assertTrue(torch.equal(w0_before, w0_after))

        # Now LoRA enabled differs from LoRA disabled
        model.eval()
        with torch.no_grad():
            p_en2 = model(x)["logit"]
            with model.lora_disabled():
                p_dis2 = model(x)["logit"]
        self.assertFalse(torch.allclose(p_en2, p_dis2, atol=1e-6))

    def test_qkv_row_mask_and_tune_modes(self):
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_qkv="v",
            lora_apply_out_proj=False,
            tune_mode="lora",
            pretrained=False,
        )
        lp = model._lora_params[0]
        with torch.no_grad():
            lp.B.fill_(1.0)
            lp.A.fill_(1.0)
        dW = lp.delta_weight()
        d = dW.shape[0] // 3
        self.assertEqual(float(dW[: 2 * d].abs().max().item()), 0.0)
        self.assertGreater(float(dW[2 * d :].abs().min().item()), 0.0)

        # FFT unfreezes visual encoder ONLY (text encoder remains frozen for DDP safety)
        model.set_tune_mode("fft")
        text_trainable = [n for n, p in model.model.transformer.named_parameters() if p.requires_grad]
        visual_trainable = [n for n, p in model.model.visual.named_parameters() if p.requires_grad]
        self.assertEqual(len(text_trainable), 0)
        self.assertGreater(len(visual_trainable), 0)

        # LP freezes backbone + LoRA, trains only fc
        model.set_tune_mode("lp")
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertEqual(set(trainable_names), {"fc.weight", "fc.bias"})

    def test_clip_state_dict_roundtrip(self):
        clip_m = load_clip_backbone(name="ViT-Tiny-Test", pretrained=False)
        rebuilt = build_clip_model(clip_m.state_dict())
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            self.assertTrue(torch.allclose(clip_m.encode_image(x), rebuilt.encode_image(x), atol=1e-6))

    def test_looped_lora_vit_l14_parameter_count(self):
        """Plan A adds only 91 params/module (4,368 total across 48 modules, +0.37%)."""
        model = CLIP_LORA_PURE(
            name="ViT-L/14",
            lora_r=8,
            lora_alpha=16.0,
            lora_type="loop",
            loop_steps=3,
            tune_mode="lora",
            pretrained=False,
        )
        stats = model.parameter_summary()
        self.assertEqual(stats["lora_type"], "loop")
        self.assertEqual(stats["loop_steps"], 3)
        self.assertEqual(stats["num_lora_modules"], 48)
        self.assertEqual(stats["trainable"], 1_180_417 + 48 * 91)
        self.assertEqual(stats["frozen"], 427_616_513)

    def test_looped_lora_init_identity_and_t0_equivalence(self):
        """Verify B=0 matches frozen CLIP identically and T=0 matches standard linear LoRA."""
        torch.manual_seed(123)
        m_std = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="standard",
            tune_mode="lora",
            pretrained=False,
        )
        torch.manual_seed(123)
        m_loop = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="loop",
            loop_steps=3,
            tune_mode="lora",
            pretrained=False,
        )
        # Copy exact fc & base CLIP weights
        m_loop.fc.load_state_dict(m_std.fc.state_dict())
        # Both start at B=0 so outputs must match frozen CLIP identically
        x = torch.randn(3, 3, 224, 224)
        m_std.eval()
        m_loop.eval()
        with torch.no_grad():
            out_std = m_std(x)["logit"]
            out_loop = m_loop(x)["logit"]
        self.assertTrue(torch.allclose(out_std, out_loop, atol=1e-5))

        # Now verify T=0 with non-zero A, B matches standard LoRA identically
        torch.manual_seed(123)
        m_t0 = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="loop",
            loop_steps=0,
            tune_mode="lora",
            pretrained=False,
        )
        m_t0.fc.load_state_dict(m_std.fc.state_dict())
        with torch.no_grad():
            for lp_s, lp_t in zip(m_std._lora_params, m_t0._lora_params):
                lp_s.A.normal_(0, 0.05)
                lp_s.B.normal_(0, 0.05)
                lp_t.A.copy_(lp_s.A)
                lp_t.B.copy_(lp_s.B)
            self.assertTrue(torch.allclose(m_std(x)["logit"], m_t0(x)["logit"], atol=1e-5))

    def test_looped_lora_freeze_and_multi_step_updates(self):
        """Verify frozen W_0 stays byte-identical while A, B, loop_proj, and gammas all update."""
        torch.manual_seed(7)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="loop",
            loop_steps=3,
            tune_mode="lora",
            pretrained=False,
        )
        blk0_attn = model.model.visual.transformer.resblocks[0].attn
        w0_in_before = blk0_attn.base_attn.in_proj_weight.detach().clone()
        w0_out_before = blk0_attn.base_attn.out_proj.weight.detach().clone()
        m_before = blk0_attn.in_proj_lora.loop_proj.weight.detach().clone()
        g_before = blk0_attn.in_proj_lora.gammas.detach().clone()

        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        model.train()
        for _ in range(3):
            opt.zero_grad()
            loss = model(x, y)["backward_loss"]
            loss.backward()
            opt.step()

        # Frozen CLIP weights strictly untouched
        self.assertTrue(torch.equal(w0_in_before, blk0_attn.base_attn.in_proj_weight.detach()))
        self.assertTrue(torch.equal(w0_out_before, blk0_attn.base_attn.out_proj.weight.detach()))
        # Loop operator M and damping gammas updated
        self.assertFalse(torch.equal(m_before, blk0_attn.in_proj_lora.loop_proj.weight.detach()))
        self.assertFalse(torch.equal(g_before, blk0_attn.in_proj_lora.gammas.detach()))

        model.eval()
        with torch.no_grad():
            p_en = model(x)["logit"]
            with model.lora_disabled():
                p_dis = model(x)["logit"]
        self.assertFalse(torch.allclose(p_en, p_dis, atol=1e-6))

    def test_gated_looped_lora_params_init_and_updates(self):
        """Plan A+ Gated Looped LoRA: exact param count, B=0 CLIP identity, and gate updates."""
        m_large = CLIP_LORA_PURE(
            name="ViT-L/14",
            lora_r=8,
            lora_alpha=16.0,
            lora_type="gated_loop",
            loop_steps=3,
            loop_init_gamma=0.2,
            tune_mode="lora",
            pretrained=False,
        )
        stats = m_large.parameter_summary()
        # 91 (static loop) + 128 (W_g: 8x16) + 24 (b_g: 3x8) = 243 extra params/module
        self.assertEqual(stats["lora_type"], "gated_loop")
        self.assertEqual(stats["loop_steps"], 3)
        self.assertEqual(stats["trainable"], 1_180_417 + 48 * 243)
        self.assertEqual(stats["frozen"], 427_616_513)

        torch.manual_seed(99)
        m_std = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="standard",
            tune_mode="lora",
            pretrained=False,
        )
        torch.manual_seed(99)
        m_gated = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="gated_loop",
            loop_steps=3,
            loop_init_gamma=0.2,
            tune_mode="lora",
            pretrained=False,
        )
        m_gated.fc.load_state_dict(m_std.fc.state_dict())
        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])

        m_std.eval()
        m_gated.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(m_std(x)["logit"], m_gated(x)["logit"], atol=1e-5))

        blk0 = m_gated.model.visual.transformer.resblocks[0].attn
        w0_before = blk0.base_attn.in_proj_weight.detach().clone()
        wg_before = blk0.in_proj_lora.gate_proj.weight.detach().clone()
        bg_before = blk0.in_proj_lora.gate_bias.detach().clone()

        opt = torch.optim.AdamW([p for p in m_gated.parameters() if p.requires_grad], lr=1e-2)
        m_gated.train()
        for _ in range(3):
            opt.zero_grad()
            loss = m_gated(x, y)["backward_loss"]
            loss.backward()
            opt.step()

        self.assertTrue(torch.equal(w0_before, blk0.base_attn.in_proj_weight.detach()))
        self.assertFalse(torch.equal(wg_before, blk0.in_proj_lora.gate_proj.weight.detach()))
        self.assertFalse(torch.equal(bg_before, blk0.in_proj_lora.gate_bias.detach()))

    def test_layer_loop_plan_b_params_sharing_and_reload(self):
        """Plan B Weight-Tied Layer-Looped LoRA: 6x fewer params, shared basis grads, clean save/reload."""
        m_large = CLIP_LORA_PURE(
            name="ViT-L/14",
            lora_r=8,
            lora_alpha=16.0,
            lora_type="layer_loop",
            loop_groups=4,
            loop_layer_scale=True,
            tune_mode="lora",
            pretrained=False,
        )
        stats = m_large.parameter_summary()
        # 4 groups * (32768 + 16384) = 196608 shared + 48 * 8 = 384 layer_scale + 769 fc = 197,761
        self.assertEqual(stats["lora_type"], "layer_loop")
        self.assertEqual(stats["loop_groups"], 4)
        self.assertEqual(stats["num_shared_bases"], 8)
        self.assertEqual(stats["num_lora_modules"], 48)
        self.assertEqual(stats["trainable"], 197_761)
        self.assertEqual(stats["frozen"], 427_616_513)

        # Tiny 2-block model with loop_groups=1 -> both blocks share the exact same in_proj & out_proj basis
        torch.manual_seed(55)
        m_b = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="layer_loop",
            loop_groups=1,
            loop_layer_scale=True,
            tune_mode="lora",
            pretrained=False,
        )
        self.assertEqual(len(m_b.shared_lora_bases), 2)
        blk0 = m_b.model.visual.transformer.resblocks[0].attn
        blk1 = m_b.model.visual.transformer.resblocks[1].attn
        self.assertIs(blk0.parametrizations.in_proj_weight[0].basis, blk1.parametrizations.in_proj_weight[0].basis)

        w0_before = blk0.parametrizations.in_proj_weight.original.detach().clone()
        s0_before = blk0.parametrizations.in_proj_weight[0].layer_scale.detach().clone()
        s1_before = blk1.parametrizations.in_proj_weight[0].layer_scale.detach().clone()

        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        opt = torch.optim.AdamW([p for p in m_b.parameters() if p.requires_grad], lr=1e-2)
        m_b.train()
        for _ in range(3):
            opt.zero_grad()
            loss = m_b(x, y)["backward_loss"]
            loss.backward()
            opt.step()

        self.assertTrue(torch.equal(w0_before, blk0.parametrizations.in_proj_weight.original.detach()))
        self.assertFalse(torch.equal(s0_before, blk0.parametrizations.in_proj_weight[0].layer_scale.detach()))
        self.assertFalse(torch.equal(s1_before, blk1.parametrizations.in_proj_weight[0].layer_scale.detach()))
        # Per-layer scales diverge between block 0 and block 1 despite shared basis!
        self.assertFalse(
            torch.allclose(
                blk0.parametrizations.in_proj_weight[0].layer_scale.detach(),
                blk1.parametrizations.in_proj_weight[0].layer_scale.detach(),
            )
        )

        # Save, audit via verify_checkpoint, reload via load_model_from_checkpoint, verify exact match
        m_b.eval()
        with torch.no_grad():
            expected_logit = m_b(x)["logit"]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "layer_loop.pth"
            torch.save(
                {
                    "model": m_b.state_dict(),
                    "epoch": 0,
                    "config": {
                        "model_name": "ViT-Tiny-Test",
                        "lora_r": 4,
                        "lora_alpha": 8.0,
                        "lora_type": "layer_loop",
                        "loop_groups": 1,
                        "loop_layer_scale": True,
                        "tune_mode": "lora",
                    },
                },
                ckpt_p,
            )
            audit = verify_checkpoint(ckpt_p)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["num_lora_A"], 2)
            self.assertEqual(audit["num_lora_B"], 2)
            self.assertEqual(audit["loop_extra_elements"], 16)  # 4 layers * r=4

            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt_p),
                model_name="", lora_r=None, lora_alpha=None, lora_qkv="",
                lora_apply_out_proj=None, tune_mode="",
                clip_weight_path="", clip_cache_dir="",
                pretrained=False, device=torch.device("cpu"),
            )
            with torch.no_grad():
                self.assertTrue(torch.allclose(expected_logit, reloaded(x)["logit"], atol=1e-6))

    def test_molr_token_routing_threshold_update_and_checkpoint_reload(self):
        """Check token-wise stopping, proportional threshold balancing, gradients, and model round-trip."""
        routing = MoLRRoutingState(max_steps=3, threshold_lr=0.04)
        routing.configure_routes(1)
        branch = MoLRBranch(
            out_features=2,
            in_features=2,
            routing_state=routing,
            route_index=0,
            r=2,
            alpha=2.0,
        )
        # Verify step_encoding is non-degenerate and softly scaled even for max_steps=2
        enc2 = MoLRBranch._make_step_encoding(max_steps=2, rank=8)
        self.assertGreater(float(enc2[:, 0::2].abs().max().item()), 0.0)
        self.assertLess(float(enc2[0].norm().item()), 0.5)

        with torch.no_grad():
            branch.A.copy_(torch.eye(2))
            branch.B.fill_(1.0)
            branch.latent_weight.zero_()
            branch.router_weight.copy_(torch.tensor([1.0, 0.0]))
            routing.thresholds[0].copy_(torch.tensor([0.5, 0.8, 0.0]))

        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
        branch.train()
        output = branch(x)
        summary = routing.update_thresholds()
        self.assertAlmostEqual(summary["mean_depth"], 0.5, places=6)
        self.assertEqual(summary["depth_fractions"], [0.5, 0.5, 0.0, 0.0])
        # T=3 targets: step0=3/4, step1=2/3; obs: step0=0.5, step1=0.0
        self.assertAlmostEqual(float(routing.thresholds[0, 0]), 0.5 + 0.04 * (0.5 - 0.75), places=6)
        self.assertAlmostEqual(float(routing.thresholds[0, 1]), 0.8 + 0.04 * (0.0 - 2.0 / 3.0), places=6)
        self.assertGreaterEqual(float(routing.thresholds.min().item()), 0.0)
        self.assertLessEqual(float(routing.thresholds.max().item()), 1.0)
        output.sum().backward()
        for parameter in branch.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

        torch.manual_seed(811)
        standard = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0,
            tune_mode="lora", pretrained=False,
        )
        torch.manual_seed(811)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0,
            lora_type="molr", molr_max_steps=2, molr_threshold_lr=0.01,
            tune_mode="lora", pretrained=False,
        )
        model.fc.load_state_dict(standard.fc.state_dict())
        self.assertEqual(model.parameter_summary()["num_lora_modules"], 4)
        # Extra per MoLR branch (r=4): latent_weight(16) + router_weight(4) + latent_norm(8) + step_scale(1) = 29
        self.assertEqual(model.parameter_summary()["trainable"], 3_137 + 4 * 29)

        images = torch.randn(2, 3, 224, 224)
        labels = torch.tensor([0.0, 1.0])
        standard.eval()
        model.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(standard(images)["logit"], model(images)["logit"], atol=1e-5))

        frozen_weights = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters() if not parameter.requires_grad
        }
        latent_before = model._lora_params[0].latent_weight.detach().clone()
        router_before = model._lora_params[0].router_weight.detach().clone()
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-2
        )
        model.train()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = model(images, labels)["backward_loss"]
            loss.backward()
            for parameter in model.parameters():
                if parameter.requires_grad:
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
            optimizer.step()
            routing_summary = model.update_molr_thresholds()
            # Thresholds start at 0.5 -> genuine token routing activates from step 1 (0 < mean_depth < 2)
            self.assertGreater(routing_summary["mean_depth"], 0.0)
            self.assertLess(routing_summary["mean_depth"], 2.0)
        self.assertFalse(torch.equal(latent_before, model._lora_params[0].latent_weight))
        self.assertFalse(torch.equal(router_before, model._lora_params[0].router_weight))
        for name, parameter in model.named_parameters():
            if name in frozen_weights:
                self.assertTrue(torch.equal(frozen_weights[name], parameter))

        model.eval()
        with torch.no_grad():
            expected = model(images)["logit"]
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "molr.pth"
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": 0,
                    "config": {
                        "model_name": "ViT-Tiny-Test",
                        "lora_r": 4,
                        "lora_alpha": 8.0,
                        "lora_type": "molr",
                        "molr_max_steps": 2,
                        "molr_threshold_lr": 0.01,
                        "tune_mode": "lora",
                    },
                },
                checkpoint,
            )
            audit = verify_checkpoint(checkpoint)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["molr_extra_elements"], 4 * 29)
            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(checkpoint),
                model_name="", lora_r=None, lora_alpha=None, lora_qkv="",
                lora_apply_out_proj=None, tune_mode="",
                clip_weight_path="", clip_cache_dir="",
                pretrained=False, device=torch.device("cpu"),
            )
            with torch.no_grad():
                self.assertTrue(torch.allclose(expected, reloaded(images)["logit"], atol=1e-6))
            self.assertTrue(torch.equal(model.molr_routing.thresholds, reloaded.molr_routing.thresholds))

            reloaded.set_molr_inference_steps(0)
            thresholds_before = reloaded.molr_routing.thresholds.clone()
            with torch.no_grad():
                for adapter in reloaded._lora_params:
                    probe = torch.randn(3, adapter.in_features)
                    self.assertTrue(torch.allclose(
                        adapter(probe), torch.nn.functional.linear(probe, adapter.linear_delta_weight()),
                        atol=1e-5,
                    ))
            self.assertTrue(torch.equal(thresholds_before, reloaded.molr_routing.thresholds))

        # All tokens halting must still produce gradients for DDP's conditional parameters.
        model.molr_routing.thresholds.fill_(1.0)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        model(images, labels)["backward_loss"].backward()
        for parameter in model.parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_fa_molr_full_and_compact_end_to_end(self):
        """FA-MoLR: shallow shared basis + mid-deep conflict router + 2D DWConv + global budget + Step=0 merge."""
        from sica.models.fa_molr import FAMoLRBranch
        from sica.models.lora import LayerLoopedLoRAParametrization

        torch.manual_seed(11)
        standard = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0, lora_type="standard",
            tune_mode="lora", pretrained=False,
        )
        torch.manual_seed(11)
        # ViT-Tiny-Test has 2 blocks: block 1 shallow shared linear, block 2 deep FA-MoLR
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0, lora_type="fa_molr",
            molr_max_steps=2, molr_threshold_lr=0.01,
            fa_shallow_blocks=1, fa_shallow_groups=1, fa_deep_groups=0,
            fa_conflict_router=True, fa_spatial_conv=True, fa_anchor_init=0.5, fa_global_budget=True,
            tune_mode="lora", pretrained=False,
        )
        model.fc.load_state_dict(standard.fc.state_dict())

        # Verify hierarchical heterogeneity: 2 shallow LayerLooped + 2 deep FAMoLRBranch
        self.assertEqual(model.parameter_summary()["num_lora_modules"], 4)
        self.assertEqual(sum(isinstance(m, LayerLoopedLoRAParametrization) for m in model._lora_params), 2)
        self.assertEqual(sum(isinstance(m, FAMoLRBranch) for m in model._lora_params), 2)

        # At init (B == 0), FA-MoLR equals standard baseline identically
        images = torch.randn(2, 3, 224, 224)
        labels = torch.tensor([0.0, 1.0])
        standard.eval()
        model.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(standard(images)["logit"], model(images)["logit"], atol=1e-5))

        # Train 3 steps and audit every trainable parameter gradient & frozen immutability
        frozen_weights = {
            name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad
        }
        deep_branch = [m for m in model._lora_params if isinstance(m, FAMoLRBranch)][0]
        conv_before = deep_branch.spatial_conv.weight.detach().clone()
        conflict_before = deep_branch.conflict_weight.detach().clone()

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        model.train()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = model(images, labels)["backward_loss"]
            loss.backward()
            for p in model.parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                else:
                    self.assertIsNone(p.grad)
            optimizer.step()
            rs = model.update_molr_thresholds()
            self.assertGreater(rs["mean_depth"], 0.0)
            self.assertLess(rs["mean_depth"], 2.0)
            self.assertIn("route_depth_std", rs)

        self.assertFalse(torch.equal(conv_before, deep_branch.spatial_conv.weight))
        self.assertFalse(torch.equal(conflict_before, deep_branch.conflict_weight))
        for name, p in model.named_parameters():
            if name in frozen_weights:
                self.assertTrue(torch.equal(frozen_weights[name], p))

        # Checkpoint save, audit, strict reload & Step=0 exact linear mergeability
        model.eval()
        with torch.no_grad():
            expected = model(images)["logit"]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "fa_molr.pth"
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": 0,
                    "config": {
                        "model_name": "ViT-Tiny-Test",
                        "lora_r": 4,
                        "lora_alpha": 8.0,
                        "lora_type": "fa_molr",
                        "molr_max_steps": 2,
                        "molr_threshold_lr": 0.01,
                        "fa_shallow_blocks": 1,
                        "fa_shallow_groups": 1,
                        "fa_deep_groups": 0,
                        "fa_conflict_router": True,
                        "fa_spatial_conv": True,
                        "fa_anchor_init": 0.5,
                        "fa_global_budget": True,
                        "tune_mode": "lora",
                    },
                },
                ckpt_path,
            )
            audit = verify_checkpoint(ckpt_path)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["trainable_lora_plus_fc_elements"], model.parameter_summary()["trainable"])

            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt_path),
                model_name="", lora_r=None, lora_alpha=None, lora_qkv="",
                lora_apply_out_proj=None, tune_mode="",
                clip_weight_path="", clip_cache_dir="",
                pretrained=False, device=torch.device("cpu"),
            )
            with torch.no_grad():
                self.assertTrue(torch.allclose(expected, reloaded(images)["logit"], atol=1e-6))

            # Step=0 exact linear merge equivalence
            reloaded.set_molr_inference_steps(0)
            with torch.no_grad():
                for adapter in reloaded._lora_params:
                    if isinstance(adapter, FAMoLRBranch):
                        probe = torch.randn(17, 2, adapter.in_features)
                        self.assertTrue(torch.allclose(
                            adapter(probe),
                            torch.nn.functional.linear(probe, adapter.linear_delta_weight()),
                            atol=1e-5,
                        ))

        # Spectral weight iterator compatibility
        layers = list(model.iter_attention_weights())
        self.assertEqual(len(layers), 4)

        # Compact mode (stage-shared deep bases, T=3, label_smoothing=0.05) + all-halt DDP gradient safety
        compact = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0, lora_type="fa_molr",
            molr_max_steps=3, molr_threshold_lr=0.01,
            fa_shallow_blocks=1, fa_shallow_groups=1, fa_deep_groups=1,
            label_smoothing=0.05,
            tune_mode="lora", pretrained=False,
        )
        compact.eval()
        with torch.no_grad():
            loss_eval = compact(images, labels)["loss"]
        compact.train()
        loss_train = compact(images, labels)["backward_loss"]
        self.assertFalse(torch.allclose(loss_eval, loss_train))
        compact.molr_routing.thresholds.fill_(1.0)
        compact(images, labels)["backward_loss"].backward()
        for p in compact.parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())


class TestSpectralAndMetrics(unittest.TestCase):
    def test_svd_equations_2_to_8_identities(self):
        """Verify Eq. (7) and Eq. (8): r_k + sim_k^2 == 1, plus exact orthogonal/principal cases."""
        torch.manual_seed(42)
        W0 = torch.randn(48, 32, dtype=torch.float64)
        U, _S, Vh = torch.linalg.svd(W0, full_matrices=False)
        V = Vh.T

        # 1. General random update satisfies Pythagorean identity r_k + sim_k^2 = 1
        dW_rand = torch.randn(48, 32, dtype=torch.float64)
        res = compute_layer_spectral_metrics(W0, dW_rand, k_values=[4, 8, 16, 32])
        for k, m in res.items():
            self.assertAlmostEqual(m["r_L"] + m["sim_L"] ** 2, 1.0, places=9)
            self.assertAlmostEqual(m["r_R"] + m["sim_R"] ** 2, 1.0, places=9)
        self.assertAlmostEqual(res[32]["r_R"], 0.0, places=9)
        self.assertAlmostEqual(res[32]["sim_R"], 1.0, places=9)

        # 2. Purely orthogonal update outside top-8 subspace (Effort-like) -> r_8 == 1, sim_8 == 0
        k = 8
        dW_orth = U[:, k:] @ torch.randn(32 - k, 32 - k, dtype=torch.float64) @ V[:, k:].T
        res_orth = compute_layer_spectral_metrics(W0, dW_orth, k_values=[k])
        self.assertAlmostEqual(res_orth[k]["r_L"], 1.0, places=9)
        self.assertAlmostEqual(res_orth[k]["r_R"], 1.0, places=9)
        self.assertAlmostEqual(res_orth[k]["sim_L"], 0.0, places=9)
        self.assertAlmostEqual(res_orth[k]["sim_R"], 0.0, places=9)

        # 3. Purely principal update inside top-8 subspace -> r_8 == 0, sim_8 == 1
        dW_prin = U[:, :k] @ torch.randn(k, k, dtype=torch.float64) @ V[:, :k].T
        res_prin = compute_layer_spectral_metrics(W0, dW_prin, k_values=[k])
        self.assertAlmostEqual(res_prin[k]["r_L"], 0.0, places=9)
        self.assertAlmostEqual(res_prin[k]["r_R"], 0.0, places=9)
        self.assertAlmostEqual(res_prin[k]["sim_L"], 1.0, places=9)
        self.assertAlmostEqual(res_prin[k]["sim_R"], 1.0, places=9)

    def test_cosine_lr_schedule(self):
        self.assertAlmostEqual(compute_cosine_lr(0.0, lr=1e-4, min_lr=1e-5, epochs=10), 1e-4, places=10)
        self.assertAlmostEqual(compute_cosine_lr(5.0, lr=1e-4, min_lr=1e-5, epochs=10), 5.5e-5, places=10)
        self.assertAlmostEqual(compute_cosine_lr(10.0, lr=1e-4, min_lr=1e-5, epochs=10), 1e-5, places=10)

    def test_paper_table2_aggregation(self):
        rows = [
            # Deepfake: 2 reals (correct), 1 EFS fake (correct), 1 FE fake (wrong)
            {"path": "a", "label": 0, "probability": 0.1, "domain": "deepfake", "mani_type": ""},
            {"path": "b", "label": 0, "probability": 0.2, "domain": "deepfake", "mani_type": ""},
            {"path": "c", "label": 1, "probability": 0.9, "domain": "deepfake", "mani_type": "EntireFaceSynthesis"},
            {"path": "d", "label": 1, "probability": 0.1, "domain": "deepfake", "mani_type": "FaceEditing"},
            # AIGC: 1 real (correct), 1 Gan fake (correct)
            {"path": "e", "label": 0, "probability": 0.1, "domain": "AIGC", "mani_type": ""},
            {"path": "f", "label": 1, "probability": 0.9, "domain": "AIGC", "mani_type": "Gan"},
        ]
        res = aggregate_predictions(rows, threshold=0.5, split_name="unit")
        # Deepfake EFS pair = [2 real, 1 fake] -> 3/3 = 1.0; FE pair = [2 real, 1 fake] -> 2/3
        df_avg_acc = (1.0 + 2.0 / 3.0) / 2.0
        aigc_avg_acc = 1.0
        self.assertAlmostEqual(res["paper_protocol"]["per_domain"]["Deepfake"]["domain_avg"]["ACC"], df_avg_acc, places=6)
        self.assertAlmostEqual(res["paper_protocol"]["per_domain"]["AIGC"]["domain_avg"]["ACC"], aigc_avg_acc, places=6)
        self.assertAlmostEqual(
            res["paper_protocol"]["overall_macro_domain"]["ACC"],
            (df_avg_acc + aigc_avg_acc) / 2.0,
            places=6,
        )

    def test_sd_lodo_summary_and_robustness_perturbations(self):
        sd = {
            "Deepfake": {"Deepfake": 0.92, "AIGC": 0.65, "IMDL": 0.56, "Doc": 0.45},
            "AIGC": {"Deepfake": 0.55, "AIGC": 0.96, "IMDL": 0.42, "Doc": 0.64},
            "IMDL": {"Deepfake": 0.81, "AIGC": 0.59, "IMDL": 0.88, "Doc": 0.70},
            "Doc": {"Deepfake": 0.48, "AIGC": 0.50, "IMDL": 0.55, "Doc": 0.89},
        }
        uni = {"Deepfake": 0.92, "AIGC": 0.95, "IMDL": 0.88, "Doc": 0.86}
        summary = build_sd_lodo_summary(sd, uni)
        self.assertAlmostEqual(summary["diagonal_diff_unified_minus_sd"]["AIGC"], -0.01, places=6)
        md = format_sd_lodo_markdown(summary)
        self.assertIn("Unified", md)

        img = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
        for pert, sev in [("gaussian_blur", 1.5), ("gaussian_noise", 10.0), ("jpeg_compression", 50), ("resize", 0.5)]:
            out_img = apply_perturbation(img, pert, sev, noise_seed=123)
            self.assertEqual(out_img.size, (64, 64))
            self.assertEqual(out_img.mode, "RGB")


class TestEndToEndSyntheticPipeline(unittest.TestCase):
    def test_train_verify_eval_spectral_end_to_end(self):
        """Full synthetic pipeline: manifest -> SD/LODO filter -> train -> verify ckpt -> strict eval -> SVD."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_dir = tmp_dir / "imgs"
            img_dir.mkdir()

            entries = []
            domains = [
                ("deepfake", "FaceSwap"),
                ("AIGC", "Gan"),
                ("IMDL", "Generative"),
                ("Doc", "non-AIGC"),
            ]
            idx = 0
            for dom, mt in domains:
                for lbl in (0, 1):
                    for rep in range(2):
                        p = img_dir / f"img_{idx}.png"
                        arr = np.full((32, 32, 3), 50 if lbl == 0 else 200, dtype=np.uint8)
                        Image.fromarray(arr).save(p)
                        entries.append(
                            {
                                "domain": dom,
                                "image": p.name,
                                "label": lbl,
                                "mani_type": None if lbl == 0 else mt,
                                "sub_mani_type": None if lbl == 0 else f"sub_{mt}",
                                "ori_dataset": "synthetic",
                                "path": f"/fake_prefix/{p.name}",
                            }
                        )
                        idx += 1

            # Also add 1 corrupted/missing image to val to verify strict non-substitution!
            val_entries = list(entries) + [
                {
                    "domain": "AIGC",
                    "image": "missing_corrupt.jpg",
                    "label": 1,
                    "mani_type": "Gan",
                    "sub_mani_type": "sub_Gan",
                    "ori_dataset": "synthetic",
                    "path": "/fake_prefix/missing_corrupt.jpg",
                }
            ]

            train_json = tmp_dir / "train.json"
            val_json = tmp_dir / "val.json"
            train_json.write_text(json.dumps(entries), encoding="utf-8")
            val_json.write_text(json.dumps(val_entries), encoding="utf-8")

            # Test manifest loading + prefix remapping + SD/LODO filtering
            loaded = load_manifest(
                train_json,
                path_prefix_from="/fake_prefix/",
                path_prefix_to=str(img_dir) + "/",
            )
            self.assertEqual(len(loaded), 16)
            self.assertEqual(len(filter_samples_by_domain_mode(loaded, "sd", "Deepfake")), 4)
            self.assertEqual(len(filter_samples_by_domain_mode(loaded, "lodo", "Deepfake")), 12)
            self.assertEqual(len(sample_balanced_subset(loaded, n_real=3, n_fake=3, seed=42)), 6)

            # Run 2-epoch synthetic training
            out_dir = tmp_dir / "run_out"
            cfg = TrainConfig(
                model_name="ViT-Tiny-Test",
                lora_r=4,
                lora_alpha=8.0,
                tune_mode="lora",
                pretrained=False,
                train_manifest=str(train_json),
                val_manifest=str(val_json),
                path_prefix_from="/fake_prefix/",
                path_prefix_to=str(img_dir) + "/",
                epochs=2,
                batch_size=4,
                val_batch_size=4,
                accum_iter=2,
                lr=1e-3,
                min_lr=1e-4,
                num_workers=0,
                use_amp=False,
                output_dir=str(out_dir),
                log_interval=0,
                save_epoch0=True,
            )
            summary = run_training(cfg)
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["epochs_completed"], 2)

            ckpt_path = out_dir / "checkpoint-last.pth"
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue((out_dir / "epoch_metrics.csv").is_file())
            self.assertTrue((out_dir / "train.log").is_file())

            # Verify checkpoint integrity
            audit = verify_checkpoint(ckpt_path)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["num_lora_A"], 4)  # 2 blocks * (in_proj + out_proj)
            self.assertEqual(audit["num_lora_B"], 4)

            # Strict eval must evaluate 16 valid images and skip the 1 missing image
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = CLIP_LORA_PURE(
                name="ViT-Tiny-Test",
                lora_r=4,
                lora_alpha=8.0,
                tune_mode="lora",
                pretrained=False,
            )
            model.load_state_dict(ckpt["model"], strict=True)
            val_loaded = load_manifest(
                val_json,
                path_prefix_from="/fake_prefix/",
                path_prefix_to=str(img_dir) + "/",
            )
            eval_csv = tmp_dir / "eval" / "val.csv"
            metrics = dump_predictions(
                model=model,
                samples=val_loaded,
                out_csv=eval_csv,
                device=torch.device("cpu"),
                batch_size=4,
                num_workers=0,
                use_amp=False,
                split_name="val",
                log_interval=0,
            )
            self.assertEqual(metrics["n_raw"], 17)
            self.assertEqual(metrics["n_evaluated"], 16)
            self.assertEqual(metrics["n_skipped"], 1)
            self.assertTrue(math.isfinite(metrics["paper_protocol"]["overall_macro_domain"]["ACC"]))

            # Run SVD spectral analysis directly on the trained checkpoint
            pairs = extract_attention_deltas_from_sica_state(ckpt["model"], lora_alpha=8.0, lora_r=4)
            self.assertEqual(len(pairs), 4)
            spec = analyze_checkpoint_spectrum(pairs, k_values=[2, 8, 16])
            self.assertEqual(spec["num_layers"], 4)
            for k in (2, 8, 16):
                self.assertGreaterEqual(spec["mean_over_layers"][k]["r_L"], 0.0)
                self.assertLessEqual(spec["mean_over_layers"][k]["r_L"], 1.0)

            # Also verify Plan A State-Looped LoRA end-to-end train -> verify -> auto-reload eval -> SVD
            loop_out = tmp_dir / "run_loop_out"
            loop_cfg = TrainConfig(
                model_name="ViT-Tiny-Test",
                lora_r=4,
                lora_alpha=8.0,
                lora_type="loop",
                loop_steps=3,
                tune_mode="lora",
                pretrained=False,
                train_manifest=str(train_json),
                val_manifest=str(val_json),
                path_prefix_from="/fake_prefix/",
                path_prefix_to=str(img_dir) + "/",
                epochs=2,
                batch_size=4,
                val_batch_size=4,
                accum_iter=2,
                lr=1e-3,
                min_lr=1e-4,
                num_workers=0,
                use_amp=False,
                output_dir=str(loop_out),
                log_interval=0,
            )
            loop_summary = run_training(loop_cfg)
            self.assertEqual(loop_summary["status"], "completed")
            loop_ckpt = loop_out / "checkpoint-last.pth"
            loop_audit = verify_checkpoint(loop_ckpt)
            self.assertTrue(loop_audit["passed"])
            self.assertEqual(loop_audit["num_lora_A"], 4)
            self.assertGreater(loop_audit["loop_extra_elements"], 0)

            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(loop_ckpt),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            self.assertEqual(reloaded.lora_type, "loop")
            self.assertEqual(reloaded.loop_steps, 3)
            loop_metrics = dump_predictions(
                model=reloaded,
                samples=val_loaded,
                out_csv=tmp_dir / "eval_loop" / "val.csv",
                device=torch.device("cpu"),
                batch_size=4,
                num_workers=0,
                use_amp=False,
                split_name="val_loop",
                log_interval=0,
            )
            self.assertEqual(loop_metrics["n_evaluated"], 16)
            self.assertEqual(loop_metrics["n_skipped"], 1)

            loop_sd = torch.load(loop_ckpt, map_location="cpu", weights_only=False)["model"]
            loop_pairs = extract_attention_deltas_from_sica_state(loop_sd, lora_alpha=8.0, lora_r=4)
            self.assertEqual(len(loop_pairs), 4)

    def test_fa_molr_patch_mil_head_params_grads_and_roundtrip(self):
        """Verify RecursionGuidedPatchMILHead param count, closed-loop grads, step=0 fallback, and checkpoint roundtrip."""
        # 1. Exact ViT-L/14 parameter count check
        m_large = CLIP_LORA_PURE(
            name="ViT-L/14",
            lora_r=8,
            lora_alpha=16.0,
            lora_type="fa_molr",
            molr_max_steps=3,
            fa_shallow_blocks=8,
            fa_shallow_groups=8,
            fa_deep_groups=0,
            label_smoothing=0.05,
            use_patch_mil=True,
            patch_mil_topk=16,
            patch_mil_attn_dim=16,
            tune_mode="lora",
            pretrained=False,
        )
        stats = m_large.parameter_summary()
        self.assertTrue(stats["use_patch_mil"])
        self.assertEqual(stats["patch_mil_topk"], 16)
        # FA-MoLR-v3 (1,186,273) + RG-MIL head (LN 1536 + fc1 12304 + fc2 16 + depth_w 1 + fc_patch 769 + fusion 1 = 14,627)
        self.assertEqual(stats["trainable"], 1_186_273 + 14_627)
        del m_large

        # 2. Gradient audit & closed-loop patch_map & step=0 fallback on ViT-Tiny-Test
        torch.manual_seed(42)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="fa_molr",
            molr_max_steps=3,
            fa_shallow_blocks=1,
            fa_shallow_groups=1,
            fa_deep_groups=0,
            label_smoothing=0.05,
            use_patch_mil=True,
            patch_mil_topk=8,
            patch_mil_attn_dim=8,
            patch_mil_aux_weight=0.2,
            tune_mode="lora",
            pretrained=False,
        )
        x = torch.randn(3, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 1.0])
        model.train()
        out = model(image=x, label=y, return_features=True, return_patch_map=True)
        self.assertIn("cls_logit", out)
        self.assertIn("patch_logit", out)
        self.assertIn("bce_patch", out["visual_loss"])
        self.assertIn("patch_map", out)
        n_patches = (224 // 32) ** 2  # ViT-Tiny-Test uses patch_size=32 -> 49 patches
        self.assertEqual(tuple(out["patch_map"]["patch_depth"].shape), (3, n_patches))
        self.assertEqual(tuple(out["patch_map"]["patch_logits"].shape), (3, n_patches))
        self.assertEqual(tuple(out["patch_map"]["topk_indices"].shape), (3, 8))

        out["backward_loss"].backward()
        missing_grads = []
        frozen_leaks = []
        for n, p in model.named_parameters():
            if p.requires_grad:
                if p.grad is None or not torch.isfinite(p.grad).all():
                    missing_grads.append(n)
            elif p.grad is not None:
                frozen_leaks.append(n)
        self.assertEqual(missing_grads, [])
        self.assertEqual(frozen_leaks, [])
        # Ensure depth_weight received non-zero gradient from closed-loop MIL supervision
        self.assertGreater(float(model.patch_mil_head.depth_weight.grad.abs().item()), 0.0)
        self.assertGreater(float(model.patch_mil_head.fusion_scale.grad.abs().item()), 0.0)

        # Ensure step=0 evaluation works cleanly without patch_depth
        model.eval()
        model.set_molr_inference_steps(0)
        with torch.no_grad():
            out_s0 = model(image=x, return_patch_map=True)
        self.assertTrue(torch.isfinite(out_s0["logit"]).all())
        self.assertNotIn("patch_depth", out_s0["patch_map"])
        model.set_molr_inference_steps(3)

        # 3. Checkpoint save -> verify -> strict reload roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_dir = tmp_dir / "imgs"
            img_dir.mkdir()
            rows = []
            for i in range(8):
                p = img_dir / f"img_{i}.png"
                arr = np.full((64, 64, 3), 50 + 20 * (i % 2), dtype=np.uint8)
                Image.fromarray(arr).save(p)
                rows.append(
                    {
                        "path": f"/pfx/img_{i}.png",
                        "label": i % 2,
                        "domain": "IMDL",
                        "mani_type": "real" if i % 2 == 0 else "splicing",
                    }
                )
            man_path = tmp_dir / "train.json"
            man_path.write_text(json.dumps(rows), encoding="utf-8")

            run_out = tmp_dir / "run_rgmil"
            cfg = TrainConfig(
                model_name="ViT-Tiny-Test",
                lora_r=4,
                lora_alpha=8.0,
                lora_type="fa_molr",
                molr_max_steps=3,
                fa_shallow_blocks=1,
                fa_shallow_groups=1,
                label_smoothing=0.05,
                use_patch_mil=True,
                patch_mil_topk=8,
                patch_mil_attn_dim=8,
                patch_mil_aux_weight=0.2,
                tune_mode="lora",
                pretrained=False,
                train_manifest=str(man_path),
                val_manifest=str(man_path),
                path_prefix_from="/pfx/",
                path_prefix_to=str(img_dir) + "/",
                epochs=1,
                batch_size=4,
                val_batch_size=4,
                lr=1e-3,
                min_lr=1e-4,
                num_workers=0,
                use_amp=False,
                output_dir=str(run_out),
                log_interval=0,
            )
            summary = run_training(cfg)
            self.assertEqual(summary["status"], "completed")
            ckpt_path = run_out / "checkpoint-last.pth"
            audit = verify_checkpoint(ckpt_path)
            self.assertTrue(audit["passed"])

            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt_path),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            self.assertTrue(reloaded.use_patch_mil)
            self.assertIsNotNone(reloaded.patch_mil_head)
            self.assertTrue(reloaded.molr_routing.collect_patch_depth)
            with torch.no_grad():
                logits = reloaded(x)["logit"]
            self.assertTrue(torch.isfinite(logits).all())

    def test_spectral_orth_regularizer_and_fa_molr_extraction(self):
        """Verify exp_orth adds zero trainable params/ckpt bloat, drives r_k up cleanly, and reloads strictly."""
        torch.manual_seed(42)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="fa_molr",
            molr_max_steps=3,
            fa_shallow_blocks=1,
            fa_shallow_groups=1,
            fa_deep_groups=0,
            label_smoothing=0.05,
            spectral_orth_weight=0.2,
            spectral_orth_k=8,
            tune_mode="lora",
            pretrained=False,
        )
        m_ref = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="fa_molr",
            molr_max_steps=3,
            fa_shallow_blocks=1,
            fa_shallow_groups=1,
            fa_deep_groups=0,
            label_smoothing=0.05,
            spectral_orth_weight=0.0,
            tune_mode="lora",
            pretrained=False,
        )
        # Zero extra trainable params & identical persistent state_dict keys!
        self.assertEqual(model.parameter_summary()["trainable"], m_ref.parameter_summary()["trainable"])
        self.assertEqual(set(model.state_dict().keys()), set(m_ref.state_dict().keys()))
        self.assertEqual(model.spectral_orth_reg.num_layers, 4)

        # Verify finite gradients at step 0 (when B=0) and reduction of subspace leakage over steps
        x = torch.randn(3, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 1.0])
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
        model.train()
        out0 = model(image=x, label=y)
        self.assertIn("orth_loss", out0["visual_loss"])
        leak0 = float(out0["visual_loss"]["orth_loss"].item())
        self.assertTrue(math.isfinite(leak0))
        out0["backward_loss"].backward()
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, msg=f"Missing grad on {n}")
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad on {n}")
            else:
                self.assertIsNone(p.grad, msg=f"Frozen leak on {n}")
        opt.step()

        # Run a few pure-orth steps to verify leakage drops monotonically
        for _ in range(15):
            opt.zero_grad()
            orth_l, _ = model.spectral_orth_reg(model._extract_lora_factor_pairs())
            orth_l.backward()
            opt.step()
        orth_after, stats_after = model.spectral_orth_reg(model._extract_lora_factor_pairs())
        self.assertLess(float(orth_after.item()), leak0)
        self.assertGreater(stats_after["r_R_est"], 0.90)

        # Verify extract_attention_deltas_from_sica_state extracts ALL layers (shallow shared + mid-deep FA-MoLR)
        pairs = extract_attention_deltas_from_sica_state(model.state_dict(), lora_alpha=8.0, lora_r=4)
        self.assertEqual(len(pairs), 4)

    def test_domain_pairwise_rank_and_orth_calib_training(self):
        """Verify exp_orth_calib: zero extra params, exact within-domain macro AUC-margin loss, and finite grads."""
        torch.manual_seed(11)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="fa_molr",
            molr_max_steps=3,
            fa_shallow_blocks=1,
            fa_shallow_groups=1,
            label_smoothing=0.05,
            spectral_orth_weight=0.10,
            spectral_orth_k=8,
            domain_rank_weight=0.20,
            domain_rank_margin=1.5,
            tune_mode="lora",
            pretrained=False,
        )
        # Exact mathematical check of _compute_domain_pairwise_rank_loss across 2 domains
        logits = torch.tensor([2.0, 0.0, 1.0, 1.0], requires_grad=True)
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        doms = torch.tensor([0, 0, 1, 1])
        # dom 0: softplus(1.5 - (2.0 - 0.0)) = softplus(-0.5)
        # dom 1: softplus(1.5 - (1.0 - 1.0)) = softplus(1.5)
        expected = 0.5 * (torch.nn.functional.softplus(torch.tensor(-0.5)) + torch.nn.functional.softplus(torch.tensor(1.5)))
        got = CLIP_LORA_PURE._compute_domain_pairwise_rank_loss(logits, labels, doms, margin=1.5)
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))

        # Full forward + backward gradient check
        x = torch.randn(4, 3, 224, 224)
        model.train()
        out = model(image=x, label=labels, domain_ids=doms)
        self.assertIn("rank_loss", out["visual_loss"])
        self.assertIn("orth_loss", out["visual_loss"])
        out["backward_loss"].backward()
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, msg=f"Missing grad on {n}")
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad on {n}")
            else:
                self.assertIsNone(p.grad, msg=f"Frozen leak on {n}")

    def test_multilayer_cls_rine_head_params_grads_and_roundtrip(self):
        """Verify exp_rine_cls: exact ViT-L/14 param count, all grads finite, layer weights sum to 1, and reload."""
        m_large = CLIP_LORA_PURE(
            name="ViT-L/14",
            lora_r=8,
            lora_alpha=16.0,
            lora_type="standard",
            label_smoothing=0.05,
            use_multilayer_cls=True,
            multilayer_cls_dropout=0.1,
            tune_mode="lora",
            pretrained=False,
        )
        stats = m_large.parameter_summary()
        self.assertTrue(stats["use_multilayer_cls"])
        # Standard SICA (1,180,417) + MultiLayerCLSHead (LN 1536 + gate_proj 18432 + logits 24 + scales 24 = 20,016)
        self.assertEqual(stats["trainable"], 1_180_417 + 20_016)
        del m_large

        torch.manual_seed(21)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="standard",
            label_smoothing=0.05,
            use_multilayer_cls=True,
            multilayer_cls_dropout=0.1,
            tune_mode="lora",
            pretrained=False,
        )
        x = torch.randn(3, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 1.0])
        model.train()
        out = model(image=x, label=y, return_features=True, return_layer_weights=True)
        self.assertIn("layer_weights", out)
        lw = out["layer_weights"]
        self.assertEqual(tuple(lw.shape), (3, 2))  # ViT-Tiny-Test has 2 blocks
        self.assertTrue(torch.allclose(lw.sum(dim=-1), torch.ones(3), atol=1e-5))

        out["backward_loss"].backward()
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, msg=f"Missing grad on {n}")
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad on {n}")
            else:
                self.assertIsNone(p.grad, msg=f"Frozen leak on {n}")
        # Ensure gate_proj received non-zero gradient from step 0 despite zero-init
        self.assertGreater(float(model.multilayer_cls_head.gate_proj.weight.grad.abs().sum().item()), 0.0)

        # Save -> verify -> reload -> output parity check
        model.eval()
        with torch.no_grad():
            expected_logit = model(image=x)["logit"]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "rine.pth"
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": 0,
                    "config": {
                        "model_name": "ViT-Tiny-Test",
                        "lora_r": 4,
                        "lora_alpha": 8.0,
                        "lora_type": "standard",
                        "use_multilayer_cls": True,
                        "multilayer_cls_dropout": 0.1,
                        "tune_mode": "lora",
                    },
                },
                ckpt,
            )
            audit = verify_checkpoint(ckpt)
            self.assertTrue(audit["passed"])
            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            self.assertTrue(reloaded.use_multilayer_cls)
            with torch.no_grad():
                got_logit = reloaded(image=x)["logit"]
            self.assertTrue(torch.allclose(expected_logit, got_logit, atol=1e-6))

    def test_hydra_lora_params_init_grads_diversity_and_reload(self):
        """Verify exp_hydra: exact ViT-L/14 param count, B=0 init identity, symmetry breaking, grads, strict reload."""
        m_large = CLIP_LORA_PURE(
            name="ViT-L/14",
            lora_r=8,
            lora_alpha=16.0,
            lora_type="hydra",
            hydra_experts=4,
            hydra_shallow_blocks=8,
            hydra_balance_weight=0.01,
            hydra_div_weight=0.05,
            label_smoothing=0.05,
            tune_mode="lora",
            pretrained=False,
        )
        stats = m_large.parameter_summary()
        self.assertEqual(stats["lora_type"], "hydra")
        self.assertEqual(stats["hydra_experts"], 4)
        self.assertEqual(stats["hydra_shallow_blocks"], 8)
        self.assertEqual(stats["trainable"], 2_851_649)
        self.assertEqual(stats["frozen"], 427_616_513)
        del m_large

        torch.manual_seed(33)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_r=4,
            lora_alpha=8.0,
            lora_type="hydra",
            hydra_experts=4,
            hydra_shallow_blocks=1,
            hydra_balance_weight=0.01,
            hydra_div_weight=0.05,
            label_smoothing=0.05,
            tune_mode="lora",
            pretrained=False,
        )
        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])

        # Verify B=0 init matches lora_disabled() identically
        model.eval()
        with torch.no_grad():
            p_en = model(x)["logit"]
            with model.lora_disabled():
                p_dis = model(x)["logit"]
        self.assertTrue(torch.allclose(p_en, p_dis, atol=1e-6))

        # Verify 2 optimizer steps: all grads finite, zero frozen leaks, and symmetry broken across experts
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
        model.train()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            out = model(image=x, label=y)
            self.assertIn("hydra_bal_loss", out["visual_loss"])
            self.assertIn("hydra_div_loss", out["visual_loss"])
            out["backward_loss"].backward()
            for n, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, msg=f"Step {step} missing grad on {n}")
                    self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Step {step} non-finite grad on {n}")
                else:
                    self.assertIsNone(p.grad, msg=f"Frozen leak on {n}")
            opt.step()

        # Verify experts broke symmetry (B_0 != B_1)
        hydra_branch = [lp for lp in model._lora_params if hasattr(lp, "B_experts")][0]
        b_all = hydra_branch.B_experts.detach().view(hydra_branch.out_features, 4, 4)
        self.assertFalse(torch.allclose(b_all[:, 0, :], b_all[:, 1, :], atol=1e-6))

        # Verify strict save -> verify -> reload -> output parity + eval gate collection
        model.eval()
        model.hydra_routing.collect_eval_gates = True
        with torch.no_grad():
            expected_logit = model(image=x)["logit"]
            eval_gates = model.hydra_routing.consume_eval_gates()
        self.assertEqual(tuple(eval_gates.shape), (1, 4, 4))  # 1 mid-deep block, B=4, E=4
        self.assertTrue(torch.allclose(eval_gates.sum(dim=-1), torch.ones(1, 4), atol=1e-5))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "hydra.pth"
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": 0,
                    "config": {
                        "model_name": "ViT-Tiny-Test",
                        "lora_r": 4,
                        "lora_alpha": 8.0,
                        "lora_type": "hydra",
                        "hydra_experts": 4,
                        "hydra_shallow_blocks": 1,
                        "hydra_balance_weight": 0.01,
                        "hydra_div_weight": 0.05,
                        "hydra_router_dropout": 0.1,
                        "tune_mode": "lora",
                    },
                },
                ckpt,
            )
            audit = verify_checkpoint(ckpt)
            self.assertTrue(audit["passed"])
            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            self.assertEqual(reloaded.lora_type, "hydra")
            with torch.no_grad():
                got_logit = reloaded(image=x)["logit"]
            self.assertTrue(torch.allclose(expected_logit, got_logit, atol=1e-6))

    def test_flat_lora_perturbation_and_eval_parity(self):
        from sica.models.lora import sample_flat_weight_perturbation
        from sica.models.sica_model import CLIP_LORA_PURE

        # 1. Exact filter-wise norm scaling check
        torch.manual_seed(0)
        w = torch.randn(12, 8)
        pert = sample_flat_weight_perturbation(w, rho=0.08)
        self.assertEqual(tuple(pert.shape), tuple(w.shape))
        self.assertTrue(
            torch.allclose(pert.norm(dim=1), 0.08 * w.norm(dim=1), atol=1e-5, rtol=1e-4)
        )
        self.assertFalse(pert.requires_grad)

        # 2. Training stochasticity vs exact eval determinism & zero-extra-param parity
        torch.manual_seed(7)
        base_m = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0, lora_type="standard", flat_rho=0.0, pretrained=False
        )
        flat_m = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0, lora_type="standard", flat_rho=0.08, pretrained=False
        )
        flat_m.load_state_dict(base_m.state_dict(), strict=True)
        self.assertEqual(
            flat_m.parameter_summary()["trainable"],
            base_m.parameter_summary()["trainable"],
        )

        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])

        # Eval mode: zero perturbation, exact parity with standard LoRA
        base_m.eval()
        flat_m.eval()
        with torch.no_grad():
            l_base = base_m(image=x)["logit"]
            l_flat1 = flat_m(image=x)["logit"]
            l_flat2 = flat_m(image=x)["logit"]
        self.assertTrue(torch.allclose(l_base, l_flat1, atol=1e-6))
        self.assertTrue(torch.equal(l_flat1, l_flat2))

        # Train mode: stochastic full-space perturbation changes logits across calls & yields valid grads
        flat_m.train()
        opt = torch.optim.AdamW([p for p in flat_m.parameters() if p.requires_grad], lr=1e-3)
        out1 = flat_m(image=x, label=y)
        out2 = flat_m(image=x, label=y)
        self.assertFalse(torch.allclose(out1["logit"].detach(), out2["logit"].detach(), atol=1e-5))
        opt.zero_grad(set_to_none=True)
        out2["backward_loss"].backward()
        for n, p in flat_m.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, msg=f"Missing grad on {n}")
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite grad on {n}")
            else:
                self.assertIsNone(p.grad, msg=f"Frozen leak on {n}")
        opt.step()

    def test_trainable_ema_and_flat_ema_training_smoke(self):
        from scripts.evaluate import load_model_from_checkpoint
        from scripts.verify_checkpoint import verify_checkpoint
        from sica.engine.ema import TrainableEMA
        from sica.engine.trainer import TrainConfig, run_training
        from sica.models.sica_model import CLIP_LORA_PURE

        # 1. TrainableEMA tracks ONLY trainable params, updates shadow, and restores raw weights cleanly
        torch.manual_seed(11)
        m = CLIP_LORA_PURE(
            name="ViT-Tiny-Test", lora_r=4, lora_alpha=8.0, lora_type="standard", flat_rho=0.08, pretrained=False
        )
        ema = TrainableEMA(m, decay=0.99, use_warmup=True)
        self.assertEqual(ema.num_tracked_elements, m.parameter_summary()["trainable"])

        orig_fc = m.fc.weight.detach().clone()
        with torch.no_grad():
            m.fc.weight.add_(1.0)
        mutated_fc = m.fc.weight.detach().clone()
        d1 = ema.update(m)
        self.assertAlmostEqual(d1, 2.0 / 11.0, places=6)

        with ema.average_parameters(m):
            expected_shadow = d1 * orig_fc + (1.0 - d1) * mutated_fc
            self.assertTrue(torch.allclose(m.fc.weight, expected_shadow, atol=1e-6))
        # Restored exactly to raw weights after context exit
        self.assertTrue(torch.allclose(m.fc.weight, mutated_fc, atol=1e-7))

        # 2. End-to-end training smoke test with flat_rho=0.08 + ema_decay=0.99
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "imgs"
            img_dir.mkdir()
            rows = []
            for i in range(8):
                im_path = img_dir / f"im_{i}.png"
                Image.new("RGB", (64, 64), color=(i * 25, 100, 255 - i * 25)).save(im_path)
                rows.append(
                    {
                        "path": str(im_path),
                        "label": i % 2,
                        "domain": "AIGC" if i < 4 else "Deepfake",
                        "primary_type": "Gan" if i < 4 else "FaceSwap",
                    }
                )
            man_path = tmp_path / "train.json"
            man_path.write_text(json.dumps(rows), encoding="utf-8")

            out_dir = tmp_path / "out_flat_ema"
            cfg = TrainConfig(
                model_name="ViT-Tiny-Test",
                lora_r=4,
                lora_alpha=8.0,
                lora_type="standard",
                label_smoothing=0.05,
                flat_rho=0.08,
                flat_prob=1.0,
                ema_decay=0.99,
                pretrained=False,
                train_manifest=str(man_path),
                val_manifest=str(man_path),
                epochs=1,
                batch_size=4,
                val_batch_size=4,
                num_workers=0,
                use_amp=False,
                output_dir=str(out_dir),
            )
            summary = run_training(cfg)
            self.assertEqual(summary["status"], "completed")
            self.assertIn("ema", summary["final_epoch"])
            self.assertGreater(summary["final_epoch"]["ema"]["num_updates"], 0)

            ckpt0 = out_dir / "checkpoint-0.pth"
            ckpt_last = out_dir / "checkpoint-last.pth"
            self.assertTrue(ckpt0.is_file())
            self.assertTrue(ckpt_last.is_file())
            p0 = torch.load(ckpt0, map_location="cpu", weights_only=False)
            plast = torch.load(ckpt_last, map_location="cpu", weights_only=False)
            self.assertTrue(p0["is_ema_weights"])
            self.assertFalse(plast["is_ema_weights"])
            self.assertIn("ema", p0)
            # Verify saved EMA model tensors genuinely match ema shadow and differ from raw weights
            self.assertTrue(
                torch.allclose(p0["model"]["fc.weight"].float(), p0["ema"]["shadow"]["fc.weight"].float(), atol=1e-6)
            )
            self.assertFalse(
                torch.allclose(p0["model"]["fc.weight"].float(), plast["model"]["fc.weight"].float(), atol=1e-7)
            )

            audit = verify_checkpoint(ckpt0)
            self.assertTrue(audit["passed"])
            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt0),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            self.assertEqual(reloaded.flat_rho, 0.0)

    def test_effort_svd_residual_subspace_end_to_end(self):
        from scripts.evaluate import load_model_from_checkpoint
        from scripts.verify_checkpoint import verify_checkpoint
        from sica.analysis.spectral import extract_attention_deltas_from_sica_state
        from sica.models.effort_svd import EffortSVDBlock
        from sica.models.sica_model import CLIP_LORA_PURE

        # 1. Rank-deficient weight (tail singular values == 0.0, mirroring CLIP Block 1 Q/K)
        torch.manual_seed(0)
        u_tmp = torch.randn(16, 8)
        v_tmp = torch.randn(8, 16)
        w_rank_def = u_tmp @ v_tmp  # rank <= 8 < 16 -> trailing 8 singular values are 0.0
        blk = EffortSVDBlock(w_rank_def, r_res=4, k_main=8, s_floor=0.05)
        self.assertTrue(torch.allclose(blk.delta_weight(), torch.zeros_like(w_rank_def), atol=1e-6))
        o0, k0 = blk.regularization_losses(w_rank_def)
        self.assertLess(float(o0.item()), 1e-5)
        self.assertLess(float(k0.item()), 1e-5)
        # Step-0 backward must yield non-zero finite grads on ALL U_res, S_res, Vh_res
        loss_rd = (blk.delta_weight() * torch.randn_like(w_rank_def)).sum()
        loss_rd.backward()
        for p_name, p in [("U_res", blk.U_res), ("S_res", blk.S_res), ("Vh_res", blk.Vh_res)]:
            self.assertIsNotNone(p.grad, msg=f"Missing Step-0 grad on {p_name}")
            self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite Step-0 grad on {p_name}")
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0, msg=f"Dead zero Step-0 grad on {p_name}")

        # 2. Full CLIP_LORA_PURE(lora_type='effort') identity, optimization, reload & spectral extraction
        torch.manual_seed(13)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_type="effort",
            effort_r=4,
            effort_k_main=16,
            effort_orth_weight=0.1,
            effort_ksv_weight=0.05,
            effort_s_floor=0.05,
            label_smoothing=0.05,
            pretrained=False,
        )
        summary = model.parameter_summary()
        self.assertEqual(summary["lora_type"], "effort")
        self.assertEqual(summary["effort_r"], 4)
        self.assertEqual(summary["effort_k_main"], 16)

        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        model.eval()
        with torch.no_grad():
            logit_eff0 = model(image=x)["logit"]
            with model.lora_disabled():
                logit_base = model(image=x)["logit"]
        self.assertTrue(torch.allclose(logit_eff0, logit_base, atol=1e-5))

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
        model.train()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            out = model(image=x, label=y)
            self.assertIn("effort_orth_loss", out["visual_loss"])
            self.assertIn("effort_ksv_loss", out["visual_loss"])
            out["backward_loss"].backward()
            for n, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, msg=f"Step {step} missing grad on {n}")
                    self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Step {step} non-finite grad on {n}")
                else:
                    self.assertIsNone(p.grad, msg=f"Frozen leak on {n}")
            opt.step()

        model.eval()
        with torch.no_grad():
            expected_logit = model(image=x)["logit"]

        # Verify offline spectral extraction works on effort state_dict
        pairs = extract_attention_deltas_from_sica_state(model.state_dict())
        self.assertEqual(len(pairs), 4)
        for _tag, w0, dw in pairs:
            self.assertEqual(tuple(w0.shape), tuple(dw.shape))
            self.assertGreater(float(dw.abs().sum().item()), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "effort.pth"
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": 0,
                    "config": {
                        "model_name": "ViT-Tiny-Test",
                        "lora_type": "effort",
                        "effort_r": 4,
                        "effort_k_main": 16,
                        "effort_orth_weight": 0.1,
                        "effort_ksv_weight": 0.05,
                        "effort_s_floor": 0.05,
                        "tune_mode": "lora",
                    },
                },
                ckpt,
            )
            audit = verify_checkpoint(ckpt)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["trainable_lora_plus_fc_elements"], summary["trainable"])
            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            self.assertEqual(reloaded.lora_type, "effort")
            with torch.no_grad():
                got_logit = reloaded(image=x)["logit"]
            self.assertTrue(torch.allclose(expected_logit, got_logit, atol=1e-6))

        # 3. Verify Hierarchical Spectral-Stiffness Effort (shallow vs deep k_main/s_floor/orth_w)
        hier_m = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_type="effort",
            effort_r=4,
            effort_k_main=20,
            effort_orth_weight=0.15,
            effort_ksv_weight=0.03,
            effort_s_floor=0.08,
            effort_shallow_blocks=1,
            effort_k_main_shallow=8,
            effort_s_floor_shallow=0.15,
            effort_orth_weight_shallow=0.03,
            pretrained=False,
        )
        self.assertEqual(hier_m.parameter_summary()["effort_shallow_blocks"], 1)
        shallow_eps = [lp for lp in hier_m._lora_params if lp.layer_id == 1]
        deep_eps = [lp for lp in hier_m._lora_params if lp.layer_id == 2]
        self.assertTrue(all(lp.k_main == 8 and abs(lp.effort_orth_weight - 0.03) < 1e-8 for lp in shallow_eps))
        self.assertTrue(all(lp.k_main == 20 and abs(lp.effort_orth_weight - 0.15) < 1e-8 for lp in deep_eps))
        hier_m.train()
        out_h = hier_m(image=x, label=y)
        out_h["backward_loss"].backward()
        for n, p in hier_m.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, msg=f"Missing hier grad on {n}")
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Non-finite hier grad on {n}")

    def test_spectral_effort_fa_molr_hybrid(self):
        """Verify Stage 1.3 Spectral-Effort FA-MoLR (Shallow Effort SVD + Deep Tail-SVD FA-MoLR + k-orth)."""
        torch.manual_seed(77)
        model = CLIP_LORA_PURE(
            name="ViT-Tiny-Test",
            lora_type="fa_molr",
            lora_r=4,
            lora_alpha=8.0,
            molr_max_steps=3,
            fa_shallow_blocks=1,
            fa_shallow_groups=1,
            fa_deep_groups=0,
            fa_shallow_effort=True,
            fa_deep_tail_svd_init=True,
            effort_r=4,
            effort_k_main=16,
            effort_orth_weight=0.10,
            effort_ksv_weight=0.02,
            effort_s_floor=0.10,
            spectral_orth_weight=0.15,
            spectral_orth_k=16,
            label_smoothing=0.05,
            pretrained=False,
        )
        summary = model.parameter_summary()
        self.assertTrue(summary["fa_shallow_effort"])
        self.assertTrue(summary["fa_deep_tail_svd_init"])
        self.assertEqual(summary["effort_r"], 4)
        self.assertEqual(summary["molr_max_steps"], 3)
        self.assertEqual(model.spectral_orth_reg.num_layers, 2)  # Only deep block (2 modules)

        # 1. Exact Step-0 zero delta on ALL layers (shallow Effort + deep FA-MoLR)
        deltas_0 = list(model.iter_attention_weights())
        self.assertEqual(len(deltas_0), 4)
        for tag, w0, dw in deltas_0:
            self.assertEqual(tuple(w0.shape), tuple(dw.shape))
            self.assertLess(float(dw.abs().max().item()), 1e-6, msg=f"Non-zero Step-0 delta on {tag}")

        # 2. Deep branch A starts strictly orthogonal to top-16 right singular subspace (leak_R ~ 0)
        _orth_l0, orth_s0 = model.spectral_orth_reg(model._extract_lora_factor_pairs())
        self.assertLess(orth_s0["leak_R"], 1e-5, msg=f"Tail-SVD A leaked into top-k: {orth_s0}")

        # 3. 2 training steps: both Effort losses AND Deep spectral_orth loss fire with finite grads
        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
        model.train()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            out = model(image=x, label=y)
            self.assertIn("effort_orth_loss", out["visual_loss"])
            self.assertIn("effort_ksv_loss", out["visual_loss"])
            self.assertIn("orth_loss", out["visual_loss"])
            out["backward_loss"].backward()
            for n, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, msg=f"Step {step} missing grad on {n}")
                    self.assertTrue(torch.isfinite(p.grad).all(), msg=f"Step {step} non-finite grad on {n}")
                else:
                    self.assertIsNone(p.grad, msg=f"Frozen leak on {n}")
            opt.step()
            model.update_molr_thresholds(distributed=False)

        # 4. Offline spectral extraction recovers all 4 attention deltas cleanly
        pairs = extract_attention_deltas_from_sica_state(model.state_dict(), lora_alpha=8.0, lora_r=4)
        self.assertEqual(len(pairs), 4)
        for _tag, w0, dw in pairs:
            self.assertEqual(tuple(w0.shape), tuple(dw.shape))
            self.assertGreater(float(dw.abs().sum().item()), 0.0)

        # 5. Elastic inference Step=0 & strict checkpoint reload parity
        model.eval()
        with torch.no_grad():
            expected_logit = model(image=x)["logit"]
        model.set_molr_inference_steps(0)
        with torch.no_grad():
            step0_logit = model(image=x)["logit"]
        self.assertTrue(torch.isfinite(step0_logit).all())
        model.set_molr_inference_steps(3)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "se_molr.pth"
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": 0,
                    "config": {
                        "model_name": "ViT-Tiny-Test",
                        "lora_type": "fa_molr",
                        "lora_r": 4,
                        "lora_alpha": 8.0,
                        "molr_max_steps": 3,
                        "fa_shallow_blocks": 1,
                        "fa_shallow_groups": 1,
                        "fa_deep_groups": 0,
                        "fa_shallow_effort": True,
                        "fa_deep_tail_svd_init": True,
                        "effort_r": 4,
                        "effort_k_main": 16,
                        "effort_orth_weight": 0.10,
                        "effort_ksv_weight": 0.02,
                        "effort_s_floor": 0.10,
                        "tune_mode": "lora",
                    },
                },
                ckpt,
            )
            audit = verify_checkpoint(ckpt)
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["trainable_lora_plus_fc_elements"], summary["trainable"])
            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(ckpt),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            with torch.no_grad():
                got_logit = reloaded(image=x)["logit"]
            self.assertTrue(torch.allclose(expected_logit, got_logit, atol=1e-6))

    def test_orthogonal_residual_swa_end_to_end(self):
        """Verify end-to-end single-trajectory OR-SWA + ID bias calibration + zero-overhead reload."""
        from sica.engine.residual_swa import fit_id_bias_offset

        # 1. Unit check fit_id_bias_offset recovers exact known negative skew
        rng = np.random.default_rng(7)
        y_syn = np.array([0] * 100 + [1] * 100)
        z_syn = np.concatenate([rng.normal(-2.5, 0.5, 100), rng.normal(+1.5, 0.5, 100)])
        db, info = fit_id_bias_offset(z_syn, y_syn)
        self.assertGreater(db, 0.2)
        self.assertLess(db, 0.9)
        self.assertGreaterEqual(info["id_calibrated"]["BACC"], info["id_raw"]["BACC"])

        # 2. Full 3-epoch synthetic training with Effort + OR-SWA
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_dir = tmp_dir / "imgs"
            img_dir.mkdir()
            entries = []
            for idx in range(8):
                lbl = idx % 2
                p = img_dir / f"img_{idx}.png"
                arr = np.full((32, 32, 3), 40 if lbl == 0 else 210, dtype=np.uint8)
                Image.fromarray(arr).save(p)
                entries.append(
                    {
                        "domain": "IMDL" if idx < 4 else "Doc",
                        "image": p.name,
                        "label": lbl,
                        "mani_type": None if lbl == 0 else "Generative",
                        "sub_mani_type": None if lbl == 0 else "sub",
                        "ori_dataset": "syn",
                        "path": str(p),
                    }
                )
            man = tmp_dir / "syn.json"
            man.write_text(json.dumps(entries), encoding="utf-8")
            out_dir = tmp_dir / "swa_run"

            cfg = TrainConfig(
                model_name="ViT-Tiny-Test",
                lora_type="effort",
                effort_r=4,
                effort_k_main=16,
                effort_orth_weight=0.05,
                effort_ksv_weight=0.02,
                effort_s_floor=0.15,
                residual_swa=True,
                residual_swa_start_epoch=1,
                residual_swa_end_epoch=-1,
                residual_swa_save_snapshots=True,
                label_smoothing=0.05,
                tune_mode="lora",
                pretrained=False,
                train_manifest=str(man),
                val_manifest=str(man),
                epochs=3,
                batch_size=4,
                val_batch_size=4,
                lr=5e-4,
                min_lr=5e-5,
                warmup_epochs=0.5,
                max_grad_norm=1.0,
                output_dir=str(out_dir),
                seed=42,
                num_workers=0,
                use_amp=False,
            )
            summary = run_training(cfg)
            self.assertEqual(summary["status"], "completed")
            self.assertIsNotNone(summary["orswa"])
            self.assertEqual(summary["orswa"]["num_snapshots"], 2)
            self.assertEqual(summary["orswa"]["epochs"], [1, 2])

            # Check lightweight per-epoch trainable snapshots
            for ep in (0, 1, 2):
                snap = out_dir / "epoch_deltas" / f"epoch_{ep}.pt"
                self.assertTrue(snap.is_file(), msg=f"Missing snapshot {snap}")
                payload = torch.load(snap, map_location="cpu", weights_only=False)
                self.assertEqual(payload["epoch"], ep)
                self.assertIn("fc.weight", payload["trainable_params"])

            # Check merged zero-overhead OR-SWA checkpoint loads cleanly via evaluate.py loader
            orswa_ckpt = out_dir / "checkpoint-orswa.pth"
            self.assertTrue(orswa_ckpt.is_file())
            audit = verify_checkpoint(orswa_ckpt)
            self.assertTrue(audit["passed"])

            reloaded = load_model_from_checkpoint(
                checkpoint_path=str(orswa_ckpt),
                model_name="",
                lora_r=None,
                lora_alpha=None,
                lora_qkv="",
                lora_apply_out_proj=None,
                tune_mode="",
                clip_weight_path="",
                clip_cache_dir="",
                pretrained=False,
                device=torch.device("cpu"),
            )
            self.assertEqual(reloaded.tune_mode, "fft")
            x = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                out = reloaded(image=x)
            self.assertTrue(torch.isfinite(out["logit"]).all())
            self.assertTrue(torch.isfinite(out["pred_label"]).all())


if __name__ == "__main__":
    unittest.main()
