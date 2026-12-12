# SICA Reproduction (`arXiv:2602.06676`)

Faithful, self-contained PyTorch reproduction of:

> **Can We Build a Monolithic Model for Fake Image Detection? SICA: Semantic-Induced Constrained Adaptation for Unified-Yet-Discriminative Artifact Feature Space Reconstruction**  
> Bo Du, Xiaochen Ma, Xuekang Zhu, Zhe Yang, Chaoqun Niu, Chenfan Qu, Mingqi Fang, Zhenming Wang, Jingjing Liu, Jian Liu, Ji-Zhe Zhou (ICML 2026)

## Implemented Paper Experiments

| Paper Section | Experiment | Entry Point / Config |
|---|---|---|
| **Sec. 4.2 & 5.1 / App. E.1** | SICA Unified Training (`CLIP ViT-L/14` frozen + Attention LoRA `r=8, α=16`, AdamW, Cosine `1e-4→1e-5`, 10 epochs, global batch 96, BCE loss) | `scripts/train.py`, `configs/sica_vit_l14_4gpu.yaml`, `configs/sica_vit_l14_1gpu.yaml` |
| **Extension (Plan A)** | **State-Looped LoRA** (`lora_type=loop`, `T=3` recurrent bottleneck refinement inside $r$-dim LoRA subspace with frozen $W_0$) | `configs/sica_loop_vit_l14_4gpu.yaml`, `configs/sica_loop_vit_l14_1gpu.yaml` |
| **Extension (Plan A+)** | **Gated Looped LoRA** (`lora_type=gated_loop`, input- & step-adaptive sigmoid gating $g^{(t)} \in (0,1)^r$ over recurrent bottleneck steps) | `configs/sica_gated_loop_vit_l14_4gpu.yaml`, `configs/sica_gated_loop_vit_l14_1gpu.yaml` |
| **Extension (Plan B)** | **Weight-Tied Layer-Looped LoRA** (`lora_type=layer_loop`, `G=4` stage-shared LoRA bases with lightweight per-layer $s_l \in \mathbb{R}^r$ scaling; **6× fewer trainable params**) | `configs/sica_layer_loop_vit_l14_4gpu.yaml`, `configs/sica_layer_loop_vit_l14_1gpu.yaml` |
| **Extension (MoLR)** | **Mixture of Latent Recursions** (`lora_type=molr`, token-wise adaptive stopping in rank-$r$ space with per-adapter balanced thresholds) | `configs/sica_molr_vit_l14_4gpu.yaml`, `configs/sica_molr_vit_l14_1gpu.yaml` |
| **Sec. 5.2 (Tables 2, 6–8)** | Full ID & 4-Domain OOD Evaluation (both **Paper Macro-over-Types** & **Direct Split Micro/Macro** protocols for ACC / AUC / AP / F1) | `scripts/evaluate.py`, `scripts/aggregate_metrics.py`, `scripts/run_eval_all.sh` |
| **Sec. 4.3 (Eq. 2–8, Fig. 5)** | SVD Spectral Analysis of $\Delta W$ vs $W_0$ (Outside Energy Ratio $r_k^L, r_k^R$ & Cosine Similarity $\text{sim}_k^L, \text{sim}_k^R$ for SICA vs FFT) | `scripts/spectral_analysis.py` |
| **Sec. 5.3 (Table 3, Fig. 7)** | Feature Space Reconstruction Analysis: Single-Domain (SD), Leave-One-Domain-Out (LODO), and Unified comparison | `configs/sica_sd_template.yaml`, `configs/sica_lodo_template.yaml`, `scripts/run_sd_lodo.sh` |
| **Sec. 5.4 (Fig. 8, Table 4)** | LoRA Rank Ablation (`r ∈ {2..512}`) & Backbone Ablation (`CLIP ViT-L/14`, `CLIP RN50`, `DINOv2`, `SigLIP`, `ResNet-50`) | `scripts/run_ablation_rank.sh`, `--model-name` / `--lora-r` |
| **Sec. 5.6 (Fig. 10)** | Post-Processing Robustness (2,500 real + 2,500 fake; Gaussian Blur, Gaussian Noise, JPEG Compression, Resize) | `scripts/eval_robustness.py` |
| **Audit & Preflight** | Offline weight check, gradient flow audit, peak VRAM check & checkpoint SHA-256 verification | `scripts/run_preflight.py`, `scripts/verify_checkpoint.py` |

## Architecture Fidelity

- Self-contained OpenAI CLIP backbone (`sica/models/clip_backbone.py`) loading local `.pt` weights **strictly offline** (zero dependency on external `clip` package).
- Exact `CLIP_LORA_PURE` parameter naming via `torch.nn.utils.parametrize` (`in_proj_weight` + `out_proj.weight` across all 24 visual attention blocks), 100% state-dict compatible with ForensicHub and the official `SICA_OpenMMSec` checkpoints:
  - `ViT-L/14` (`r=8, α=16`): **428,796,930** total / **1,180,417** trainable / **427,616,513** frozen parameters (48 LoRA modules + linear head `fc`).
- Strict evaluation data-integrity policy: unreadable/corrupted images are **never** substituted during evaluation and are logged deterministically to `*.skipped.json`.
- The MoLR adapter has its own implementation in `sica/models/molr.py`. Its spectral report measures the depth-zero $BA$ component because the complete routed update depends on each input.

## Quick Start

1. **Configure local environment variables** (never commit `env.sh`):
   ```bash
   cp env.sh.example env.sh
   # Edit OPENMMSEC_ROOT, PATH_PREFIX_FROM/TO, and CLIP_CACHE_DIR
   source env.sh
   ```

2. **Run preflight check** (verify offline weights, gradient flow, and VRAM):
   ```bash
   python scripts/run_preflight.py --batch-size 24
   ```

3. **Train SICA** (global batch = 96):
   ```bash
   # 4-GPU DDP (4 x 24 x accum 1 = 96)
   bash scripts/run_train_4gpu.sh configs/sica_vit_l14_4gpu.yaml

   # Single-GPU equivalent (1 x 24 x accum 4 = 96)
   bash scripts/run_train_1gpu.sh configs/sica_vit_l14_1gpu.yaml
   ```

4. **Evaluate on ID + 4 OOD Domains**:
   ```bash
   bash scripts/run_eval_all.sh outputs/sica_vit_l14_r8_4gpu/checkpoint-last.pth outputs/eval_sica_r8
   ```

   Train MoLR with its matched single-GPU or 4-GPU config. Evaluation reads the trained depth and thresholds from the checkpoint. `--molr-inference-steps` caps evaluation depth for compute comparisons.

   ```bash
   bash scripts/run_train_4gpu.sh configs/sica_molr_vit_l14_4gpu.yaml
   python scripts/evaluate.py --checkpoint outputs/sica_molr_vit_l14_r8_t2_4gpu/checkpoint-best.pth \
     --manifest "$MANIFEST_DIR/id_test.json" --output-dir outputs/eval_molr --molr-inference-steps 1
   ```

5. **Run SVD Spectral Analysis (Sec. 4.3)** & **Robustness Suite (Sec. 5.6)**:
   ```bash
   python scripts/spectral_analysis.py \
     --sica-ckpt outputs/sica_vit_l14_r8_4gpu/checkpoint-last.pth \
     --out-dir outputs/spectral_sica

   python scripts/eval_robustness.py \
     --checkpoint outputs/sica_vit_l14_r8_4gpu/checkpoint-last.pth \
     --manifest "$MANIFEST_DIR/total_ood_test.json" \
     --output-dir outputs/robustness_sica
   ```

## MoLR adapters

The adapter implements token-wise stopping, a shared latent transformation and router, sinusoidal step encodings, and per-adapter threshold balancing. The default maximum depth is 2 and the threshold update rate is 0.001. For ViT-L/14 at rank 8, the latent transformation and router add 3,456 trainable parameters across 48 adapters.

Thresholds start at zero and update once per optimizer step using accumulated microbatches. DDP sums routing counts across ranks before updating each adapter threshold. Checkpoints include thresholds, and the run log records routing summaries.

```bash
python scripts/run_preflight.py --lora-type molr --molr-max-steps 2 --batch-size 24
bash scripts/run_train_4gpu.sh configs/sica_molr_vit_l14_4gpu.yaml
# Single-GPU configuration uses four gradient accumulation steps.
bash scripts/run_train_1gpu.sh configs/sica_molr_vit_l14_1gpu.yaml
```

Evaluation restores MoLR settings from the checkpoint. The optional `--molr-inference-steps` flag caps evaluation depth between zero and the trained maximum. Spectral analysis reports the depth-zero `B @ A` component because the complete routed update depends on the input.

## Local Unit Tests

Run the full offline test suite (no dataset or pretrained weights required):

```bash
python -m unittest discover -s tests -v
```
