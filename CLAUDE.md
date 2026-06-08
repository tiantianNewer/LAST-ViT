# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Train LAST-ViT on ImageNet (8 GPUs)
python cls_pretrain/lazy_train.py

# Evaluate a checkpoint (1 GPU)
python cls_pretrain/lazy_train.py \
    --config-file cls_pretrain/conf.py \
    --num-gpus 1 \
    --eval-only \
    train.init_checkpoint=/path/to/ViT_190k.pth \
    dataloader.test.dataset.root=/path/to/imagenet/val

# Evaluate patch-bbox hit ratio
python visualization/evaluate_patch_hit.py \
    --checkpoint ViT_190k.pth \
    --imagenet-root /path/to/imagenet \
    --batch-size 32

# Visualize patch score distribution (Figure 2a style)
python visualization/visualize_patch_score_distribution.py \
    --model-kind lastvit \
    --checkpoint ViT_190k.pth \
    --imagenet-val-dir /path/to/imagenet/val \
    --label-dir /path/to/labels \
    --mask-cache-dir /path/to/cache \
    --output-plot dist.png \
    --output-json dist.json

# Visualize token selection patterns
python visualization/visualize_token_selection.py \
    --checkpoint ViT_190k.pth \
    --num-samples 500 \
    --output-dir ./visualize
```

## Dependencies

- torch 2.1.2+cu118, torchvision 0.16.2+cu118
- **detectron2** must be installed separately from source (not on PyPI)
- Full list in `cls_pretrain/requirements.txt`

## Architecture

### Project Structure

- **`cls_pretrain/`** — ImageNet classification training and evaluation

  - `conf.py`: Detectron2 LazyConfig defining model, dataloader (ImageNetValFolder), optimizer, and LR schedule. Contains the `dense_vit` class.
  - `lazy_train.py`: Entry point using Detectron2's training engine (AMPTrainer/SimpleTrainer, DDP, checkpointing, evaluation hooks).
- **`visualization/`** — Analysis tools from the paper

  - `patch_score.py`: `DenseViT` model wrapper exposing patch tokens and cosine-similarity patch scores. Used by `evaluate_patch_hit.py`.
  - `evaluate_patch_hit.py`: Evaluates whether the highest-scoring patch falls inside the ground-truth bounding box.
  - `imagenet_dataloader.py`: `ImageNetValDataset` with XML bbox annotation parsing, single-object filtering, and optional SAM2 mask loading.
  - `visualize_patch_score_distribution.py`: Foreground/background patch-score distributions using SAM2-refined masks. Contains a standalone `LASTAggregator` module implementing the frequency-domain selection.
  - `visualize_token_selection.py`: Token selection frequency analysis across different k values, with heatmap and mask-overlay visualization.

### LAST-ViT Core Mechanism

The core method is defined in `dense_vit.forward()` (`cls_pretrain/conf.py:215-239`):

1. Run standard ViT encoder
2. Detach patch tokens, apply FFT along the hidden dimension
3. Multiply by a Gaussian kernel in frequency domain (low-pass filter)
4. Inverse FFT → compute stability score: `patch_tokens / |low_pass - patch_tokens|`
5. `topk(diff, k=1)` picks the patch with the highest stability score
6. The selected patch replaces the CLS token for classification

Key design: `k=1` selects a single patch per image; the Gaussian kernel sigma equals `sqrt(hidden_dim)` (e.g., `sqrt(768)`).

### Key Config Parameters (`conf.py`)

- Model: ViT-B/16
- Optimizer: AdamW
- LR schedule: Cosine with 1% warmup
- Batch size:  train 128/ test 32(per GPU)
- Image size: 224×224, patch size: 16
