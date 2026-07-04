"""ViT-S/16 dual encoder backbone with attention-rollout explainability.

This module provides a lightweight ViT-Small/16 alternative to the ViT-B/16
backbone defined in ``ml.model``. ViT-S/16 has ~22M parameters (vs ~86M for
ViT-B/16), making it significantly faster to train and deploy while retaining
competitive representation quality for SAR ↔ Optical retrieval.

Key components
--------------
* **ViTSEncoder** — single-modality ViT-S/16 encoder (timm) + ProjectionHead.
* **ViTSDualEncoder** — dual encoder wrapper mirroring the ``DualEncoder``
  interface in ``ml.model`` (same ``forward``, ``encode_sar``,
  ``encode_optical``, ``set_freeze_schedule``, ``update_momentum_encoders``).
* **AttentionRollout** — interpretability tool that aggregates multi-layer
  attention maps into a single saliency heatmap for any input image.
* **create_vit_model** — factory helper that instantiates a ``ViTSDualEncoder``,
  optionally loads a checkpoint, and places the model on the target device.

Architecture notes
------------------
* ViT-S/16: 12 transformer blocks, 6 attention heads, feature dim = 384.
* ``timm.create_model('vit_small_patch16_224', ...)`` handles ``in_chans``
  adaptation automatically (weight averaging for 1-channel SAR input).
* The ``ProjectionHead`` imported from ``ml.model`` maps 384-d features to
  the shared embedding space (default 256-d) with L2 normalisation.

Usage
-----
::

    from ml.vit_backbone import create_vit_model, AttentionRollout

    model = create_vit_model(emb_dim=256, device="cuda")
    sar_emb, opt_emb = model(sar_batch, optical_batch)

    # Explainability
    rollout = AttentionRollout(model.sar_encoder)
    heatmap = rollout(sar_batch[0:1])
    rollout.visualize(sar_batch[0], heatmap, "attention_map.png")
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from loguru import logger

# Import ProjectionHead from the existing model module — DO NOT modify model.py
from ml.model import ProjectionHead


# ---------------------------------------------------------------------------
# ViT-S/16 constants
# ---------------------------------------------------------------------------

_VIT_SMALL_FEAT_DIM: int = 384       # ViT-S/16 feature dimension
_VIT_SMALL_NUM_BLOCKS: int = 12      # total transformer blocks in ViT-S/16
_VIT_SMALL_NUM_HEADS: int = 6        # attention heads per block
_VIT_SMALL_PATCH_SIZE: int = 16      # patch size
_VIT_SMALL_IMAGE_SIZE: int = 224     # expected input resolution
_PATCH_GRID: int = _VIT_SMALL_IMAGE_SIZE // _VIT_SMALL_PATCH_SIZE  # 14


# ---------------------------------------------------------------------------
# Single-modality ViT-S/16 encoder
# ---------------------------------------------------------------------------


class ViTSEncoder(nn.Module):
    """Single-modality ViT-S/16 encoder with a trainable ProjectionHead.

    Uses ``timm.create_model('vit_small_patch16_224', ...)`` as the backbone,
    followed by a two-layer MLP projection head (imported from ``ml.model``)
    that maps the 384-d features to a shared embedding space.

    Args:
        in_channels: Number of input channels (1 for SAR, 3 for Optical).
        emb_dim:     Output embedding dimension (default 256).
        pretrained:  Whether to load ImageNet-pretrained weights (default True).
    """

    def __init__(
        self,
        in_channels: int = 3,
        emb_dim: int = 256,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "timm is required for the ViT-S/16 backbone. "
                "Install it with: pip install timm"
            ) from exc

        # ViT-S/16 backbone — timm handles in_chans adaptation automatically.
        # When in_chans=1, timm averages the pretrained 3-channel patch-embed
        # weights along the channel axis to produce a 1-channel kernel.
        self.backbone = timm.create_model(
            "vit_small_patch16_224",
            pretrained=pretrained,
            num_classes=0,              # remove classifier → outputs (B, 384)
            in_chans=in_channels,
        )

        # Verify expected feature dimension
        feat_dim = self.backbone.num_features  # should be 384 for ViT-S/16
        assert feat_dim == _VIT_SMALL_FEAT_DIM, (
            f"Expected ViT-S/16 feature dim {_VIT_SMALL_FEAT_DIM}, "
            f"got {feat_dim}."
        )

        # Two-layer MLP projection: 384 → emb_dim (L2-normalized output)
        self.projection = ProjectionHead(in_dim=feat_dim, out_dim=emb_dim)

        logger.debug(
            f"ViTSEncoder created (in_channels={in_channels}, "
            f"feat_dim={feat_dim}, emb_dim={emb_dim}, "
            f"pretrained={pretrained})."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: backbone features → projection → L2-normalised embeddings.

        Args:
            x: Input tensor of shape ``(B, in_channels, 224, 224)``.

        Returns:
            L2-normalized embeddings of shape ``(B, emb_dim)``.
        """
        features = self.backbone(x)          # (B, 384)
        return self.projection(features)     # (B, emb_dim), L2-normalised


# ---------------------------------------------------------------------------
# Dual encoder wrapper (ViT-S/16)
# ---------------------------------------------------------------------------


class ViTSDualEncoder(nn.Module):
    """Dual-encoder for cross-modal SAR ↔ Optical contrastive learning using ViT-S/16.

    This class mirrors the interface of ``ml.model.DualEncoder`` so it can be
    used as a drop-in replacement in the training pipeline.  It maintains
    separate ViT-S/16 encoders for each modality (SAR: 1-ch, Optical: 3-ch).

    Unlike ``DualEncoder``, this wrapper does **not** use momentum encoders —
    ViT-S/16 is lightweight enough that MoCo-style EMA is unnecessary.  The
    ``update_momentum_encoders()`` method is a no-op for API compatibility.

    Freeze schedule
    ---------------
    * **Epochs 0–4:** the patch-embedding layer and the first 6 transformer
      blocks (``blocks[0:6]``) are frozen.  Only the last 6 blocks and the
      projection head are trainable.
    * **Epoch 5+:** all parameters are unfrozen for full fine-tuning.

    Args:
        emb_dim:    Shared embedding dimension (default 256).
        pretrained: Whether to load ImageNet-pretrained backbone weights.
    """

    def __init__(
        self,
        emb_dim: int = 256,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim

        logger.info(f"Building SAR ViT-S/16 encoder (1-ch, emb_dim={emb_dim})…")
        self.sar_encoder = ViTSEncoder(
            in_channels=1, emb_dim=emb_dim, pretrained=pretrained
        )

        logger.info(f"Building Optical ViT-S/16 encoder (3-ch, emb_dim={emb_dim})…")
        self.optical_encoder = ViTSEncoder(
            in_channels=3, emb_dim=emb_dim, pretrained=pretrained
        )

        # Track whether the early layers are currently frozen
        self._frozen = False

        logger.info(
            f"ViTSDualEncoder ready (emb_dim={emb_dim}, "
            f"params={sum(p.numel() for p in self.parameters()) / 1e6:.1f}M)."
        )

    # ------------------------------------------------------------------
    # Internal helpers for freezing / unfreezing
    # ------------------------------------------------------------------

    def _all_online_encoders(self) -> list[ViTSEncoder]:
        """Return a list of all online (non-momentum) encoders."""
        return [self.sar_encoder, self.optical_encoder]

    def _freeze_early_layers(self, frozen: bool) -> None:
        """Freeze or unfreeze patch embeddings and the first 6 transformer blocks.

        Args:
            frozen: If True, set ``requires_grad = False``; otherwise True.
        """
        for enc in self._all_online_encoders():
            backbone = enc.backbone

            # 1. Patch embedding layer (conv projection + position embeddings)
            if hasattr(backbone, "patch_embed"):
                for param in backbone.patch_embed.parameters():
                    param.requires_grad = not frozen

            # cls_token and pos_embed are nn.Parameter, not inside a sub-module
            if hasattr(backbone, "cls_token") and backbone.cls_token is not None:
                backbone.cls_token.requires_grad = not frozen
            if hasattr(backbone, "pos_embed") and backbone.pos_embed is not None:
                backbone.pos_embed.requires_grad = not frozen

            # 2. First 6 transformer blocks (half the network)
            blocks = backbone.blocks  # nn.Sequential of Block modules
            num_frozen_blocks = min(6, len(blocks))
            for block in blocks[:num_frozen_blocks]:
                for param in block.parameters():
                    param.requires_grad = not frozen

        self._frozen = frozen

    # ------------------------------------------------------------------
    # Public interface (mirrors DualEncoder)
    # ------------------------------------------------------------------

    def set_freeze_schedule(self, epoch: int) -> None:
        """Apply the layer-freezing schedule based on the current epoch.

        * **Epochs 0–4:** patch embed + first 6 transformer blocks frozen.
        * **Epoch 5+:** all layers unfrozen for full fine-tuning.

        Args:
            epoch: Current training epoch (0-indexed).
        """
        if epoch < 5:
            if not self._frozen:
                self._freeze_early_layers(frozen=True)
                logger.debug(
                    f"Epoch {epoch}: patch_embed + blocks[0:6] frozen."
                )
        else:
            if self._frozen:
                self._freeze_early_layers(frozen=False)
                logger.debug(f"Epoch {epoch}: all layers unfrozen.")

    def update_momentum_encoders(self) -> None:
        """No-op — ViTSDualEncoder does not use momentum encoders.

        This method exists purely for interface compatibility with
        ``ml.model.DualEncoder``.
        """
        pass  # intentional no-op

    def encode_sar(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of SAR images.

        Args:
            x: SAR tensor of shape ``(B, 1, 224, 224)``.

        Returns:
            L2-normalized embeddings of shape ``(B, emb_dim)``.
        """
        return self.sar_encoder(x)

    def encode_optical(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of Optical images.

        Args:
            x: Optical tensor of shape ``(B, 3, 224, 224)``.

        Returns:
            L2-normalized embeddings of shape ``(B, emb_dim)``.
        """
        return self.optical_encoder(x)

    def forward(
        self, sar: torch.Tensor, optical: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a paired batch of SAR and Optical images.

        Args:
            sar:     SAR tensor of shape ``(B, 1, 224, 224)``.
            optical: Optical tensor of shape ``(B, 3, 224, 224)``.

        Returns:
            Tuple of ``(sar_emb, optical_emb)`` — both shape ``(B, emb_dim)``,
            L2-normalized.
        """
        return self.encode_sar(sar), self.encode_optical(optical)


# ---------------------------------------------------------------------------
# Attention Rollout — explainability / interpretability
# ---------------------------------------------------------------------------


class AttentionRollout:
    """Compute attention rollout heatmaps for ViT-based encoders.

    Attention rollout aggregates attention weight matrices across all
    transformer layers by iterative matrix multiplication.  The result is a
    single attention map from the ``[CLS]`` token to every spatial patch,
    revealing *which image regions the model attends to*.

    Algorithm
    ---------
    1. Register forward hooks on every ``Attention`` module to capture the
       raw attention weight matrices ``(B, num_heads, seq_len, seq_len)``.
    2. For each layer, average across heads → ``(B, seq_len, seq_len)``.
    3. Add an identity matrix (residual connection) and re-normalise rows.
    4. Multiply attention matrices across layers (rollout):
       ``R = A_L · A_{L-1} · … · A_1``.
    5. Extract the ``[CLS]`` token's attention to spatial patches: row 0,
       columns 1: → reshape to ``(patch_grid, patch_grid)``.
    6. Upsample to ``(224, 224)`` for overlay visualisation.

    Args:
        encoder: A ``ViTSEncoder`` (or any timm ViT model) to analyse.

    Example::

        rollout = AttentionRollout(model.sar_encoder)
        heatmap = rollout(sar_image_batch[0:1])         # (224, 224)
        rollout.visualize(sar_image_batch[0], heatmap, "rollout.png")
        rollout.remove_hooks()  # clean up when done
    """

    def __init__(self, encoder: ViTSEncoder) -> None:
        self.encoder = encoder
        self._attention_maps: List[torch.Tensor] = []
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

        # Resolve the underlying timm ViT backbone
        backbone = encoder.backbone if hasattr(encoder, "backbone") else encoder

        # Register forward hooks on every Attention sub-module.
        # timm's ``Attention`` stores ``attn_weights`` in ``self.attn_drop``
        # but the cleanest approach is to hook ``Attention.forward`` and
        # capture the softmax output via a wrapper.
        for block in backbone.blocks:
            attn_module = block.attn
            hook = attn_module.register_forward_hook(self._hook_fn)
            self._hooks.append(hook)

        # Ensure timm attention modules output attention weights.
        # timm ViTs have ``attn.fused_attn`` — we disable it so the
        # attention matrix is computed explicitly and accessible.
        for block in backbone.blocks:
            if hasattr(block.attn, "fused_attn"):
                block.attn.fused_attn = False

    def _hook_fn(
        self,
        module: nn.Module,
        input: tuple,
        output: torch.Tensor,
    ) -> None:
        """Forward hook that captures attention weights from timm Attention.

        timm's ``Attention.forward`` returns ``x`` when ``fused_attn=False``,
        but internally computes ``attn = (q @ k.transpose(-2, -1)) * scale``
        then ``attn = attn.softmax(dim=-1)``.  We recompute the attention
        weights from the module's stored ``q``, ``k`` to keep the hook
        non-intrusive.
        """
        # Re-derive attention weights from the module's input
        # The input to Attention.forward is (x,) of shape (B, N, C)
        x_in = input[0]  # (B, seq_len, embed_dim)
        B, N, C = x_in.shape

        # Access qkv projection
        qkv = module.qkv(x_in)  # (B, N, 3 * num_heads * head_dim)
        num_heads = module.num_heads
        head_dim = C // num_heads

        qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)  # each: (B, num_heads, N, head_dim)

        scale = head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale   # (B, num_heads, N, N)
        attn = attn.softmax(dim=-1)                 # (B, num_heads, N, N)

        self._attention_maps.append(attn.detach().cpu())

    @torch.no_grad()
    def __call__(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Compute the attention rollout heatmap for a single input.

        Args:
            input_tensor: Image tensor of shape ``(1, C, 224, 224)`` or
                          ``(C, 224, 224)`` (will be unsqueezed).

        Returns:
            Attention rollout heatmap of shape ``(224, 224)`` with values
            in [0, 1], indicating relative attention intensity per pixel.
        """
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        assert input_tensor.shape[0] == 1, (
            "AttentionRollout expects a single image (batch size 1)."
        )

        # Clear any previously captured attention maps
        self._attention_maps.clear()

        # Forward pass through the encoder to trigger hooks
        device = next(self.encoder.parameters()).device
        self.encoder.eval()
        _ = self.encoder(input_tensor.to(device))

        # --- Rollout computation ---
        # Each attention map is (1, num_heads, seq_len, seq_len)
        # seq_len = 1 (CLS) + 14*14 (patches) = 197

        # Start with identity matrix (represents the initial "self-attention")
        num_tokens = self._attention_maps[0].shape[-1]
        rollout = torch.eye(num_tokens, dtype=torch.float32)  # (N, N)

        for attn in self._attention_maps:
            # Average across heads: (1, num_heads, N, N) → (N, N)
            attn_avg = attn.squeeze(0).mean(dim=0)  # (N, N)

            # Add identity matrix for residual connection and re-normalise
            attn_avg = attn_avg + torch.eye(num_tokens, dtype=attn_avg.dtype)
            attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)

            # Accumulate via matrix multiplication
            rollout = attn_avg @ rollout  # (N, N)

        # Extract CLS token's attention to spatial patches (skip CLS itself)
        # rollout[0, :] is the CLS token's aggregated attention over all tokens
        cls_attention = rollout[0, 1:]  # (num_patches,) = (196,)

        # Reshape to 2D patch grid and normalise to [0, 1]
        heatmap = cls_attention.reshape(_PATCH_GRID, _PATCH_GRID)  # (14, 14)
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        # Upsample to full image resolution (224, 224) via bilinear interpolation
        heatmap = heatmap.unsqueeze(0).unsqueeze(0)  # (1, 1, 14, 14)
        heatmap = F.interpolate(
            heatmap,
            size=(_VIT_SMALL_IMAGE_SIZE, _VIT_SMALL_IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        heatmap = heatmap.squeeze()  # (224, 224)

        return heatmap

    def visualize(
        self,
        image_tensor: torch.Tensor,
        rollout_map: torch.Tensor,
        save_path: str,
    ) -> None:
        """Save a side-by-side visualisation: original image | attention heatmap overlay.

        Args:
            image_tensor: Original image tensor of shape ``(C, H, W)`` with
                          values in [0, 1] or arbitrary range (auto-normalised).
            rollout_map:  Attention rollout heatmap from ``__call__``, shape
                          ``(H, W)`` with values in [0, 1].
            save_path:    Output file path (e.g. ``"attention.png"``).
        """
        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend for saving
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            logger.warning(
                "matplotlib is required for AttentionRollout.visualize(). "
                "Install it with: pip install matplotlib"
            )
            return

        # Convert image tensor to numpy HWC format
        img = image_tensor.detach().cpu()
        if img.dim() == 3:
            # (C, H, W) → (H, W, C)
            img = img.permute(1, 2, 0)
        img = img.numpy().astype(np.float32)

        # Auto-normalise to [0, 1] for display
        img_min, img_max = img.min(), img.max()
        if img_max - img_min > 1e-6:
            img = (img - img_min) / (img_max - img_min)

        # For single-channel images, squeeze to 2D for grayscale display
        if img.shape[-1] == 1:
            img = img.squeeze(-1)

        heatmap = rollout_map.detach().cpu().numpy()

        # Create side-by-side figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Left: original image
        if img.ndim == 2:
            axes[0].imshow(img, cmap="gray")
        else:
            axes[0].imshow(img)
        axes[0].set_title("Original Image", fontsize=13)
        axes[0].axis("off")

        # Right: attention heatmap overlay on original image
        if img.ndim == 2:
            axes[1].imshow(img, cmap="gray")
        else:
            axes[1].imshow(img)
        overlay = axes[1].imshow(
            heatmap,
            cmap="jet",
            alpha=0.5,       # semi-transparent overlay
            vmin=0.0,
            vmax=1.0,
        )
        axes[1].set_title("Attention Rollout Overlay", fontsize=13)
        axes[1].axis("off")

        # Colour bar for the heatmap
        cbar = fig.colorbar(overlay, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label("Attention Intensity", fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Attention rollout visualisation saved to {save_path}")

    def remove_hooks(self) -> None:
        """Remove all registered forward hooks and clean up captured data.

        Always call this method when you are done with the ``AttentionRollout``
        instance to avoid memory leaks from lingering hook references.
        """
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._attention_maps.clear()
        logger.debug("AttentionRollout hooks removed and data cleared.")

    def __del__(self) -> None:
        """Destructor — automatically clean up hooks on garbage collection."""
        self.remove_hooks()


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def create_vit_model(
    emb_dim: int = 256,
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
) -> ViTSDualEncoder:
    """Create a ViTSDualEncoder, optionally loading a saved checkpoint.

    This factory mirrors the pattern in ``ml.model_factory.create_model`` and
    can be used as a standalone entry-point for the ViT-S/16 backbone.

    Args:
        emb_dim:         Shared embedding dimension (default 256).
        checkpoint_path: Optional path to a saved ``best_model.pt`` checkpoint.
                         The checkpoint may contain either a raw ``state_dict``
                         or a dict with a ``"model_state_dict"`` key.
        device:          Target device string (default: auto-detect CUDA/CPU).

    Returns:
        A ``ViTSDualEncoder`` on the specified device, in eval mode.

    Example::

        model = create_vit_model(emb_dim=256, device="cuda")
        sar_emb, opt_emb = model(sar_batch, optical_batch)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(
        f"Creating ViTSDualEncoder (emb_dim={emb_dim}, device={device})…"
    )
    model = ViTSDualEncoder(emb_dim=emb_dim, pretrained=True)

    # Load checkpoint if provided
    if checkpoint_path is not None:
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            logger.warning(f"Missing keys ({len(missing)}): {missing[:5]}…")
        if unexpected:
            logger.warning(
                f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}…"
            )
        logger.info("Checkpoint loaded successfully.")

    model = model.to(device)
    model.eval()
    return model
