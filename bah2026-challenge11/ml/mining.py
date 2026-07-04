"""Hard negative mining strategies for contrastive learning.

This module provides pluggable mining strategies that control *which* in-batch
negatives receive extra weight during the InfoNCE loss computation.  The design
wraps — but never modifies — the existing ``InfoNCELoss`` in ``ml/loss.py``.

Mining Strategies
-----------------
* **RandomMining** — Baseline.  All negatives are treated equally (uniform
  weight = 1).  Equivalent to the vanilla InfoNCE loss.
* **SemiHardMining** — For each anchor *i* with positive similarity
  ``s_pos = sim[i, i]``, semi-hard negatives satisfy
  ``s_pos > s_neg > s_pos - margin``.  These are "close but not yet
  violations" and provide the most informative gradient signal without
  causing collapse.  Semi-hard negatives are up-weighted by 2×.
* **HardMining** — Selects the top-K hardest negatives (highest similarity
  to the anchor, excluding the positive) and up-weights them by 3×.  This is
  aggressive and can cause embedding collapse if used alone — combine with
  warm-up or anneal the weight over training.

``MinedContrastiveLoss`` is the main entry-point.  Its ``forward()`` signature
is identical to ``InfoNCELoss.forward()`` so it can be swapped in
transparently.

Example::

    from ml.mining import get_mining_loss

    loss_fn = get_mining_loss("semi_hard", temperature=0.07, margin=0.2)
    loss, acc = loss_fn(sar_emb, optical_emb)  # same API as InfoNCELoss
    print(loss_fn.last_mining_stats)
"""

from __future__ import annotations

import abc
from typing import Dict, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class MiningStrategy(abc.ABC):
    """Abstract base class that defines the interface for all mining strategies.

    Every concrete strategy receives the *raw* cosine-similarity matrix
    (before temperature scaling) and a label vector, and returns a dictionary
    containing:

    * ``"weights"`` — a ``(B, B)`` tensor of per-element weights for the
      similarity matrix.  A weight of 1.0 means "treat normally"; values > 1
      up-weight that negative in the loss.
    * ``"pct_hard"`` — float, the fraction of total negatives classified as
      "hard" (or semi-hard) by this strategy.
    * ``"avg_hard_neg_sim"`` — float, average cosine similarity of the
      hard/semi-hard negatives selected.  ``0.0`` when no hard negatives.

    Sub-classes implement :meth:`mine`.
    """

    @abc.abstractmethod
    def mine(
        self,
        sim_matrix: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, object]:
        """Return mining information for the given similarity matrix.

        Args:
            sim_matrix: Raw cosine-similarity matrix of shape ``(B, B)``.
                        **Not** temperature-scaled.  Diagonal entries
                        ``sim_matrix[i, i]`` correspond to positive pairs.
            labels:     Ground-truth label indices of shape ``(B,)`` — for
                        standard contrastive learning this is simply
                        ``torch.arange(B)``.

        Returns:
            A dict with at least the keys ``"weights"``, ``"pct_hard"``,
            and ``"avg_hard_neg_sim"``.
        """
        ...


# ---------------------------------------------------------------------------
# RandomMining (baseline — no mining)
# ---------------------------------------------------------------------------

class RandomMining(MiningStrategy):
    """Baseline mining strategy: all negatives are treated equally.

    Returns a uniform weight matrix (all ones), meaning every negative
    contributes equally to the loss — identical to vanilla InfoNCE.
    """

    def mine(
        self,
        sim_matrix: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, object]:
        """Return uniform weights (no mining).

        Args:
            sim_matrix: Cosine-similarity matrix ``(B, B)``.
            labels:     Label indices ``(B,)``.

        Returns:
            ``{"weights": ones(B,B), "pct_hard": 0.0,
              "avg_hard_neg_sim": 0.0}``
        """
        B = sim_matrix.size(0)
        weights = torch.ones_like(sim_matrix)  # (B, B) — all 1s

        logger.debug(
            "[RandomMining] No mining applied — 0% hard negatives "
            "(batch_size={})",
            B,
        )

        return {
            "weights": weights,
            "pct_hard": 0.0,
            "avg_hard_neg_sim": 0.0,
        }


# ---------------------------------------------------------------------------
# SemiHardMining
# ---------------------------------------------------------------------------

class SemiHardMining(MiningStrategy):
    """Semi-hard negative mining strategy.

    For each anchor *i*, the positive similarity is ``s_pos = sim[i, i]``.
    A negative *j* (j ≠ i) is **semi-hard** when:

        ``s_pos  >  sim[i, j]  >  s_pos − margin``

    These negatives are "close but haven't yet exceeded" the positive
    similarity, which makes them the most informative training signal
    according to the FaceNet paper (Schroff et al., 2015).

    Semi-hard negatives are up-weighted by **2×** in the loss.  If *no*
    semi-hard negative exists for a given anchor (all negatives are either
    easy or hard violations), we fall back to the single hardest negative
    (highest similarity that is still less than the positive).

    Args:
        margin: The margin below the positive similarity within which a
                negative is considered "semi-hard".  Default ``0.2``.
    """

    def __init__(self, margin: float = 0.2) -> None:
        self.margin = margin

    def mine(
        self,
        sim_matrix: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, object]:
        """Identify semi-hard negatives and return up-weighted matrix.

        Algorithm
        ---------
        1. Extract positive similarities from the diagonal.
        2. Build a Boolean mask for off-diagonal (negative) entries.
        3. For each row, mark negatives where
           ``s_pos > s_neg > s_pos − margin``.
        4. If a row has zero semi-hard negatives, select the single hardest
           negative (max similarity among negatives).
        5. Build a weight matrix: 1.0 everywhere, 2.0 on semi-hard slots.

        Args:
            sim_matrix: Cosine-similarity matrix ``(B, B)``, *not* scaled.
            labels:     Label indices ``(B,)``.

        Returns:
            Dict with ``"weights"``, ``"pct_hard"``, ``"avg_hard_neg_sim"``.
        """
        B = sim_matrix.size(0)
        device = sim_matrix.device

        with torch.no_grad():
            # --- Positive similarities: diagonal of the sim matrix ----------
            # Shape: (B, 1) for broadcasting
            pos_sim = sim_matrix.diag().unsqueeze(1)  # (B, 1)

            # --- Negative mask: everything off the diagonal -----------------
            neg_mask = ~torch.eye(B, dtype=torch.bool, device=device)  # (B, B)

            # --- Semi-hard condition: s_pos > s_neg > s_pos - margin --------
            lower_bound = pos_sim - self.margin  # (B, 1)
            semi_hard_mask = (
                neg_mask
                & (sim_matrix < pos_sim)      # stricter than positive
                & (sim_matrix > lower_bound)  # but within margin
            )  # (B, B)

            # --- Fallback: rows with no semi-hard → pick hardest negative ---
            has_semi_hard = semi_hard_mask.any(dim=1)  # (B,)

            if not has_semi_hard.all():
                # For rows without semi-hard negatives, find the hardest neg
                neg_sim_masked = sim_matrix.clone()
                neg_sim_masked[~neg_mask] = -float("inf")  # ignore positives
                hardest_idx = neg_sim_masked.argmax(dim=1)  # (B,)

                # Build fallback mask for rows that need it
                fallback_rows = (~has_semi_hard).nonzero(as_tuple=True)[0]
                fallback_cols = hardest_idx[fallback_rows]
                semi_hard_mask[fallback_rows, fallback_cols] = True

            # --- Build weight matrix: 2× for semi-hard, 1× elsewhere -------
            weights = torch.ones_like(sim_matrix)
            weights[semi_hard_mask] = 2.0

            # --- Statistics -------------------------------------------------
            total_negatives = B * (B - 1)
            n_hard = semi_hard_mask.sum().item()
            pct_hard = (n_hard / total_negatives) * 100.0 if total_negatives > 0 else 0.0

            hard_neg_sims = sim_matrix[semi_hard_mask]
            avg_hard_neg_sim = (
                hard_neg_sims.mean().item() if hard_neg_sims.numel() > 0 else 0.0
            )

        logger.debug(
            "[SemiHardMining] margin={:.2f} | semi-hard negatives: "
            "{}/{} ({:.1f}%) | avg hard-neg sim: {:.4f}",
            self.margin,
            int(n_hard),
            total_negatives,
            pct_hard,
            avg_hard_neg_sim,
        )

        return {
            "weights": weights,
            "pct_hard": pct_hard,
            "avg_hard_neg_sim": avg_hard_neg_sim,
        }


# ---------------------------------------------------------------------------
# HardMining
# ---------------------------------------------------------------------------

class HardMining(MiningStrategy):
    """Pure hard negative mining strategy.

    For each anchor, selects the top-K hardest negatives — those with the
    **highest** cosine similarity to the anchor that are *not* the positive
    pair — and up-weights them by **3×**.

    .. warning::

        Pure hard mining is aggressive.  Without safeguards (learning-rate
        warm-up, gradient clipping, temperature annealing) it can cause
        embedding collapse where all embeddings converge to a single point.
        Prefer :class:`SemiHardMining` for most training runs.

    K is computed as ``max(1, int(0.25 * (B − 1)))``, i.e. the hardest 25 %
    of negatives per anchor.
    """

    def mine(
        self,
        sim_matrix: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, object]:
        """Select top-K hardest negatives and return 3× up-weighted matrix.

        Args:
            sim_matrix: Cosine-similarity matrix ``(B, B)``, *not* scaled.
            labels:     Label indices ``(B,)``.

        Returns:
            Dict with ``"weights"``, ``"pct_hard"``, ``"avg_hard_neg_sim"``.
        """
        B = sim_matrix.size(0)
        device = sim_matrix.device
        K = max(1, int(0.25 * (B - 1)))

        with torch.no_grad():
            # --- Negative mask: off-diagonal entries only -------------------
            neg_mask = ~torch.eye(B, dtype=torch.bool, device=device)

            # Copy sim matrix and suppress positives so topk picks negatives
            neg_sim = sim_matrix.clone()
            neg_sim[~neg_mask] = -float("inf")

            # Top-K hardest negatives per row
            _, hard_indices = neg_sim.topk(K, dim=1)  # (B, K)

            # Build weight matrix
            weights = torch.ones_like(sim_matrix)
            weights.scatter_(1, hard_indices, 3.0)

            # --- Statistics -------------------------------------------------
            total_negatives = B * (B - 1)
            n_hard = B * K
            pct_hard = (n_hard / total_negatives) * 100.0 if total_negatives > 0 else 0.0

            # Gather hard negative similarities for stats
            hard_neg_sims = sim_matrix.gather(1, hard_indices)  # (B, K)
            avg_hard_neg_sim = hard_neg_sims.mean().item()

        logger.debug(
            "[HardMining] K={} per anchor | hard negatives: "
            "{}/{} ({:.1f}%) | avg hard-neg sim: {:.4f}",
            K,
            n_hard,
            total_negatives,
            pct_hard,
            avg_hard_neg_sim,
        )

        return {
            "weights": weights,
            "pct_hard": pct_hard,
            "avg_hard_neg_sim": avg_hard_neg_sim,
        }


# ---------------------------------------------------------------------------
# MinedContrastiveLoss — drop-in replacement for InfoNCELoss
# ---------------------------------------------------------------------------

_STRATEGY_REGISTRY: Dict[str, type] = {
    "random": RandomMining,
    "semi_hard": SemiHardMining,
    "hard": HardMining,
}


class MinedContrastiveLoss(nn.Module):
    """Symmetric InfoNCE loss with pluggable hard-negative mining.

    This is a **drop-in replacement** for
    :class:`~ml.loss.InfoNCELoss`.  Its ``forward()`` method accepts the
    same ``(sar_emb, optical_emb)`` arguments and returns the same
    ``(loss, accuracy)`` tuple.

    Internally the loss computation proceeds as:

    1. Compute the raw cosine-similarity matrix ``S = sar_emb @ opt_emb.T``.
    2. Run the selected :class:`MiningStrategy` on ``S`` to obtain a
       per-element weight matrix ``W``.
    3. Scale by temperature: ``logits = S / τ``.
    4. Compute weighted symmetric cross-entropy:
       ``L = ½ · [CE(logits * W, labels) + CE((logits * W)ᵀ, labels)]``.
    5. Compute top-1 retrieval accuracy (unweighted logits).

    Mining statistics from the last ``forward()`` call are stored in
    :attr:`last_mining_stats`.

    Args:
        temperature: Softmax temperature τ (default ``0.07``).
        mining:      Mining strategy name — one of ``"random"``,
                     ``"semi_hard"``, or ``"hard"``.
        margin:      Margin for semi-hard mining (ignored by other
                     strategies).  Default ``0.2``.

    Attributes:
        last_mining_stats (dict): Statistics from the most recent forward
            pass.  Keys: ``pct_hard_negatives``, ``avg_pos_sim``,
            ``avg_neg_sim``, ``avg_hard_neg_sim``.

    Example::

        loss_fn = MinedContrastiveLoss(temperature=0.07, mining="semi_hard")
        loss, acc = loss_fn(sar_emb, optical_emb)
        print(loss_fn.last_mining_stats)
    """

    def __init__(
        self,
        temperature: float = 0.07,
        mining: Literal["random", "semi_hard", "hard"] = "random",
        margin: float = 0.2,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.margin = margin

        # Instantiate the selected mining strategy
        if mining not in _STRATEGY_REGISTRY:
            raise ValueError(
                f"Unknown mining strategy '{mining}'. "
                f"Choose from {list(_STRATEGY_REGISTRY.keys())}."
            )
        if mining == "semi_hard":
            self.strategy: MiningStrategy = SemiHardMining(margin=margin)
        else:
            self.strategy = _STRATEGY_REGISTRY[mining]()

        self._mining_name = mining

        # Publicly-accessible mining statistics from the last forward pass.
        self.last_mining_stats: Dict[str, float] = {
            "pct_hard_negatives": 0.0,
            "avg_pos_sim": 0.0,
            "avg_neg_sim": 0.0,
            "avg_hard_neg_sim": 0.0,
        }

        logger.debug(
            "[MinedContrastiveLoss] Initialised with strategy='{}', "
            "temperature={}, margin={}",
            mining,
            temperature,
            margin,
        )

    # ------------------------------------------------------------------
    # Weighted cross-entropy helper
    # ------------------------------------------------------------------

    @staticmethod
    def _weighted_cross_entropy(
        logits: torch.Tensor,
        weights: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy with per-element logit weighting.

        Multiplies the logits element-wise by ``weights`` before computing
        ``F.cross_entropy``.  This has the effect of *amplifying* logits for
        hard/semi-hard negatives so they receive a larger share of the
        softmax probability mass and therefore a larger gradient.

        Args:
            logits:  Similarity matrix / temperature, shape ``(B, B)``.
            weights: Per-element weight matrix, shape ``(B, B)``.
            labels:  Ground-truth indices, shape ``(B,)``.

        Returns:
            Scalar loss tensor.
        """
        weighted_logits = logits * weights
        return F.cross_entropy(weighted_logits, labels)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        sar_emb: torch.Tensor,
        optical_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Compute symmetric mined InfoNCE loss.

        This method is a **drop-in replacement** for
        ``InfoNCELoss.forward()``.

        Args:
            sar_emb:     L2-normalised SAR embeddings, shape ``(B, D)``.
            optical_emb: L2-normalised Optical embeddings, shape ``(B, D)``.

        Returns:
            ``(loss, accuracy)`` where *loss* is a differentiable scalar
            tensor and *accuracy* is the average of SAR→Optical and
            Optical→SAR top-1 retrieval accuracy (a plain ``float``).
        """
        B = sar_emb.size(0)
        device = sar_emb.device

        # --- 1. Raw cosine-similarity matrix (B, B) ----------------------
        # Embeddings are expected to be L2-normalised, so dot product
        # equals cosine similarity.
        sim = torch.mm(sar_emb, optical_emb.t())  # (B, B), values in [-1, 1]

        # --- 2. Mining — compute weights on the *raw* similarities -------
        labels = torch.arange(B, device=device)
        mine_info = self.strategy.mine(sim, labels)
        weights: torch.Tensor = mine_info["weights"]  # (B, B)

        # --- 3. Temperature-scaled logits --------------------------------
        logits = sim / self.temperature  # (B, B)

        # --- 4. Weighted symmetric cross-entropy -------------------------
        loss_s2o = self._weighted_cross_entropy(logits, weights, labels)
        loss_o2s = self._weighted_cross_entropy(logits.t(), weights.t(), labels)
        loss = 0.5 * (loss_s2o + loss_o2s)

        # --- 5. Top-1 retrieval accuracy (unweighted) --------------------
        with torch.no_grad():
            acc_s2o = (logits.argmax(dim=1) == labels).float().mean().item()
            acc_o2s = (logits.t().argmax(dim=1) == labels).float().mean().item()
            accuracy = 0.5 * (acc_s2o + acc_o2s)

        # --- 6. Collect mining statistics --------------------------------
        with torch.no_grad():
            neg_mask = ~torch.eye(B, dtype=torch.bool, device=device)
            avg_pos_sim = sim.diag().mean().item()
            avg_neg_sim = sim[neg_mask].mean().item() if B > 1 else 0.0

        self.last_mining_stats = {
            "pct_hard_negatives": mine_info["pct_hard"],
            "avg_pos_sim": avg_pos_sim,
            "avg_neg_sim": avg_neg_sim,
            "avg_hard_neg_sim": mine_info["avg_hard_neg_sim"],
        }

        logger.debug(
            "[MinedContrastiveLoss] strategy={} | loss={:.4f} | acc={:.2%} | "
            "pos_sim={:.4f} | neg_sim={:.4f} | hard%={:.1f}%",
            self._mining_name,
            loss.item(),
            accuracy,
            avg_pos_sim,
            avg_neg_sim,
            mine_info["pct_hard"],
        )

        return loss, accuracy


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def get_mining_loss(
    mining_strategy: Literal["random", "semi_hard", "hard"] = "random",
    temperature: float = 0.07,
    margin: float = 0.2,
) -> MinedContrastiveLoss:
    """Create a :class:`MinedContrastiveLoss` with the given configuration.

    This is the recommended entry-point for constructing a mining-aware loss.

    Args:
        mining_strategy: One of ``"random"`` (baseline, no mining),
            ``"semi_hard"`` (semi-hard negatives within margin), or
            ``"hard"`` (top-K hardest negatives).
        temperature: Softmax temperature τ.
        margin: Semi-hard mining margin (only used when
            ``mining_strategy="semi_hard"``).

    Returns:
        A configured :class:`MinedContrastiveLoss` instance.

    Example::

        loss_fn = get_mining_loss("semi_hard", temperature=0.05, margin=0.15)
        loss, acc = loss_fn(sar_emb, optical_emb)
    """
    return MinedContrastiveLoss(
        temperature=temperature,
        mining=mining_strategy,
        margin=margin,
    )
