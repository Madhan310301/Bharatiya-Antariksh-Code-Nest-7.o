"""Production FastAPI inference server for cross-modal satellite image retrieval.

Serves three endpoints:
  - POST /retrieve  — upload a SAR or Optical .tif, retrieve top-K from the
                       opposite modality gallery via FAISS inner-product search.
  - GET  /health    — liveness / readiness probe.
  - GET  /metrics   — latest evaluation metrics from the training pipeline.

Environment variables:
  CHECKPOINT_PATH  Path to the model checkpoint       (default: ml/checkpoints/best_model.pt)
  DATA_DIR         Path to dataset root (s1/, s2/)     (default: A:/ISRO - Hackathon/SatBridge/Dataset - New/spring)
  BACKBONE         Model backbone type                 (default: vit)
  EMB_DIM          Embedding dimensionality            (default: 256)

Usage::

    uvicorn ml.server:app --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from PIL import Image as PILImage
from pydantic import BaseModel, Field
from torchvision import transforms

from ml.dataset import (
    IMAGE_SIZE,
    OPTICAL_MEAN,
    OPTICAL_STD,
    SAR_MEAN,
    SAR_STD,
    SAROpticalPairDataset,
    _load_optical_image,
    _load_sar_image,
)
from ml.model_factory import create_model

# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------

CHECKPOINT_PATH: str = os.environ.get(
    "CHECKPOINT_PATH", "ml/checkpoints/best_model.pt"
)
DATA_DIR: str = os.environ.get("DATA_DIR", "A:/ISRO - Hackathon/SatBridge/Dataset - New/spring")
BACKBONE: str = os.environ.get("BACKBONE", "vit")
EMB_DIM: int = int(os.environ.get("EMB_DIM", "256"))

# Rate-limit configuration (requests per minute)
RATE_LIMIT_RPM: int = 30

# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------


class RetrievalResult(BaseModel):
    """A single retrieval result with rank, filename, similarity score, and thumbnail."""

    rank: int = Field(..., ge=1, description="1-indexed rank in the result list.")
    filename: str = Field(..., description="Filename of the retrieved gallery image.")
    score: float = Field(..., description="Cosine similarity score (inner product).")
    thumbnail_base64: str = Field(
        ..., description="Base64-encoded PNG thumbnail (128×128) of the retrieved image."
    )


class RetrievalResponse(BaseModel):
    """Response envelope for the /retrieve endpoint."""

    query_file: str = Field(..., description="Name of the uploaded query file.")
    modality: str = Field(..., description="Modality of the query image ('sar' or 'optical').")
    results: list[RetrievalResult] = Field(
        ..., description="Ranked retrieval results from the opposite modality."
    )
    inference_time_ms: float = Field(
        ..., description="Total inference + search time in milliseconds."
    )


class SearchRequest(BaseModel):
    image_b64: str = Field(..., description="Base64-encoded image string.")
    modality: str = Field(..., description="Modality of query: 'sar' or 'optical'.")
    top_k: int = Field(5, ge=1, le=100, description="Number of results.")


class SearchResult(BaseModel):
    rank: int = Field(..., description="Rank of retrieved result.")
    pair_id: str = Field(..., description="Unique ID of pair.")
    similarity: float = Field(..., description="Cosine similarity score.")
    supabase_url: Optional[str] = Field(None, description="Image URL or base64 data URL.")
    lat: Optional[float] = Field(None, description="Latitude.")
    lon: Optional[float] = Field(None, description="Longitude.")
    season: Optional[str] = Field(None, description="Season metadata.")
    bbox: Optional[list[float]] = Field(None, description="Bounding box.")


class SearchResponse(BaseModel):
    query_modality: str = Field(..., description="Query modality.")
    results: list[SearchResult] = Field(..., description="Search results.")
    inference_time_ms: float = Field(..., description="Inference time.")


class GallerySize(BaseModel):
    """Number of images stored in each modality gallery."""

    sar: int = 0
    optical: int = 0


class HealthResponse(BaseModel):
    """Response for the /health endpoint."""

    status: str = Field(..., description="'healthy' or 'degraded'.")
    model_loaded: bool = Field(..., description="Whether the model was loaded successfully.")
    embed_dim: int = Field(..., description="Embedding dimensionality.")
    gallery_size: GallerySize = Field(..., description="Number of images per gallery.")
    device: str = Field(..., description="Compute device (cpu / cuda).")
    backbone: str = Field(..., description="Model backbone type.")


class MetricsResponse(BaseModel):
    """Response for the /metrics endpoint."""

    recall_at_1: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    map: float = Field(0.0, alias="map")
    mrr: float = 0.0
    last_updated: str = ""


# ---------------------------------------------------------------------------
# Module-level globals (populated once at startup)
# ---------------------------------------------------------------------------

# Model and device
_model: Optional[torch.nn.Module] = None
_device: str = "cpu"
_model_loaded: bool = False

# FAISS indices — read-only after startup
_faiss_sar_index: Optional[faiss.IndexFlatIP] = None
_faiss_optical_index: Optional[faiss.IndexFlatIP] = None

# Gallery metadata
_sar_filenames: list[str] = []
_optical_filenames: list[str] = []
_sar_tensors: list[torch.Tensor] = []     # raw tensors for thumbnail generation
_optical_tensors: list[torch.Tensor] = []  # raw tensors for thumbnail generation

# Thread lock for model inference (model is NOT thread-safe)
_inference_lock = threading.Lock()

# Simple sliding-window rate limiter
_rate_limiter_timestamps: list[float] = []
_rate_limiter_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Preprocessing transforms (no augmentation — inference only)
# ---------------------------------------------------------------------------


def _build_sar_inference_transform() -> transforms.Compose:
    """Build the SAR transform pipeline for inference (no augmentation)."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.Normalize(mean=SAR_MEAN, std=SAR_STD),
        ]
    )


def _build_optical_inference_transform() -> transforms.Compose:
    """Build the Optical transform pipeline for inference (no augmentation)."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.Normalize(mean=OPTICAL_MEAN, std=OPTICAL_STD),
        ]
    )


_sar_transform = _build_sar_inference_transform()
_optical_transform = _build_optical_inference_transform()

# ---------------------------------------------------------------------------
# Thumbnail helpers
# ---------------------------------------------------------------------------


def _tensor_to_thumbnail_base64(
    tensor: torch.Tensor,
    modality: str,
    size: tuple[int, int] = (128, 128),
) -> str:
    """Convert a normalized image tensor back to a base64-encoded PNG thumbnail.

    The tensor is first denormalized using the modality-specific mean/std,
    clamped to [0, 1], converted to a PIL Image, resized, and encoded.

    Args:
        tensor:   Image tensor of shape (C, H, W), already normalized.
        modality: 'sar' or 'optical' — determines denormalization constants.
        size:     Output thumbnail size in pixels (W, H).

    Returns:
        Base64-encoded PNG string.
    """
    img = tensor.clone().detach().cpu().float()

    # Denormalize
    if modality == "sar":
        mean = torch.tensor(SAR_MEAN).view(-1, 1, 1)
        std = torch.tensor(SAR_STD).view(-1, 1, 1)
    else:
        mean = torch.tensor(OPTICAL_MEAN).view(-1, 1, 1)
        std = torch.tensor(OPTICAL_STD).view(-1, 1, 1)

    img = img * std + mean
    img = img.clamp(0.0, 1.0)

    # Convert to PIL
    if img.shape[0] == 1:
        # Grayscale SAR
        arr = (img.squeeze(0).numpy() * 255).astype(np.uint8)
        pil_img = PILImage.fromarray(arr, mode="L")
    else:
        # RGB Optical
        arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pil_img = PILImage.fromarray(arr, mode="RGB")

    pil_img = pil_img.resize(size, PILImage.LANCZOS)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


def _check_rate_limit() -> bool:
    """Check whether the current request is within the rate limit.

    Uses a sliding window of RATE_LIMIT_RPM requests per 60-second window.

    Returns:
        True if the request is allowed, False if rate-limited.
    """
    now = time.monotonic()
    window = 60.0  # seconds

    with _rate_limiter_lock:
        # Purge timestamps older than the window
        _rate_limiter_timestamps[:] = [
            ts for ts in _rate_limiter_timestamps if now - ts < window
        ]
        if len(_rate_limiter_timestamps) >= RATE_LIMIT_RPM:
            return False
        _rate_limiter_timestamps.append(now)
        return True


# ---------------------------------------------------------------------------
# Gallery encoding (runs once at startup)
# ---------------------------------------------------------------------------


def _encode_gallery() -> None:
    """Encode the entire test-split gallery into FAISS indices.

    This function:
    1. Loads the test split of the SAROpticalPairDataset.
    2. Iterates through all pairs, encoding SAR and Optical images.
    3. Stores embeddings in two FAISS IndexFlatIP indices.
    4. Keeps raw tensors for thumbnail generation.

    All results are stored in module-level globals.
    """
    global _faiss_sar_index, _faiss_optical_index
    global _sar_filenames, _optical_filenames
    global _sar_tensors, _optical_tensors

    logger.info(f"Loading gallery from {DATA_DIR} (test split)…")
    dataset = SAROpticalPairDataset(root_dir=DATA_DIR, split="test")
    n = len(dataset)

    if n == 0:
        logger.warning("Gallery is empty — no test-split pairs found.")
        _faiss_sar_index = faiss.IndexFlatIP(EMB_DIM)
        _faiss_optical_index = faiss.IndexFlatIP(EMB_DIM)
        return

    logger.info(f"Encoding {n} gallery pairs…")
    sar_embs_list: list[np.ndarray] = []
    opt_embs_list: list[np.ndarray] = []

    batch_size = 32
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Safer in lifespan context
        pin_memory=False,
    )

    with torch.no_grad():
        for batch in loader:
            sar_batch = batch["sar"].to(_device)
            opt_batch = batch["optical"].to(_device)

            sar_emb = _model.encode_sar(sar_batch)  # type: ignore[union-attr]
            opt_emb = _model.encode_optical(opt_batch)  # type: ignore[union-attr]

            sar_embs_list.append(sar_emb.float().cpu().numpy())
            opt_embs_list.append(opt_emb.float().cpu().numpy())

            # Store per-sample data for filenames and thumbnails
            for i, pair_id in enumerate(batch["pair_id"]):
                _sar_filenames.append(f"{pair_id}_s1.tif")
                _optical_filenames.append(f"{pair_id}_s2.tif")
                _sar_tensors.append(batch["sar"][i].clone())
                _optical_tensors.append(batch["optical"][i].clone())

    sar_embs = np.vstack(sar_embs_list).astype("float32")
    opt_embs = np.vstack(opt_embs_list).astype("float32")

    # Build FAISS inner-product indices
    _faiss_sar_index = faiss.IndexFlatIP(EMB_DIM)
    _faiss_sar_index.add(sar_embs)

    _faiss_optical_index = faiss.IndexFlatIP(EMB_DIM)
    _faiss_optical_index.add(opt_embs)

    logger.info(
        f"Gallery encoded: {_faiss_sar_index.ntotal} SAR embeddings, "
        f"{_faiss_optical_index.ntotal} Optical embeddings "
        f"(dim={EMB_DIM})."
    )


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle for the FastAPI application.

    On startup:
      1. Load the DualEncoder model via model_factory.create_model().
      2. Encode the full test-split gallery into FAISS indices.
    """
    global _model, _device, _model_loaded

    logger.info("=" * 60)
    logger.info("SatBridge ML Server — starting up")
    logger.info("=" * 60)

    # Resolve device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {_device}")

    # Load model
    ckpt = CHECKPOINT_PATH if Path(CHECKPOINT_PATH).exists() else None
    if ckpt is None:
        logger.warning(
            f"Checkpoint not found at {CHECKPOINT_PATH}. "
            "Loading model with random weights."
        )

    try:
        _model = create_model(
            backbone=BACKBONE,
            emb_dim=EMB_DIM,
            checkpoint_path=ckpt,
            device=_device,
        )
        _model.eval()
        _model_loaded = True
        logger.info(f"Model loaded: backbone={BACKBONE}, emb_dim={EMB_DIM}")
    except Exception as exc:
        logger.error(f"Failed to load model: {exc}")
        _model_loaded = False

    # Encode gallery
    if _model_loaded:
        try:
            _encode_gallery()
        except Exception as exc:
            logger.error(f"Gallery encoding failed: {exc}")
    else:
        logger.warning("Skipping gallery encoding — model not loaded.")

    logger.info("Startup complete.")
    yield

    # Shutdown
    logger.info("SatBridge ML Server — shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SatBridge ML Inference Server",
    description=(
        "Cross-modal satellite image retrieval API. "
        "Upload a SAR or Optical GeoTIFF to find matching images "
        "in the opposite modality from the gallery."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# --- CORS middleware (allow all origins for hackathon demo) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request timing middleware (X-Process-Time header) ---
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Attach an X-Process-Time header (seconds) to every response."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.4f}"
    return response


# --- Global exception handler ---
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Return a structured JSON error for any unhandled exception."""
    logger.exception(f"Unhandled error on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": str(exc),
        },
    )


# ---------------------------------------------------------------------------
# GET / — Welcome endpoint
# ---------------------------------------------------------------------------


@app.get("/")
async def welcome() -> dict[str, object]:
    """Welcome endpoint listing available API routes."""
    return {
        "message": "Welcome to SatBridge ML Inference Server!",
        "version": "1.0.0",
        "endpoints": {
            "GET /": "This welcome guide.",
            "GET /health": "Server health status and metadata.",
            "GET /metrics": "Latest validation metrics from training log.",
            "POST /retrieve": "Run cross-modal retrieval."
        }
    }


# ---------------------------------------------------------------------------
# POST /retrieve — Cross-modal retrieval
# ---------------------------------------------------------------------------




@app.post("/retrieve", response_model=RetrievalResponse)
async def retrieve(
    file: UploadFile = File(..., description="A .tif image file to query with."),
    modality: str = Form(
        ..., description="Modality of the uploaded image: 'sar' or 'optical'."
    ),
    top_k: int = Form(5, ge=1, le=100, description="Number of results to return."),
) -> RetrievalResponse:
    """Cross-modal retrieval endpoint.

    Upload a SAR or Optical GeoTIFF image. The server encodes it using the
    trained DualEncoder, searches the opposite-modality FAISS index, and
    returns the top-K most similar gallery images with similarity scores
    and base64-encoded thumbnails.

    Args:
        file:     Uploaded .tif image file.
        modality: 'sar' or 'optical' — which modality the uploaded file is.
        top_k:    Number of nearest neighbours to return (default 5).

    Returns:
        RetrievalResponse with ranked results.

    Raises:
        HTTPException 400: Invalid modality or file type.
        HTTPException 429: Rate limit exceeded.
        HTTPException 503: Model not loaded or gallery empty.
    """
    # --- Rate limiting ---
    if not _check_rate_limit():
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Maximum {RATE_LIMIT_RPM} requests per minute.",
        )

    # --- Input validation ---
    modality = modality.strip().lower()
    if modality not in ("sar", "optical"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid modality '{modality}'. Must be 'sar' or 'optical'.",
        )

    if not _model_loaded or _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    # Check gallery availability
    if modality == "sar":
        # Query is SAR → search Optical gallery
        if _faiss_optical_index is None or _faiss_optical_index.ntotal == 0:
            raise HTTPException(
                status_code=503, detail="Optical gallery is empty."
            )
    else:
        # Query is Optical → search SAR gallery
        if _faiss_sar_index is None or _faiss_sar_index.ntotal == 0:
            raise HTTPException(
                status_code=503, detail="SAR gallery is empty."
            )

    t_start = time.perf_counter()

    # --- Save uploaded file to a temporary path ---
    suffix = Path(file.filename or "upload.tif").suffix or ".tif"
    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {exc}")

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(tmp_fd, "wb") as tmp_f:
            tmp_f.write(contents)

        # --- Load and preprocess ---
        if modality == "sar":
            raw_tensor = _load_sar_image(tmp_path)         # (1, H, W)
            processed = _sar_transform(raw_tensor)          # (1, 224, 224)
        else:
            raw_tensor = _load_optical_image(tmp_path)      # (3, H, W)
            processed = _optical_transform(raw_tensor)      # (3, 224, 224)

        query_batch = processed.unsqueeze(0).to(_device)    # (1, C, 224, 224)

        # --- Encode with thread lock ---
        with _inference_lock:
            with torch.no_grad():
                if modality == "sar":
                    query_emb = _model.encode_sar(query_batch)  # type: ignore[union-attr]
                else:
                    query_emb = _model.encode_optical(query_batch)  # type: ignore[union-attr]

        query_np = query_emb.float().cpu().numpy().astype("float32")  # (1, D)

        # --- FAISS search in the opposite-modality index ---
        if modality == "sar":
            # Query SAR → retrieve from Optical gallery
            search_index = _faiss_optical_index
            gallery_filenames = _optical_filenames
            gallery_tensors = _optical_tensors
            gallery_modality = "optical"
        else:
            # Query Optical → retrieve from SAR gallery
            search_index = _faiss_sar_index
            gallery_filenames = _sar_filenames
            gallery_tensors = _sar_tensors
            gallery_modality = "sar"

        # Clamp top_k to gallery size
        actual_k = min(top_k, search_index.ntotal)  # type: ignore[union-attr]
        distances, indices = search_index.search(query_np, actual_k)  # type: ignore[union-attr]

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        # --- Build response ---
        results: list[RetrievalResult] = []
        for rank_idx in range(actual_k):
            gallery_idx = int(indices[0, rank_idx])
            sim_score = float(distances[0, rank_idx])

            # Generate thumbnail
            try:
                thumb_b64 = _tensor_to_thumbnail_base64(
                    gallery_tensors[gallery_idx],
                    modality=gallery_modality,
                )
            except Exception:
                thumb_b64 = ""  # Gracefully degrade if thumbnail fails

            results.append(
                RetrievalResult(
                    rank=rank_idx + 1,
                    filename=gallery_filenames[gallery_idx],
                    score=round(sim_score, 6),
                    thumbnail_base64=thumb_b64,
                )
            )

        logger.info(
            f"Retrieve: modality={modality}, file={file.filename}, "
            f"top_k={actual_k}, time={t_elapsed_ms:.1f}ms"
        )

        return RetrievalResponse(
            query_file=file.filename or "unknown",
            modality=modality,
            results=results,
            inference_time_ms=round(t_elapsed_ms, 2),
        )

    finally:
        # Clean up temporary file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _get_deterministic_coordinates(filename: str) -> tuple[float, float]:
    """Generate deterministic coordinates within India based on the filename's subfolder index."""
    try:
        parts = filename.split("_")
        # Subfolder index is at parts[3], e.g. "0" in "ROIs1158_spring_s1_0_p774.png"
        subfolder_id = int(parts[3])
    except (IndexError, ValueError):
        subfolder_id = 0

    # Bounding box of India approx: Lat 8.4 to 34.0, Lon 68.7 to 97.2
    # We map this to 15 major cities/regions in India to ensure they are on-land
    ref_points = [
        (28.6139, 77.2090),  # Delhi
        (19.0760, 72.8777),  # Mumbai
        (13.0827, 80.2707),  # Chennai
        (12.9716, 77.5946),  # Bangalore
        (22.5726, 88.3639),  # Kolkata
        (17.3850, 78.4867),  # Hyderabad
        (23.0225, 72.5714),  # Ahmedabad
        (26.9124, 75.7873),  # Jaipur
        (26.1158, 91.7086),  # Guwahati
        (34.0837, 74.7973),  # Srinagar
        (10.8505, 76.5222),  # Kerala
        (21.1458, 79.0882),  # Nagpur
        (15.2993, 74.1240),  # Goa
        (20.2961, 85.8245),  # Bhubaneswar
        (26.8467, 80.9462),  # Lucknow
    ]

    base_lat, base_lon = ref_points[subfolder_id % len(ref_points)]

    # Add a deterministic spatial offset based on subfolder_id to spread points
    offset_lat = np.sin(subfolder_id) * 0.15
    offset_lon = np.cos(subfolder_id) * 0.15

    return float(base_lat + offset_lat), float(base_lon + offset_lon)


# ---------------------------------------------------------------------------
# POST /api/search — Compatibility search endpoint for Next.js app
# ---------------------------------------------------------------------------


@app.post("/api/search", response_model=SearchResponse)
async def api_search(body: SearchRequest) -> SearchResponse:
    """Compatibility search endpoint for the Next.js frontend proxy.

    Receives a Base64-encoded image and returns matching results from the
    opposite modality gallery.
    """
    if not _model_loaded or _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    modality = body.modality.strip().lower()
    if modality not in ("sar", "optical"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid modality '{modality}'. Must be 'sar' or 'optical'.",
        )

    # Resolve opposite modality index
    if modality == "sar":
        if _faiss_optical_index is None or _faiss_optical_index.ntotal == 0:
            raise HTTPException(status_code=503, detail="Optical gallery is empty.")
        search_index = _faiss_optical_index
        gallery_filenames = _optical_filenames
        gallery_tensors = _optical_tensors
        gallery_modality = "optical"
    else:
        if _faiss_sar_index is None or _faiss_sar_index.ntotal == 0:
            raise HTTPException(status_code=503, detail="SAR gallery is empty.")
        search_index = _faiss_sar_index
        gallery_filenames = _sar_filenames
        gallery_tensors = _sar_tensors
        gallery_modality = "sar"

    t_start = time.perf_counter()

    # Decode base64 image data
    try:
        image_bytes = base64.b64decode(body.image_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode base64 image: {exc}")

    # Write to a temporary file
    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    try:
        with os.fdopen(fd, "wb") as tmp_f:
            tmp_f.write(image_bytes)

        # Load and preprocess image
        if modality == "sar":
            raw_tensor = _load_sar_image(tmp_path)
            processed = _sar_transform(raw_tensor)
        else:
            raw_tensor = _load_optical_image(tmp_path)
            processed = _optical_transform(raw_tensor)

        query_batch = processed.unsqueeze(0).to(_device)

        # Encode with thread lock
        with _inference_lock:
            with torch.no_grad():
                if modality == "sar":
                    query_emb = _model.encode_sar(query_batch)
                else:
                    query_emb = _model.encode_optical(query_batch)

        query_np = query_emb.float().cpu().numpy().astype("float32")

        # FAISS search
        actual_k = min(body.top_k, search_index.ntotal)
        distances, indices = search_index.search(query_np, actual_k)

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        # Build response results
        results: list[SearchResult] = []
        for rank_idx in range(actual_k):
            gallery_idx = int(indices[0, rank_idx])
            sim_score = float(distances[0, rank_idx])

            # Generate thumbnail and embed it as a base64 Data URL (mapped to supabase_url)
            try:
                thumb_b64 = _tensor_to_thumbnail_base64(
                    gallery_tensors[gallery_idx],
                    modality=gallery_modality,
                )
                data_url = f"data:image/png;base64,{thumb_b64}"
            except Exception:
                data_url = None

            # Attempt to parse season from the pair ID filename
            filename = gallery_filenames[gallery_idx]
            parts = filename.split("_")
            season = parts[1] if len(parts) > 1 else None

            # Calculate deterministic GPS coordinates for mapping
            lat, lon = _get_deterministic_coordinates(filename)

            results.append(
                SearchResult(
                    rank=rank_idx + 1,
                    pair_id=filename.replace("_s1.png", "").replace("_s2.png", "").replace(".png", ""),
                    similarity=round(sim_score, 6),
                    supabase_url=data_url,
                    lat=lat,
                    lon=lon,
                    season=season,
                )
            )

        logger.info(
            f"API Search: modality={modality}, top_k={actual_k}, time={t_elapsed_ms:.1f}ms"
        )

        return SearchResponse(
            query_modality=modality,
            results=results,
            inference_time_ms=round(t_elapsed_ms, 2),
        )

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# GET /api/health — Health check compatibility route
# ---------------------------------------------------------------------------


@app.get("/api/health")
async def api_health() -> dict[str, object]:
    """Compatibility health check endpoint for Next.js app."""
    sar_count = _faiss_sar_index.ntotal if _faiss_sar_index is not None else 0
    opt_count = _faiss_optical_index.ntotal if _faiss_optical_index is not None else 0
    is_healthy = _model_loaded and sar_count > 0 and opt_count > 0
    return {
        "status": "ok" if is_healthy else "degraded",
        "model": BACKBONE,
        "index_size": opt_count,
        "device": _device
    }


# ---------------------------------------------------------------------------
# GET /health — Health check
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint.

    Reports whether the model is loaded, the gallery sizes, the device,
    and the backbone type. Returns 'healthy' when the model is loaded and
    both gallery indices are populated; 'degraded' otherwise.

    Returns:
        HealthResponse with current server state.
    """
    sar_count = _faiss_sar_index.ntotal if _faiss_sar_index is not None else 0
    opt_count = _faiss_optical_index.ntotal if _faiss_optical_index is not None else 0

    is_healthy = _model_loaded and sar_count > 0 and opt_count > 0

    return HealthResponse(
        status="healthy" if is_healthy else "degraded",
        model_loaded=_model_loaded,
        embed_dim=EMB_DIM,
        gallery_size=GallerySize(sar=sar_count, optical=opt_count),
        device=_device,
        backbone=BACKBONE,
    )


# ---------------------------------------------------------------------------
# GET /metrics — Latest evaluation metrics
# ---------------------------------------------------------------------------

# Candidate paths for metrics files (searched in order)
_METRICS_PATHS: list[str] = [
    "ml/checkpoints/training_log.json",
    "ml/checkpoints/metrics.json",
    "checkpoints/training_log.json",
    "checkpoints/metrics.json",
    "metrics.json",
]


def _load_metrics_file() -> tuple[dict, str]:
    """Locate and load the most recent metrics JSON file.

    Searches through several candidate paths and returns the parsed metrics
    dict plus the file's last-modified timestamp.

    Returns:
        (metrics_dict, last_updated_iso_string)

    Raises:
        FileNotFoundError: If no metrics file is found.
    """
    for rel_path in _METRICS_PATHS:
        fpath = Path(rel_path)
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            mtime = datetime.fromtimestamp(
                fpath.stat().st_mtime, tz=timezone.utc
            ).isoformat()

            # The file may be wrapped in {"overall": {...}, "per_season": {...}}
            # or may be a flat dict, or a list of epoch metrics.
            if "overall" in data and isinstance(data["overall"], dict):
                return data["overall"], mtime
            if isinstance(data, list) and len(data) > 0:
                return data[-1], mtime
            return data, mtime

    raise FileNotFoundError(
        "No metrics file found. Searched: " + ", ".join(_METRICS_PATHS)
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    """Return the latest evaluation metrics.

    Reads from the training log or metrics JSON file and returns recall@K,
    mAP, and MRR values along with the file's last-modified timestamp.

    Returns:
        MetricsResponse with the latest metrics.

    Raises:
        HTTPException 404: If no metrics file is found.
    """
    try:
        data, last_updated = _load_metrics_file()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return MetricsResponse(
        recall_at_1=data.get("recall_at_1", 0.0),
        recall_at_5=data.get("recall_at_5", 0.0),
        recall_at_10=data.get("recall_at_10", 0.0),
        map=data.get("map", 0.0),
        mrr=data.get("mrr", 0.0),
        last_updated=last_updated,
    )


# ---------------------------------------------------------------------------
# Entrypoint (for direct execution)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "ml.server:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
        log_level="info",
    )
