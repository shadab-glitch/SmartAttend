"""Storage for student embeddings (prototype: one .npz file per student).

Each file holds:
  mean    : (512,)   representative embedding (L2-normalized)
  samples : (N, 512) the individual sample embeddings
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ai_module import config

logger = logging.getLogger(__name__)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def _validate_id(student_id: str) -> str:
    student_id = student_id.strip()
    if not _ID_PATTERN.match(student_id):
        raise ValueError("student_id must be 1-32 characters: letters, digits, _ or -")
    return student_id


def _path(student_id: str) -> Path:
    return config.EMBEDDINGS_DIR / f"{_validate_id(student_id)}.npz"


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def save_student(student_id: str, samples: np.ndarray) -> Path:
    """Save samples (N,512) and their normalized mean for a student."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 2 or samples.shape[1] != 512:
        raise ValueError(f"samples must have shape (N, 512), got {samples.shape}")
    mean = _normalize(samples.mean(axis=0)).astype(np.float32)
    config.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(student_id)
    np.savez(path, mean=mean, samples=samples)
    logger.info("Saved %s (%d samples) -> %s", student_id, len(samples), path)
    return path


def student_exists(student_id: str) -> bool:
    return _path(student_id).exists()


def load_student(student_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mean, samples) for one student."""
    data = np.load(_path(student_id))
    return data["mean"], data["samples"]


def list_students() -> List[str]:
    if not config.EMBEDDINGS_DIR.exists():
        return []
    return sorted(p.stem for p in config.EMBEDDINGS_DIR.glob("*.npz"))


def load_all() -> Dict[str, np.ndarray]:
    """Return {student_id: mean_embedding} for every registered student."""
    return {sid: load_student(sid)[0] for sid in list_students()}


def delete_student(student_id: str) -> bool:
    """Delete a student's biometric data. Returns True if something was deleted."""
    path = _path(student_id)
    if path.exists():
        path.unlink()
        logger.info("Deleted embeddings for %s", student_id)
        return True
    return False