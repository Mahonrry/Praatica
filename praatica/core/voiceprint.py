"""Huella de voz: ¿suenan como la misma persona?

Los promedios (tono, resonancia, brillo…) los comparten muchas personas: dos
voces pueden coincidir en todos y sonar a gente distinta. Lo que el oído usa
para reconocer a alguien está repartido por todo el espectro. Para eso la
industria usa modelos de reconocimiento de hablante: convierten unos segundos
de voz en una «huella» (un vector), y la similitud entre dos huellas dice si
suenan a la misma persona. Es la medida estándar para evaluar la clonación de
voz.

Aquí se usa ResNet34 de WeSpeaker, entrenado con VoxCeleb (miles de personas
en muchos idiomas, grabadas en condiciones muy distintas), en ONNX. No viene con
el programa: se descarga si se usa (ver ``components``). Las características de
entrada (banco de filtros mel al estilo de Kaldi) se calculan aquí con numpy.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from . import components
from .components import VOICEPRINT

RATE = 16000
N_MELS = 80
MAX_SECONDS = 60.0
MIN_SECONDS = 2.0

# De similitud (coseno, −1…1) a parecido (0–100). Calibrado con voces reales: entre personas
# distintas sale de 0 a 0.3 (casi nunca más de 0.5); con la misma persona, de 0.7 a 0.95.
# A partir de ~0.5 el modelo ya las daría por la misma persona.
CENTER = 0.40
SPREAD = 0.08
SAME_PERSON = 0.50

FAKE_MODEL = "<prueba>"  # para las pruebas: una «huella» sacada del espectro medio, sin ONNX Runtime


def model_path() -> str:
    return components.model_path(VOICEPRINT)


def is_ready() -> bool:
    return components.is_ready(VOICEPRINT)


def download_size_mb() -> int:
    return components.download_size_mb([VOICEPRINT])


# ---------------------------------------------------------------------------
# Características: banco de filtros mel como el de Kaldi (lo que espera el modelo)
# ---------------------------------------------------------------------------

_BANKS: dict = {}


def _mel_banks(n_mels: int, n_fft: int, rate: int, low: float = 20.0) -> np.ndarray:
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)  # noqa: E731
    lo, hi = mel(low), mel(rate / 2.0)
    centers = lo + (hi - lo) / (n_mels + 1) * np.arange(n_mels + 2)
    fft_mel = mel(np.arange(n_fft // 2) * rate / n_fft)
    banks = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        left, centre, right = centers[m], centers[m + 1], centers[m + 2]
        up = (fft_mel - left) / (centre - left)
        down = (right - fft_mel) / (right - centre)
        banks[m, : n_fft // 2] = np.maximum(0.0, np.minimum(up, down))
    return banks


def fbank(x: np.ndarray, rate: int = RATE, n_mels: int = N_MELS) -> np.ndarray:
    """Log-energías mel por cuadro (25 ms cada 10 ms), igual que ``kaldi.fbank`` con ventana de Hamming."""
    x = np.asarray(x, dtype=np.float64)
    length, shift, n_fft = int(0.025 * rate), int(0.010 * rate), 512
    if x.size < length:
        return np.zeros((0, n_mels))
    n = 1 + (x.size - length) // shift
    frames = x[np.arange(length)[None, :] + shift * np.arange(n)[:, None]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    emphasized = frames.copy()
    emphasized[:, 1:] -= 0.97 * frames[:, :-1]
    emphasized[:, 0] -= 0.97 * frames[:, 0]
    k = np.arange(length)
    window = 0.54 - 0.46 * np.cos(2.0 * np.pi * k / (length - 1))
    power = np.abs(np.fft.rfft(emphasized * window, n=n_fft, axis=1)) ** 2
    key = (n_mels, n_fft, rate)
    if key not in _BANKS:
        _BANKS[key] = _mel_banks(n_mels, n_fft, rate)
    return np.log(np.maximum(power @ _BANKS[key].T, np.finfo(np.float32).eps))


# ---------------------------------------------------------------------------
# Huella y parecido
# ---------------------------------------------------------------------------


def _speech_only(x: np.ndarray) -> np.ndarray:
    """Quita los silencios largos (no dicen nada de quién habla y diluyen la huella)."""
    hop = RATE // 100
    n = x.size // hop
    if n < 10:
        return x
    energy = 10.0 * np.log10(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    keep = energy > np.percentile(energy, 95) - 40.0
    keep = np.convolve(keep.astype(float), np.ones(15), "same") > 0  # con un poco de margen
    out = x[: n * hop].reshape(n, hop)[keep].ravel()
    return out if out.size >= MIN_SECONDS * RATE else x


def embed(samples: np.ndarray, sample_rate: int, model: str, session=None) -> list:
    """La huella de voz de ``samples`` (vector de norma 1), o [] si hay muy poca voz."""
    from .profile import make_sound

    x = np.asarray(samples, dtype=np.float64).ravel()
    if sample_rate != RATE:
        x = np.asarray(make_sound(x, sample_rate).resample(float(RATE), 50).values[0])
    x = _speech_only(x[: int(MAX_SECONDS * RATE)])
    if x.size < MIN_SECONDS * RATE:
        return []
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        return []
    feats = fbank(x / peak * 0.9 * 32768.0)  # el modelo se entrenó con muestras de 16 bits
    feats = feats - feats.mean(axis=0)
    if model == FAKE_MODEL and session is None:
        vector = feats.std(axis=0) + np.abs(feats).mean(axis=0)  # solo para probar el camino, no distingue a nadie
    else:
        if session is None:
            session = components.open_session(model, VOICEPRINT.title)
        name = session.get_inputs()[0].name
        vector = np.asarray(session.run(None, {name: feats[None].astype(np.float32)})[0][0], dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return [float(round(v, 6)) for v in vector / norm] if norm > 0 else []


def similarity(a: list, b: list) -> Optional[float]:
    if not a or not b or len(a) != len(b):
        return None
    return float(np.dot(np.asarray(a), np.asarray(b)))


def closeness(cos: float) -> float:
    """Parecido de 0 a 100 a partir de la similitud entre huellas."""
    return 100.0 / (1.0 + math.exp(-(cos - CENTER) / SPREAD))
