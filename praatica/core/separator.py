"""Separar la voz de la música: para voces que solo existen con una canción de fondo.

Usa un modelo de separación de pistas (UVR-MDX-NET «Voc FT», del proyecto
Ultimate Vocal Remover, licencia MIT) con ONNX Runtime, sin necesidad de
PyTorch ni de tarjeta gráfica. No va en el programa: se descarga la primera vez
que se usa (ver ``components``).

El modelo trabaja sobre el espectrograma del audio (44.1 kHz, estéreo) en
trozos de seis segundos que se solapan, y devuelve el espectrograma de la voz.
Aquí se rehace por fuera lo mismo que hace el proyecto original con PyTorch:
la transformada de Fourier por tramos, de ida y de vuelta, con numpy.

Separar no es perfecto. Con un fondo instrumental la voz sale limpia y su tono
intacto; si en la canción canta alguien más (coros, una segunda voz), sale
también. Y se lleva consigo la reverberación y los efectos del disco.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..i18n import tr
from . import components
from .components import SEPARATOR, ComponentError, ProgressFn

SeparatorError = ComponentError  # el mismo error: el mensaje va tal cual a la persona

# Parámetros del modelo (los mismos con los que se entrenó)
SAMPLE_RATE = 44100
N_FFT = 7680
HOP = 1024
DIM_F = 3072
DIM_T = 256
COMPENSATE = 1.021  # el modelo devuelve la voz un poco más floja: se le devuelve el nivel
OVERLAP = 0.25

# Para las pruebas: un «modelo» que no separa nada y no necesita ONNX Runtime.
FAKE_MODEL = "<prueba>"

NO_MEMORY = tr(
    "No hay memoria suficiente para separar la voz (hacen falta unos 1.5 GB libres). "
    "Cierra otros programas y vuelve a intentarlo.",
    "Not enough memory to separate the voice. You need about 1.5 GB of free memory. "
    "Close other programs and try again."
)


def model_path() -> str:
    return components.model_path(SEPARATOR)


def is_ready() -> bool:
    return components.is_ready(SEPARATOR)


def download_size_mb() -> int:
    return components.download_size_mb([SEPARATOR])


# ---------------------------------------------------------------------------
# Separación
# ---------------------------------------------------------------------------


class MDXSeparator:
    """El modelo MDX-Net con su transformada de Fourier por tramos, sin PyTorch.

    ``session`` es algo con ``run(None, {"input": x})`` como una sesión de ONNX
    Runtime; se puede pasar otra (en las pruebas) para no depender del modelo.
    """

    def __init__(self, session) -> None:
        self.session = session
        self.chunk = HOP * (DIM_T - 1)
        n = np.arange(N_FFT)
        self.window = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / N_FFT)  # Hann periódica, como la del entrenamiento

    @classmethod
    def from_file(cls, path: str) -> "MDXSeparator":
        return cls(components.open_session(path, SEPARATOR.title))

    def stft(self, x: np.ndarray) -> np.ndarray:
        """(2, chunk) → (4, DIM_F, DIM_T): parte real e imaginaria de los dos canales."""
        pad = N_FFT // 2
        padded = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(DIM_T)[:, None]
        spec = np.fft.rfft(padded[:, idx] * self.window, axis=-1)  # (2, DIM_T, bins)
        spec = spec.transpose(0, 2, 1)[:, :DIM_F, :]
        return np.stack([spec[0].real, spec[0].imag, spec[1].real, spec[1].imag]).astype(np.float32)

    def istft(self, s: np.ndarray) -> np.ndarray:
        """(4, DIM_F, DIM_T) → (2, chunk). Lo que el modelo no ve (por encima de 17.6 kHz) queda en silencio."""
        full = np.zeros((2, N_FFT // 2 + 1, DIM_T), dtype=np.complex128)
        full[0, :DIM_F] = s[0] + 1j * s[1]
        full[1, :DIM_F] = s[2] + 1j * s[3]
        frames = np.fft.irfft(full.transpose(0, 2, 1), n=N_FFT, axis=-1) * self.window
        total = N_FFT + HOP * (DIM_T - 1)
        out = np.zeros((2, total))
        envelope = np.zeros(total)
        squared = self.window**2
        for t in range(DIM_T):
            out[:, t * HOP : t * HOP + N_FFT] += frames[:, t]
            envelope[t * HOP : t * HOP + N_FFT] += squared
        pad = N_FFT // 2
        return out[:, pad : pad + self.chunk] / np.maximum(envelope[pad : pad + self.chunk], 1e-8)

    def separate(self, mix: np.ndarray, progress: Optional[ProgressFn] = None) -> np.ndarray:
        """``mix``: (2, n) a 44.1 kHz. Devuelve la voz, (2, n)."""
        n = mix.shape[1]
        trim = N_FFT // 2
        step = int(self.chunk * (1.0 - OVERLAP))
        total = trim + n + self.chunk
        padded = np.zeros((2, total))
        padded[:, trim : trim + n] = mix
        out = np.zeros((2, total))
        weight = np.zeros(total)
        fade = np.hanning(self.chunk) + 1e-3  # los trozos se funden unos con otros
        starts = list(range(0, trim + n, step))
        for k, start in enumerate(starts):
            spec = self.stft(padded[:, start : start + self.chunk])
            spec[:, :3, :] = 0.0  # lo más grave (por debajo de 17 Hz) no es voz
            try:
                voice = self.session.run(None, {"input": spec[None]})[0][0]
            except Exception as exc:
                if isinstance(exc, MemoryError) or "alloc" in str(exc).lower():
                    raise SeparatorError(NO_MEMORY) from exc
                raise
            out[:, start : start + self.chunk] += self.istft(voice) * fade
            weight[start : start + self.chunk] += fade
            if progress:
                progress((k + 1) / len(starts), tr(
                    "Separando la voz de la música",
                    "Separating the voice from the music",
                ))
        return (out / np.maximum(weight, 1e-6))[:, trim : trim + n] * COMPENSATE


def separate_voice(samples: np.ndarray, sample_rate: int, model: str, progress: Optional[ProgressFn] = None) -> tuple:
    """La voz de ``samples`` sin la música de fondo: (muestras, 44100)."""
    from .profile import make_sound

    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size == 0:
        raise SeparatorError(tr("No hay audio que separar.", "There’s no audio to separate."))
    if sample_rate != SAMPLE_RATE:
        x = np.asarray(make_sound(x, sample_rate).resample(float(SAMPLE_RATE), 50).values[0])
    if model == FAKE_MODEL:
        if progress:
            progress(1.0, tr("Separando la voz de la música", "Separating the voice from the music"))
        return x.astype(np.float32), SAMPLE_RATE
    with components.low_priority():
        separator = MDXSeparator.from_file(model)
        try:
            voice = separator.separate(np.stack([x, x]), progress).mean(axis=0)
        except MemoryError as exc:
            raise SeparatorError(NO_MEMORY) from exc
    peak = float(np.max(np.abs(voice))) if voice.size else 0.0
    if peak < 1e-4:
        raise SeparatorError(tr(
            "Separando no quedó ninguna voz: puede que en este tramo solo haya música.",
            "No voice remained after separation. This section may contain only music.",
        ))
    if peak > 0.99:
        voice = voice * (0.99 / peak)
    return voice.astype(np.float32), SAMPLE_RATE
