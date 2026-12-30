"""Lectura y escritura de archivos de audio.

Leer: cualquier formato que entienda FFmpeg (WAV, MP3, M4A, OGG, OPUS, FLAC,
WMA…) y también la pista de audio de un video (MP4, MKV, WEBM, MOV). FFmpeg
viene incluido con el paquete ``imageio-ffmpeg``; si faltara, se recurre al
lector de WAV de Python y al de Praat.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

from ..i18n import tr

MAX_RATE = 48000
MAX_SECONDS = 600.0  # de un archivo largo solo se cargan los primeros diez minutos

AUDIO_EXTENSIONS = ("wav", "mp3", "m4a", "aac", "flac", "ogg", "oga", "opus", "wma", "aif", "aiff", "amr", "3gp")
VIDEO_EXTENSIONS = ("mp4", "mkv", "webm", "mov", "avi", "m4v")


class AudioLoadError(Exception):
    """No se pudo leer el archivo; el mensaje se muestra tal cual a la persona."""


def find_ffmpeg() -> str | None:
    """Ruta del ejecutable de FFmpeg: el incluido con la aplicación o el del sistema."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _quiet_flags() -> dict:
    """Cómo llamar a FFmpeg desde una aplicación de ventanas.

    Sin entrada estándar (la aplicación puede no tener consola de la que
    heredarla) y, en Windows, sin que se abra una ventana de consola.
    """
    flags: dict = {"stdin": subprocess.DEVNULL}
    if sys.platform == "win32":
        flags["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return flags


def _load_with_ffmpeg(ffmpeg: str, path: str, max_seconds: float) -> tuple[np.ndarray, int]:
    # Una entrada local puede contener referencias a otros recursos. Tanto el
    # sondeo como la lectura deben excluir protocolos de red.
    source = ["-protocol_whitelist", "file", "-i", os.path.abspath(path)]
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", *source],
        capture_output=True,
        timeout=30,
        **_quiet_flags(),
    )
    info = probe.stderr.decode("utf-8", errors="replace")
    audio_line = re.search(r"Stream #.*Audio:.*", info)
    if not audio_line:
        if "No such file" in info:
            raise AudioLoadError(tr("No encuentro ese archivo.", "File not found."))
        raise AudioLoadError(tr("Ese archivo no contiene audio que pueda leer.", "This file contains no readable audio."))
    rate_match = re.search(r"(\d+) Hz", audio_line.group(0))
    rate = int(rate_match.group(1)) if rate_match else 44100
    rate = int(min(max(rate, 8000), MAX_RATE))
    run = subprocess.run(
        [ffmpeg, "-v", "error", "-nostdin", "-t", f"{max_seconds:.3f}", *source,
         "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-acodec", "pcm_f32le", "-"],
        capture_output=True,
        timeout=180,
        **_quiet_flags(),
    )
    data = np.frombuffer(run.stdout, dtype="<f4")
    if data.size == 0:
        raise AudioLoadError(tr("No pude decodificar el audio de ese archivo.", "Could not decode the audio in this file."))
    return data.astype(np.float32, copy=True), rate


def _load_wav(path: str, max_seconds: float) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(int(min(w.getnframes(), max_seconds * rate)))
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8 >> 8).astype(np.float32) / 8388608.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise AudioLoadError(tr("Formato WAV no admitido.", "Unsupported WAV format."))
    if channels > 1:
        x = x[: (x.size // channels) * channels].reshape(-1, channels).mean(axis=1)
    return x.astype(np.float32), int(rate)


def _load_with_praat(path: str, max_seconds: float) -> tuple[np.ndarray, int]:
    import parselmouth

    snd = parselmouth.Sound(path)
    x = np.asarray(snd.values).mean(axis=0)
    rate = int(round(snd.sampling_frequency))
    return x[: int(max_seconds * rate)].astype(np.float32), rate


def load_audio(path: str | os.PathLike, max_seconds: float = MAX_SECONDS) -> tuple[np.ndarray, int]:
    """Devuelve (muestras mono en −1…1, frecuencia de muestreo)."""
    path = str(path)
    if not os.path.isfile(path):
        raise AudioLoadError(tr("No encuentro ese archivo.", "File not found."))
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        try:
            return _finish(*_load_with_ffmpeg(ffmpeg, path, max_seconds))
        except AudioLoadError:
            raise
        except subprocess.TimeoutExpired as exc:
            raise AudioLoadError(tr("La lectura del archivo tardó demasiado.", "Reading the file timed out.")) from exc
        except OSError:  # FFmpeg no arrancó. Quedan los lectores locales.
            pass
    if Path(path).suffix.lower() == ".wav":
        try:
            return _finish(*_load_wav(path, max_seconds))
        except AudioLoadError:
            raise
        except (OSError, EOFError, ValueError, wave.Error):
            pass
    if os.path.getsize(path) < 200 * 1024 * 1024:
        try:
            return _finish(*_load_with_praat(path, max_seconds))
        except Exception:
            pass
    raise AudioLoadError(tr("No pude leer ese archivo. Prueba con WAV, MP3 o M4A.", "Could not read this file. Try WAV, MP3 or M4A."))


def _finish(x: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    if x.size < rate // 4:
        raise AudioLoadError(tr("El archivo dura menos de un cuarto de segundo.", "This file is shorter than a quarter of a second."))
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -1.0, 1.0).astype(np.float32), int(rate)


def save_wav(path: str | os.PathLike | BinaryIO, samples: np.ndarray, sample_rate: int) -> None:
    """Guarda audio mono como WAV de 16 bits."""
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(os.fspath(path) if isinstance(path, os.PathLike) else path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def file_dialog_filter() -> str:
    audio = " ".join(f"*.{e}" for e in AUDIO_EXTENSIONS)
    video = " ".join(f"*.{e}" for e in VIDEO_EXTENSIONS)
    return tr(f"Audio y video ({audio} {video});;Todos los archivos (*)", f"Audio and video ({audio} {video});;All files (*)")


def is_supported(path: str) -> bool:
    return Path(path).suffix.lower().lstrip(".") in AUDIO_EXTENSIONS + VIDEO_EXTENSIONS
