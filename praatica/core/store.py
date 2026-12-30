"""Lo que Praatica recuerda entre sesiones: la voz objetivo y el historial de intentos.

Todo queda en una carpeta del propio usuario; nada sale del equipo.
"""

from __future__ import annotations

import hashlib
import json
import math
import ntpath
import time
from pathlib import Path
from typing import BinaryIO, Optional

import numpy as np

from ..i18n import tr

from .audio_io import load_audio, save_wav
from .paths import atomic_output, data_dir, settings_path  # noqa: F401  (se importan desde aquí en otros módulos)
from .profile import VoiceProfile

# Praat puede dejar una medida sin definir. Solo en estos campos se
# representa la ausencia interna (NaN) mediante null en el JSON local.
_UNDEFINED = ("hnr_db", "cpps_db", "jitter_pct", "shimmer_pct", "alpha_ratio_db")


def _digest(stream: BinaryIO) -> str:
    sha = hashlib.sha256()
    stream.seek(0)
    for block in iter(lambda: stream.read(1 << 20), b""):
        sha.update(block)
    return sha.hexdigest()


def _write_json(path: Path, data: dict) -> None:
    encoded = json.dumps(data, allow_nan=False).encode("utf-8")
    with atomic_output(path) as out:
        out.write(encoded)


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _load_profile(data: dict) -> VoiceProfile:
    """Los perfiles antiguos pueden omitir campos, pero no cambiar su tipo."""
    profile = VoiceProfile.from_dict(data)
    for name, default in vars(VoiceProfile()).items():
        value = getattr(profile, name)
        if name in _UNDEFINED and value is None:
            setattr(profile, name, math.nan)
            continue
        if default is None and value is None:
            continue
        if isinstance(default, list):
            valid = isinstance(value, list) and all(
                isinstance(item, str) if name == "warnings" else _number(item) for item in value
            )
        elif isinstance(default, int):  # incluye los booleanos, que no son medidas
            valid = type(value) is type(default)
        else:
            valid = _number(value)
        if not valid:
            raise ValueError(f"Valor de perfil incorrecto: {name}")
    if (
        len(profile.times_s) != len(profile.f0_hz)
        or len(profile.vowel_f1) != len(profile.vowel_f2)
        or len(profile.ltas_freq_hz) != len(profile.ltas_db)
    ):
        raise ValueError("Curvas del perfil incompletas")
    return profile


def _history_key(target: str) -> str:
    # La clave que recibe la aplicación incluye el nombre del archivo. Se
    # necesita una referencia estable, no el nombre en claro en el historial.
    return "sha256:" + hashlib.sha256(target.encode("utf-8")).hexdigest()


def _attempts(data: dict, target: str) -> list:
    entries = data.get(_history_key(target), data.get(target, []))
    if not isinstance(entries, list):
        return []
    return [
        a for a in entries
        if isinstance(a, dict) and type(a.get("overall")) in (int, float) and 0 <= a["overall"] <= 100
    ][-200:]


class Store:
    def __init__(self, folder: Optional[Path] = None) -> None:
        self.folder = Path(folder) if folder else data_dir()
        self.folder.mkdir(parents=True, exist_ok=True)
        self._target_wav = self.folder / "objetivo.wav"
        self._target_json = self.folder / "objetivo.json"
        self._history_json = self.folder / "historial.json"

    # ------------------------------------------------------------------ voz objetivo

    def save_target(self, name: str, samples: np.ndarray, sample_rate: int, selection: tuple, profile: VoiceProfile) -> None:
        try:
            values = profile.to_dict()
            for field in _UNDEFINED:
                if math.isnan(values[field]):
                    values[field] = None
            payload = dict(name=ntpath.basename(name), selection=list(selection), profile=values, saved=time.time())
            with atomic_output(self._target_wav) as out:
                save_wav(out, samples, sample_rate)
                # Si se interrumpe el segundo reemplazo nunca se asociará el
                # perfil nuevo con el audio anterior al restaurar la sesión.
                payload["audio_sha256"] = _digest(out)
                _write_json(self._target_json, payload)
        except (OSError, ValueError, TypeError):
            pass  # sin permiso de escritura: se sigue trabajando, solo que no se recuerda

    def load_target(self) -> Optional[dict]:
        if not (self._target_wav.exists() and self._target_json.exists()):
            return None
        try:
            meta = json.loads(self._target_json.read_text(encoding="utf-8"))
            profile = _load_profile(meta["profile"])
            if "audio_sha256" in meta:  # antes se guardaba sin suma
                with self._target_wav.open("rb") as stream:
                    if _digest(stream) != meta["audio_sha256"]:
                        return None
            samples, rate = load_audio(self._target_wav)
            selection = tuple(meta.get("selection", (0.0, samples.size / rate)))
            if len(selection) != 2 or not all(map(_number, selection)) or not 0 <= selection[0] < selection[1]:
                return None
            return dict(
                name=ntpath.basename(meta.get("name", tr("Voz objetivo", "Target voice"))),
                samples=samples,
                sample_rate=rate,
                selection=selection,
                profile=profile,
            )
        except Exception:
            return None

    def clear_target(self) -> bool:
        """Indica si se pudieron retirar ambas copias locales."""
        cleared = True
        for path in (self._target_wav, self._target_json):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                cleared = False
        return cleared

    # ------------------------------------------------------------------ historial

    def _read_history(self) -> dict:
        try:
            data = json.loads(self._history_json.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, RecursionError):
            return {}

    def add_attempt(self, target_key: str, overall: float, scores: dict) -> list:
        """Guarda un intento y devuelve los parecidos globales de todos los intentos con esa voz."""
        data = self._read_history()
        attempts = _attempts(data, target_key)
        if not 0 <= overall <= 100:
            return [a["overall"] for a in attempts]
        data.pop(target_key, None)  # al continuar una serie antigua se conserva con la nueva clave
        data[_history_key(target_key)] = attempts
        # El porcentaje se redondea una sola vez, al dibujarlo.
        attempts.append(dict(when=time.time(), overall=float(overall), scores=scores))
        del attempts[:-200]
        try:
            _write_json(self._history_json, data)
        except (OSError, ValueError, TypeError):
            pass
        return [a["overall"] for a in attempts]

    def history(self, target_key: str) -> list:
        return [a["overall"] for a in _attempts(self._read_history(), target_key)]
