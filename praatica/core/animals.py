"""Biblioteca de sonidos de animales para imitar.

Un sonido de animal no tiene autor, pero su grabación sí: quien graba tiene
derechos sobre ella. Por eso aquí solo hay grabaciones que sus autores dejaron
en dominio público (CC0), y de cada una se guarda de dónde viene.

No vienen con Praatica: se descargan la primera vez que se piden (unos 2.5 MB),
desde las copias publicadas en GitHub, fijadas a una versión concreta y
comprobadas una a una.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ..i18n import tr
from .components import ComponentError, cached_digest
from .paths import atomic_output, tools_dir

ProgressFn = Callable[[float, str], None]

_FARM = ("DJWoodZ/Animal-Sounds", "0fd2848e54f6278c47ed7592e7ff90488e3a6e87")
_CC0_POOL = ("lavenderdotpet/CC0-Public-Domain-Sounds", "f2b6264f9ab89fabc266914c3654685d68c5a39b")


@dataclass(frozen=True)
class Sound:
    key: str
    name: str  # cómo se muestra: «Vaca (mugido)»
    repo: tuple  # (dueño/repositorio, versión fijada)
    path: str  # dentro del repositorio
    size: int
    sha256: str
    author: str
    note: str = ""

    @property
    def url(self) -> str:
        repo, commit = self.repo
        return f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(self.path)}"

    @property
    def filename(self) -> str:
        return self.key + Path(self.path).suffix.lower()


_FARM_AUTHOR = tr("Proyecto Animal-Sounds de DJWoodZ (sonidos CC0)", "DJWoodZ’s Animal-Sounds project (CC0 sounds)")
_CAT_AUTHOR = tr(
    "Ben Burnes (Abstraction), «Micro Pack - Cat Meows» (CC0)",
    "Ben Burnes (Abstraction), “Micro Pack - Cat Meows” (CC0)",
)
_CREATURE_AUTHOR = tr(
    "Pack «80 CC0 creature SFX» (CC0), en la colección CC0-Public-Domain-Sounds",
    "“80 CC0 creature SFX” pack (CC0), from the CC0-Public-Domain-Sounds collection",
)

SOUNDS = (
    Sound("vaca", tr("Vaca (mugido)", "Cow (moo)"), _FARM, "src/sounds/cow-moo.ogg", 17895,
          "e43f15885099b5608fd19a3e4d564e6d89e420d0469185951a8320a6022187c1", _FARM_AUTHOR),
    Sound("oveja", tr("Oveja (balido)", "Sheep (baa)"), _FARM, "src/sounds/sheep-baa.ogg", 7353,
          "c9bc2438ce6200785333c66db814800063fa5d5ae223f11dff1723c431b8b957", _FARM_AUTHOR),
    Sound("gallina", tr("Gallina (cacareo)", "Hen (cluck)"), _FARM, "src/sounds/chicken-cluck.ogg", 10939,
          "ef845950689159377fe042b5e4e51985067b646f4abd3eec94b7d69aaa353dd2", _FARM_AUTHOR),
    Sound("cerdo", tr("Cerdo (gruñido)", "Pig (oink)"), _FARM, "src/sounds/pig-oink.ogg", 13313,
          "82a2cd86ac0e11260d95bf2c5a5cdd2e49634ad7cbc398f97d0ac908dcb070a7", _FARM_AUTHOR,
          tr(
              "Casi no tiene tono: aquí cuentan la duración y la forma del sonido.",
              "There’s very little pitch here. Focus on the duration and shape of the sound.",
          )),
    Sound("gato-1", tr("Gato (maullido corto)", "Cat (short meow)"), _CC0_POOL,
          "Micro Pack - Cat Meows/Cat Meows - Food Time 7.wav", 158804,
          "f4db5a13f5fb344bf7034e73eca5b82974ef936b21b712db41576b6fa50f3d6a", _CAT_AUTHOR),
    Sound("gato-2", tr("Gato (maullido grave)", "Cat (low meow)"), _CC0_POOL,
          "Micro Pack - Cat Meows/Cat Meows - Food Time 2.wav", 132344,
          "bb1a3ce543e3101f0b8a3be642f89b70b8bdb564f5fade42ccdf6b39069b35f7", _CAT_AUTHOR),
    Sound("gato-3", tr("Gato (maullido largo)", "Cat (long meow)"), _CC0_POOL,
          "Micro Pack - Cat Meows/Cat Meows - Food Time 13.wav", 211724,
          "a9e721dccee0c7c53d6728108171891a092c2010d78f4de97d37b0ed6ba396e0", _CAT_AUTHOR),
    Sound("gato-4", tr("Gato (muchos maullidos)", "Cat (several meows)"), _CC0_POOL,
          "Micro Pack - Cat Meows/Cat Meows - Feeding Frenzy.wav", 1975040,
          "39e702f99fe8e61ba15ff1e8ede1aca8261e297b06a609bba375e41cc393e5d4", _CAT_AUTHOR),
    Sound("perro", tr("Perro (ladrido)", "Dog (bark)"), _CC0_POOL, "80-CC0-creature-SFX/barking_01.ogg", 17341,
          "f9b32cc139f0b8e7ae1f3b2409c08f374faa3d3a0935beb85b13e822d84bbb3d", _CREATURE_AUTHOR,
          tr(
              "Efecto de sonido de un pack para videojuegos: puede no ser un perro grabado.",
              "This video game sound effect may not be a recording of a real dog.",
          )),
    Sound("lobo", tr("Lobo (aullido)", "Wolf (howl)"), _CC0_POOL, "80-CC0-creature-SFX/howl.ogg", 25641,
          "e63e29a219dfbe64724525600f36db7aab6017145650ffbc92763f87181c7825", _CREATURE_AUTHOR,
          tr(
              "Efecto de sonido de un pack para videojuegos: puede no ser un lobo grabado.",
              "This video game sound effect may not be a recording of a real wolf.",
          )),
)
BY_KEY = {s.key: s for s in SOUNDS}
TOTAL_MB = round(sum(s.size for s in SOUNDS) / 1e6, 1)


def library_dir() -> Path:
    """Dentro de la carpeta del programa, o en la de datos si ahí no se puede escribir."""
    try:
        return tools_dir("animales")
    except OSError as exc:
        raise ComponentError(tr(
            "No encuentro una carpeta donde guardar los sonidos.",
            "Couldn’t find a folder to save the sounds.",
        )) from exc


def sound_path(sound: Sound, folder: Optional[Path] = None) -> Path:
    return (folder or library_dir()) / sound.filename


def available(folder: Optional[Path] = None) -> list:
    """Los sonidos ya descargados (enteros)."""
    try:
        folder = folder or library_dir()
    except ComponentError:
        return []
    ready = []
    for sound in SOUNDS:
        path = sound_path(sound, folder)
        try:
            if path.is_file() and cached_digest(path, sound.size) == sound.sha256:
                ready.append(sound)
        except OSError:
            continue
    return ready


def is_ready(folder: Optional[Path] = None) -> bool:
    return len(available(folder)) == len(SOUNDS)


def _fetch(sound: Sound, dest: Path) -> None:
    try:
        request = urllib.request.Request(sound.url, headers={"User-Agent": "Praatica"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(sound.size + 1)
        if len(data) != sound.size or hashlib.sha256(data).hexdigest() != sound.sha256:
            raise ComponentError(tr(
                f"El sonido «{sound.name}» no se descargó bien (llegó distinto). Vuelve a intentarlo.",
                f"The download for “{sound.name}” didn’t match the expected file. Please try again.",
            ))
        with atomic_output(dest) as out:
            out.write(data)
    except (OSError, http.client.HTTPException) as exc:
        raise ComponentError(tr(
            "No pude descargar los sonidos. Revisa la conexión a internet y el espacio disponible.",
            "Couldn’t download the sounds. Check your internet connection and available disk space.",
        )) from exc


def download(progress: Optional[ProgressFn] = None, folder: Optional[Path] = None) -> list:
    """Descarga los que falten. Devuelve la lista de sonidos disponibles."""
    folder = folder or library_dir()
    ready = available(folder)
    missing = [s for s in SOUNDS if s not in ready]
    for k, sound in enumerate(missing):
        if progress:
            progress(k / max(1, len(missing)), tr(
                f"Descargando los sonidos ({k + 1} de {len(missing)})",
                f"Downloading sounds ({k + 1} of {len(missing)})",
            ))
        _fetch(sound, sound_path(sound, folder))
    credits = [
        dict(sonido=s.name, autor=s.author, licencia=tr("CC0 1.0 (dominio público)", "CC0 1.0 (public domain)"),
             fuente=s.url, nota=s.note)
        for s in SOUNDS
    ]
    with atomic_output(folder / "CREDITOS.json") as out:
        out.write(json.dumps(credits, ensure_ascii=False, indent=1).encode("utf-8"))
    if progress:
        progress(1.0, tr("Sonidos listos", "Sounds ready"))
    return available(folder)
