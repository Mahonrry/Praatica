"""Dónde guarda Praatica sus cosas en este equipo.

Este módulo solo usa la biblioteca estándar de Python: tiene que poder
cargarse aunque falte todo lo demás, porque de él depende el registro de
fallos.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from pathlib import Path
from typing import BinaryIO, Iterator


def data_dir() -> Path:
    """Carpeta de datos de la aplicación según el sistema operativo."""
    override = os.environ.get("PRAATICA_DATOS")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Praatica"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Praatica"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "praatica"
    base.mkdir(parents=True, exist_ok=True)
    return base


def tools_dir(name: str) -> Path:
    """Carpeta de un componente. Una ubicación explícita mantiene aisladas las pruebas."""
    override = os.environ.get("PRAATICA_HERRAMIENTAS")
    if override:
        return _writable_dir(Path(override) / name)
    try:
        return _writable_dir(Path(__file__).resolve().parents[2] / ".herramientas" / name)
    except OSError:
        return _writable_dir(data_dir() / name)


def _writable_dir(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    # Dos procesos pueden comprobar el directorio a la vez. Cada uno crea su propia prueba.
    with tempfile.TemporaryFile(dir=folder):
        pass
    return folder


@contextlib.contextmanager
def atomic_output(target: Path) -> Iterator[BinaryIO]:
    """Publica el archivo solo al cerrar correctamente y conserva el anterior ante un fallo."""
    out = tempfile.NamedTemporaryFile(dir=target.parent, suffix=".parte", delete=False)
    partial = Path(out.name)
    try:
        with out:
            yield out
        partial.replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            partial.unlink()
        raise


def settings_path() -> str:
    """Archivo de preferencias (tema, micrófono, tamaño de ventana)."""
    return str(data_dir() / "ajustes.ini")


def log_path() -> Path:
    """Archivo de texto donde se anotan los fallos."""
    return data_dir() / "registro.txt"
