"""Registro de fallos.

Abierta desde su icono, la aplicación no tiene consola: sin esto, un error
simplemente desaparecería. Aquí se anota en ``registro.txt`` (en la carpeta de
datos) qué pasó, y si el fallo impide abrir la ventana se muestra un aviso.

Solo usa la biblioteca estándar: tiene que funcionar justo cuando lo demás
no funciona.
"""

from __future__ import annotations

import faulthandler
import os
import platform
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from . import APP_NAME, __version__
from .core.paths import log_path
from .i18n import tr

MAX_LOG_BYTES = 400 * 1024  # al pasar de aquí se conserva solo la parte final
MAX_REPORTS = 40  # un fallo que se repite en cada cuadro no debe llenar el disco
MAX_MESSAGE = 16_384

_log = None  # archivo de registro abierto (o None si no se pudo abrir)
_lock = threading.Lock()
_reports = 0
_notified = False
_listener: Optional[Callable[[str], None]] = None  # la ventana se apunta aquí para avisar del primer fallo
_previous_hook = sys.excepthook
_private_paths = []


def install() -> None:
    """Prepara el registro. Se llama una vez, lo primero al arrancar."""
    global _log, _previous_hook
    if _log is None:
        _log = _open_log()
    ensure_streams()
    if sys.excepthook is not _on_exception:
        _previous_hook = sys.excepthook
        sys.excepthook = _on_exception
    threading.excepthook = _on_thread_exception
    if _log is not None:
        try:  # si Praat, Qt o el audio hacen caer el proceso, queda dicho por dónde iba Python
            faulthandler.enable(file=_log)
        except Exception:
            pass
    write(
        f"=== {APP_NAME} {__version__} · {time.strftime('%Y-%m-%d %H:%M:%S')} · Python {platform.python_version()} "
        f"· {platform.platform()} · {platform.machine()}"
    )


def ensure_streams() -> None:
    """Sin consola (pythonw en Windows) no hay salida estándar: se le da una para que nada falle al escribir."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = _log if _log is not None else open(os.devnull, "w", encoding="utf-8")


def _open_log():
    try:
        path = log_path()
        # Los rastreos incluyen rutas absolutas, a menudo con el nombre del usuario.
        _private_paths.clear()
        for folder, alias in (
            (path.parent, "[datos]"),
            (Path(__file__).resolve().parent.parent, "[Praatica]"),
            (Path.home(), "[usuario]"),
        ):
            if folder.is_absolute() and folder.parent != folder:
                _private_paths.append((re.compile(re.escape(str(folder)), re.I if os.name == "nt" else 0), alias))
        if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
            with path.open("rb") as src:
                src.seek(-(MAX_LOG_BYTES // 2), os.SEEK_END)
                tail = src.read(MAX_LOG_BYTES // 2)
            # El corte puede caer en mitad de una línea o un carácter UTF-8.
            path.write_bytes(tail.partition(b"\n")[2])
        return open(path, "a", encoding="utf-8", errors="replace", buffering=1)
    except (OSError, RuntimeError):
        return None


def write(text: str) -> None:
    """Añade una línea al registro."""
    if _log is None:
        return
    with _lock:
        try:
            if len(text) > MAX_MESSAGE:
                text = text[: MAX_MESSAGE // 2] + "\n[…]\n" + text[-MAX_MESSAGE // 2 :]
            for pattern, alias in _private_paths:
                text = pattern.sub(alias, text)
            _log.write(text.rstrip("\n") + "\n")
            _log.flush()
        except (OSError, ValueError):
            pass


def set_listener(listener: Optional[Callable[[str], None]]) -> None:
    """``listener(resumen)`` se llama con el primer fallo inesperado de la sesión."""
    global _listener
    _listener = listener


def report(where: str, exc: BaseException, notify: bool = True) -> None:
    """Anota un fallo inesperado con todo su detalle.

    Con ``notify`` se avisa además a la ventana (solo la primera vez en la
    sesión); se pasa ``False`` cuando quien llama ya muestra su propio mensaje.
    """
    global _reports, _notified
    with _lock:
        _reports += 1
        count = _reports
    if count > MAX_REPORTS:
        return
    detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    write(f"--- {time.strftime('%H:%M:%S')} · {where}\n{detail}")
    if count == MAX_REPORTS:
        write("(demasiados fallos en esta sesión: dejo de anotarlos)")
    if notify and not _notified and _listener is not None:
        _notified = True
        try:
            _listener(summary(exc))
        except Exception:
            pass


def summary(exc: BaseException) -> str:
    """El fallo en una línea."""
    lines = "".join(traceback.format_exception_only(type(exc), exc)).strip().splitlines()
    return lines[-1] if lines else type(exc).__name__


def _on_exception(exc_type, exc, tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        _previous_hook(exc_type, exc, tb)
        return
    report("Fallo inesperado", exc if exc is not None else exc_type())
    if sys.stderr is not _log:  # con consola, que también se vea ahí
        try:
            _previous_hook(exc_type, exc, tb)
        except Exception:
            pass


def _on_thread_exception(args) -> None:
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread is not None else "?"
    report(f"Fallo en el hilo «{name}»", args.exc_value if args.exc_value is not None else args.exc_type())


def startup_failure(exc: BaseException) -> None:
    """La aplicación no llegó a abrir su ventana: se anota y se le dice a la persona."""
    report("No se pudo abrir la aplicación", exc)
    where = str(log_path()) if _log is not None else ""
    detail = summary(exc)
    message = tr(
        f"{APP_NAME} no pudo abrirse.\n\n{detail}\n\n"
        + (f"El detalle completo quedó en:\n{where}\n\n" if where else "")
        + "Para volver a preparar el entorno, cierra Praatica, cambia el nombre de la carpeta «.venv» "
        "junto a «Iniciar Praatica» y abre el lanzador de nuevo.",
        f"{APP_NAME} could not start.\n\n{detail}\n\n"
        + (f"The full report is in\n{where}\n\n" if where else "")
        + "To rebuild the environment, close Praatica, rename the “.venv” folder next to the Praatica launcher "
        "and open the launcher again.",
    )
    if sys.platform == "win32" and sys.__stderr__ is None:
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, APP_NAME, 0x10)  # icono de error
            return
        except Exception:
            pass
    try:
        print(message, file=sys.__stderr__ or sys.stderr)
    except Exception:
        pass
