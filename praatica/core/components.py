"""Componentes que se descargan aparte, solo si se usan: ONNX Runtime y los modelos.

Ninguno viene con Praatica. La primera vez que hace falta uno, se instala ONNX
Runtime en el entorno de Praatica (con su propio pip) y se descarga el modelo
dentro de la carpeta del programa, comprobando que llega entero y sin alterar.
Después todo funciona sin internet, y en el propio equipo.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import importlib
import importlib.util
import os
import stat
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from ..i18n import tr
from .paths import atomic_output, tools_dir

ProgressFn = Callable[[float, str], None]

# Versiones fijadas, como en requirements.txt. Hay dos porque ninguna sirve para
# todos: desde la 1.24 ONNX Runtime ya no publica instaladores para Python 3.10,
# para Mac con Intel ni para macOS 13; y la 1.23 no tiene para Python 3.14.
# Se prueba la primera y, si pip no encuentra instalador para este equipo, la otra.
RUNTIME_REQUIREMENT = "onnxruntime==1.24.4"
RUNTIME_FALLBACK = "onnxruntime==1.23.2"
RUNTIME_PINS = (RUNTIME_REQUIREMENT, RUNTIME_FALLBACK)
RUNTIME_MB = 15  # lo que ocupa la descarga de ONNX Runtime (para decírselo a la persona antes)
VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


class ComponentError(Exception):
    """Fallo al preparar o usar un componente; el mensaje se muestra tal cual a la persona."""


@dataclass(frozen=True)
class Model:
    key: str
    filename: str
    url: str
    size: int
    sha256: str
    folder: str  # subcarpeta dentro de «.herramientas»
    title: str  # cómo se nombra ante la persona: «el separador de voz»
    # Otras ediciones del mismo archivo que también valen, como (tamaño, sha256): quien lo
    # publica puede volver a subirlo con el mismo nombre (y ya lo hizo una vez).
    also_valid: tuple = ()
    # Paquetes de Python que necesita además de ONNX Runtime: (nombre al importarlo, requisito de pip, MB).
    packages: tuple = ()

    @property
    def mb(self) -> int:
        return round(self.size / 1e6)

    @property
    def editions(self) -> tuple:
        return ((self.size, self.sha256), *self.also_valid)

    def accepts(self, size: int, sha256: Optional[str] = None) -> bool:
        """¿Es una de las ediciones buenas? Sin ``sha256`` solo se mira el tamaño."""
        return any(size == s and (sha256 is None or sha256 == h) for s, h in self.editions)


SEPARATOR = Model(
    key="separador",
    filename="UVR-MDX-NET-Voc_FT.onnx",
    url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx",
    size=66_762_490,
    sha256="534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
    folder="separador",
    title=tr("el separador de voz", "the voice separator"),
)
VOICEPRINT = Model(
    key="huella",
    filename="wespeaker_en_voxceleb_resnet34_LM.onnx",
    url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
    size=26_530_589,
    sha256="ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
    folder="huella",
    # El 7 de diciembre de 2026 sherpa-onnx lo volvió a subir con un metadato más
    # (feature_normalize_type); los pesos son idénticos: quitándole ese metadato sale,
    # byte a byte, el archivo anterior. Quien ya lo tenga descargado puede seguir con él.
    also_valid=((26_530_550, "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012"),),
    title=tr("el medidor de identidad", "the voice identity model"),
)
PRONUNCIATION = Model(
    key="pronunciacion",
    filename="wav2vec2-xlsr-53-espeak-cv-ft-int8.onnx",
    # El modelo de Meta (facebook/wav2vec2-xlsr-53-espeak-cv-ft, Apache 2.0) pasado a ONNX y
    # comprimido a 8 bits. Fijado a una versión (commit) concreta: no puede cambiar sin que se note.
    url="https://huggingface.co/KraZho/wav2vec2-xlsr-53-espeak-cv-ft-ONNX-int8/resolve/"
    "65a4450e0c663fd15a8e288660246ee8cd3890ab/onnx/model_quantized.onnx",
    size=355_377_040,
    sha256="4a37c09cf848075f9d35e7b9e28418615a1514066009000b5bca9e338313c7bf",
    folder="pronunciacion",
    title=tr("el oído de pronunciación", "the pronunciation model"),
    packages=(("espeakng_loader", "espeakng-loader==0.2.4", 10),),
)
MODELS = {m.key: m for m in (SEPARATOR, VOICEPRINT, PRONUNCIATION)}


# ---------------------------------------------------------------------------
# Dónde está y si ya está listo
# ---------------------------------------------------------------------------


def component_dir(model: Model) -> Path:
    """Carpeta del modelo: dentro de la del programa (junto a lo demás que se descargó), o en la de datos."""
    try:
        return tools_dir(model.folder)
    except OSError as exc:
        raise ComponentError(tr(
            f"No encuentro una carpeta donde guardar {model.title}.",
            f"Couldn’t find a folder to save {model.title}.",
        )) from exc


def model_path(model: Model) -> str:
    return str(component_dir(model) / model.filename)


def runtime_ready() -> bool:
    """¿Está ONNX Runtime instalado, entero? (Se mira de nuevo cada vez: puede instalarse con el programa abierto.)"""
    importlib.invalidate_caches()
    try:
        spec = importlib.util.find_spec("onnxruntime")
    except (ImportError, ValueError):
        return False
    if spec is None or not spec.submodule_search_locations:
        return False
    # Una instalación cortada a medias deja la carpeta sin la parte compilada.
    return any(any((Path(folder) / "capi").glob("onnxruntime_pybind11_state*")) for folder in spec.submodule_search_locations)


def cached_digest(path: Path, size: int) -> str:
    """SHA-256 por bloques, leyendo como máximo un byte más que el tamaño previsto."""
    digest = hashlib.sha256()
    done = 0
    with path.open("rb") as saved:
        while block := saved.read(min(1 << 20, size - done + 1)):
            done += len(block)
            if done > size:
                return ""
            digest.update(block)
    return digest.hexdigest() if done == size else ""


def model_ready(model: Model, path: Optional[str] = None) -> bool:
    """Consulta rápida de la interfaz. Con una ruta explícita, comprueba también el SHA-256.

    Antes de cargar el modelo, el proceso auxiliar hace la comprobación completa.
    Si falla, deja una marca para que la ventana vuelva a ofrecer la descarga sin
    tener que leer cientos de MB cada vez que se escribe una letra.
    """
    try:
        p = Path(model_path(model) if path is None else path)
        info = p.stat()
        if not stat.S_ISREG(info.st_mode) or not model.accepts(info.st_size):
            return False
        # La marca solo corresponde a esta copia. Una sustitución atómica la deja obsoleta.
        marker = p.with_name(f".{model.key}-{info.st_ino:x}-{info.st_mtime_ns:x}.invalido")
        if path is None:
            return not marker.exists()
        if model.accepts(info.st_size, cached_digest(p, info.st_size)):
            return True
        marker.touch(exist_ok=False)
        return False
    except (ComponentError, OSError):
        return False


def package_ready(name: str) -> bool:
    importlib.invalidate_caches()
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def missing_packages(models: Iterable[Model]) -> list:
    """Los paquetes extra que faltan para estos modelos: [(nombre, requisito, MB)], sin repetir."""
    seen, out = set(), []
    for model in models:
        for name, requirement, mb in model.packages:
            if name not in seen and not package_ready(name):
                seen.add(name)
                out.append((name, requirement, mb))
    return out


def is_ready(model: Model) -> bool:
    return runtime_ready() and model_ready(model) and not missing_packages([model])


def download_size_mb(models: Iterable[Model]) -> int:
    """Cuánto falta por descargar para tener listos estos modelos (0 si ya está todo)."""
    models = list(models)
    extra = sum(mb for _, _, mb in missing_packages(models))
    return (0 if runtime_ready() else RUNTIME_MB) + extra + sum(m.mb for m in models if not model_ready(m))


# ---------------------------------------------------------------------------
# Instalación (una sola vez)
# ---------------------------------------------------------------------------


def _python_for_pip(python: Optional[str] = None) -> str:
    """El Python del entorno de Praatica, en su versión de consola (en Windows el programa va con pythonw)."""
    exe = Path(python or sys.executable)
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists():
        exe = exe.with_name("python.exe")
    return str(exe)


def install_command(python: Optional[str] = None, requirement: str = RUNTIME_REQUIREMENT) -> list:
    """La orden de pip que instala ONNX Runtime en el entorno de Praatica.

    numpy se fija a la versión que ya hay: está cargado en el programa abierto y,
    en Windows, pip no podría reemplazarlo.
    """
    return [
        _python_for_pip(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
        "--no-warn-script-location", "--only-binary=:all:", requirement, f"numpy=={np.__version__}",
    ]


def _no_installer_for_this_machine(output: str) -> bool:
    """¿Falló pip solo porque esa versión no tiene instalador para este equipo?"""
    return "No matching distribution" in output or "Could not find a version" in output


def install_packages(requirements: list, python: Optional[str] = None) -> None:
    """Instala con pip paquetes extra (fijados y con instalador listo, sin compilar nada)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PIP_PROGRESS_BAR="off")
    cmd = [
        _python_for_pip(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
        "--no-warn-script-location", "--only-binary=:all:", *requirements,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, creationflags=flags, env=env
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ComponentError(tr(
            "No pude instalar los componentes ({}).",
            "Couldn’t install the components ({}).",
        ).format(exc)) from exc
    if result.returncode != 0:
        detail = [line.strip() for line in (result.stderr or result.stdout or "").splitlines() if line.strip()]
        raise ComponentError(
            tr(
                "No pude instalar los componentes. Revisa la conexión a internet y vuelve a intentarlo.",
                "Couldn’t install the components. Check your internet connection and try again.",
            )
            + (f" ({detail[-1]})" if detail else "")
        )


def install_runtime(python: Optional[str] = None) -> None:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    # Lo que escriba pip se lee en UTF-8 (en Windows, por defecto, iría en otra codificación).
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PIP_PROGRESS_BAR="off")
    result = None
    for requirement in RUNTIME_PINS:
        try:
            result = subprocess.run(
                install_command(python, requirement),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1800,
                creationflags=flags,
                env=env,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ComponentError(tr(
                "No pude instalar los componentes ({}).",
                "Couldn’t install the components ({}).",
            ).format(exc)) from exc
        if result.returncode == 0 and runtime_ready():
            return
        # Otra versión solo arregla la falta de instalador. (Sin internet pip dice lo mismo:
        # se prueba la otra en balde, pero sale enseguida con el mismo aviso.)
        if not _no_installer_for_this_machine((result.stderr or "") + (result.stdout or "")):
            break
    detail = [line.strip() for line in (result.stderr or result.stdout or "").splitlines() if line.strip()]
    raise ComponentError(
        tr(
            "No pude instalar los componentes. Revisa la conexión a internet y vuelve a intentarlo.",
            "Couldn’t install the components. Check your internet connection and try again.",
        )
        + (f" ({detail[-1]})" if detail else "")
    )


def download(model: Model, progress: Optional[ProgressFn] = None, dest: Optional[str] = None) -> str:
    """Descarga el modelo (comprobando que llega entero y sin alterar) y devuelve su ruta."""
    target = Path(dest or model_path(model))
    limit = max(size for size, _ in model.editions)
    digest = hashlib.sha256()
    done = 0
    try:
        request = urllib.request.Request(model.url, headers={"User-Agent": "Praatica"})
        with atomic_output(target) as out, urllib.request.urlopen(request, timeout=60) as response:
            while block := response.read(min(1 << 20, limit - done + 1)):
                done += len(block)
                if done > limit:
                    break
                out.write(block)
                digest.update(block)
                if progress:
                    progress(done / limit, tr(
                        f"Descargando {model.title} ({done / 1e6:.0f} de {model.mb} MB)",
                        f"Downloading {model.title} ({done / 1e6:.0f} of {model.mb} MB)",
                    ))
            if not model.accepts(done, digest.hexdigest()):
                title = model.title[0].upper() + model.title[1:]
                raise ComponentError(tr(
                    f"{title} no se descargó bien (llegó incompleto o distinto). Vuelve a intentarlo.",
                    f"{title} didn’t download correctly. The file is incomplete or has changed. Please try again.",
                ))
    except (OSError, http.client.HTTPException) as exc:
        raise ComponentError(tr(
            f"No pude descargar {model.title}. Revisa la conexión a internet y el espacio disponible.",
            f"Couldn’t download {model.title}. Check your internet connection and available disk space.",
        )) from exc
    return str(target)


def prepare(models: Iterable[Model], progress: Optional[ProgressFn] = None, python: Optional[str] = None) -> dict:
    """Instala ONNX Runtime (y los paquetes extra) si faltan y descarga los modelos que falten. Devuelve {clave: ruta}.

    ``python`` es el intérprete del entorno de Praatica (el del programa abierto), con el que se llama a pip.
    """
    models = list(models)
    if not runtime_ready():
        if progress:
            progress(0.0, tr("Instalando los componentes (solo esta vez)", "Installing components (one-time setup)"))
        install_runtime(python)
    extra = missing_packages(models)
    if extra:
        if progress:
            progress(0.0, tr("Instalando los componentes (solo esta vez)", "Installing components (one-time setup)"))
        install_packages([requirement for _, requirement, _ in extra], python)
        if missing_packages(models):
            raise ComponentError(tr(
                "No pude instalar los componentes. Vuelve a intentarlo.",
                "Couldn’t install the components. Please try again.",
            ))
    for model in models:
        if not model_ready(model, model_path(model)):
            download(model, progress)
    return {m.key: model_path(m) for m in models}


# ---------------------------------------------------------------------------
# Usarlos
# ---------------------------------------------------------------------------


def _windows_runtime_dirs() -> None:
    """En Windows, ONNX Runtime necesita las bibliotecas de C++ de Microsoft (MSVCP140).

    Casi todos los equipos las tienen; si faltan, se usan las que trae Qt para Python,
    que ya está instalado con Praatica.
    """
    if sys.platform != "win32":
        return
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    if all((system / name).is_file() for name in ("msvcp140.dll", "msvcp140_1.dll")):
        return
    try:
        spec = importlib.util.find_spec("shiboken6")
    except (ImportError, ValueError):
        return
    for folder in (spec.submodule_search_locations or []) if spec else []:
        if (Path(folder) / "msvcp140.dll").is_file():
            try:
                os.add_dll_directory(folder)
            except OSError:
                pass


def import_runtime():
    importlib.invalidate_caches()
    _windows_runtime_dirs()
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as exc:
        raise ComponentError(tr(
            "Faltan los componentes: vuelve a intentarlo para instalarlos.",
            "Some components are missing. Try again to install them.",
        )) from exc
    except ImportError as exc:  # en Windows: «DLL load failed»
        raise ComponentError(
            tr(
                "No pude cargar los componentes: a Windows le faltan las bibliotecas de C++ de Microsoft. "
                f"Instálalas desde {VC_REDIST_URL} y vuelve a intentarlo.",
                "Couldn’t load the components. Windows is missing the Microsoft C++ libraries. "
                f"Install them from {VC_REDIST_URL} and try again.",
            )
        ) from exc
    return ort


def open_session(path: str, title: str):
    """Una sesión de ONNX Runtime para el modelo de ``path``, con poca memoria y sin avisos."""
    model = next((m for m in MODELS.values() if m.title == title), None)
    if model is None or not path or not model_ready(model, path):
        raise ComponentError(tr(
            f"No pude verificar {title}. Vuelve a descargarlo para continuar.",
            f"Couldn’t verify {title}. Download it again to continue.",
        ))
    ort = import_runtime()
    try:
        options = ort.SessionOptions()
        options.log_severity_level = 3  # solo errores: los avisos de ONNX Runtime no le dicen nada a nadie
        # Sin la reserva de memoria de ONNX Runtime el pico baja mucho (de casi 3 GB a 1.5 GB al separar).
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as exc:  # archivo dañado, falta de memoria…
        raise ComponentError(tr(
            "No pude abrir {title} ({detail}).",
            "Couldn’t open {title} ({detail}).",
        ).format(title=title, detail=str(exc).strip()[:200])) from exc


@contextlib.contextmanager
def low_priority():
    """Un cálculo largo ocupa el procesador un buen rato: en Windows se le da menos prioridad que a la ventana."""
    restore = None
    if sys.platform == "win32":
        try:
            import ctypes

            kernel = ctypes.WinDLL("kernel32")  # una copia propia: los tipos de aquí no afectan a nadie más
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.GetPriorityClass.argtypes = [ctypes.c_void_p]
            kernel.GetPriorityClass.restype = ctypes.c_uint32
            kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            process = kernel.GetCurrentProcess()
            before = kernel.GetPriorityClass(process)
            if before and kernel.SetPriorityClass(process, 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
                restore = lambda: kernel.SetPriorityClass(process, before)  # noqa: E731
        except Exception:
            restore = None
    try:
        yield
    finally:
        if restore is not None:
            try:
                restore()
            except Exception:
                pass
