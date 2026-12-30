#!/bin/sh
# ---------------------------------------------------------------------------
#  Praatica launcher for macOS and Linux.
#
#  On first launch, Praatica sets up a local environment (.venv) with
#  its dependencies. Later launches reuse that environment.
#  Downloaded components stay in this folder.
#
#  This is the counterpart to "Iniciar Praatica.bat" on Windows.
# ---------------------------------------------------------------------------

CDPATH='' cd "$(dirname "$0")" || exit 1
AQUI=$(pwd)

PY=".venv/bin/python"
LISTO=".venv/praatica-listo.txt"
UVDIR=".herramientas/uv"
# Pin the uv version and verify the download against its SHA-256 checksum.
UV_VERSION="0.13.14"

# Keep the uv and pip download caches in this folder.
export UV_PYTHON_INSTALL_DIR="$AQUI/.herramientas/python"
export UV_CACHE_DIR="$AQUI/.herramientas/cache-uv"
export PIP_CACHE_DIR="$AQUI/.herramientas/cache-pip"

abrir() {
    exec "$PY" -m praatica
}

fallo() {
    echo
    for linea in "$@"; do echo "  $linea"; done
    echo
    exit 1
}

fallo_descarga() {
    fallo "The download failed. Check your internet connection and open this file" \
          "again. If the problem persists, install Python 3.12 from" \
          "https://www.python.org/downloads/ and try again."
}

fallo_entorno() {
    fallo "Praatica could not create its environment in this folder." \
          "Move the entire folder somewhere you can write to, such as" \
          "Documents, and open this file again."
}

# Compute the SHA-256 checksum with sha256sum on Linux or shasum on macOS.
suma_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

fallo_componentes() {
    fallo "Praatica could not download or install the components. Check your" \
          "internet connection and open this file again to resume setup."
}

# Check that the launcher is still with the rest of Praatica.
# It might have been copied to another folder on its own.
if [ ! -f requirements.txt ] || [ ! -f praatica/__main__.py ]; then
    fallo "Keep this launcher in the same folder as the rest of Praatica." \
          "Extract the entire folder and open the launcher from there."
fi

# Parselmouth has no installer for Linux on ARM processors, such as
# those in a Raspberry Pi. Check before starting setup.
if [ "$(uname -s)" = "Linux" ] && [ ! -f "$LISTO" ]; then
    case "$(uname -m)" in
        arm64 | aarch64 | armv7l | armv6l)
            fallo "Praatica does not yet support Linux on ARM because the Praat" \
                  "engine has no installer for that platform. You can use Windows," \
                  "macOS or Linux on an Intel or AMD processor." ;;
    esac
fi

# Reuse the environment only when its Python belongs to this folder.
entorno_sirve() {
    [ -x "$PY" ] && [ -f .venv/pyvenv.cfg ] &&
        "$PY" -I -c "import sys, pathlib, pip; raise SystemExit(0 if sys.prefix != sys.base_prefix and pathlib.Path(sys.prefix).samefile('.venv') else 1)" >/dev/null 2>&1
}

# Preserve the previous environment if the program moved or setup failed.
guardar_entorno() {
    if [ -e .venv ] || [ -L .venv ]; then
        anterior=$(mktemp -d ./.venv.anterior.XXXXXXXX) || fallo_entorno
        mv .venv "$anterior/" || fallo_entorno
        echo "  Saved the previous environment in $anterior"
    fi
}

# --- Open Praatica if the environment is ready --------------------------------
if [ -f "$LISTO" ]; then
    if [ "$(cat "$LISTO")" = "$AQUI" ] && entorno_sirve; then
        abrir
    fi
    # The environment stores the original folder path. Rebuild it after a move.
    echo
    echo "  Praatica needs to rebuild its environment."
    guardar_entorno
fi

echo
echo "  Setting up Praatica for the first time."
echo "  This takes a few minutes and requires an internet connection."
echo

if ! entorno_sirve; then
    guardar_entorno

    # --- 1) Check installed Python versions (3.10 to 3.14) in order of preference ---
    for candidato in python3.12 python3.13 python3.11 python3.10 python3.14 python3 python; do
        ruta=$(command -v "$candidato" 2>/dev/null) || continue
        # On macOS, /usr/bin/python3 may be a stub. Without the Apple developer
        # tools, it opens an installation prompt instead of starting Python.
        if [ "$ruta" = "/usr/bin/python3" ] && [ "$(uname -s)" = "Darwin" ] && ! xcode-select -p >/dev/null 2>&1; then
            continue
        fi
        "$candidato" -I -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >/dev/null 2>&1 || continue
        echo "  Creating the environment with $candidato..."
        "$candidato" -I -m venv .venv >/dev/null 2>&1
        if entorno_sirve; then
            break
        fi
        # Some Python installations lack the module for creating virtual environments.
        guardar_entorno
    done
fi

if ! entorno_sirve; then
    # --- 2) Use uv to download Python if needed -----------------------------------
    echo "  Praatica needs a compatible version of Python."
    echo "  Downloading a copy just for Praatica into this folder."
    echo
    if [ ! -x "$UVDIR/uv" ]; then
        case "$(uname -s)-$(uname -m)" in
            Darwin-arm64 | Darwin-aarch64)
                plataforma="aarch64-apple-darwin"
                suma="698daab0890891db80485b6f400c1952b322c651f0a2a0213ce933da91e6a368" ;;
            Darwin-x86_64)
                plataforma="x86_64-apple-darwin"
                suma="6d070845aa31c6733cc1e6e1900ffbbbfbaad6069a5a52a6ce5f745f179c9c3b" ;;
            Linux-x86_64 | Linux-amd64)
                plataforma="x86_64-unknown-linux-gnu"
                suma="7102a7a85acbd33cd847451ead0b1e955ce28029e17ddb6bcc2bbc35f8fa2595" ;;
            *) fallo_descarga ;;
        esac
        mkdir -p "$UVDIR" || fallo_entorno
        paquete=$(mktemp "$UVDIR/uv.tar.gz.XXXXXXXX") || fallo_entorno
        curl --proto '=https' -LsSf -o "$paquete" "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$plataforma.tar.gz" || fallo_descarga
        if [ "$(suma_sha256 "$paquete")" != "$suma" ]; then
            rm -f "$paquete"
            fallo_descarga
        fi
        tar -xzf "$paquete" -C "$UVDIR" --strip-components=1 || fallo_descarga
        rm -f "$paquete"
        [ -x "$UVDIR/uv" ] || fallo_descarga
    fi
    echo "  Downloading Python..."
    "$UVDIR/uv" venv --seed --python 3.12 .venv || fallo_entorno
    entorno_sirve || fallo_entorno
fi

echo "  Downloading Praat, Qt and audio components. This may take a few minutes..."
echo
"$PY" -I -m pip --require-virtualenv install --disable-pip-version-check -r requirements.txt || fallo_componentes
if ! "$PY" -c "import parselmouth, PySide6, sounddevice, numpy, imageio_ffmpeg"; then
    # On Linux, sounddevice requires the system PortAudio library.
    if [ "$(uname -s)" = "Linux" ] && ! "$PY" -c "import sounddevice" >/dev/null 2>&1; then
        fallo "Praatica needs two system libraries for audio and the interface." \
              "On Ubuntu or Debian, install them with the following command." \
              "" \
              "    sudo apt install libportaudio2 libxcb-cursor0" \
              "" \
              "On Fedora, run sudo dnf install portaudio xcb-util-cursor." \
              "Then open this file again."
    fi
    fallo_componentes
fi
printf '%s\n' "$AQUI" > "$LISTO" || fallo_entorno
echo
echo "  Setup complete. Opening Praatica..."
abrir
