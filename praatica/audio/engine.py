"""Entrada y salida de audio: micrófono, grabación y reproducción.

Todo pasa por PortAudio (biblioteca ``sounddevice``). El micrófono se abre una
vez y su audio va a un búfer circular; de ahí leen el análisis en vivo (los
últimos milisegundos) y la grabación (todo lo que llega mientras está activa).

Si el equipo no tiene PortAudio o no hay micrófono, el motor sigue
funcionando sin entrada: se pueden importar archivos y usar la demostración.
"""

from __future__ import annotations

import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import diagnostics
from ..i18n import tr

try:
    import sounddevice as sd
except Exception:  # PortAudio no está instalado (típico en Linux recién instalado)
    sd = None

RING_SECONDS = 30.0
MAX_RECORD_SECONDS = 120.0


class AudioError(Exception):
    """Fallo de audio; el mensaje se muestra tal cual a la persona."""


def _start_stream(stream) -> None:
    """PortAudio ya ha abierto el dispositivo aunque falle el arranque."""
    try:
        stream.start()
    except Exception:
        with suppress(Exception):
            stream.close()
        raise


@dataclass
class InputDevice:
    index: int
    name: str
    is_default: bool
    sample_rate: int
    channels: int


class _Ring:
    """Búfer circular de un solo escritor (el hilo de audio) y varios lectores."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self._data = np.zeros(int(RING_SECONDS * sample_rate), dtype=np.float32)
        self._written = 0
        self._lock = threading.Lock()

    def write(self, block: np.ndarray) -> None:
        n = block.size
        size = self._data.size
        if n >= size:
            block, n = block[-size:], size
        with self._lock:
            pos = self._written % size
            first = min(n, size - pos)
            self._data[pos : pos + first] = block[:first]
            if first < n:
                self._data[: n - first] = block[first:]
            self._written += n

    def tail(self, n: int) -> tuple[np.ndarray, int]:
        """Las últimas ``n`` muestras (o las que haya) y el total escrito hasta ahora."""
        size = self._data.size
        with self._lock:
            written = self._written
            n = int(min(n, written, size))
            end = written % size
            if n <= end:
                out = self._data[end - n : end].copy()
            else:
                out = np.concatenate((self._data[size - (n - end) :], self._data[:end]))
        return out, written


class AudioEngine:
    """Micrófono, grabación y reproducción para toda la aplicación."""

    def __init__(self) -> None:
        self.available = sd is not None
        self.unavailable_reason = self._explain_missing() if sd is None else ""
        self._stream = None
        self._ring: Optional[_Ring] = None
        self._channels = 1
        self._lock = threading.Lock()
        self._recording = False
        self._record_blocks: list = []
        self._record_samples = 0
        self._record_limit = 0
        self._peak = 0.0
        self._rms = 0.0
        self._last_block_time = 0.0
        self._sim_thread: Optional[threading.Thread] = None
        self._sim_stop = threading.Event()
        self.simulated = False
        self.overflows = 0
        self.input_name = ""
        self.input_api = ""  # interfaz de audio con la que se abrió el micrófono (para el registro)
        # Reproducción
        self._out = None
        self._play_data: Optional[np.ndarray] = None
        self._play_pos = 0
        self._play_rate = 0
        self._play_done = True
        self.play_tag = ""  # qué se está reproduciendo ("objetivo", "mia"…)

    # ------------------------------------------------------------------ dispositivos

    @staticmethod
    def _explain_missing() -> str:
        if sys.platform.startswith("linux"):
            return tr(
                "Falta la biblioteca de audio PortAudio. Instálala con «sudo apt install libportaudio2» "
                "(o el paquete equivalente de tu distribución) y vuelve a abrir Praatica.",
                "PortAudio is missing. Install it with “sudo apt install libportaudio2” "
                "(or the equivalent package for your distribution) and reopen Praatica.",
            )
        return tr("No pude iniciar el sistema de audio de este equipo.", "Could not start audio on this computer.")

    def describe(self) -> str:
        """El sistema de audio en una línea, para el registro."""
        if not self.available:
            return "audio no disponible"
        try:
            api = str(sd.query_hostapis(self._preferred_hostapi())["name"])
            version = str(sd.get_portaudio_version()[1])
            return f"audio {api}, {len(self.input_devices())} micrófono(s) · {version}"
        except Exception as exc:
            return f"audio sin dispositivos ({type(exc).__name__})"

    @staticmethod
    def _preferred_hostapi() -> int:
        """En Windows, WASAPI: es la interfaz moderna y la de menor retraso."""
        apis = sd.query_hostapis()
        for i, api in enumerate(apis):
            if api["name"] == "Windows WASAPI" and api.get("default_input_device", -1) >= 0:
                return i
        return sd.default.hostapi

    def input_devices(self) -> list[InputDevice]:
        if not self.available:
            return []
        try:
            host = self._preferred_hostapi()
            default = sd.query_hostapis(host).get("default_input_device", -1)
            out = []
            for i, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0 and dev["hostapi"] == host:
                    out.append(
                        InputDevice(
                            index=i,
                            name=str(dev["name"]),
                            is_default=(i == default),
                            sample_rate=int(dev["default_samplerate"]),
                            channels=int(dev["max_input_channels"]),
                        )
                    )
            return out
        except Exception:
            return []

    def refresh_devices(self) -> None:
        """Vuelve a detectar dispositivos (por si se conectó un micrófono). Cierra la entrada."""
        if not self.available:
            return
        self.close_input()
        self.stop_playback()
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass

    @staticmethod
    def _extra_settings(device_index: Optional[int], for_input: bool):
        """En WASAPI, que Windows convierta la frecuencia de muestreo si hace falta."""
        try:
            if device_index is None:
                device_index = sd.default.device[0 if for_input else 1]
            host = sd.query_hostapis(sd.query_devices(device_index)["hostapi"])["name"]
            if host == "Windows WASAPI":
                return sd.WasapiSettings(auto_convert=True)
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------ entrada

    @property
    def input_open(self) -> bool:
        return self._ring is not None and (self._stream is not None or self.simulated)

    @property
    def sample_rate(self) -> int:
        return self._ring.sample_rate if self._ring else 0

    def open_input(self, device_index: Optional[int] = None, low_latency: bool = True) -> None:
        """Abre el micrófono. Si ``device_index`` es ``None`` usa el predeterminado.

        ``low_latency`` pide búferes cortos (para ver la voz al instante en el
        modo En vivo). Para grabar conviene lo contrario: búferes holgados,
        que no pierden muestras aunque el equipo esté ocupado un momento.
        """
        if not self.available:
            raise AudioError(self.unavailable_reason)
        self.close_input()
        devices = self.input_devices()
        if not devices:
            raise AudioError(tr(
                "No encontré ningún micrófono. Conecta uno (o unos audífonos con micrófono) y pulsa «Buscar micrófonos».",
                "No microphone found. Connect a microphone or headset and select “Find microphones”.",
            ))
        chosen = next((d for d in devices if d.index == device_index), None)
        if chosen is None:
            if device_index is not None:
                raise AudioError(tr("El micrófono elegido ya no está disponible. Pulsa «Buscar micrófonos» y elige uno.",
                                    "The selected microphone is unavailable. Select “Find microphones” and choose one."))
            chosen = next((d for d in devices if d.is_default), devices[0])

        last_error = ""
        alternatives = self._same_microphone_elsewhere(chosen, allow_default=device_index is None)
        for device in [chosen] + alternatives:
            for rate in dict.fromkeys((device.sample_rate, 48000, 44100, 32000, 16000)):
                for channels in dict.fromkeys((1, min(2, device.channels))):
                    try:
                        self._open_stream(device, int(rate), int(channels), low_latency)
                    except Exception as exc:
                        if not last_error:
                            last_error = str(exc)
                            diagnostics.write(f"No abre el micrófono a {rate} Hz: {type(exc).__name__}")
                        self._ring = None
                        continue
                    self.input_name = chosen.name
                    diagnostics.write(f"Micrófono abierto: {self.input_api} · {rate} Hz · {channels} canal(es)")
                    return
        detail = last_error.splitlines()[0] if last_error else tr("sin detalle", "no details available")
        raise AudioError(tr(
            f"No pude abrir el micrófono «{chosen.name}». Comprueba que ninguna otra aplicación lo tenga en "
            f"exclusiva y que Praatica tenga permiso para usarlo. ({detail})",
            f"Could not open “{chosen.name}”. Check microphone permissions and whether another app has exclusive access. ({detail})",
        ))

    def _open_stream(self, device: InputDevice, rate: int, channels: int, low_latency: bool) -> None:
        self._channels = channels
        self._ring = _Ring(rate)
        stream = sd.InputStream(
            device=device.index,
            samplerate=rate,
            channels=channels,
            dtype="float32",
            blocksize=0,
            latency="low" if low_latency else "high",
            callback=self._on_input,
            extra_settings=self._extra_settings(device.index, True),
        )
        _start_stream(stream)
        self._stream = stream
        self.simulated = False
        self.input_api = self._hostapi_name(device.index)
        self._last_block_time = time.monotonic()

    @staticmethod
    def _hostapi_name(device_index: int) -> str:
        try:
            return str(sd.query_hostapis(sd.query_devices(device_index)["hostapi"])["name"])
        except Exception:
            return ""

    @staticmethod
    def _same_microphone_elsewhere(chosen: InputDevice, *, allow_default: bool) -> list[InputDevice]:
        """El mismo micrófono visto por las interfaces de audio antiguas de Windows.

        WASAPI es la interfaz preferida, pero con algunos controladores no
        consigue abrir el dispositivo. MME y DirectSound tienen más retraso y
        son más tolerantes: sirven de segunda oportunidad. Fuera de Windows
        no existen y la lista sale vacía.
        """
        found: list[InputDevice] = []
        try:
            devices = list(sd.query_devices())
            own_api = devices[chosen.index]["hostapi"]
            for api_index, api in enumerate(sd.query_hostapis()):
                if api_index == own_api or api["name"] not in ("MME", "Windows DirectSound"):
                    continue
                # MME recorta el nombre a 31 caracteres. Si dos entradas se
                # llaman igual tras el recorte, no sabemos cuál eligió la persona.
                limit = 31 if api["name"] == "MME" else None
                name = chosen.name[:limit]
                originals = [
                    d for d in devices
                    if d["hostapi"] == own_api and d["max_input_channels"] > 0 and d["name"][:limit] == name
                ]
                matches = [
                    i for i in api["devices"]
                    if devices[i]["max_input_channels"] > 0 and devices[i]["name"] in (chosen.name, name)
                ]
                if name and len(originals) == len(matches) == 1:
                    match = matches[0]
                elif allow_default and chosen.is_default:
                    match = int(api.get("default_input_device", -1))
                else:
                    continue
                if match >= 0:
                    dev = devices[match]
                    found.append(
                        InputDevice(match, chosen.name, chosen.is_default, int(dev["default_samplerate"]), int(dev["max_input_channels"]))
                    )
        except Exception:
            pass
        return found

    def open_simulated(self, samples: np.ndarray, sample_rate: int, loop: bool = True, name: str = tr("Demostración", "Demo")) -> None:
        """Alimenta el motor con un audio ya grabado, a velocidad real, como si fuera el micrófono."""
        self.close_input()
        self._ring = _Ring(int(sample_rate))
        self.simulated = True
        self.input_name = name
        self._sim_stop.clear()
        data = np.asarray(samples, dtype=np.float32)

        def feed() -> None:
            block = max(1, int(sample_rate * 0.01))
            pos = 0
            sent = 0
            start = time.perf_counter()
            while not self._sim_stop.is_set():
                due = int((time.perf_counter() - start) * sample_rate) - sent
                while due >= block:
                    if pos + block <= data.size:
                        chunk = data[pos : pos + block]
                        pos += block
                    elif loop and data.size >= block:
                        rest = block - (data.size - pos)
                        chunk = np.concatenate((data[pos:], data[:rest]))
                        pos = rest
                    else:  # se acabó el audio: silencio
                        chunk = np.zeros(block, dtype=np.float32)
                        chunk[: data.size - pos] = data[pos:]
                        pos = data.size
                    self._push(chunk)
                    sent += block
                    due -= block
                time.sleep(0.004)

        self._sim_thread = threading.Thread(target=feed, name="praatica-demo", daemon=True)
        self._sim_thread.start()

    def close_input(self) -> None:
        self._sim_stop.set()
        if self._sim_thread is not None:
            self._sim_thread.join(timeout=1.0)
            self._sim_thread = None
        stream, self._stream = self._stream, None
        if stream is not None:
            with suppress(Exception):
                stream.stop()
            with suppress(Exception):
                stream.close()
        self.simulated = False
        with self._lock:
            self._recording = False
            self._record_blocks = []
            self._record_samples = 0
            self._record_limit = 0
        self.input_name = self.input_api = ""
        self._ring = None
        self._peak = self._rms = 0.0

    def _on_input(self, indata, frames, time_info, status) -> None:  # hilo de PortAudio
        if status and status.input_overflow:
            self.overflows += 1
        block = indata[:, 0] if indata.shape[1] == 1 else indata.mean(axis=1)
        self._push(np.ascontiguousarray(block, dtype=np.float32))

    def _push(self, block: np.ndarray) -> None:
        ring = self._ring
        if ring is None or block.size == 0:
            return
        ring.write(block)
        self._peak = float(np.max(np.abs(block)))
        self._rms = float(np.sqrt(np.mean(block * block)))
        self._last_block_time = time.monotonic()
        if self._recording:
            with self._lock:
                if self._recording:
                    n = min(block.size, self._record_limit - self._record_samples)
                    self._record_blocks.append(block[:n].copy())
                    self._record_samples += n
                    if self._record_samples >= self._record_limit:
                        self._recording = False

    def tail(self, n: int) -> tuple[np.ndarray, float]:
        """Las últimas ``n`` muestras del micrófono y el instante (s) en que termina la última."""
        ring = self._ring
        if ring is None:
            return np.zeros(0, dtype=np.float32), 0.0
        data, written = ring.tail(n)
        return data, written / ring.sample_rate

    def level(self) -> tuple[float, float]:
        """(nivel RMS en dB, pico 0–1) del último bloque recibido."""
        rms_db = 20.0 * float(np.log10(max(self._rms, 1e-7)))
        return rms_db, self._peak

    def seconds_since_audio(self) -> float:
        return time.monotonic() - self._last_block_time if self._ring is not None else 0.0

    # ------------------------------------------------------------------ grabación

    def start_recording(self, max_seconds: float = MAX_RECORD_SECONDS) -> None:
        if not self.input_open:
            raise AudioError(tr("El micrófono no está abierto.", "The microphone is not active."))
        with self._lock:
            self._record_blocks = []
            self._record_samples = 0
            self._record_limit = int(max_seconds * self.sample_rate)
            self._recording = self._record_limit > 0

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def recorded_seconds(self) -> float:
        return self._record_samples / self.sample_rate if self.sample_rate else 0.0

    def stop_recording(self) -> tuple[np.ndarray, int]:
        """Detiene la grabación y devuelve (muestras, frecuencia de muestreo)."""
        with self._lock:
            self._recording = False
            blocks, self._record_blocks = self._record_blocks, []
            self._record_samples = 0
        rate = self.sample_rate
        if not blocks:
            return np.zeros(0, dtype=np.float32), rate
        return np.concatenate(blocks), rate

    # ------------------------------------------------------------------ reproducción

    def play(self, samples: np.ndarray, sample_rate: int, start_s: float = 0.0, tag: str = "") -> None:
        if not self.available:
            raise AudioError(self.unavailable_reason)
        self.stop_playback()
        data = np.ascontiguousarray(samples, dtype=np.float32)
        if data.size == 0:
            return
        # Un margen por debajo del máximo evita saturar altavoces pequeños.
        peak = float(np.max(np.abs(data)))
        if peak > 0.98:
            data = data * (0.98 / peak)
        start = int(np.clip(start_s * sample_rate, 0, data.size))
        self.play_tag = tag
        last_error = ""
        for rate in (int(sample_rate), None):
            try:
                # Un primer intento fallido puede haber consumido muestras o
                # disparado el callback de fin antes de probar otra frecuencia.
                self._play_data = data
                self._play_rate = int(sample_rate)
                self._play_pos = start
                self._play_done = False
                if rate is None:
                    rate = int(sd.query_devices(kind="output")["default_samplerate"])
                    if rate == self._play_rate:
                        break
                    self._resample_for_playback(rate)
                out = sd.OutputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="float32",
                    callback=self._on_output,
                    finished_callback=self._on_output_finished,
                    extra_settings=self._extra_settings(None, False),
                )
                _start_stream(out)
                self._out = out
                return
            except Exception as exc:
                last_error = str(exc)
                self._out = None
        self.stop_playback()
        detail = last_error.splitlines()[0] if last_error else tr("sin detalle", "no details available")
        raise AudioError(tr(
            f"No pude reproducir el audio. Comprueba que haya altavoces o audífonos conectados. ({detail})",
            f"Could not play audio. Check that speakers or headphones are connected. ({detail})",
        ))

    def _resample_for_playback(self, rate: int) -> None:
        import parselmouth

        snd = parselmouth.Sound(self._play_data.astype(np.float64), sampling_frequency=float(self._play_rate))
        resampled = np.asarray(snd.resample(float(rate), 20).values[0], dtype=np.float32)
        self._play_pos = int(self._play_pos * rate / self._play_rate)
        self._play_data = np.clip(resampled, -1.0, 1.0)
        self._play_rate = rate

    def _on_output(self, outdata, frames, time_info, status) -> None:  # hilo de PortAudio
        data = self._play_data
        pos = self._play_pos
        if data is None:
            outdata[:] = 0.0
            raise sd.CallbackStop
        chunk = data[pos : pos + frames]
        outdata[: chunk.size, 0] = chunk
        self._play_pos = pos + chunk.size
        if chunk.size < frames:
            outdata[chunk.size :, 0] = 0.0
            raise sd.CallbackStop

    def _on_output_finished(self) -> None:
        self._play_data = None
        self._play_done = True

    @property
    def playing(self) -> bool:
        return self._out is not None and not self._play_done

    @property
    def playback_seconds(self) -> float:
        return self._play_pos / self._play_rate if self._play_rate else 0.0

    def stop_playback(self) -> None:
        out, self._out = self._out, None
        self._play_done = True
        self.play_tag = ""
        if out is not None:
            with suppress(Exception):
                out.abort()
            with suppress(Exception):
                out.close()
        self._play_data = None
        self._play_pos = self._play_rate = 0

    def close(self) -> None:
        self.stop_playback()
        self.close_input()
