"""Análisis en segundo plano, en procesos aparte.

Praat no suelta el intérprete de Python mientras calcula: un análisis de dos
segundos dentro del programa principal congelaría la ventana dos segundos.
Por eso los trabajos largos (leer un archivo, perfilar una voz, alinear dos
melodías) se mandan a procesos auxiliares y la interfaz solo pregunta de vez
en cuando si ya terminaron.

Leer un archivo no necesita a Praat (lo hace FFmpeg, en su propio proceso):
eso va en un hilo del programa, para que importar responda siempre al momento.

Si un proceso auxiliar se cae o se queda colgado, el servicio lo nota, los
reinicia y vuelve a mandar lo que quedaba pendiente: nada se queda esperando
para siempre.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import queue
import time
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..i18n import language, set_language, tr

_progress_queue = None  # en cada proceso auxiliar: cola para avisar del avance


def _init_worker(progress_queue, ui_language: str) -> None:
    global _progress_queue
    _progress_queue = progress_queue
    set_language(ui_language)
    import warnings

    from .. import diagnostics

    diagnostics.ensure_streams()  # sin consola no hay salida estándar, y alguna biblioteca escribe en ella
    warnings.simplefilter("ignore")


def _report(job_id: int, fraction: float, message: str) -> None:
    if _progress_queue is not None:
        try:
            _progress_queue.put_nowait((job_id, float(fraction), message))
        except Exception:
            pass


def _run_job(fn: Callable, job_id: int, *args):
    """En el proceso auxiliar: avisa de que el trabajo empieza (para vigilar cuánto tarda) y lo hace."""
    if _progress_queue is not None:
        try:
            _progress_queue.put_nowait((job_id, None, ""))
        except Exception:
            pass
    return fn(job_id, *args)


# --- Trabajos (funciones de módulo: tienen que poder enviarse a otro proceso) ---


def job_load_audio(job_id: int, path: str):
    from .audio_io import load_audio

    _report(job_id, 0.2, tr("Leyendo el archivo", "Reading the file"))
    return load_audio(path)


def job_profile(job_id: int, samples, sample_rate: int, voiceprint_model: Optional[str] = None):
    """El perfil de la voz y, si el medidor de identidad está instalado, su huella."""
    from .profile import analyze_voice

    profile = analyze_voice(samples, sample_rate, lambda f, m: _report(job_id, f, m))
    if voiceprint_model:
        profile.voiceprint = _voiceprint(samples, sample_rate, voiceprint_model)
    return profile


def job_voiceprint(job_id: int, samples, sample_rate: int, model: str):
    """Solo la huella de voz (para un perfil medido antes de instalar el medidor)."""
    _report(job_id, 0.5, tr("Midiendo la identidad de la voz", "Analyzing the voiceprint"))
    return _voiceprint(samples, sample_rate, model)


def _voiceprint(samples, sample_rate: int, model: str) -> list:
    from .voiceprint import embed

    try:
        return embed(samples, sample_rate, model)
    except Exception as exc:  # sin huella se compara igual, con lo demás
        from .. import diagnostics

        diagnostics.report("La huella de voz falló", exc, notify=False)
        return []


def job_melody(job_id: int, mine_samples, mine_rate, mine_profile, target_samples, target_rate, target_profile):
    from .melody import align_melody

    _report(job_id, 0.3, tr("Alineando las dos frases", "Aligning the two phrases"))
    return align_melody(mine_samples, mine_rate, mine_profile, target_samples, target_rate, target_profile)


def job_sustained(job_id: int, samples, sample_rate: int):
    from .profile import analyze_sustained

    return analyze_sustained(samples, sample_rate)


def job_formant_ceiling(job_id: int, samples, sample_rate: int):
    """Techo de formantes adecuado para la voz de este audio (para el modo En vivo)."""
    import numpy as np

    from .profile import FRAME, make_sound, measure_formants, measure_pitch

    x = np.asarray(samples, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak < 1e-4:
        return None
    snd = make_sound(x / peak * 0.9, sample_rate)
    times, f0, floor, _ceiling = measure_pitch(snd)
    it = snd.to_intensity(minimum_pitch=float(min(floor, 100.0)), time_step=FRAME, subtract_mean=True)
    level = np.interp(times, np.asarray(it.xs()), np.asarray(it.values[0]))
    result = measure_formants(snd, times, f0, level)
    return dict(ceiling=result.ceiling, delta_f=result.delta_f, pitch_floor=floor)


def job_sound(job_id: int, samples, sample_rate: int):
    """Perfil de un sonido para imitar (un animal, o tu imitación)."""
    from .imitation import analyze_sound

    return analyze_sound(samples, sample_rate)


def job_animals(job_id: int):
    """Descarga la biblioteca de sonidos de animales (lo que falte). Devuelve las claves disponibles."""
    from .animals import download

    sounds = _separator_call(download, lambda f, m: _report(job_id, f, m),
                             what=tr("La descarga de los sonidos", "Sound download"))
    return [s.key for s in sounds]


def job_prepare_components(job_id: int, keys: list, python: str):
    """Deja listos esos componentes (instalar ONNX Runtime, descargar los modelos). Devuelve {clave: ruta}."""
    from .components import MODELS, prepare

    return _separator_call(
        prepare, [MODELS[k] for k in keys], lambda f, m: _report(job_id, f, m), python=python,
        what=tr("La instalación de los componentes", "Component installation")
    )


def job_separate(job_id: int, samples, sample_rate: int, model: str):
    """La voz de ``samples`` sin la música de fondo: (muestras, frecuencia)."""
    from .separator import separate_voice

    return _separator_call(separate_voice, samples, sample_rate, model, lambda f, m: _report(job_id, f, m))


def job_pronunciation(job_id: int, samples, sample_rate: int, model: str, language: str, text: str = "", target=None):
    """Cómo se pronunció cada sonido: contra un texto (en ``language``) o contra los sonidos de ``target``."""
    from . import pronunciation as P

    def run():
        _report(job_id, 0.2, tr("Escuchando tu pronunciación", "Listening to your pronunciation"))
        words = list(target) if target is not None else P.expected_words(text, language)
        if not words:
            raise P.PhonemizerError(tr("No encuentro palabras que leer en el texto.", "I couldn't find any words to read."))
        lp = P.log_probs(P.session(model), samples, sample_rate)
        _report(job_id, 0.8, tr("Comparando sonido a sonido", "Comparing each sound"))
        return P.assess(lp, words, language if target is None else "")

    return _pronunciation_call(run)


def job_pronunciation_target(job_id: int, samples, sample_rate: int, model: str):
    """Los sonidos que se oyen en una grabación para imitar (lista de palabras)."""
    from . import pronunciation as P

    def run():
        _report(job_id, 0.3, tr("Escuchando los sonidos", "Listening to the sounds"))
        return P.target_words(P.log_probs(P.session(model), samples, sample_rate))

    return _pronunciation_call(run)


def _pronunciation_call(fn: Callable):
    from . import pronunciation as P
    from .components import ComponentError

    try:
        return fn()
    except P.UnreadableText as exc:
        raise ComponentError(
            tr("En japonés solo sé leer hiragana y katakana, no kanji. Escribe «" + "», «".join(exc.words) + "» en kana.",
               "For Japanese, use hiragana or katakana instead of kanji. Write “" + "”, “".join(exc.words) + "” in kana.")
        ) from None
    except (P.PhonemizerError, ComponentError) as exc:
        raise ComponentError(str(exc)) from None
    except Exception as exc:
        from .. import diagnostics

        diagnostics.report("La pronunciación falló", exc, notify=False)
        msg = tr("Escuchar la pronunciación falló de forma inesperada", "Pronunciation analysis failed unexpectedly")
        raise ComponentError(f"{msg} ({diagnostics.summary(exc)}).") from None


def _separator_call(fn: Callable, *args, what: Optional[str] = None, **kwargs):
    what = what or tr("La separación", "Voice separation")
    from .components import ComponentError

    try:
        return fn(*args, **kwargs)
    except ComponentError:
        raise
    except Exception as exc:
        from .. import diagnostics

        diagnostics.report(f"{what} falló", exc, notify=False)  # el mensaje ya sale en la tarjeta
        msg = tr("falló de forma inesperada", "failed unexpectedly")
        raise ComponentError(f"{what} {msg} ({diagnostics.summary(exc)}).") from None


# Cuánto puede tardar como mucho cada trabajo una vez empezado; pasado eso, se da por colgado.
# Holgados a propósito: un equipo lento tarda varias veces más que uno rápido.
JOB_LIMITS_S = {
    "job_load_audio": 240.0,
    "job_profile": 300.0,
    "job_melody": 240.0,
    "job_sustained": 120.0,
    "job_formant_ceiling": 120.0,
    "job_prepare_components": 3600.0,
    "job_voiceprint": 120.0,
    "job_sound": 60.0,
    "job_animals": 900.0,
    "job_separate": 2400.0,
    "job_pronunciation": 300.0,
    "job_pronunciation_target": 300.0,
}
DEFAULT_LIMIT_S = 300.0
QUEUE_STALL_S = 90.0  # con un proceso libre, ningún trabajo debería esperar tanto a empezar
MAX_ATTEMPTS = 3  # veces que se reintenta un trabajo que no llegó a empezar
THREAD_JOBS = ("job_load_audio",)  # trabajos que van en un hilo del programa, no en un proceso auxiliar
STUCK_MESSAGE = tr("El análisis se quedó atascado y tuve que reiniciarlo. Inténtalo de nuevo.",
                   "Analysis stopped responding and had to restart. Please try again.")
CRASH_MESSAGE = tr("El análisis se interrumpió. Inténtalo de nuevo.", "Analysis was interrupted. Please try again.")


@dataclass
class JobEvent:
    job_id: int
    kind: str  # "progress", "done" o "error"
    fraction: float = 0.0
    message: str = ""
    result: Any = None


@dataclass
class _Job:
    fn: Callable
    args: tuple
    future: Future
    in_thread: bool
    submitted: float
    limit: float
    started: Optional[float] = None
    attempts: int = 1


class AnalysisService:
    """Cola de trabajos de análisis. Se consulta con ``poll()`` desde la interfaz."""

    def __init__(self, workers: int = 2) -> None:
        self._workers = workers
        self._ctx = mp.get_context("spawn")
        self._queue = None
        self._pool: Optional[ProcessPoolExecutor] = None
        self._threads: Optional[ThreadPoolExecutor] = None
        self._jobs: dict[int, _Job] = {}
        self._orphans: dict[int, _Job] = {}  # cancelados que ya estaban en marcha: aún ocupan un proceso
        self._warm: list[Future] = []
        self._ids = itertools.count(1)
        self._last_activity = time.monotonic()

    def start(self) -> None:
        """Arranca los procesos auxiliares (tarda un instante: conviene hacerlo al abrir)."""
        if self._threads is None:
            self._threads = ThreadPoolExecutor(max_workers=2, thread_name_prefix="praatica-lectura")
        if self._pool is None:
            self._queue = self._ctx.Queue()
            self._pool = ProcessPoolExecutor(
                max_workers=self._workers,
                mp_context=self._ctx,
                initializer=_init_worker,
                initargs=(self._queue, language()),
            )
            self._last_activity = time.monotonic()

    def warm_up(self) -> None:
        """Hace que los procesos carguen Praat ya, para que el primer análisis no espere."""
        self.start()
        for _ in range(self._workers):
            try:
                self._warm.append(self._pool.submit(_warm))
            except Exception:
                pass

    def submit(self, fn: Callable, *args) -> int:
        """Encola ``fn(job_id, *args)`` y devuelve el identificador del trabajo."""
        self.start()
        job_id = next(self._ids)
        name = getattr(fn, "__name__", "")
        in_thread = name in THREAD_JOBS
        now = time.monotonic()
        job = _Job(fn, args, None, in_thread, now, JOB_LIMITS_S.get(name, DEFAULT_LIMIT_S), now if in_thread else None)
        job.future = self._send(job, job_id)
        self._jobs[job_id] = job
        return job_id

    def _send(self, job: _Job, job_id: int) -> Future:
        if job.in_thread:
            return self._threads.submit(job.fn, job_id, *job.args)
        try:
            return self._pool.submit(_run_job, job.fn, job_id, *job.args)
        except BrokenProcessPool:
            self._restart_pool()
            return self._pool.submit(_run_job, job.fn, job_id, *job.args)

    def cancel(self, job_id: int) -> None:
        """Deja de esperar un trabajo (si ya empezó, termina pero su resultado se descarta)."""
        job = self._jobs.pop(job_id, None)
        if job is None:
            return
        if not job.future.cancel() and not job.future.done() and not job.in_thread:
            self._orphans[job_id] = job

    def busy(self) -> bool:
        return bool(self._jobs)

    def poll(self) -> list[JobEvent]:
        """Novedades desde la última consulta: avances, resultados y errores."""
        events: list[JobEvent] = []
        now = time.monotonic()
        self._read_progress(events, now)
        broken = False
        for job_id, job in list(self._jobs.items()):
            if not job.future.done():
                continue
            try:
                result = job.future.result()
            except BrokenProcessPool:
                broken = True  # se resuelve abajo, con todos los pendientes a la vez
                continue
            except CancelledError:
                del self._jobs[job_id]
                continue
            except Exception as exc:
                del self._jobs[job_id]
                events.append(JobEvent(job_id, "error", message=_friendly(exc)))
            else:
                del self._jobs[job_id]
                events.append(JobEvent(job_id, "done", 1.0, "", result))
            self._last_activity = now
        for job_id, job in list(self._orphans.items()):
            if job.future.done():
                del self._orphans[job_id]
                self._last_activity = now
        self._warm = [f for f in self._warm if not f.done()]
        if broken:
            events += self._recover(now, crashed=True)
        else:
            events += self._watch(now)
        return events

    def _read_progress(self, events: list, now: float) -> None:
        if self._queue is None:
            return
        while True:
            try:
                job_id, fraction, message = self._queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            self._last_activity = now
            job = self._jobs.get(job_id) or self._orphans.get(job_id)
            if fraction is None:  # empezó
                if job is not None and job.started is None:
                    job.started = now
            elif job_id in self._jobs:
                events.append(JobEvent(job_id, "progress", fraction, message))

    def _watch(self, now: float) -> list[JobEvent]:
        """Trabajos que no acaban nunca, o que no llegan a empezar habiendo un proceso libre."""
        events = []
        for job_id, job in list(self._jobs.items()):
            if job.in_thread and now - job.started > job.limit:
                # Un hilo no se puede parar: se deja de esperar (FFmpeg, además, tiene su propio límite).
                del self._jobs[job_id]
                self._note(f"La lectura de un archivo pasó de {job.limit:.0f} s: se deja de esperar.")
                message = tr("No pude leer ese archivo a tiempo. Inténtalo de nuevo.", "Reading the file timed out. Please try again.")
                events.append(JobEvent(job_id, "error", message=message))
        in_pool = [j for j in list(self._jobs.items()) + list(self._orphans.items()) if not j[1].in_thread]
        running = [(i, j) for i, j in in_pool if j.started is not None]
        stuck = [i for i, j in running if now - j.started > j.limit]
        if stuck:
            names = ", ".join(sorted({self._name(i) for i in stuck}))
            self._note(f"Trabajo colgado ({names}): se reinician los procesos de análisis.")
            return events + self._recover(now, failed=set(stuck))
        waiting = [j for _i, j in in_pool if j.started is None and _i in self._jobs]
        busy = len(running) + len(self._warm)
        if waiting and busy < self._workers:
            since = max(self._last_activity, min(j.submitted for j in waiting))
            if now - since > QUEUE_STALL_S:
                self._note("Los procesos de análisis no recogen trabajo: se reinician.")
                return events + self._recover(now, failed=set())
        return events

    def _recover(self, now: float, crashed: bool = False, failed: Optional[set] = None) -> list[JobEvent]:
        """Reinicia los procesos auxiliares y vuelve a mandar lo pendiente.

        Lo que estaba en marcha cuando un proceso se cayó (o lo que se colgó) se
        da por fallido; lo que aún no había empezado se manda otra vez.
        """
        if crashed:
            self._note("Un proceso de análisis se cerró de golpe; se reinician.")
        pending = {i: j for i, j in self._jobs.items() if not j.in_thread}
        if failed is None:
            failed = {i for i, j in pending.items() if j.started is not None}
        self._orphans.clear()
        self._warm.clear()
        self._restart_pool()
        events = []
        for job_id, job in pending.items():
            if job_id in failed or job.attempts >= MAX_ATTEMPTS:
                del self._jobs[job_id]
                events.append(JobEvent(job_id, "error", message=CRASH_MESSAGE if crashed else STUCK_MESSAGE))
                continue
            job.attempts += 1
            job.started, job.submitted = None, now
            job.future = self._send(job, job_id)
        self._last_activity = now
        return events

    def _name(self, job_id: int) -> str:
        job = self._jobs.get(job_id) or self._orphans.get(job_id)
        return getattr(job.fn, "__name__", "?") if job else "?"

    @staticmethod
    def _note(text: str) -> None:
        from .. import diagnostics

        diagnostics.write(text)

    def _restart_pool(self) -> None:
        self._stop_pool()
        self.start()

    def _stop_pool(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            processes = list((getattr(pool, "_processes", None) or {}).values())
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            # Un trabajo largo o colgado no debe retener ni el reinicio ni el cierre del programa.
            for process in processes:
                try:
                    if process.is_alive():
                        process.terminate()
                except Exception:
                    pass
        if self._queue is not None:
            try:
                self._queue.close()
            except Exception:
                pass
            self._queue = None

    def shutdown(self) -> None:
        self._jobs.clear()
        self._orphans.clear()
        self._warm.clear()
        self._stop_pool()
        threads, self._threads = self._threads, None
        if threads is not None:
            threads.shutdown(wait=False, cancel_futures=True)


def _warm() -> bool:
    import parselmouth  # noqa: F401  (el coste está en cargar la biblioteca)

    from . import melody, profile  # noqa: F401

    return True


def _friendly(exc: Exception) -> str:
    """Mensaje para la persona: los errores previstos van tal cual; los demás, con su tipo."""
    from .audio_io import AudioLoadError
    from .profile import AnalysisError
    from .components import ComponentError
    from .imitation import SoundError

    if isinstance(exc, (AnalysisError, AudioLoadError, ComponentError, SoundError)):
        return str(exc)
    from .. import diagnostics

    diagnostics.report("Un análisis falló", exc, notify=False)  # el mensaje ya sale en la tarjeta
    message = tr("El análisis falló de forma inesperada", "Analysis failed unexpectedly")
    return f"{message} ({diagnostics.summary(exc)})."
