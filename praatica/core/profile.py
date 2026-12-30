"""Perfil acústico de una voz, medido con Praat.

``analyze_voice`` recibe audio mono y devuelve un ``VoiceProfile`` con todo lo
que Praatica sabe decir de una voz: tono, resonancia (formantes), calidad,
timbre, ritmo y vocales. Las medidas de Praat se combinan con estimadores
propios de actividad, rango de F0, resonancia, espectro y sílabas.

Algoritmos de Praat usados (Praat 6.1, vía Parselmouth):

==========================  =================================================
Medida                      Comando de Praat
==========================  =================================================
Tono (F0)                   Sound: To Pitch (ac), en dos pasadas
Formantes F1–F4             Sound: To Formant (burg), con varios techos
Intensidad                  Sound: To Intensity
Armónicos/ruido (HNR)       Sound: To Harmonicity (cc)
Prominencia cepstral        Sound: To PowerCepstrogram → Get CPPS
Jitter y shimmer            Sound: To PointProcess (periodic, cc)
Espectro medio (LTAS)       Sound: To Ltas (pitch-corrected)
==========================  =================================================
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Optional

import numpy as np
import parselmouth
from parselmouth.praat import call

from ..i18n import tr

FRAME = 0.01  # paso de análisis, en segundos
SPEED_OF_SOUND = 35000.0  # cm/s en el aire cálido y húmedo del tracto vocal

# Techos candidatos para el análisis de formantes (Hz). Praat recomienda
# 5000 Hz para tractos largos y 5500 Hz para tractos cortos; en vez de
# preguntarle a la persona, probamos varios y elegimos con los datos.
FORMANT_CEILINGS = tuple(range(4250, 7001, 250))
MAX_BANDWIDTH = 700.0  # Hz; un "formante" más ancho que esto no es un formante
_TUBE_WEIGHTS = np.array([0.5, 1.5, 2.5, 3.5])

MIN_VOICED_SECONDS = 1.0
MAX_ANALYSIS_SECONDS = 90.0

# Sube cuando cambia lo que se mide: un perfil guardado con un número menor
# se vuelve a calcular en vez de darse por bueno.
ANALYSIS_VERSION = 4  # conserva excursiones continuas de F0 al ajustar el rango

# --- Fondo sonoro (música, ruido, eco)
# Tres medidas dicen cuántos decibelios por debajo de la voz queda lo que
# suena cuando la voz calla (ver ``measure_background``). Los umbrales salen de
# mezclar voces reales con música real, ruido, murmullo y eco a volúmenes
# conocidos, y de mirar a partir de dónde deja de valer cada medida
# (herramientas/calibrar_fondo.py repite la prueba).
BACKGROUND_BAND_HZ = 2000.0  # el fondo se mide por debajo de aquí: la s, la f y la ch quedan por encima
BACKGROUND_SOME_DB = 18.0  # ``background_db`` menor que esto: la claridad, el brillo y la entonación ya no son solo de la voz
BACKGROUND_CLEAR_DB = 15.5  # …ni la resonancia ni las vocales
BACKGROUND_STRONG_DB = 8.0  # …ni el tono ni el ritmo: no hay nada que medir
HISS_SOME_DB = 18.0  # lo mismo para ``noise_floor_db`` (el soplido, que vive en los agudos)
HISS_CLEAR_DB = 14.0
PAUSE_NOISE_SOME_DB = 15.0  # y para ``snr_db`` (el ruido de las pausas largas)
PAUSE_NOISE_CLEAR_DB = 12.0
# Cuando el seguidor de tono va de la voz a la música y vuelta, la curva recorre más de lo que recorre una
# voz Y además va a saltos. Hacen falta las dos cosas: una sola voz también puede recorrer dos octavas
# (una sirena, una escala, alguien probando agudos), pero se desliza; no salta.
# Cuanto menos se sabe del fondo, más saltos hacen falta para creérselo.
TWO_SOURCES_SPAN_ST = 16.0  # recorrido (P10–P90) a partir del cual se sospecha
TWO_SOURCES_JUMPS = 0.01  # …si hay un fondo claro y salta 1 de cada 100 cuadros
TWO_SOURCES_JUMPS_BLIND = 0.02  # …o 2 de cada 100 cuando el fondo es leve o no se ha podido medir
TWO_SOURCES_JUMPS_ALONE = 0.03  # sin medida del fondo, con 3 de cada 100 ya no hace falta mirar el recorrido
PITCH_JUMP_ST = 2.0  # un salto: más de esto de un cuadro (10 ms) al siguiente; ninguna voz cambia de nota tan deprisa
# Y al revés: una voz nunca se queda quieta. Ni la nota más firme aguanta 200 ms sin moverse 3 centésimas
# de semitono; un zumbido eléctrico o una nota de órgano o de piano, sí. Si el seguidor de tono pasa más
# de la décima parte del tiempo clavado en una misma nota, lo que sigue ahí no es la voz.
STEADY_PITCH_ST = 0.03
STEADY_PITCH_FRAMES = 20
STEADY_TONE_SHARE = 0.10
CLEAN_DB = 20.0  # la entonación pide más que lo demás: que no haya nada a menos de esto
CLARITY_CLEAN_DB = 22.0  # y la claridad, la más delicada de todas, un poco más todavía

ProgressFn = Callable[[float, str], None]


class AnalysisError(Exception):
    """El audio no se puede analizar; el mensaje se muestra tal cual a la persona."""


@dataclass
class VoiceProfile:
    """Todo lo medido en una grabación. Las unidades van en el nombre del campo."""

    # --- Datos de la grabación
    duration_s: float = 0.0
    sample_rate: int = 0
    speech_s: float = 0.0  # tiempo con voz (sin pausas)
    voiced_s: float = 0.0  # tiempo con cuerdas vocales vibrando
    snr_db: Optional[float] = None  # voz frente al ruido de las pausas (None = no hay pausas sin voz)
    background_db: Optional[float] = None  # voz frente a lo que suena en sus huecos (None = no deja huecos)
    noise_floor_db: Optional[float] = None  # voz frente a lo más callado de sus huecos, en todo el espectro
    pitch_jump_rate: float = 0.0  # fracción de cuadros en los que el tono salta más de 2 semitonos
    pitch_tracks_two: bool = False  # sin huecos y con el tono a saltos: el seguidor va de la voz a una melodía
    steady_tone: float = 0.0  # parte de los cuadros con tono clavados en una misma nota (un zumbido, un instrumento)
    bandwidth_hz: float = 0.0  # hasta dónde llega el espectro útil
    clipped_fraction: float = 0.0
    warnings: list = field(default_factory=list)
    analysis_version: int = 0  # con qué versión del análisis se midió (0 = anterior a llevar la cuenta)

    # --- Tono
    f0_median_hz: float = 0.0
    f0_mean_hz: float = 0.0
    f0_p10_hz: float = 0.0
    f0_p90_hz: float = 0.0
    f0_min_hz: float = 0.0  # percentil 2
    f0_max_hz: float = 0.0  # percentil 98
    f0_span_st: float = 0.0  # P10–P90 en semitonos: amplitud de la entonación
    f0_sd_st: float = 0.0
    pitch_floor_hz: float = 0.0
    pitch_ceiling_hz: float = 0.0

    # --- Resonancia (formantes)
    f1_hz: float = 0.0
    f2_hz: float = 0.0
    f3_hz: float = 0.0
    f4_hz: float = 0.0
    delta_f_hz: float = 0.0  # separación media entre formantes
    vtl_cm: float = 0.0  # longitud aparente del tracto vocal
    formant_ceiling_hz: float = 0.0
    resonance_reliable: bool = True

    # --- Vocales
    vowel_f1: list = field(default_factory=list)  # un punto por sílaba
    vowel_f2: list = field(default_factory=list)
    vowel_space: float = 0.0  # área del espacio vocálico, normalizada por ΔF

    # --- Calidad de la voz
    hnr_db: float = 0.0
    cpps_db: float = 0.0
    jitter_pct: float = 0.0
    shimmer_pct: float = 0.0
    h1h2_db: Optional[float] = None  # H1–H2 sin corregir por la influencia de los formantes

    # --- Identidad (huella de voz; vacía si el medidor no está instalado)
    voiceprint: list = field(default_factory=list)

    # --- Timbre (espectro medio de las partes sonoras)
    ltas_freq_hz: list = field(default_factory=list)
    ltas_db: list = field(default_factory=list)  # relativo a su propia media
    alpha_ratio_db: float = 0.0  # energía 1–5 kHz frente a 50 Hz–1 kHz

    # --- Ritmo
    n_syllables: int = 0
    speech_rate: float = 0.0  # sílabas por segundo, pausas incluidas
    articulation_rate: float = 0.0  # sílabas por segundo, sin pausas
    pause_ratio: float = 0.0  # fracción del tiempo en pausa
    n_pauses: int = 0
    mean_pause_s: float = 0.0
    syllable_times: list = field(default_factory=list)

    # --- Dinámica
    intensity_sd_db: float = 0.0

    # --- Curvas para dibujar
    times_s: list = field(default_factory=list)
    f0_hz: list = field(default_factory=list)  # 0 = sin voz
    intensity_db: list = field(default_factory=list)  # relativa al máximo

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "VoiceProfile":
        known = {f.name for f in fields(cls)}
        profile = cls(**{k: v for k, v in data.items() if k in known})
        # El objetivo puede haberse guardado en el otro idioma. Conserva los
        # avisos desconocidos y deja que el lector valide los tipos como antes.
        if isinstance(profile.warnings, list):
            profile.warnings = [
                _LOCAL_WARNINGS.get(note, note) if isinstance(note, str) else note for note in profile.warnings
            ]
        return profile

    def f0_array(self) -> np.ndarray:
        """Curva de tono con NaN donde no hay voz."""
        f = np.asarray(self.f0_hz, dtype=float)
        return np.where(f > 0, f, np.nan)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def make_sound(samples: np.ndarray, sample_rate: float) -> parselmouth.Sound:
    return parselmouth.Sound(np.asarray(samples, dtype=np.float64), sampling_frequency=float(sample_rate))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Tramos consecutivos de ``True`` como pares (inicio, fin exclusivo)."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    change = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(change[::2], change[1::2])]


def _energy_mean_db(db: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(10.0 ** (np.asarray(db) / 10.0))))


def tube_delta_f(formants: np.ndarray) -> np.ndarray:
    """ΔF por cuadro: ajuste por mínimos cuadrados de F_i = (i − ½)·ΔF.

    Es el estimador de Reby y McComb (2003): trata el tracto como un tubo
    uniforme cerrado en la glotis. ``formants`` tiene forma (n, 4).
    """
    return formants @ _TUBE_WEIGHTS / float(_TUBE_WEIGHTS @ _TUBE_WEIGHTS)


def delta_f_to_vtl(delta_f_hz: float) -> float:
    """Longitud aparente del tracto vocal (cm) para una ΔF dada."""
    return SPEED_OF_SOUND / (2.0 * delta_f_hz) if delta_f_hz > 0 else 0.0


def vtl_to_delta_f(vtl_cm: float) -> float:
    return SPEED_OF_SOUND / (2.0 * vtl_cm) if vtl_cm > 0 else 0.0


# ---------------------------------------------------------------------------
# Tono
# ---------------------------------------------------------------------------


def _pitch_limits(f0: np.ndarray) -> tuple[float, float]:
    """Ajuste por cuartiles con margen para descensos y ascensos continuos.

    Un cambio que ocupa menos de un cuarto de la toma puede quedar fuera
    del segundo análisis. Solo ampliamos el rango si el tramo conecta con
    el centro de la voz sin cruzar silencios ni saltos grandes. Los 100 ms
    de apoyo y el margen del 10 % son heurísticas de Praatica.
    """
    q1, q3 = np.percentile(f0[f0 > 0], [25, 75])
    floor = float(np.clip(0.75 * q1, 50.0, 300.0))
    ceiling = float(np.clip(2.2 * q3, 200.0, 900.0))
    if not np.any(((f0 > 0) & (f0 < floor)) | (f0 > ceiling)):
        return floor, ceiling

    left, right = f0[:-1], f0[1:]
    continuous = (left > 0) & (right > 0) & (
        np.maximum(left, right) <= np.minimum(left, right) * 2 ** (PITCH_JUMP_ST / 12)
    )
    support = round(0.1 / FRAME)
    lower, upper = floor, ceiling
    for a, b in _runs(continuous):
        # La máscara representa pares, de modo que hay un cuadro más.
        segment = f0[a : b + 1]
        if segment.size <= support or not np.any((segment >= q1) & (segment <= q3)):
            continue
        for start, end in _runs(segment < floor):
            if end - start >= support:
                lower = min(lower, 0.9 * float(np.percentile(segment[start:end], 10)))
        for start, end in _runs(segment > ceiling):
            if end - start >= support:
                upper = max(upper, 1.1 * float(np.percentile(segment[start:end], 90)))
    return max(50.0, lower), min(900.0, upper)


def measure_pitch(snd: parselmouth.Sound) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Curva de tono con dos pasadas de autocorrelación de Praat.

    La primera pasada usa un rango amplio; con sus cuartiles se ajustan el
    piso y el techo a esta voz y se repite. Aún puede haber errores de octava.
    Devuelve (tiempos, f0 con 0 donde no hay voz, piso, techo).
    """
    try:
        first = snd.to_pitch_ac(time_step=FRAME, pitch_floor=60.0, pitch_ceiling=700.0)
    except parselmouth.PraatError as exc:  # audio demasiado corto
        raise AnalysisError(tr(
            "La grabación es demasiado corta para medir el tono.",
            "The recording is too short to measure pitch.",
        )) from exc
    f = first.selected_array["frequency"]
    voiced = f[f > 0]
    if voiced.size < MIN_VOICED_SECONDS / FRAME:
        raise AnalysisError(tr(
            "No encontré suficiente voz en el audio. Graba al menos unos segundos hablando "
            "cerca del micrófono, o elige un fragmento donde se oiga la voz con claridad.",
            "I couldn't detect enough speech. Record at least a few seconds of speech close to "
            "the microphone, or select a passage where the voice is clear.",
        ))
    floor, ceiling = _pitch_limits(f)
    second = snd.to_pitch_ac(
        time_step=FRAME,
        pitch_floor=floor,
        max_number_of_candidates=15,
        very_accurate=False,
        silence_threshold=0.03,
        voicing_threshold=0.45,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        pitch_ceiling=ceiling,
    )
    result = np.asarray(second.selected_array["frequency"])
    if np.count_nonzero(result > 0) < MIN_VOICED_SECONDS / FRAME:
        raise AnalysisError(tr(
            "No encontré suficiente voz tras ajustar el rango de tono. Prueba con un tramo más largo.",
            "I couldn't detect enough speech after adjusting the pitch range. Try a longer clip.",
        ))
    return np.asarray(second.xs()), result, floor, ceiling


# ---------------------------------------------------------------------------
# Actividad de voz y pausas
# ---------------------------------------------------------------------------


@dataclass
class _Activity:
    sounding: np.ndarray  # máscara por cuadro: hay sonido (incluye huecos cortos)
    pauses: list  # (inicio_s, fin_s) de cada pausa interna
    first_s: float
    last_s: float
    threshold_db: float
    snr_db: Optional[float]
    loud: np.ndarray  # máscara por cuadro: suena por encima del umbral
    first: int  # primer cuadro con sonido
    last: int  # uno más que el último


def detect_activity(
    times: np.ndarray, intensity_db: np.ndarray, min_pause_s: float = 0.25, voice: Optional[np.ndarray] = None
) -> _Activity:
    """Separa habla y silencio con un umbral 25 dB bajo el nivel alto del habla.

    Con ``voice`` (en qué cuadros suena una voz: tienen tono y no está
    clavado), el ruido de las pausas se mide solo en los demás. La nota más
    floja de una voz que no para (una sirena, canto ligado) suena poco, pero
    no es ruido de fondo; un zumbido que llena las pausas, sí.
    """
    top = float(np.percentile(intensity_db, 99))
    floor = float(np.percentile(intensity_db, 5))
    threshold = max(top - 25.0, floor + 3.0) if top - floor > 12.0 else top - 25.0
    loud = intensity_db > threshold

    # Sonidos de menos de 50 ms son chasquidos, no habla.
    for a, b in _runs(loud):
        if (b - a) * FRAME < 0.05:
            loud[a:b] = False
    if not loud.any():
        raise AnalysisError(tr("No encontré voz en el audio.", "I couldn't detect a voice in the audio."))
    first, last = int(np.flatnonzero(loud)[0]), int(np.flatnonzero(loud)[-1]) + 1

    # Un silencio corto (oclusivas, respiraciones mínimas) sigue siendo habla.
    sounding = loud.copy()
    pauses = []
    for a, b in _runs(~loud):
        if a < first or b > last:
            continue
        if (b - a) * FRAME < min_pause_s:
            sounding[a:b] = True
        else:
            pauses.append((float(times[a]), float(times[min(b, len(times) - 1)])))

    silent = ~loud
    silent[first:last] &= ~sounding[first:last]
    if voice is not None:
        silent &= ~voice
    snr = None
    if silent.sum() * FRAME >= 0.3:
        noise = _energy_mean_db(np.sort(intensity_db[silent])[: max(3, int(silent.sum() * 0.8))])
        speech = _energy_mean_db(intensity_db[loud])
        snr = float(speech - noise)
    return _Activity(sounding, pauses, float(times[first]), float(times[last - 1]), threshold, snr, loud, first, last)


# ---------------------------------------------------------------------------
# Fondo sonoro: música, ruido o eco detrás de la voz
# ---------------------------------------------------------------------------

_LOCAL_WARNINGS: dict[str, str] = {}


def _warning(es: str, en: str) -> str:
    """Reconoce ambas versiones de un aviso guardado junto al perfil."""
    text = tr(es, en)
    _LOCAL_WARNINGS[es] = _LOCAL_WARNINGS[en] = text
    return text


BACKGROUND_TOO_LOUD = _warning(
    "El fondo (música, ruido o eco) suena casi tan fuerte como la voz y no puedo separarlos. "
    "Usa un audio donde solo se oiga la voz, o marca un tramo en el que suene sola.",
    "The background music, noise or echo is almost as loud as the voice. I can't separate them. "
    "Use a recording of the voice alone, or select a passage where only the voice is audible.",
)
BACKGROUND_TAKEN_FOR_VOICE = _warning(
    "Además de la voz suena algo con tono propio (música, un instrumento o un zumbido) y no puedo "
    "separarlos: mediría las dos cosas a la vez. "
    "Usa un audio donde solo se oiga la voz, o marca un tramo en el que suene sola.",
    "Another sound has its own pitch, such as music, an instrument or a hum. I can't tell it apart "
    "from the voice. Use a recording of the voice alone, or select a passage where only the voice is audible.",
)
BACKGROUND_CLEAR_NOTE = _warning(
    "Hay música, ruido o eco de fondo. Con este audio solo comparo el tono y el ritmo, y conviene "
    "tomarlos con cautela; lo demás se mezclaría con el fondo.",
    "Background music, noise or echo limits this comparison to pitch and rhythm. "
    "Treat even those results with caution.",
)
BACKGROUND_SOME_NOTE = _warning(
    "Se oye algo de fondo (música, ruido o eco). La claridad, el brillo y la entonación no se comparan.",
    "Some background music, noise or echo is audible. This comparison leaves out clarity, brightness and intonation.",
)
_SHORT_VOICE_NOTE = _warning(
    "Hay poca voz en esta grabación (menos de 4 segundos). Las medidas serán más estables con 10 a 30 segundos.",
    "This recording has less than 4 seconds of voiced sound. Try 10 to 30 seconds for more stable measurements.",
)
_CLIPPING_NOTE = _warning(
    "El audio está saturado (demasiado volumen de entrada). Baja la ganancia o aléjate un poco del micrófono.",
    "The audio is clipping. Lower the input gain or move a little farther from the microphone.",
)
_BANDWIDTH_NOTE = _warning(
    "El audio tiene poca banda (calidad telefónica). La resonancia y el timbre son solo orientativos.",
    "The recording has limited bandwidth, like a phone call. Resonance and timbre are rough estimates.",
)
_FORMANTS_NOTE = _warning(
    "Los formantes de esta voz fueron difíciles de seguir. Toma la resonancia como orientativa.",
    "The formants were hard to track in this voice. Treat resonance as a rough estimate.",
)


def measure_background(
    snd: parselmouth.Sound, times: np.ndarray, f0: np.ndarray, activity: _Activity
) -> tuple[Optional[float], Optional[float]]:
    """Cuántos decibelios por debajo de la voz queda lo que suena cuando la voz calla.

    Al hablar, la voz deja huecos todo el rato: las pausas y las consonantes
    sordas (p, t, k, s, f…). En una grabación limpia, en esos huecos no suena
    casi nada. Con música, ruido o mucho eco los huecos se llenan. Devuelve
    dos medidas de ese relleno, las dos respecto al nivel de la voz:

    * el **fondo**: el nivel típico (la mediana) de los huecos por debajo de
      2 kHz. Ahí la s, la f o la ch apenas tienen energía, así que no cuentan
      como ruido, y la mediana ve también los fondos a golpes (una batería);
    * el **suelo**: lo más callado de los huecos (su percentil 20) en todo el
      espectro. Es lo que delata un soplido, que vive en los agudos y por
      debajo de 2 kHz casi no se ve. Se toma lo más callado porque, con todo
      el espectro, cada «s» suena fuerte sin ser ruido.

    La intensidad se mide con una ventana corta (16 ms): con la ventana
    normal, las vocales vecinas tapan el hueco de una p o una t.

    En una frase corta puede no haber huecos bastantes para fiarse de su
    mediana (y con música fuerte quedan menos, porque el seguidor de tono
    toma la música por voz). Entonces el fondo se estima con lo más callado
    de todo el tramo, y el suelo queda sin medir. Y si la voz no deja nada
    sin voz por dentro (una vocal sostenida, canto ligado, una frase toda
    sonora), no hay forma de saberlo: devuelve ``(None, None)``.
    """
    first, last = activity.first, activity.last
    unvoiced = f0 <= 0
    gaps = np.zeros(f0.size, dtype=bool)
    n_gaps = 0
    for a, b in _runs(unvoiced):
        a, b = max(a, first), min(b, last)
        if b - a >= 5:  # menos de 50 ms no es un hueco
            gaps[a + 1 : b - 1] = True  # los bordes todavía llevan voz
            n_gaps += 1

    def level(sound: parselmouth.Sound) -> np.ndarray:
        it = sound.to_intensity(minimum_pitch=200.0, time_step=FRAME, subtract_mean=True)
        it_v, it_t = np.asarray(it.values[0]), np.asarray(it.xs())
        return np.interp(times, it_t, it_v, left=it_v.min(), right=it_v.min())

    def low_band() -> np.ndarray:
        return level(call(snd, "Filter (pass Hann band)", 0.0, BACKGROUND_BAND_HZ, 100.0))

    if n_gaps >= 4 and gaps.sum() * FRAME >= 0.3:
        low, full = low_band(), level(snd)
        background = _energy_mean_db(low[activity.loud]) - np.median(low[gaps])
        floor = _energy_mean_db(full[activity.loud]) - np.percentile(full[gaps], 20.0)
        return float(background), float(floor)

    # Pocos huecos. Lo que hay sin voz al principio y al final no cuenta: ahí
    # la voz arranca o se apaga (o se sale del rango del seguidor de tono).
    inside = unvoiced[first:last]
    i, j = 0, inside.size
    while i < j and inside[i]:
        i += 1
    while j > i and inside[j - 1]:
        j -= 1
    if inside[i:j].sum() < 0.10 * inside.size:
        return None, None
    low = low_band()
    # Lo más callado del tramo (su percentil 5) suena menos que la mediana de los huecos: con música o
    # ruido, unos 3 dB menos. Se le restan 2 para dejarlo en la misma escala sin pasarse de severo.
    quietest = np.percentile(low[first:last], 5.0)
    return float(_energy_mean_db(low[activity.loud]) - quietest - 2.0), None


def pitch_jumps(f0: np.ndarray, activity: _Activity) -> tuple[int, float]:
    """Cuántos pares de cuadros seguidos con voz hay, y en qué fracción el tono salta de uno a otro.

    Una voz cambia de nota deslizándose, a no más de un semitono por cuadro
    poco más o menos. Un salto de más de 2 es un error del seguidor, un
    gallo… o que ha pasado de la voz a otra cosa que suena a la vez. Con
    música de fondo, eso último ocurre varias veces por segundo.
    """
    inside = f0[activity.first : activity.last]
    both = (inside[1:] > 0) & (inside[:-1] > 0)
    if not both.any():
        return 0, 0.0
    steps = np.abs(12.0 * np.log2(inside[1:][both] / inside[:-1][both]))
    return int(both.sum()), float(np.mean(steps > PITCH_JUMP_ST))


def steady_pitch(f0: np.ndarray) -> np.ndarray:
    """Cuadros en los que el tono está «clavado»: no se mueve ni 3 centésimas de semitono en 200 ms.

    Es la huella de algo que no es una voz. Las cuerdas vocales tiemblan
    siempre un poco, y hasta una vocal sostenida con cuidado se mueve varias
    veces eso; un zumbido eléctrico, un órgano o un piano dan la misma
    frecuencia ciclo tras ciclo.
    """
    voiced = f0 > 0
    semitones = np.zeros(f0.size)
    semitones[voiced] = 12.0 * np.log2(f0[voiced])
    n = STEADY_PITCH_FRAMES
    edges = np.zeros(f0.size + 1)  # +1 donde empieza una ventana clavada, −1 donde acaba
    for a, b in _runs(voiced):
        if b - a < n:
            continue
        x = semitones[a:b] - semitones[a]
        sums = np.cumsum(np.concatenate(([0.0], x)))
        squares = np.cumsum(np.concatenate(([0.0], x * x)))
        mean = (sums[n:] - sums[:-n]) / n
        sd = np.sqrt(np.maximum(0.0, (squares[n:] - squares[:-n]) / n - mean * mean))
        starts = a + np.flatnonzero(sd < STEADY_PITCH_ST)
        np.add.at(edges, starts, 1.0)
        np.add.at(edges, starts + n, -1.0)
    return np.cumsum(edges[:-1]) > 0.5


def steady_tone_share(f0: np.ndarray, steady: np.ndarray) -> float:
    """Qué parte de los cuadros con tono está clavada en UNA misma nota (la que más se repite, ±0.1 semitonos).

    Que sea siempre la misma es lo que distingue un zumbido o una nota tenida,
    que suenan a la vez que la voz, de una voz pasada por un afinador
    automático, que también se queda clavada pero va cambiando de nota.
    """
    if not steady.any():
        return 0.0
    notes = np.sort(12.0 * np.log2(f0[steady]))
    upto = np.searchsorted(notes, notes + 0.2, side="right")
    return float((upto - np.arange(notes.size)).max() / np.count_nonzero(f0 > 0))


def _tracks_two_things(pairs: int, jump_rate: float, span_st: float) -> bool:
    """¿Sigue el tono dos cosas a la vez: la voz y una melodía que suena igual de fuerte?

    Es el caso que ``measure_background`` no puede medir: cuando un instrumento
    suena tan fuerte como la voz, el seguidor de tono lo toma por voz y los
    huecos «desaparecen». Queda una pista: la curva salta de la voz al
    instrumento y vuelta. Con muchos saltos basta; con menos, además tiene
    que recorrer más de lo que recorre una voz hablando. Una voz que de verdad
    no deja huecos (una vocal sostenida, una sirena de dos octavas, canto
    ligado, una frase toda sonora) puede recorrer lo que sea, pero no salta.

    Solo tiene sentido preguntarlo cuando no hay medida del fondo.
    """
    if pairs < 150:  # con menos de segundo y medio de voz no hay de dónde sacarlo
        return False
    return jump_rate >= TWO_SOURCES_JUMPS_ALONE or (span_st >= TWO_SOURCES_SPAN_ST and jump_rate >= TWO_SOURCES_JUMPS_BLIND)


def _measured_level(p: "VoiceProfile") -> int:
    """El nivel de fondo que dan las tres medidas de volumen, sin mirar todavía qué hace el tono."""
    level = 0
    for value, some, clear, strong in (
        (p.background_db, BACKGROUND_SOME_DB, BACKGROUND_CLEAR_DB, BACKGROUND_STRONG_DB),
        (p.noise_floor_db, HISS_SOME_DB, HISS_CLEAR_DB, -math.inf),
        (p.snr_db, PAUSE_NOISE_SOME_DB, PAUSE_NOISE_CLEAR_DB, -math.inf),
    ):
        if value is not None:
            level = max(level, 3 if value < strong else 2 if value < clear else 1 if value < some else 0)
    return level


def background_level(p: "VoiceProfile") -> int:
    """Cuánto estorba el fondo de una grabación: 0 nada · 1 algo · 2 claro · 3 tapa la voz.

    Con 1 no valen la claridad, el brillo ni la entonación; con 2, solo el
    tono y el ritmo; con 3 nada (``analyze_voice`` ni siquiera devuelve un perfil).
    """
    level = _measured_level(p)
    # Habiendo fondo, un tono que va y viene más de 16 semitonos A SALTOS no es de una sola voz:
    # el seguidor va de la voz a la música y vuelta, y el tono medio sale de la mezcla.
    jumps_needed = {1: TWO_SOURCES_JUMPS_BLIND, 2: TWO_SOURCES_JUMPS}.get(level)
    if jumps_needed is not None and p.f0_span_st >= TWO_SOURCES_SPAN_ST and p.pitch_jump_rate >= jumps_needed:
        level = 3
    # Sin medida del fondo y con el tono a saltos, o con el tono clavado en una nota: lo mismo.
    if p.pitch_tracks_two or p.steady_tone >= STEADY_TONE_SHARE:
        level = 3
    return level


def background_refusal(p: "VoiceProfile") -> str:
    """Con qué palabras se rechaza una grabación de nivel 3: por lo fuerte que suena el fondo, o porque
    el seguidor de tono lo toma por voz aunque no suene tan fuerte."""
    return BACKGROUND_TOO_LOUD if _measured_level(p) >= 3 else BACKGROUND_TAKEN_FOR_VOICE


def is_clean(p: "VoiceProfile", at_least_db: float = CLEAN_DB) -> bool:
    """¿Está la grabación limpia del todo, sin nada medible a menos de ``at_least_db`` de la voz?

    Es lo que piden las dos medidas más delicadas. Un fondo veinte decibelios
    por debajo de la voz casi no se oye y no cambia el tono medio ni la
    resonancia; pero si es música, sus notas se cuelan en la curva de tono y
    la entonación parece más amplia de lo que es, y a la claridad cualquier
    fondo le quita un par de decibelios, que es lo que separa una voz limpia
    de una con aire (por eso se le pide ``CLARITY_CLEAN_DB``).
    """
    measures = (p.background_db, p.noise_floor_db, p.snr_db)
    return background_level(p) == 0 and all(v is None or v >= at_least_db for v in measures)


# ---------------------------------------------------------------------------
# Formantes y resonancia
# ---------------------------------------------------------------------------


def _formant_frames(snd: parselmouth.Sound, ceiling: float, n_formants: float = 5.0):
    """Frecuencias y anchos de banda de todos los cuadros de un análisis Burg."""
    fm = snd.to_formant_burg(
        time_step=FRAME,
        max_number_of_formants=n_formants,
        maximum_formant=ceiling,
        window_length=0.025,
        pre_emphasis_from=50.0,
    )
    t = np.asarray(fm.xs())
    n_slots = int(math.ceil(n_formants))
    freq = np.full((t.size, n_slots), np.nan)
    band = np.full((t.size, n_slots), np.nan)
    for i in range(n_slots):
        for k, tk in enumerate(t):
            freq[k, i] = fm.get_value_at_time(i + 1, tk)
            band[k, i] = fm.get_bandwidth_at_time(i + 1, tk)
    return t, freq, band


def _narrow_formants(freq: np.ndarray, band: np.ndarray, n_keep: int = 4) -> np.ndarray:
    """Los ``n_keep`` primeros polos estrechos de cada cuadro.

    Praat devuelve polos del modelo LPC; los que son formantes de verdad son
    estrechos. Los polos anchos (> 700 Hz) son relleno del modelo y, si no se
    quitan, desplazan la numeración: el F3 real acaba llamándose F4.
    """
    ok = ~np.isnan(freq) & (band < MAX_BANDWIDTH) & (freq > 150.0)
    out = np.full((freq.shape[0], n_keep), np.nan)
    order = np.cumsum(ok, axis=1) - 1  # posición de cada polo válido
    for j in range(n_keep):
        pick = ok & (order == j)
        rows = pick.any(axis=1)
        out[rows, j] = freq[pick]
    return out


@dataclass
class _FormantResult:
    times: np.ndarray
    formants: np.ndarray  # (n, 4), NaN donde falta
    vowel_mask: np.ndarray
    ceiling: float
    delta_f: float
    medians: np.ndarray
    reliable: bool
    candidates: list  # diagnóstico: una fila por techo


def measure_formants(
    snd: parselmouth.Sound,
    times: np.ndarray,
    f0: np.ndarray,
    intensity_db: np.ndarray,
    progress: Optional[ProgressFn] = None,
) -> _FormantResult:
    """Formantes F1–F4 eligiendo el techo de análisis con los propios datos.

    Para cada techo candidato se mide, en los cuadros de vocal:

    * ``full``: fracción de cuadros con cuatro formantes estrechos;
    * ``rough``: cuánto saltan F1–F3 de un cuadro al siguiente;
    * ``delta_f``: separación media entre formantes.

    Un techo demasiado bajo mete polos de más (ΔF se desploma) y uno
    demasiado alto se salta formantes (ΔF se dispara). Entre medias hay una
    meseta donde ΔF apenas cambia: ahí el análisis es correcto.
    """
    nyquist = snd.sampling_frequency / 2.0
    voiced = f0 > 0
    if voiced.sum() < 20:
        raise AnalysisError(tr(
            "No hay suficiente voz para medir la resonancia.",
            "There isn't enough voiced sound to measure resonance.",
        ))
    level = np.percentile(intensity_db[voiced], 95) - 12.0
    vowel_on_pitch_grid = voiced & (intensity_db > level)

    work = snd
    if snd.sampling_frequency > 16000.0 + 1:
        # Los techos llegan a 7 kHz: con 16 kHz de muestreo sobra y cada
        # análisis (que remuestrea por dentro) va varias veces más rápido.
        work = snd.resample(16000.0, 50)
        nyquist = 8000.0

    ceilings = [c for c in FORMANT_CEILINGS if c <= nyquist - 100.0]
    reliable = True
    n_formants = 5.0
    if not ceilings:
        # Audio de banda estrecha (teléfono): solo caben tres o cuatro formantes.
        ceilings = [nyquist - 50.0]
        n_formants = max(3.0, round((nyquist - 50.0) / 1000.0))
        reliable = False

    rows = []
    for idx, ceiling in enumerate(ceilings):
        if progress:
            progress(idx / len(ceilings), "")
        t, freq, band = _formant_frames(work, ceiling, n_formants)
        near = np.clip(np.searchsorted(times, t), 0, len(times) - 1)
        vowel = vowel_on_pitch_grid[near]
        narrow = _narrow_formants(freq, band, 4)
        complete = vowel & ~np.isnan(narrow).any(axis=1)
        full = float(complete.sum() / max(1, vowel.sum()))
        if complete.sum() >= 10:
            d_f = float(np.median(tube_delta_f(narrow[complete])))
        else:
            d_f = float("nan")
        steps = np.abs(np.diff(np.log(narrow[:, :3]), axis=0))
        both = (vowel[1:] & vowel[:-1])[:, None] & ~np.isnan(steps)
        rough = float(np.median(steps[both])) if both.any() else float("nan")
        rows.append(
            dict(ceiling=float(ceiling), full=full, rough=rough, delta_f=d_f, t=t, narrow=narrow, vowel=vowel)
        )

    best = _choose_ceiling(rows)
    row = rows[best]
    complete = row["vowel"] & ~np.isnan(row["narrow"]).any(axis=1)
    if complete.sum() < 10:
        raise AnalysisError(tr(
            "No pude seguir los formantes de esta voz. Prueba con un audio más limpio.",
            "I couldn't track the formants in this voice. Try a clearer recording.",
        ))
    # ΔF final: mediana de los techos vecinos al elegido que siguen en la
    # meseta, para que no dependa de una sola corrida del modelo.
    neighbours = [
        rows[j]["delta_f"]
        for j in range(max(0, best - 1), min(len(rows), best + 2))
        if not math.isnan(rows[j]["delta_f"]) and abs(math.log(rows[j]["delta_f"] / row["delta_f"])) < 0.04
    ]
    delta_f = float(np.median(neighbours)) if neighbours else row["delta_f"]
    medians = np.nanmedian(row["narrow"][complete], axis=0)
    if n_formants < 5:
        delta_f = float(np.median(row["narrow"][complete][:, :3] @ _TUBE_WEIGHTS[:3] / (_TUBE_WEIGHTS[:3] @ _TUBE_WEIGHTS[:3])))
    return _FormantResult(
        times=row["t"],
        formants=row["narrow"],
        vowel_mask=row["vowel"],
        ceiling=row["ceiling"],
        delta_f=delta_f,
        medians=medians,
        reliable=reliable and row["full"] > 0.35,
        candidates=[{k: r[k] for k in ("ceiling", "full", "rough", "delta_f")} for r in rows],
    )


def _choose_ceiling(rows: list) -> int:
    """Índice del mejor techo: muchos cuadros completos, trazas suaves y ΔF estable."""
    if len(rows) == 1:
        return 0
    full = np.array([r["full"] for r in rows])
    rough = np.array([r["rough"] for r in rows])
    d_f = np.array([r["delta_f"] for r in rows])
    log_df = np.log(np.where(np.isnan(d_f), 1.0, d_f))
    # Pendiente local de ΔF respecto al techo: cerca de cero en la meseta.
    slope = np.zeros(len(rows))
    for i in range(len(rows)):
        a, b = max(0, i - 1), min(len(rows) - 1, i + 1)
        slope[i] = abs(log_df[b] - log_df[a]) / max(1, b - a)
    rough_rel = rough / np.nanmin(rough) - 1.0
    score = full / np.nanmax(full) - 1.5 * rough_rel - 6.0 * slope
    score[np.isnan(score) | np.isnan(d_f)] = -np.inf
    return int(np.argmax(score))


# ---------------------------------------------------------------------------
# Sílabas y ritmo
# ---------------------------------------------------------------------------


def detect_syllables(
    snd: parselmouth.Sound,
    times: np.ndarray,
    f0: np.ndarray,
    activity: _Activity,
    min_dip_db: float = 2.0,
) -> np.ndarray:
    """Núcleos silábicos: picos de intensidad con voz, separados por un valle.

    Es el método de De Jong y Wempe (2009, Behavior Research Methods 41),
    el estándar para medir la velocidad del habla sin transcripción. Tiende a
    contar de menos cuando se habla muy rápido, porque las sílabas se funden;
    como mide igual a las dos voces, la comparación entre ellas sigue valiendo.
    """
    # Filtrar a la banda de las vocales (300–3300 Hz) antes de medir la
    # intensidad hace que las consonantes sordas no cuenten como sílabas
    # (versión 3 del método: De Jong, Pacilly y Heeren, 2021).
    band = call(snd, "Filter (pass Hann band)", 300.0, 3300.0, 100.0)
    it = band.to_intensity(minimum_pitch=50.0, time_step=None, subtract_mean=True)
    v = np.asarray(it.values[0])
    t = np.asarray(it.xs())
    if v.size < 5:
        return np.array([])
    top = float(np.percentile(v, 99))
    threshold = max(top - 25.0, float(v.min()))
    is_peak = (v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]) & (v[1:-1] > threshold)
    peaks = np.flatnonzero(is_peak) + 1
    if peaks.size == 0:
        return np.array([])

    valid = []
    for n, p in enumerate(peaks):
        nxt = peaks[n + 1] if n + 1 < peaks.size else min(v.size - 1, p + int(0.3 / (t[1] - t[0])))
        dip = float(v[p : nxt + 1].min())
        if v[p] - dip > min_dip_db:
            valid.append(p)

    nuclei = []
    for p in valid:
        tp = float(t[p])
        k = int(np.clip(np.searchsorted(times, tp), 1, len(times) - 2))
        if not activity.sounding[k]:
            continue
        if (f0[k - 2 : k + 3] > 0).any():
            nuclei.append(tp)
    return np.array(nuclei)


# ---------------------------------------------------------------------------
# Calidad y timbre
# ---------------------------------------------------------------------------


def extract_voiced(snd: parselmouth.Sound, times: np.ndarray, f0: np.ndarray, max_seconds: float = 30.0) -> parselmouth.Sound:
    """Une solo los tramos con voz, como hace el índice AVQI para habla continua."""
    sr = snd.sampling_frequency
    x = np.asarray(snd.values[0])
    ramp_n = int(0.004 * sr)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, ramp_n))
    pieces, total = [], 0
    for a, b in _runs(f0 > 0):
        if (b - a) * FRAME < 0.04:
            continue
        i0 = int(max(0.0, times[a] - FRAME / 2) * sr)
        i1 = int(min(snd.duration, times[b - 1] + FRAME / 2) * sr)
        seg = x[i0:i1].copy()
        if seg.size < 2 * ramp_n + 2:
            continue
        seg[:ramp_n] *= ramp
        seg[-ramp_n:] *= ramp[::-1]
        pieces.append(seg)
        total += seg.size
        if total >= max_seconds * sr:
            break
    if not pieces:
        raise AnalysisError(tr(
            "No hay tramos de voz suficientemente largos para medir la calidad.",
            "There are no voiced sections long enough to measure voice quality.",
        ))
    return make_sound(np.concatenate(pieces), sr)


def measure_quality(voiced: parselmouth.Sound, floor: float, ceiling: float) -> dict:
    """HNR, CPPS, jitter y shimmer sobre los tramos con voz."""
    out = dict(hnr_db=float("nan"), cpps_db=float("nan"), jitter_pct=float("nan"), shimmer_pct=float("nan"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            h = voiced.to_harmonicity_cc(time_step=FRAME, minimum_pitch=floor, silence_threshold=0.1, periods_per_window=1.0)
            hv = np.asarray(h.values[0])
            hv = hv[hv > -150.0]
            if hv.size:
                out["hnr_db"] = float(np.mean(hv))
        except parselmouth.PraatError:
            pass
        try:
            # Parámetros del AVQI (Maryn y Weenink, 2015): CPPS con línea de
            # tendencia recta y ajuste robusto, pico buscado entre 60 y 330 Hz.
            # Paso de 5 ms en vez de 2 ms: mismo resultado (±0.05 dB) en la mitad de tiempo.
            cep = call(voiced, "To PowerCepstrogram", 60.0, 0.005, 5000.0, 50.0)
            out["cpps_db"] = float(
                call(cep, "Get CPPS", "no", 0.01, 0.001, 60.0, 330.0, 0.05, "Parabolic", 0.001, 0.0, "Straight", "Robust")
            )
        except parselmouth.PraatError:
            pass
        try:
            pp = call(voiced, "To PointProcess (periodic, cc)", floor, ceiling)
            out["jitter_pct"] = 100.0 * float(call(pp, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3))
            out["shimmer_pct"] = 100.0 * float(call([voiced, pp], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
        except parselmouth.PraatError:
            pass
    return out


def measure_h1h2(x: np.ndarray, sample_rate: float, times: np.ndarray, f0: np.ndarray, intensity_db: np.ndarray) -> Optional[float]:
    """Cuánto más fuerte suena el primer armónico que el segundo (H1–H2, en dB), en las vocales.

    Mediana de cuadros sonoros fuertes. La vocal, sus formantes y la
    grabación pueden cambiar esta diferencia sin cambiar la fonación.
    """
    voiced = f0 > 0
    if voiced.sum() < 20:
        return None
    strong = voiced & (intensity_db > np.percentile(intensity_db[voiced], 95) - 10.0)
    values = []
    for t, f in zip(times[strong][::2], f0[strong][::2]):  # uno de cada dos cuadros basta
        n = int(max(4.0 / f, 0.03) * sample_rate)
        a = int(t * sample_rate) - n // 2
        if a < 0 or a + n > x.size:
            continue
        nfft = 1 << int(np.ceil(np.log2(4 * n)))
        mag = 20.0 * np.log10(np.abs(np.fft.rfft(x[a : a + n] * np.hanning(n), nfft)) + 1e-12)
        freq = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
        h1 = mag[(freq > 0.85 * f) & (freq < 1.15 * f)]
        h2 = mag[(freq > 1.85 * f) & (freq < 2.15 * f)]
        if h1.size and h2.size:
            values.append(float(h1.max() - h2.max()))
    return float(np.median(values)) if len(values) >= 10 else None


def measure_timbre(voiced: parselmouth.Sound, floor: float, ceiling: float) -> dict:
    """Espectro medio a largo plazo, corregido por tono, y su inclinación."""
    top = float(min(8000.0, voiced.sampling_frequency / 2.0))
    ltas = call(voiced, "To Ltas (pitch-corrected)", floor, ceiling, top, 100.0, 0.0001, 0.02, 1.3)
    db = np.asarray(call(ltas, "To Matrix").values[0], dtype=float)
    freq = 50.0 + 100.0 * np.arange(db.size)
    db = np.where(np.isfinite(db), db, np.nanmin(db[np.isfinite(db)]) if np.isfinite(db).any() else -100.0)
    energy = 10.0 ** (db / 10.0)
    low = (freq >= 50.0) & (freq < 1000.0)
    high = (freq >= 1000.0) & (freq <= 5000.0)
    alpha = float(10.0 * np.log10(energy[high].sum() / energy[low].sum())) if high.any() else float("nan")
    ref = (freq >= 100.0) & (freq <= 4000.0)
    rel = db - _energy_mean_db(db[ref])
    return dict(ltas_freq_hz=freq.tolist(), ltas_db=[float(round(x, 2)) for x in rel], alpha_ratio_db=alpha)


def measure_bandwidth(snd: parselmouth.Sound) -> float:
    """Frecuencia más alta con energía útil (detecta audio telefónico o muy filtrado).

    Es la última banda del espectro medio que queda a menos de 60 dB del
    máximo. En una grabación normal sale cerca del límite del archivo; en
    audio de teléfono, alrededor de 3.4–4 kHz.
    """
    ltas = call(snd, "To Ltas", 100.0)
    db = np.asarray(call(ltas, "To Matrix").values[0], dtype=float)
    freq = 50.0 + 100.0 * np.arange(db.size)
    voice_band = (freq > 100.0) & (freq < 4000.0)
    if not voice_band.any():
        return float(freq[-1])
    peak = float(np.max(db[voice_band]))
    alive = np.flatnonzero(db > peak - 60.0)
    return float(freq[alive[-1]] + 50.0) if alive.size else float(freq[-1])


def band_covers_formants(p: "VoiceProfile") -> bool:
    """¿Llega el audio hasta donde está el cuarto formante de esta voz (≈ 3.5 × ΔF)?"""
    return p.bandwidth_hz >= max(3.7 * p.delta_f_hz, 3600.0)


# ---------------------------------------------------------------------------
# Vocales
# ---------------------------------------------------------------------------


def measure_vowels(fr: _FormantResult, nuclei: np.ndarray) -> tuple[list, list, float]:
    """Un punto (F1, F2) por sílaba y el área del espacio vocálico.

    El área es la de la elipse de covarianza de los puntos una vez divididos
    por ΔF (normalización de Johnson, 2020), así que no depende del tamaño del
    tracto ni de cuántas sílabas tenga la grabación: solo de cuánto se
    diferencian las vocales entre sí.
    """
    f1s, f2s = [], []
    for tn in nuclei:
        k = int(np.clip(np.searchsorted(fr.times, tn), 0, len(fr.times) - 1))
        a, b = max(0, k - 2), min(len(fr.times), k + 3)
        block = fr.formants[a:b, :2]
        block = block[~np.isnan(block).any(axis=1)]
        if block.shape[0] < 2:
            continue
        f1, f2 = np.median(block, axis=0)
        if 180.0 < f1 < 1250.0 and 500.0 < f2 < 3600.0 and f2 > f1 + 150.0:
            f1s.append(float(f1))
            f2s.append(float(f2))
    area = 0.0
    if len(f1s) >= 8 and fr.delta_f > 0:
        pts = np.column_stack([f1s, f2s]) / fr.delta_f
        # Covarianza robusta: se descarta el 10 % de puntos más alejados.
        centre = np.median(pts, axis=0)
        spread = np.maximum(pts.std(axis=0), 1e-6)
        dist = np.sqrt((((pts - centre) / spread) ** 2).sum(axis=1))
        keep = pts[dist <= np.percentile(dist, 90)]
        cov = np.cov(keep.T)
        area = float(math.pi * math.sqrt(max(0.0, np.linalg.det(cov))))
    return f1s, f2s, area


# ---------------------------------------------------------------------------
# Análisis completo
# ---------------------------------------------------------------------------


def analyze_voice(
    samples: np.ndarray, sample_rate: float, progress: Optional[ProgressFn] = None, strict: bool = True
) -> VoiceProfile:
    """Mide una grabación mono y devuelve su perfil.

    Si el fondo tapa la voz no hay perfil que valga y se lanza ``AnalysisError``.
    Con ``strict=False`` se mide de todos modos (para estudiar cuánto se
    estropean las medidas, no para enseñárselas a nadie).
    """

    def step(fraction: float, message: str) -> None:
        if progress:
            progress(fraction, message)

    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size < int(0.5 * sample_rate):
        raise AnalysisError(tr(
            "La grabación es demasiado corta. Hacen falta al menos unos segundos de voz.",
            "The recording is too short. Include at least a few seconds of speech.",
        ))
    if x.size > int(MAX_ANALYSIS_SECONDS * sample_rate):
        x = x[: int(MAX_ANALYSIS_SECONDS * sample_rate)]
    clipped = float(np.mean(np.abs(x) >= 0.985))
    x = x - x.mean()
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        raise AnalysisError(tr(
            "El audio está en silencio. Revisa el micrófono o el archivo.",
            "The audio is silent. Check the microphone or the file.",
        ))
    x = x / peak * 0.9

    step(0.02, tr("Preparando el audio", "Preparing audio"))
    snd = make_sound(x, sample_rate)
    if sample_rate > 48000:
        snd = snd.resample(44100.0, 50)
    profile = VoiceProfile(duration_s=float(snd.duration), sample_rate=int(snd.sampling_frequency), clipped_fraction=clipped)

    step(0.08, tr("Midiendo el tono", "Measuring pitch"))
    times, f0, floor, ceiling = measure_pitch(snd)
    voiced = f0 > 0
    v = f0[voiced]
    profile.pitch_floor_hz, profile.pitch_ceiling_hz = floor, ceiling
    profile.voiced_s = float(voiced.sum() * FRAME)
    profile.f0_median_hz = float(np.median(v))
    profile.f0_mean_hz = float(np.mean(v))
    p2, p10, p90, p98 = (float(q) for q in np.percentile(v, [2, 10, 90, 98]))
    profile.f0_p10_hz, profile.f0_p90_hz, profile.f0_min_hz, profile.f0_max_hz = p10, p90, p2, p98
    profile.f0_span_st = float(12.0 * math.log2(p90 / p10))
    st = 12.0 * np.log2(v / profile.f0_median_hz)
    profile.f0_sd_st = float(np.std(st[(v >= p2) & (v <= p98)]))

    it = snd.to_intensity(minimum_pitch=float(min(floor, 100.0)), time_step=FRAME, subtract_mean=True)
    it_v, it_t = np.asarray(it.values[0]), np.asarray(it.xs())
    intensity = np.interp(times, it_t, it_v, left=it_v.min(), right=it_v.min())
    steady = steady_pitch(f0)
    profile.steady_tone = steady_tone_share(f0, steady)
    activity = detect_activity(times, intensity, voice=voiced & ~steady)
    profile.snr_db = activity.snr_db
    profile.background_db, profile.noise_floor_db = measure_background(snd, times, f0, activity)
    pairs, profile.pitch_jump_rate = pitch_jumps(f0, activity)
    profile.pitch_tracks_two = profile.background_db is None and _tracks_two_things(pairs, profile.pitch_jump_rate, profile.f0_span_st)
    if strict and background_level(profile) >= 3:
        # Mejor decirlo que dar por buenas unas medidas que serían de la mezcla, no de la voz.
        raise AnalysisError(background_refusal(profile))
    span = max(FRAME, activity.last_s - activity.first_s + FRAME)
    pause_total = sum(b - a for a, b in activity.pauses)
    profile.speech_s = float(span - pause_total)
    profile.pause_ratio = float(pause_total / span)
    profile.n_pauses = len(activity.pauses)
    profile.mean_pause_s = float(pause_total / len(activity.pauses)) if activity.pauses else 0.0
    sounding_db = intensity[activity.sounding & (intensity > activity.threshold_db)]
    profile.intensity_sd_db = float(np.std(sounding_db)) if sounding_db.size else 0.0

    formant_message = tr("Buscando los formantes", "Tracking formants")
    step(0.2, formant_message)
    fr = measure_formants(snd, times, f0, intensity, lambda f, _m: step(0.2 + 0.4 * f, formant_message))
    profile.f1_hz, profile.f2_hz, profile.f3_hz = (float(m) for m in fr.medians[:3])
    profile.f4_hz = float(fr.medians[3]) if fr.medians.size > 3 and not math.isnan(fr.medians[3]) else 0.0
    profile.delta_f_hz = fr.delta_f
    profile.vtl_cm = delta_f_to_vtl(fr.delta_f)
    profile.formant_ceiling_hz = fr.ceiling
    profile.resonance_reliable = fr.reliable

    step(0.62, tr("Contando sílabas", "Counting syllables"))
    nuclei = detect_syllables(snd, times, f0, activity)
    profile.n_syllables = int(nuclei.size)
    profile.syllable_times = [float(round(t, 3)) for t in nuclei]
    profile.speech_rate = float(nuclei.size / span)
    profile.articulation_rate = float(nuclei.size / profile.speech_s) if profile.speech_s > 0 else 0.0
    profile.vowel_f1, profile.vowel_f2, profile.vowel_space = measure_vowels(fr, nuclei)

    step(0.7, tr("Midiendo la calidad de la voz", "Measuring voice quality"))
    voiced_snd = extract_voiced(snd, times, f0)
    for key, value in measure_quality(voiced_snd, floor, ceiling).items():
        setattr(profile, key, value)

    profile.h1h2_db = measure_h1h2(np.asarray(snd.values[0]), snd.sampling_frequency, times, f0, intensity)

    step(0.92, tr("Midiendo el timbre", "Measuring timbre"))
    for key, value in measure_timbre(voiced_snd, floor, ceiling).items():
        setattr(profile, key, value)
    profile.bandwidth_hz = measure_bandwidth(snd)

    profile.times_s = [float(round(t, 3)) for t in times]
    profile.f0_hz = [float(round(f, 2)) for f in f0]
    profile.intensity_db = [float(round(i - intensity.max(), 2)) for i in intensity]
    profile.analysis_version = ANALYSIS_VERSION
    profile.warnings = _quality_warnings(profile)
    step(1.0, tr("Listo", "Done"))
    return profile


@dataclass
class SustainedReport:
    """Medidas de una vocal sostenida: la prueba clásica de estabilidad y limpieza de la voz."""

    duration_s: float = 0.0  # tramo analizado
    f0_mean_hz: float = 0.0
    f0_sd_cents: float = 0.0  # cuánto tiembla el tono (centésimas de semitono)
    jitter_pct: float = float("nan")  # irregularidad de un ciclo al siguiente, en duración
    shimmer_pct: float = float("nan")  # irregularidad de un ciclo al siguiente, en amplitud
    hnr_db: float = float("nan")
    cpps_db: float = float("nan")
    f1_hz: float = 0.0
    f2_hz: float = 0.0
    vowel: str = ""
    vtl_cm: float = 0.0


def analyze_sustained(samples: np.ndarray, sample_rate: float) -> SustainedReport:
    """Informe de voz sobre una vocal sostenida, con los parámetros estándar de Praat.

    Es el mismo cálculo que el «Voice report» de Praat: jitter (local) y
    shimmer (local) sobre los pulsos glotales, y armonicidad por correlación
    cruzada. Se descartan el arranque y el final de la vocal, que nunca son
    estables.
    """
    from .live import VOWELS, vowel_aware_delta_f  # import tardío: live importa este módulo

    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x - x.mean()
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if x.size < int(1.0 * sample_rate) or peak < 1e-4:
        raise AnalysisError(tr(
            "La vocal duró muy poco. Sostenla al menos dos segundos.",
            "The vowel was too short. Hold it for at least two seconds.",
        ))
    snd = make_sound(x / peak * 0.9, sample_rate)
    times, f0, floor, ceiling = measure_pitch(snd)
    runs = [(a, b) for a, b in _runs(f0 > 0)]
    if not runs:
        raise AnalysisError(tr(
            "No encontré una vocal sostenida. Di «aaa» de forma continua.",
            "I couldn't detect a sustained vowel. Say “ah” in one continuous sound.",
        ))
    a, b = max(runs, key=lambda r: r[1] - r[0])
    length = (b - a) * FRAME
    trim = max(0.15, 0.1 * length)
    t0, t1 = float(times[a]) + trim, float(times[b - 1]) - trim
    if t1 - t0 < 0.8:
        raise AnalysisError(tr(
            "La vocal duró muy poco. Sostenla al menos dos segundos.",
            "The vowel was too short. Hold it for at least two seconds.",
        ))
    core = snd.extract_part(t0, t1, parselmouth.WindowShape.RECTANGULAR, 1.0, False)
    inside = (times >= t0) & (times <= t1) & (f0 > 0)
    v = f0[inside]
    report = SustainedReport(duration_s=float(t1 - t0))
    report.f0_mean_hz = float(np.mean(v))
    report.f0_sd_cents = float(np.std(1200.0 * np.log2(v / report.f0_mean_hz)))
    for key, value in measure_quality(core, floor, ceiling).items():
        setattr(report, key, value)
    try:
        it = snd.to_intensity(minimum_pitch=float(min(floor, 100.0)), time_step=FRAME, subtract_mean=True)
        level = np.interp(times, np.asarray(it.xs()), np.asarray(it.values[0]))
        fr = measure_formants(snd, times, np.where(inside, f0, 0.0), level)
        if fr.medians.size >= 4 and not np.isnan(fr.medians).any():
            report.f1_hz, report.f2_hz = float(fr.medians[0]), float(fr.medians[1])
            d_f, idx, _res = vowel_aware_delta_f(fr.medians[None, :4])
            report.vowel = VOWELS[int(idx[0])]
            report.vtl_cm = delta_f_to_vtl(float(d_f[0]))
    except (AnalysisError, parselmouth.PraatError):
        pass
    return report


def _quality_warnings(p: VoiceProfile) -> list:
    """Avisos en lenguaje llano sobre cuánto fiarse de esta grabación."""
    notes = []
    if p.voiced_s < 4.0:
        notes.append(_SHORT_VOICE_NOTE)
    if p.clipped_fraction > 0.002:
        notes.append(_CLIPPING_NOTE)
    background = background_level(p)
    if background >= 3:  # solo llega aquí un perfil pedido con strict=False
        notes.append(background_refusal(p))
    elif background == 2:
        notes.append(BACKGROUND_CLEAR_NOTE)
    elif background == 1:
        notes.append(BACKGROUND_SOME_NOTE)
    if not band_covers_formants(p):
        notes.append(_BANDWIDTH_NOTE)
    elif not p.resonance_reliable and background < 2:  # con fondo claro, la resonancia ya queda fuera
        notes.append(_FORMANTS_NOTE)
    return notes
