"""Análisis en tiempo real: de un trozo reciente de audio a medidas por cuadro.

Cada pocas centésimas de segundo se toma el último cuarto de segundo del
micrófono y se le pasan los mismos algoritmos de Praat que al análisis
completo (``To Pitch (ac)`` y ``To Formant (burg)``). De cada pasada solo se
emiten los cuadros nuevos, así que el resultado es una secuencia continua con
un cuadro cada 10 ms y unos 50–70 ms de retraso respecto a la voz.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import parselmouth

from .profile import FRAME, MAX_BANDWIDTH, SPEED_OF_SOUND

VOWELS = "ieaou"

# Plantillas de las cinco vocales del español en habla continua, con los
# cuatro formantes divididos por ΔF (así valen para cualquier tamaño de
# tracto). Medidas con este mismo análisis sobre nueve voces sintéticas
# neuronales (Piper) entrenadas con hablantes de México, España y Argentina:
# cinco agudas y cuatro graves, todas leyendo el mismo párrafo. Sus F1 y F2
# quedan a menos de un 10–15 % de los valores publicados para el español en
# habla cuidada (Bradlow, 1995; Chládková, Escudero y Boersma, 2011) una vez
# normalizados; la diferencia va en el sentido esperado, porque en habla
# continua las vocales se centralizan. Ver herramientas/plantillas_vocales.py.
VOWEL_TEMPLATES = np.array(
    [
        [0.318, 2.135, 2.616, 3.610],  # i
        [0.411, 1.730, 2.466, 3.616],  # e
        [0.641, 1.447, 2.418, 3.550],  # a
        [0.473, 1.187, 2.273, 3.396],  # o
        [0.359, 0.973, 2.368, 3.270],  # u
    ]
)
# F3 y F4 casi no cambian de una vocal a otra, así que son los que dicen el
# tamaño del tracto; F1 y F2 dicen sobre todo qué vocal es.
_TEMPLATE_WEIGHTS = np.array([0.06, 0.14, 0.40, 0.40])

# Dónde caen las vocales bien articuladas (F1/ΔF, F2/ΔF): media de hablantes
# masculinos y femeninos de español peruano e ibérico de Chládková, Escudero y
# Boersma (2011, J. Acoust. Soc. Am. 130), normalizada con ΔF = 1000 Hz para
# los hombres y 1180 Hz para las mujeres. Son las zonas de la carta de vocales.
VOWEL_TARGETS = {
    "i": (0.333, 2.200),
    "e": (0.455, 1.880),
    "a": (0.640, 1.370),
    "o": (0.490, 0.960),
    "u": (0.365, 0.810),
}
# Radios de cada zona (desviación típica entre hablantes y contextos, en ΔF).
VOWEL_SPREAD = {"i": (0.050, 0.155), "e": (0.055, 0.155), "a": (0.090, 0.160), "o": (0.050, 0.155), "u": (0.047, 0.140)}

# Para el ajuste se usan las dos versiones de cada vocal: la del habla
# continua (plantilla) y la bien articulada (zona de la carta, con el F3 y el
# F4 de la plantilla). Así una «o» sostenida y clara no se toma por una «u».
# Comprobado: en habla continua el resultado no cambia, y en vocales
# sostenidas sintéticas acierta la vocal en 39 de 40 casos (antes, 32).
_LOG_TEMPLATES = np.log(
    np.vstack(
        [VOWEL_TEMPLATES]
        + [[[VOWEL_TARGETS[v][0], VOWEL_TARGETS[v][1], VOWEL_TEMPLATES[i][2], VOWEL_TEMPLATES[i][3]] for i, v in enumerate(VOWELS)]]
    )
)

MAX_FIT_RESIDUAL = 0.11  # por encima, el cuadro no se parece a ninguna vocal


def vowel_aware_delta_f(formants: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ΔF de cada cuadro descontando qué vocal se está diciendo.

    Con el modelo de tubo simple, una «i» da una ΔF un 7 % mayor que la media
    de la persona y una «u» un 9 % menor: el medidor bailaría con cada vocal.
    Aquí se busca, para cada cuadro, la vocal y el tamaño de tracto que mejor
    explican sus cuatro formantes a la vez. Devuelve (ΔF, índice de vocal en
    ``VOWELS``, residuo del ajuste).
    """
    logs = np.log(formants)[:, None, :] - _LOG_TEMPLATES[None]  # (n, 10, 4)
    w = _TEMPLATE_WEIGHTS
    scale = (logs * w).sum(axis=2) / w.sum()
    residual = np.sqrt((((logs - scale[..., None]) ** 2) * w).sum(axis=2) / w.sum())
    best = residual.argmin(axis=1)
    rows = np.arange(formants.shape[0])
    return np.exp(scale[rows, best]), best % len(VOWELS), residual[rows, best]


@dataclass
class LiveFrame:
    """Lo medido en un instante de 10 ms."""

    t: float  # segundos desde que se abrió el micrófono
    level_db: float  # nivel RMS en dB respecto al máximo digital (0 = saturación)
    f0: float = 0.0  # Hz; 0 si no hay voz
    clarity_db: float = float("nan")  # armónicos frente a ruido
    f1: float = float("nan")
    f2: float = float("nan")
    f3: float = float("nan")
    f4: float = float("nan")
    delta_f: float = float("nan")  # solo en cuadros que parecen vocal
    vowel: str = ""

    @property
    def voiced(self) -> bool:
        return self.f0 > 0

    @property
    def vtl_cm(self) -> float:
        return SPEED_OF_SOUND / (2.0 * self.delta_f) if self.delta_f == self.delta_f and self.delta_f > 0 else float("nan")


class LiveAnalyzer:
    """Convierte el audio reciente en ``LiveFrame``. No tiene hilos propios."""

    WINDOW_S = 0.26
    JUMP_ST = 7.0  # salto de tono que hay que confirmar antes de creérselo
    CONFIRM_FRAMES = 4

    def __init__(
        self,
        sample_rate: float,
        pitch_floor: float = 65.0,
        pitch_ceiling: float = 700.0,
        formant_ceiling: float = 5500.0,
    ) -> None:
        self.sample_rate = float(sample_rate)
        self.pitch_floor = pitch_floor
        self.pitch_ceiling = pitch_ceiling
        self.formant_ceiling = formant_ceiling
        self.clipping = False
        self.reset()

    @property
    def needed_samples(self) -> int:
        """Audio reciente que hay que pasar a ``analyze`` (ventana más margen de alineación)."""
        return int((self.WINDOW_S + 2 * FRAME) * self.sample_rate) + 2

    @property
    def gate_db(self) -> float:
        """Nivel por debajo del cual se ignora la señal (ruido de fondo más margen)."""
        return self._gate_db

    def reset(self) -> None:
        self._last_t = -1.0
        self._levels: deque = deque(maxlen=1000)  # nivel de los últimos 10 s
        self._loud_db = -120.0  # nivel del habla reciente (cae despacio)
        self._gate_db = -55.0
        self._since_gate = 0
        self._recent: deque = deque(maxlen=8)  # (t, f0) aceptados hace poco
        self._history: deque = deque(maxlen=1500)  # f0 de los últimos ~15 s con voz
        self._pending: list = []  # cuadros con un salto de tono aún sin confirmar

    def _update_gate(self) -> None:
        """Ajusta el umbral por debajo del cual la señal se toma por ruido de fondo.

        El ruido de fondo es lo más bajo que se ha oído en los últimos
        segundos; el habla, lo más alto. La puerta queda 8 dB sobre el ruido
        y, como mucho, 28 dB bajo el habla: así un zumbido eléctrico (que es
        periódico y a Praat le parecería voz) queda fuera en cuanto la
        persona ha hablado. Y nunca sube a menos de 20 dB del habla, para que
        al hablar sin pausas (cuando «lo más bajo» también es voz) las sílabas
        suaves sigan entrando.
        """
        if len(self._levels) < 100:
            return
        low, high = np.percentile(np.fromiter(self._levels, dtype=float), [10, 90])
        self._loud_db = max(float(high), self._loud_db - 0.05)  # el recuerdo del habla baja 6 dB por minuto
        gate = min(max(low + 8.0, self._loud_db - 28.0), self._loud_db - 20.0)
        self._gate_db = float(np.clip(gate, -62.0, -38.0))

    def analyze(self, tail: np.ndarray, t_end: float) -> list[LiveFrame]:
        """Analiza el audio más reciente (que termina en ``t_end``) y devuelve los cuadros nuevos."""
        sr = self.sample_rate
        tail = np.asarray(tail)
        n_window = int(round(self.WINDOW_S * sr))
        t_tail_start = t_end - tail.size / sr
        # La ventana empieza siempre en un múltiplo de 10 ms: así los cuadros
        # de pasadas sucesivas caen en la misma rejilla y no se pierde ni se
        # repite ninguno.
        start = math.floor((t_end - self.WINDOW_S) / FRAME + 1e-6) * FRAME
        i0 = int(round((start - t_tail_start) * sr))
        if i0 < 0 or i0 + n_window > tail.size:
            return []
        x = np.asarray(tail[i0 : i0 + n_window], dtype=np.float64)
        n = x.size
        self.clipping = bool(np.max(np.abs(x[-int(0.05 * sr) :])) >= 0.985)
        snd = parselmouth.Sound(x, sampling_frequency=sr)

        try:
            pitch = snd.to_pitch_ac(
                time_step=FRAME,
                pitch_floor=self.pitch_floor,
                max_number_of_candidates=15,
                very_accurate=False,
                silence_threshold=0.03,
                voicing_threshold=0.45,
                octave_cost=0.01,
                octave_jump_cost=0.35,
                voiced_unvoiced_cost=0.14,
                pitch_ceiling=self.pitch_ceiling,
            )
        except parselmouth.PraatError:
            return []
        arr = pitch.selected_array
        local = np.asarray(pitch.xs())
        times = local + start
        new = times > self._last_t + FRAME * 0.5
        if not new.any():
            return []

        # Nivel RMS de 20 ms alrededor de cada cuadro.
        half = int(0.01 * sr)
        centres = (local * sr).astype(int)
        sq = np.concatenate(([0.0], np.cumsum(x * x)))
        lo = np.clip(centres - half, 0, n)
        hi = np.clip(centres + half, 0, n)
        rms = np.sqrt(np.maximum(sq[hi] - sq[lo], 0.0) / np.maximum(hi - lo, 1))
        level = 20.0 * np.log10(np.maximum(rms, 1e-7))

        f0 = np.asarray(arr["frequency"], dtype=float)
        strength = np.asarray(arr["strength"], dtype=float)
        voiced = (f0 > 0) & (level > self._gate_db)

        formants = None
        if (voiced & new).any():
            try:
                formants = snd.to_formant_burg(
                    time_step=FRAME,
                    max_number_of_formants=5.0,
                    maximum_formant=self.formant_ceiling,
                    window_length=0.025,
                    pre_emphasis_from=50.0,
                )
            except parselmouth.PraatError:
                formants = None

        frames = []
        for k in np.flatnonzero(new):
            frame = LiveFrame(t=float(times[k]), level_db=float(level[k]))
            if voiced[k]:
                frame.f0 = float(f0[k])
                r = float(min(max(strength[k], 1e-4), 0.9999))
                frame.clarity_db = 10.0 * math.log10(r / (1.0 - r))
                if formants is not None:
                    self._fill_formants(frame, formants, float(local[k]))
            self._levels.append(frame.level_db)
            frames.append(self._check_jump(frame))
        self._last_t = float(times[-1])
        self._since_gate += len(frames)
        if self._since_gate >= 50:
            self._since_gate = 0
            self._update_gate()
        return frames

    def _check_jump(self, frame: LiveFrame) -> LiveFrame:
        """Descarta saltos de tono de pocos cuadros (casi siempre errores de octava).

        Un cuadro se acepta al momento si sigue a los anteriores. Si salta más
        de ``JUMP_ST`` semitonos, queda en espera: solo se da por bueno cuando
        ``CONFIRM_FRAMES`` cuadros seguidos coinciden entre sí. Las sirenas y
        los cambios reales de tono no saltan: se deslizan, así que pasan.
        """
        if not frame.voiced:
            self._pending.clear()
            return frame
        while self._recent and frame.t - self._recent[0][0] > 0.25:
            self._recent.popleft()
        if self._recent:
            anchor = float(np.median([f for _, f in self._recent]))
            limit = self.JUMP_ST
        elif len(self._history) >= 100:
            anchor = float(np.median(np.fromiter(self._history, dtype=float)))
            limit = 12.5  # al empezar a hablar se admite hasta una octava de distancia
        else:
            anchor, limit = frame.f0, 1.0
        if abs(12.0 * math.log2(frame.f0 / anchor)) <= limit:
            self._pending.clear()
            self._accept(frame)
            return frame
        if self._pending and abs(12.0 * math.log2(frame.f0 / self._pending[-1])) > 3.0:
            self._pending.clear()
        self._pending.append(frame.f0)
        if len(self._pending) >= self.CONFIRM_FRAMES:
            self._recent.clear()
            self._pending.clear()
            self._accept(frame)
            return frame
        return LiveFrame(t=frame.t, level_db=frame.level_db)  # en espera: se emite sin voz

    def _accept(self, frame: LiveFrame) -> None:
        self._recent.append((frame.t, frame.f0))
        self._history.append(frame.f0)

    def _fill_formants(self, frame: LiveFrame, formants: parselmouth.Formant, t_local: float) -> None:
        narrow = []
        for i in range(1, 6):
            f = formants.get_value_at_time(i, t_local)
            if f != f:  # NaN: no hay más formantes en este cuadro
                break
            if f > 150.0 and formants.get_bandwidth_at_time(i, t_local) < MAX_BANDWIDTH:
                narrow.append(f)
        if len(narrow) >= 2:
            frame.f1, frame.f2 = narrow[0], narrow[1]
        if len(narrow) >= 4:
            frame.f3, frame.f4 = narrow[2], narrow[3]
            d_f, idx, residual = vowel_aware_delta_f(np.array([narrow[:4]]))
            if residual[0] < MAX_FIT_RESIDUAL:
                frame.delta_f = float(d_f[0])
                frame.vowel = VOWELS[int(idx[0])]


class RunningMedian:
    """Mediana de los últimos ``size`` valores; el medidor de resonancia la usa para no temblar."""

    def __init__(self, size: int = 70) -> None:
        self._values: deque = deque(maxlen=size)

    def push(self, value: float) -> None:
        self._values.append(value)

    def clear(self) -> None:
        self._values.clear()

    def __len__(self) -> int:
        return len(self._values)

    @property
    def value(self) -> float:
        if not self._values:
            return float("nan")
        return float(np.median(np.fromiter(self._values, dtype=float)))


class SessionStats:
    """Resumen de una sesión en vivo: tono, zona objetivo, resonancia."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.f0: list = []
        self.delta_f: list = []
        self.clarity: list = []
        self.in_zone = 0
        self.voiced_frames = 0
        self.total_frames = 0

    def add(self, frame: LiveFrame, zone: tuple | None = None) -> None:
        self.total_frames += 1
        if not frame.voiced:
            return
        self.voiced_frames += 1
        self.f0.append(frame.f0)
        if frame.clarity_db == frame.clarity_db:
            self.clarity.append(frame.clarity_db)
        if frame.delta_f == frame.delta_f:
            self.delta_f.append(frame.delta_f)
        if zone and zone[0] <= frame.f0 <= zone[1]:
            self.in_zone += 1

    @property
    def voiced_seconds(self) -> float:
        return self.voiced_frames * FRAME

    @property
    def f0_median(self) -> float:
        return float(np.median(self.f0)) if self.f0 else 0.0

    @property
    def f0_range(self) -> tuple:
        if len(self.f0) < 10:
            return (0.0, 0.0)
        low, high = np.percentile(self.f0, [5, 95])
        return (float(low), float(high))

    @property
    def zone_fraction(self) -> float:
        return self.in_zone / self.voiced_frames if self.voiced_frames else 0.0

    @property
    def vtl_cm(self) -> float:
        if len(self.delta_f) < 20:
            return 0.0
        return SPEED_OF_SOUND / (2.0 * float(np.median(self.delta_f)))

    @property
    def clarity_db(self) -> float:
        return float(np.median(self.clarity)) if self.clarity else float("nan")
