"""Imitar un sonido (un animal, o cualquier otro): qué se puede comparar y cómo.

Un maullido no tiene vocales ni «tracto vocal» que medir, y casi nunca está en
el tono de una voz humana. Lo que sí se puede imitar, y aquí se compara:

* el **tono**, admitiendo hacerlo una o dos octavas más grave (un gato maúlla a
  800 Hz; una persona lo imita bien a 200 o 400 Hz);
* la **forma de la melodía**: cómo sube y baja el tono a lo largo del sonido;
* la **forma del volumen**: si arranca de golpe, crece, se corta…;
* la **duración**;
* el **brillo**: si el sonido es agudo y chillón o apagado.

Los dos sonidos se recortan a la parte que suena antes de comparar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..i18n import tr
from .coach import Advice
from .compare import CLOSE_ENOUGH, Comparison, Dimension, LiveTargets, closeness, overall_score
from .notes import note_name

STEP = 0.01
PITCH_FLOOR = 60.0
PITCH_CEILING = 1500.0
ACTIVE_DB = 30.0  # lo que queda a menos de esto del pico cuenta como «suena»
POINTS = 60  # las curvas se comparan remuestreadas a este número de puntos


class SoundError(Exception):
    """El sonido no se puede analizar; el mensaje va tal cual a la persona."""


@dataclass
class SoundProfile:
    duration_s: float = 0.0  # lo que suena, sin silencios al principio ni al final
    start_s: float = 0.0
    times_s: list = field(default_factory=list)  # tiempos absolutos (para dibujar sobre el audio entero)
    f0_hz: list = field(default_factory=list)  # 0 = sin tono
    level_db: list = field(default_factory=list)  # volumen relativo al pico
    voiced_fraction: float = 0.0
    f0_median_hz: float = 0.0  # 0 si casi no tiene tono
    f0_p10_hz: float = 0.0
    f0_p90_hz: float = 0.0
    centroid_hz: float = 0.0

    @property
    def pitched(self) -> bool:
        return self.f0_median_hz > 0


def analyze_sound(samples: np.ndarray, sample_rate: int) -> SoundProfile:
    from .profile import make_sound

    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x - x.mean() if x.size else x
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if x.size < int(0.15 * sample_rate) or peak < 1e-4:
        raise SoundError(tr(
            "No hay sonido que analizar: está en silencio o dura muy poco.",
            "There’s no sound to analyze. The recording is silent or too short.",
        ))
    snd = make_sound(x / peak * 0.9, sample_rate)
    hop = int(STEP * sample_rate)
    n = x.size // hop
    frames = (x[: n * hop] / peak).reshape(n, hop)
    level = 10.0 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    level -= level.max()
    loud = np.flatnonzero(level > -ACTIVE_DB)
    first, last = int(loud[0]), int(loud[-1]) + 1
    if (last - first) * STEP < 0.15:
        raise SoundError(tr(
            "El sonido dura muy poco para compararlo (menos de 0.15 s).",
            "The sound is too short to compare (under 0.15 s).",
        ))
    pitch = snd.to_pitch_ac(time_step=STEP, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    times = first * STEP + STEP / 2 + STEP * np.arange(last - first)
    f0_all = np.nan_to_num(np.asarray(pitch.selected_array["frequency"], dtype=float))
    pt = np.asarray(pitch.xs())
    f0 = np.interp(times, pt, f0_all, left=0.0, right=0.0) if pt.size else np.zeros(times.size)
    # interp mezcla cuadros con y sin tono: se toma el vecino más cercano
    if pt.size:
        idx = np.clip(np.searchsorted(pt, times), 0, pt.size - 1)
        f0 = f0_all[idx]
    lev = level[first:last]
    f0 = np.where(lev > -ACTIVE_DB, f0, 0.0)
    voiced = f0 > 0
    if voiced.sum() >= 8:
        # Saltos de octava del seguidor de tono (sobre todo en los finales flojos): fuera.
        st = 12.0 * np.log2(np.where(voiced, f0, 1.0) / np.median(f0[voiced]))
        f0 = np.where(voiced & (np.abs(st) > 10.0), 0.0, f0)
        voiced = f0 > 0
    prof = SoundProfile(
        duration_s=float((last - first) * STEP),
        start_s=float(first * STEP),
        times_s=[float(round(t, 3)) for t in times],
        f0_hz=[float(round(f, 2)) for f in f0],
        level_db=[float(round(v, 2)) for v in lev],
        voiced_fraction=float(voiced.mean()),
    )
    if voiced.sum() >= 8 and voiced.mean() >= 0.15:
        v = f0[voiced]
        prof.f0_median_hz = float(np.median(v))
        prof.f0_p10_hz, prof.f0_p90_hz = (float(q) for q in np.percentile(v, [10, 90]))
    # Brillo: centroide del espectro de lo que suena
    seg = x[int(prof.start_s * sample_rate) : int((prof.start_s + prof.duration_s) * sample_rate)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    freq = np.fft.rfftfreq(seg.size, 1.0 / sample_rate)
    band = (freq >= 50) & (freq <= min(10000.0, sample_rate / 2))
    prof.centroid_hz = float(np.sum(freq[band] * spec[band]) / max(np.sum(spec[band]), 1e-20))
    return prof


# ---------------------------------------------------------------------------
# Comparar
# ---------------------------------------------------------------------------


def _curve(values: np.ndarray, valid: np.ndarray) -> Optional[np.ndarray]:
    """Una curva remuestreada a POINTS puntos, rellenando los huecos (sin tono) por interpolación."""
    if valid.sum() < 4:
        return None
    t = np.linspace(0.0, 1.0, values.size)
    filled = np.interp(t, t[valid], values[valid])
    return np.interp(np.linspace(0.0, 1.0, POINTS), t, filled)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def pitch_contour(p: SoundProfile) -> Optional[np.ndarray]:
    """La melodía del sonido en semitonos respecto a su tono medio, remuestreada."""
    f0 = np.asarray(p.f0_hz)
    if not p.pitched:
        return None
    voiced = f0 > 0
    st = np.where(voiced, 12.0 * np.log2(np.maximum(f0, 1.0) / p.f0_median_hz), 0.0)
    return _curve(st, voiced)


def level_contour(p: SoundProfile) -> np.ndarray:
    lev = np.maximum(np.asarray(p.level_db), -ACTIVE_DB)
    return _curve(lev, np.ones(lev.size, dtype=bool))


def _tip(key: str, title: str, summary: str, steps: list) -> Advice:
    return Advice(
        key=key,
        title=title,
        summary=summary,
        steps=steps,
        live_tip=tr(
            "En el modo En vivo, con «Practicar en vivo», la curva azul del sonido corre junto a la tuya.",
            "Choose “Practice live” to see the sound’s blue pitch line move alongside yours in Live mode.",
        ),
    )


def _pitch_dim(mine: SoundProfile, target: SoundProfile):
    if not (mine.pitched and target.pitched):
        why = tr(
            "Este sonido casi no tiene tono.",
            "This sound has very little pitch.",
        ) if not target.pitched else tr(
            "En tu imitación casi no encontré tono.",
            "I could barely detect pitch in your imitation.",
        )
        return Dimension(
            "tono", tr("Tono", "Pitch"), 0.0, 1.0, 0.0, tr("más grave", "lower"), tr("más agudo", "higher"), "—",
            "—", "",
            reliable=False,
            note=why,
        ), None
    d = 12.0 * math.log2(mine.f0_median_hz / target.f0_median_hz)
    octaves = int(round(d / 12.0))
    rest = d - 12.0 * octaves
    effective = abs(rest) + (0.5 if octaves else 0.0)  # imitar a otra octava vale, con un pequeño descuento
    score = closeness(effective, 3.0)
    shift = ""
    if octaves:
        n = abs(octaves)
        shift = tr(
            f" ({'una octava' if n == 1 else f'{n} octavas'} más {'aguda' if octaves > 0 else 'grave'})",
            f" ({'one octave' if n == 1 else f'{n} octaves'} {'higher' if octaves > 0 else 'lower'})",
        )
    verdict = (
        tr("En la nota", "On pitch")
        if abs(rest) < 0.5
        else tr(
            f"{abs(rest):.1f} st más {'agudo' if rest > 0 else 'grave'}",
            f"{abs(rest):.1f} st {'higher' if rest > 0 else 'lower'}",
        )
    ) + shift
    dim = Dimension(
        "tono", tr("Tono", "Pitch"), score, 1.0, rest / 3.0, tr("más grave", "lower"), tr("más agudo", "higher"),
        f"{mine.f0_median_hz:.0f} Hz ({note_name(mine.f0_median_hz)})",
        f"{target.f0_median_hz:.0f} Hz ({note_name(target.f0_median_hz)})", verdict,
        rows=[
            (tr("Tono medio", "Median pitch"), f"{mine.f0_median_hz:.0f} Hz", f"{target.f0_median_hz:.0f} Hz"),
        ],
        detail=tr(
            f"tú {mine.f0_median_hz:.0f} Hz, el sonido {target.f0_median_hz:.0f} Hz",
            f"you {mine.f0_median_hz:.0f} Hz, sound {target.f0_median_hz:.0f} Hz",
        )
        + (tr(" (se vale otra octava)", " (a different octave is fine)") if octaves else ""),
    )
    tip = None
    if score < CLOSE_ENOUGH:
        up = rest < 0
        tip = _tip(
            "tono",
            tr("Sube un poco el tono", "Raise your pitch a little")
            if up
            else tr("Baja un poco el tono", "Lower your pitch a little"),
            tr(
                f"Estás {abs(rest):.1f} semitonos más {'grave' if up else 'agudo'} que el sonido",
                f"You’re {abs(rest):.1f} semitones {'below' if up else 'above'} the sound",
            )
            + (
                tr(f", contando con que lo imitas{shift}.", f", allowing for the octave shift{shift}.")
                if octaves
                else "."
            ),
            [
                tr(
                    "Escucha el sonido y tararéalo en «mmm» hasta dar con su nota.",
                    "Listen and hum “mmm” until you match the note.",
                ),
                tr(
                    "Ahora imítalo entero empezando desde esa nota.",
                    "Now imitate the whole sound starting on that note.",
                ),
            ],
        )
    return dim, tip


def _contour_dim(mine: SoundProfile, target: SoundProfile):
    a, b = pitch_contour(mine), pitch_contour(target)
    if a is None or b is None:
        return Dimension(
            "melodia", tr("Forma de la melodía", "Melody shape"), 0.0, 1.0, 0.0, "", "", "—", "—", "",
            reliable=False,
            note=tr("Hace falta tono en los dos sonidos.", "Both sounds need a detectable pitch."),
        ), None
    target_range = float(np.ptp(b))
    mine_range = float(np.ptp(a))
    if target_range < 1.0:  # sonido casi plano: lo que cuenta es no moverse
        score = closeness(max(0.0, mine_range - target_range), 2.0)
        verdict = tr("Plana, como el sonido", "Flat, like the sound") if score >= CLOSE_ENOUGH else tr(
            "Se mueve más que el sonido",
            "Varies more than the sound",
        )
    else:
        r = _corr(a, b)
        score = 100.0 * max(0.0, r)
        verdict = (
            tr("Muy parecida", "Very similar")
            if r >= 0.8
            else tr("Parecida", "Similar") if r >= 0.55 else tr("Distinta", "Different")
        )
    dim = Dimension(
        "melodia", tr("Forma de la melodía", "Melody shape"), score, 1.0, 0.0, "", "", f"{score:.0f} %", "100 %",
        verdict,
        detail=tr(
            f"el sonido recorre {target_range:.1f} semitonos; tú {mine_range:.1f}",
            f"the sound spans {target_range:.1f} semitones compared with {mine_range:.1f} for you",
        ),
    )
    tip = None
    if score < 70:
        tip = _tip(
            "melodia",
            tr("Copia cómo sube y baja", "Follow the rise and fall"),
            tr(
                "La melodía de tu imitación no sigue la del sonido.",
                "Your imitation follows a different melody.",
            ),
            [
                tr(
                    "Escucha el sonido varias veces y dibuja con la mano cómo sube y baja.",
                    "Listen several times and trace the rise and fall of the sound with your hand.",
                ),
                tr(
                    "Imítalo despacio con «uuu», siguiendo esa curva, y después a la velocidad real.",
                    "Follow that curve slowly on “ooo”, then at the original speed.",
                ),
            ],
        )
    return dim, tip


def _level_dim(mine: SoundProfile, target: SoundProfile):
    r = _corr(level_contour(mine), level_contour(target))
    score = 100.0 * max(0.0, r)
    dim = Dimension(
        "forma", tr("Forma del volumen", "Volume contour"), score, 0.8, 0.0, "", "", f"{score:.0f} %", "100 %",
        tr("Muy parecida", "Very similar")
        if r >= 0.8
        else tr("Parecida", "Similar") if r >= 0.55 else tr("Distinta", "Different"),
        detail=tr("cómo arranca, crece y se apaga el sonido", "how the sound starts, builds and fades"),
    )
    tip = None
    if score < 70:
        tip = _tip(
            "forma",
            tr("Copia cómo arranca y se apaga", "Match the start and finish"),
            tr(
                "El volumen de tu imitación no sube y baja como el del sonido.",
                "The volume of your imitation rises and falls differently.",
            ),
            [
                tr(
                    "Fíjate si el sonido empieza de golpe o poco a poco, y cómo termina.",
                    "Listen for a sudden or gradual start and notice how the sound ends.",
                ),
                tr(
                    "Imítalo exagerando eso: un golpe seco, o un crecer lento.",
                    "Exaggerate what you hear, such as a sharp attack or a slow build.",
                ),
            ],
        )
    return dim, tip


def _duration_dim(mine: SoundProfile, target: SoundProfile):
    ratio = mine.duration_s / max(target.duration_s, 1e-6)
    score = closeness(abs(math.log(ratio)), math.log(1.35))
    verdict = (
        tr("Igual", "Same")
        if abs(math.log(ratio)) < 0.1
        else tr("Más largo", "Longer") if ratio > 1 else tr("Más corto", "Shorter")
    )
    dim = Dimension(
        "duracion", tr("Duración", "Duration"), score, 0.6, math.log(ratio) / math.log(1.35),
        tr("más corto", "shorter"), tr("más largo", "longer"), f"{mine.duration_s:.1f} s",
        f"{target.duration_s:.1f} s", verdict,
    )
    tip = None
    if score < CLOSE_ENOUGH:
        tip = _tip(
            "duracion",
            tr("Ajusta la duración", "Adjust the duration"),
            tr(
                f"Tu imitación dura {mine.duration_s:.1f} s y el sonido {target.duration_s:.1f} s.",
                f"Your imitation lasts {mine.duration_s:.1f} s and the sound lasts {target.duration_s:.1f} s.",
            ),
            [
                tr(
                    "Cuenta mentalmente lo que dura el sonido y repítelo con esa misma cuenta.",
                    "Count silently as you listen, then imitate the sound for the same count.",
                ),
            ],
        )
    return dim, tip


def _brightness_dim(mine: SoundProfile, target: SoundProfile):
    st = 12.0 * math.log2(max(mine.centroid_hz, 1.0) / max(target.centroid_hz, 1.0))
    score = closeness(abs(st), 5.0)
    verdict = (
        tr("Igual", "Same")
        if abs(st) < 1.5
        else tr("Más brillante", "Brighter") if st > 0 else tr("Más apagado", "Duller")
    )
    dim = Dimension(
        "brillo", tr("Brillo", "Brightness"), score, 0.4, st / 5.0, tr("más apagado", "duller"),
        tr("más brillante", "brighter"), f"{mine.centroid_hz:.0f} Hz", f"{target.centroid_hz:.0f} Hz", verdict,
        detail=tr("depende también del micrófono", "the mic matters too"),
    )
    tip = None
    if score < 70:
        tip = _tip(
            "brillo",
            tr("Hazlo más chillón", "Make it brighter")
            if st < 0
            else tr("Hazlo más apagado", "Make it more muted"),
            tr("El timbre de tu imitación es ", "Your imitation sounds ")
            + (tr("más apagado", "duller") if st < 0 else tr("más brillante", "brighter"))
            + tr(" que el del sonido.", " than the original."),
            [
                tr(
                    "Más chillón: sonríe y lleva el sonido a la nariz («ñiii»).",
                    "For a brighter sound, smile and aim the sound toward your nose (“nyeee”).",
                )
                if st < 0
                else tr(
                    "Más apagado: redondea los labios y abre la garganta («ooo»).",
                    "For a more muted sound, round your lips and open your throat (“ohhh”).",
                ),
            ],
        )
    return dim, tip


def compare_imitation(mine: SoundProfile, target: SoundProfile, label: str = "") -> Comparison:
    dims, advice = [], []
    for build in (_pitch_dim, _contour_dim, _level_dim, _duration_dim, _brightness_dim):
        dim, tip = build(mine, target)
        dims.append(dim)
        if tip is not None and dim.reliable:
            tip.priority = dim.weight * (100.0 - dim.score)
            advice.append(tip)
    advice.sort(key=lambda a: a.priority, reverse=True)
    usable = [d for d in dims if d.reliable]
    return Comparison(
        overall=overall_score(dims),
        dimensions=dims,
        advice=advice,
        matched=[d.name for d in usable if d.score >= CLOSE_ENOUGH],
        warnings=[],
        melody=None,
        live_targets=live_targets(target, label),
    )


def live_targets(p: SoundProfile, label: str = "") -> LiveTargets:
    if not p.pitched:
        return LiveTargets(label=label)
    centre = p.f0_median_hz
    low, high = min(p.f0_p10_hz, centre / 2 ** (1.5 / 12)), max(p.f0_p90_hz, centre * 2 ** (1.5 / 12))
    return LiveTargets(f0_low_hz=low, f0_high_hz=high, f0_center_hz=centre, label=label,
                       f0_span_st=12.0 * math.log2(max(p.f0_p90_hz, 1.0) / max(p.f0_p10_hz, 1.0)))
