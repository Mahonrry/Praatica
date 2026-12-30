"""Comparación de mi voz con la voz objetivo.

Cada dimensión se puntúa de 0 a 100 según lo cerca que estoy del objetivo en
una escala perceptiva (semitonos para el tono, porcentaje para la resonancia,
decibelios para la claridad…). La puntuación vale 50 cuando la diferencia es
igual a ``half``. Estas escalas son decisiones de la aplicación y carecen de
calibración perceptiva independiente.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

from ..i18n import tr
from . import coach, voiceprint
from .coach import Advice
from .melody import MelodyAlignment
from .notes import note_name
from .profile import CLARITY_CLEAN_DB, CLEAN_DB, VoiceProfile, background_level, band_covers_formants, is_clean

OVERALL_FLOOR = 5.0  # para la media armónica: una dimensión a 0 no hunde todo a 0
CLOSE_ENOUGH = 85.0  # a partir de aquí una dimensión se da por conseguida
MIN_PRIORITY = 10.0  # por debajo, el consejo sería ruido


def closeness(difference: float, half: float) -> float:
    """Puntuación 0–100: 100 sin diferencia, 50 cuando la diferencia es ``half``."""
    return 100.0 / (1.0 + (difference / half) ** 2)


@dataclass
class Dimension:
    key: str
    name: str
    score: float
    weight: float
    offset: float  # diferencia con signo en unidades de ``half``; 0 = igual
    low_label: str  # qué significa quedar por debajo
    high_label: str
    mine_text: str
    target_text: str
    verdict: str
    reliable: bool = True
    note: str = ""
    rows: list = field(default_factory=list)  # filas de detalle: (medida, mía, objetivo)
    detail: str = ""  # línea de detalle propia (si no, «tú …, objetivo …»)
    missing: str = ""  # componente que falta para medirla (p. ej. "huella")


@dataclass
class LiveTargets:
    """Lo que el modo En vivo necesita para entrenar hacia esta voz."""

    f0_low_hz: float = 0.0
    f0_high_hz: float = 0.0
    f0_center_hz: float = 0.0
    vtl_cm: float = 0.0
    vowel_f1: list = field(default_factory=list)
    vowel_f2: list = field(default_factory=list)
    label: str = ""
    f0_span_st: float = 0.0  # recorrido del tono (del 5 al 95 %), medido igual que en el modo En vivo

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_profile(cls, target: VoiceProfile, label: str = "") -> "LiveTargets":
        low, high = target.f0_p10_hz, target.f0_p90_hz
        centre = target.f0_median_hz
        # Una franja de menos de tres semitonos sería injusta: nadie habla tan plano.
        min_half = 2 ** (1.5 / 12.0)
        low = min(low, centre / min_half)
        high = max(high, centre * min_half)
        # Con fondo claro los formantes medidos son de la mezcla: mejor no dar objetivo de resonancia.
        resonance_ok = target.resonance_reliable and background_level(target) < 2
        voiced = sorted(f for f in target.f0_hz if f > 0)
        span = 0.0
        if len(voiced) >= 10:
            p5, p95 = voiced[int(0.05 * (len(voiced) - 1))], voiced[int(0.95 * (len(voiced) - 1))]
            span = 12.0 * math.log2(p95 / p5)
        return cls(
            f0_low_hz=float(low),
            f0_high_hz=float(high),
            f0_center_hz=float(centre),
            vtl_cm=float(target.vtl_cm) if resonance_ok else 0.0,
            vowel_f1=list(target.vowel_f1) if resonance_ok else [],
            vowel_f2=list(target.vowel_f2) if resonance_ok else [],
            label=label,
            f0_span_st=float(span),
        )


@dataclass
class Comparison:
    overall: float
    dimensions: list
    advice: list  # ordenado: lo primero es lo que más acerca al objetivo
    matched: list  # nombres de las dimensiones ya conseguidas
    warnings: list
    melody: Optional[MelodyAlignment]
    live_targets: LiveTargets
    limited: str = ""  # si el fondo redujo la comparación, qué resume el parecido global

    def dimension(self, key: str) -> Optional[Dimension]:
        return next((d for d in self.dimensions if d.key == key), None)

    def to_dict(self) -> dict:
        return asdict(self)


def _hz_text(hz: float) -> str:
    return f"{hz:.0f} Hz ({note_name(hz)})"


def _valid(*values: float) -> bool:
    return all(v is not None and not math.isnan(v) and v > 0 for v in values)


def _background_note(mine: VoiceProfile, target: VoiceProfile, level: int) -> str:
    """Frase corta que dice en cuál de las dos grabaciones hay fondo (o "" si en ninguna)."""
    in_mine, in_target = background_level(mine) >= level, background_level(target) >= level
    if in_mine and in_target:
        return tr(
            "Hay música, ruido o eco de fondo en las dos grabaciones.",
            "Both recordings have background music, noise or echo.",
        )
    if in_mine:
        return tr(
            "Hay música, ruido o eco de fondo en tu grabación.",
            "Your recording has background music, noise or echo.",
        )
    if in_target:
        return tr(
            "Hay música, ruido o eco de fondo en la voz objetivo.",
            "The target has background music, noise or echo.",
        )
    return ""


def _delicate_note(mine: VoiceProfile, target: VoiceProfile, at_least_db: float = CLEAN_DB) -> str:
    """Para la claridad y la entonación: "" si las dos grabaciones valen, o por qué no.

    Con fondo no valen; y sin llegar a tanto, piden un audio limpio del todo.
    """
    note = _background_note(mine, target, 1)
    if note:
        return note
    dirty_mine, dirty_target = not is_clean(mine, at_least_db), not is_clean(target, at_least_db)
    if dirty_mine and dirty_target:
        return tr("Hacen falta audios más limpios que estos dos.", "Both recordings need clearer audio.")
    if dirty_mine:
        return tr("Hace falta un audio más limpio que tu grabación.", "Try a cleaner recording of your voice.")
    if dirty_target:
        return tr(
            "Hace falta un audio más limpio que la voz objetivo.",
            "Try a cleaner recording of the target voice.",
        )
    return ""


def _pitch(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    st = 12.0 * math.log2(mine.f0_median_hz / target.f0_median_hz)
    score = closeness(abs(st), 3.0)
    if abs(st) < 0.5:
        verdict = tr("Igual", "Same")
    else:
        unit = tr("semitono", "semitone") if abs(abs(st) - 1.0) < 0.05 else tr("semitonos", "semitones")
        verdict = tr(
            f"{abs(st):.1f} {unit} más {'agudo' if st > 0 else 'grave'}",
            f"{abs(st):.1f} {unit} {'higher' if st > 0 else 'lower'}",
        )
    dim = Dimension(
        key="tono",
        name=tr("Tono", "Pitch"),
        score=score,
        weight=1.0,
        offset=st / 3.0,
        low_label=tr("más grave", "lower"),
        high_label=tr("más agudo", "higher"),
        mine_text=_hz_text(mine.f0_median_hz),
        target_text=_hz_text(target.f0_median_hz),
        verdict=verdict,
        rows=[
            (tr("Mediana de F0", "Median F0"), _hz_text(mine.f0_median_hz), _hz_text(target.f0_median_hz)),
            (
                tr("Zona central (P10–P90)", "Central range (P10–P90)"),
                f"{mine.f0_p10_hz:.0f}–{mine.f0_p90_hz:.0f} Hz",
                f"{target.f0_p10_hz:.0f}–{target.f0_p90_hz:.0f} Hz",
            ),
            (tr("Tiempo con tono detectado", "Time with detected pitch"), f"{mine.voiced_s:.2f} s", f"{target.voiced_s:.2f} s"),
        ],
    )
    advice = None
    if score < CLOSE_ENOUGH:
        advice = coach.pitch_advice(st, _hz_text(mine.f0_median_hz), _hz_text(target.f0_median_hz))
    return dim, advice


def _resonance(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    ok = _valid(mine.delta_f_hz, target.delta_f_hz)
    percent = 100.0 * math.log(mine.delta_f_hz / target.delta_f_hz) if ok else 0.0
    score = closeness(abs(percent), 5.0) if ok else 0.0
    background = _background_note(mine, target, 2)
    reliable = ok and mine.resonance_reliable and target.resonance_reliable and not background
    reliable = reliable and band_covers_formants(mine) and band_covers_formants(target)
    if abs(percent) < 1.5:
        verdict = tr("Igual", "Same")
    else:
        verdict = tr(
            f"Un {abs(percent):.0f} % más {'clara' if percent > 0 else 'oscura'}",
            f"{abs(percent):.0f}% {'lighter' if percent > 0 else 'darker'}",
        )
    dim = Dimension(
        key="resonancia",
        name=tr("Resonancia", "Resonance"),
        score=score,
        weight=1.0,
        offset=percent / 5.0,
        low_label=tr("más oscura", "darker"),
        high_label=tr("más clara", "lighter"),
        mine_text=f"{mine.vtl_cm:.1f} cm",
        target_text=f"{target.vtl_cm:.1f} cm",
        verdict=verdict,
        reliable=reliable,
        note="" if reliable else background or tr(
            "No pude medir bien los formantes en una de las grabaciones.",
            "I couldn’t measure the formants reliably in one recording.",
        ),
        rows=[
            (tr("Tracto vocal aparente", "Apparent vocal tract length"), f"{mine.vtl_cm:.1f} cm", f"{target.vtl_cm:.1f} cm"),
            (tr("Separación entre formantes", "Formant spacing"), f"{mine.delta_f_hz:.0f} Hz", f"{target.delta_f_hz:.0f} Hz"),
            (
                tr("Medianas F1 · F2 · F3", "Median F1 · F2 · F3"),
                f"{mine.f1_hz:.0f} · {mine.f2_hz:.0f} · {mine.f3_hz:.0f} Hz",
                f"{target.f1_hz:.0f} · {target.f2_hz:.0f} · {target.f3_hz:.0f} Hz",
            ),
        ],
    )
    advice = None
    if reliable and score < CLOSE_ENOUGH:
        advice = coach.resonance_advice(percent, mine.vtl_cm, target.vtl_cm)
    return dim, advice


def _intonation(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    ok = _valid(mine.f0_span_st, target.f0_span_st)
    log_ratio = math.log(mine.f0_span_st / target.f0_span_st) if ok else 0.0
    half = math.log(1.5)
    score = closeness(abs(log_ratio), half) if ok else 0.0
    background = _delicate_note(mine, target)  # si hay música, sus notas ensanchan el recorrido del tono
    reliable = ok and mine.voiced_s >= 3.0 and target.voiced_s >= 3.0 and not background
    if abs(log_ratio) < 0.12:
        verdict = tr("Igual", "Same")
    else:
        verdict = tr("Más expresiva", "More expressive") if log_ratio > 0 else tr("Más plana", "Flatter")
    dim = Dimension(
        key="entonacion",
        name=tr("Entonación", "Intonation"),
        score=score,
        weight=0.7,
        offset=log_ratio / half,
        low_label=tr("más plana", "flatter"),
        high_label=tr("más expresiva", "more expressive"),
        mine_text=tr(f"{mine.f0_span_st:.1f} semitonos", f"{mine.f0_span_st:.1f} semitones"),
        target_text=tr(f"{target.f0_span_st:.1f} semitonos", f"{target.f0_span_st:.1f} semitones"),
        verdict=verdict,
        reliable=reliable,
        note="" if reliable else background or tr(
            "Hace falta más voz (unos segundos más) para medir la entonación.",
            "A few more seconds of speech are needed to measure intonation.",
        ),
        rows=[
            (tr("Recorrido de la melodía", "Pitch range"), tr(
                f"{mine.f0_span_st:.1f} semitonos",
                f"{mine.f0_span_st:.1f} semitones",
            ), tr(
                f"{target.f0_span_st:.1f} semitonos",
                f"{target.f0_span_st:.1f} semitones",
            )),
            (tr("Variación típica", "Typical variation"), tr(
                f"{mine.f0_sd_st:.1f} semitonos",
                f"{mine.f0_sd_st:.1f} semitones",
            ), tr(
                f"{target.f0_sd_st:.1f} semitonos",
                f"{target.f0_sd_st:.1f} semitones",
            )),
        ],
    )
    advice = None
    if reliable and score < CLOSE_ENOUGH:
        advice = coach.intonation_advice(mine.f0_span_st, target.f0_span_st)
    return dim, advice


def _reading(value: float, unit: str) -> str:
    return f"{value:.1f} {unit}" if math.isfinite(value) else "—"


def _clarity(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    # Solo puntúa la CPPS. El HNR, el jitter y el shimmer son descriptivos.
    ok = math.isfinite(mine.cpps_db) and math.isfinite(target.cpps_db)
    diff = mine.cpps_db - target.cpps_db if ok else 0.0
    score = closeness(abs(diff), 3.0) if ok else 0.0
    background = _delicate_note(mine, target, CLARITY_CLEAN_DB)
    reliable = ok and not background
    if abs(diff) < 1.0:
        verdict = tr("Igual", "Same")
    else:
        verdict = tr("Mayor CPPS", "Higher CPPS") if diff > 0 else tr("Menor CPPS", "Lower CPPS")
    dim = Dimension(
        key="claridad",
        name=tr("Claridad", "Clarity"),
        score=score,
        weight=0.5,
        offset=diff / 3.0,
        low_label=tr("menor CPPS", "lower CPPS"),
        high_label=tr("mayor CPPS", "higher CPPS"),
        mine_text=f"{mine.cpps_db:.1f} dB" if ok else "—",
        target_text=f"{target.cpps_db:.1f} dB" if ok else "—",
        verdict=verdict,
        reliable=reliable,
        note="" if reliable else background or tr(
            "No pude medir la claridad en una de las grabaciones.",
            "I couldn’t measure clarity in one recording.",
        ),
        rows=[
            (tr(
                "Prominencia cepstral (CPPS)",
                "Cepstral peak prominence (CPPS)",
            ), _reading(mine.cpps_db, "dB"), _reading(target.cpps_db, "dB")),
            (tr(
                "Armónicos frente a ruido (HNR)",
                "Harmonics-to-noise ratio (HNR)",
            ), _reading(mine.hnr_db, "dB"), _reading(target.hnr_db, "dB")),
            (
                tr("Jitter · shimmer (orientativos)", "Jitter · shimmer (estimates)"),
                f"{_reading(mine.jitter_pct, '%')} · {_reading(mine.shimmer_pct, '%')}",
                f"{_reading(target.jitter_pct, '%')} · {_reading(target.shimmer_pct, '%')}",
            ),
        ],
    )
    advice = None
    if reliable and score < CLOSE_ENOUGH:
        advice = coach.clarity_advice(diff > 0, mine.cpps_db, target.cpps_db)
    return dim, advice


def _rhythm(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    ok = _valid(mine.articulation_rate, target.articulation_rate)
    log_ratio = math.log(mine.articulation_rate / target.articulation_rate) if ok else 0.0
    half = math.log(1.25)
    rate_score = closeness(abs(log_ratio), half) if ok else 0.0
    pause_score = closeness(abs(mine.pause_ratio - target.pause_ratio), 0.12)
    # Con fondo, las pausas se llenan y dejan de verse como pausas: se compara solo la velocidad.
    hidden_mine, hidden_target = background_level(mine) >= 1, background_level(target) >= 1
    pauses_hidden = hidden_mine or hidden_target
    score = rate_score if pauses_hidden else 0.7 * rate_score + 0.3 * pause_score
    reliable = ok and mine.n_syllables >= 8 and target.n_syllables >= 8
    if abs(log_ratio) < 0.06:
        verdict = tr("Igual", "Same")
    else:
        percent = abs(math.expm1(log_ratio)) * 100
        verdict = tr(
            f"Un {percent:.0f} % más {'rápido' if log_ratio > 0 else 'lento'}",
            f"{percent:.0f}% {'faster' if log_ratio > 0 else 'slower'}",
        )
    dim = Dimension(
        key="ritmo",
        name=tr("Ritmo", "Rhythm"),
        score=score,
        weight=0.5,
        offset=log_ratio / half,
        low_label=tr("más lento", "slower"),
        high_label=tr("más rápido", "faster"),
        mine_text=tr(f"{mine.articulation_rate:.1f} síl/s", f"{mine.articulation_rate:.1f} syl/s"),
        target_text=tr(f"{target.articulation_rate:.1f} síl/s", f"{target.articulation_rate:.1f} syl/s"),
        verdict=verdict,
        reliable=reliable,
        note=(
            tr(
                "Las grabaciones son muy cortas para medir el ritmo.",
                "The recordings are too short to measure rhythm.",
            )
            if not reliable
            else tr(
                "Con fondo no se distinguen las pausas: solo se compara la velocidad.",
                "Background sound masks pauses, so only speed is compared.",
            )
            if pauses_hidden
            else ""
        ),
        rows=[
            (tr("Velocidad sin contar pausas", "Rate excluding pauses"), tr(
                f"{mine.articulation_rate:.1f} sílabas/s",
                f"{mine.articulation_rate:.1f} syllables/s",
            ), tr(
                f"{target.articulation_rate:.1f} sílabas/s",
                f"{target.articulation_rate:.1f} syllables/s",
            )),
            (
                tr("Tiempo en pausa", "Time spent pausing"),
                "—" if hidden_mine else f"{mine.pause_ratio * 100:.0f} %",
                "—" if hidden_target else f"{target.pause_ratio * 100:.0f} %",
            ),
            (tr("Pausas", "Pauses"), "—" if hidden_mine else f"{mine.n_pauses}", "—" if hidden_target else f"{target.n_pauses}"),
        ],
    )
    advice = None
    if reliable and score < CLOSE_ENOUGH:
        # Sin pausas que comparar, al consejo se le pasan iguales para que no hable de ellas.
        pauses = (0.0, 0.0) if pauses_hidden else (mine.pause_ratio, target.pause_ratio)
        advice = coach.rhythm_advice(mine.articulation_rate, target.articulation_rate, *pauses)
    return dim, advice


# Hablando, las vocales ocupan un espacio de 0.06 a 0.19 (área normalizada; ver ``measure_vowels``). En una
# vocal sostenida, una sirena o un tarareo suena siempre la misma y el área es cien veces menor: ahí no
# hay «vocales más marcadas» ni «más juntas» que comparar, y el cociente saldría disparatado.
ONE_VOWEL_SPACE = 0.006


def _vowels(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    ok = _valid(mine.vowel_space, target.vowel_space)
    one_vowel = ""
    if ok and min(mine.vowel_space, target.vowel_space) < ONE_VOWEL_SPACE:
        who = (
            tr("tu grabación", "your recording")
            if mine.vowel_space < ONE_VOWEL_SPACE
            else tr("la voz objetivo", "the target voice")
        )
        if max(mine.vowel_space, target.vowel_space) < ONE_VOWEL_SPACE:
            who = tr("las dos grabaciones", "both recordings")
        one_vowel = tr(
            f"En {who} suena siempre la misma vocal: hace falta una frase hablada para comparar las vocales.",
            f"There’s only one vowel sound in {who}. Use a spoken sentence to compare vowels.",
        )
        ok = False
    ratio = mine.vowel_space / target.vowel_space if ok else 1.0
    half = math.log(1.8)
    score = closeness(abs(math.log(ratio)), half) if ok else 0.0
    reliable = ok and len(mine.vowel_f1) >= 12 and len(target.vowel_f1) >= 12
    background = _background_note(mine, target, 2)
    reliable = reliable and mine.resonance_reliable and target.resonance_reliable and not background
    if abs(math.log(ratio)) < 0.2:
        verdict = tr("Igual", "Same")
    else:
        verdict = (
            tr("Vocales más marcadas", "More distinct vowels")
            if ratio > 1
            else tr("Vocales más juntas", "Vowels closer together")
        )
    dim = Dimension(
        key="vocales",
        name=tr("Vocales", "Vowels"),
        score=score,
        weight=0.4,
        offset=math.log(ratio) / half,
        low_label=tr("más juntas", "closer together"),
        high_label=tr("más marcadas", "more distinct"),
        mine_text=f"{ratio * 100:.0f} %" if ok else "—",
        target_text="100 %",
        verdict=verdict,
        reliable=reliable,
        note="" if reliable else background or one_vowel or tr(
            "Hacen falta más sílabas (una frase más larga) para comparar las vocales.",
            "Use a longer sentence with more syllables to compare vowels.",
        ),
        rows=[(tr(
            "Espacio vocálico (el del objetivo = 100 %)",
            "Vowel space (target = 100%)",
        ), f"{ratio * 100:.0f} %" if ok else "—", "100 %")],
    )
    advice = None
    if reliable and score < CLOSE_ENOUGH:
        advice = coach.vowel_advice(ratio)
    return dim, advice


def _brightness(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    ok = math.isfinite(mine.alpha_ratio_db) and math.isfinite(target.alpha_ratio_db)
    diff = mine.alpha_ratio_db - target.alpha_ratio_db if ok else 0.0
    score = closeness(abs(diff), 5.0) if ok else 0.0
    background = _background_note(mine, target, 1)
    reliable = ok and not background
    # El brillo compara la energía entre 1 y 5 kHz: las dos grabaciones tienen que llegar hasta ahí.
    reliable = reliable and mine.bandwidth_hz >= 5000.0 and target.bandwidth_hz >= 5000.0
    if abs(diff) < 1.5:
        verdict = tr("Igual", "Same")
    else:
        verdict = tr("Más brillante", "Brighter") if diff > 0 else tr("Más opaco", "Duller")
    dim = Dimension(
        key="brillo",
        name=tr("Brillo", "Brightness"),
        score=score,
        weight=0.25,
        offset=diff / 5.0,
        low_label=tr("más opaco", "duller"),
        high_label=tr("más brillante", "brighter"),
        mine_text=f"{mine.alpha_ratio_db:.0f} dB" if ok else "—",
        target_text=f"{target.alpha_ratio_db:.0f} dB" if ok else "—",
        verdict=verdict,
        reliable=reliable,
        note=tr(
            "Depende del micrófono y de la distancia.",
            "The mic and distance affect this measure.",
        ) if reliable else background or tr(
            "Las grabaciones no tienen la misma calidad; el brillo no es comparable.",
            "The recordings differ in quality, so brightness can’t be compared.",
        ),
        rows=[(tr(
            "Energía de agudos frente a graves",
            "High vs. low frequency energy",
        ), _reading(mine.alpha_ratio_db, "dB"), _reading(target.alpha_ratio_db, "dB"))],
    )
    advice = None
    if reliable and score < 70.0:
        advice = coach.brightness_advice(diff > 0, diff)
    return dim, advice


def _identity(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    """¿Suenan como la misma persona? La similitud entre las dos huellas de voz."""
    cos = voiceprint.similarity(mine.voiceprint, target.voiceprint)
    ok = cos is not None
    score = voiceprint.closeness(cos) if ok else 0.0
    background = _background_note(mine, target, 2)  # con fondo claro la huella sería de la mezcla
    if not ok:
        verdict = ""
    elif cos >= 0.6:
        verdict = tr("Huellas muy similares", "Very similar voiceprints")
    elif cos >= voiceprint.SAME_PERSON:
        verdict = tr("Muy parecida", "Very similar")
    elif cos >= 0.3:
        verdict = tr("Se va acercando", "Getting closer")
    else:
        verdict = tr("Huellas poco similares", "Low voiceprint similarity")
    missing = "" if ok else ("huella" if not (mine.voiceprint and target.voiceprint) else "")
    dim = Dimension(
        key="identidad",
        name=tr("Identidad", "Identity"),
        score=score,
        weight=1.5,
        offset=0.0,
        low_label="",
        high_label="",
        mine_text=f"{cos:.2f}" if ok else "—",
        target_text="1.00",
        verdict=verdict,
        reliable=ok and not background,
        note=background or ("" if ok else tr(
            "Hace falta el medidor de identidad (se descarga una vez).",
            "The identity tool requires a one-time download.",
        )),
        rows=[(tr(
            "Similitud de las huellas de voz (de −1 a 1)",
            "Voiceprint similarity (−1 to 1)",
        ), f"{cos:.2f}" if ok else "—", "1.00")],
        detail=tr(f"similitud de huellas {cos:.2f}", f"voiceprint similarity {cos:.2f}") if ok else "",
        missing=missing,
    )
    return dim, None  # no hay un ejercicio para «la identidad»: se llega por lo demás


def _breathiness(mine: VoiceProfile, target: VoiceProfile) -> tuple[Dimension, Optional[Advice]]:
    """Contraste espectral sin corrección de formantes, sensible también a la vocal."""
    ok = all(v is not None and math.isfinite(v) for v in (mine.h1h2_db, target.h1h2_db))
    diff = (mine.h1h2_db - target.h1h2_db) if ok else 0.0
    score = closeness(abs(diff), 3.0) if ok else 0.0
    background = _delicate_note(mine, target)
    reliable = ok and not background
    if abs(diff) < 1.0:
        verdict = tr("Igual", "Same")
    else:
        verdict = tr("Mayor H1–H2", "Higher H1–H2") if diff > 0 else tr("Menor H1–H2", "Lower H1–H2")
    dim = Dimension(
        key="soplo",
        name=tr("Soplo", "Breathiness"),
        score=score,
        weight=0.5,
        offset=diff / 3.0,
        low_label=tr("menor H1–H2", "lower H1–H2"),
        high_label=tr("mayor H1–H2", "higher H1–H2"),
        mine_text=f"{mine.h1h2_db:.1f} dB" if ok else "—",
        target_text=f"{target.h1h2_db:.1f} dB" if ok else "—",
        verdict=verdict,
        reliable=reliable,
        note="" if reliable else background or tr(
            "No pude medir los armónicos en una de las grabaciones.",
            "I couldn’t measure harmonics in one recording.",
        ),
        rows=[(tr(
            "Primer armónico frente al segundo (H1–H2)",
            "First vs. second harmonic (H1–H2)",
        ), f"{mine.h1h2_db:.1f} dB" if ok else "—", f"{target.h1h2_db:.1f} dB" if ok else "—")],
    )
    advice = None
    if reliable and score < CLOSE_ENOUGH:
        advice = coach.breathiness_advice(diff > 0, mine.h1h2_db, target.h1h2_db)
    return dim, advice


def overall_score(dims: list) -> float:
    """El parecido global. No es un promedio simple: una dimensión muy lejos pesa más que varias cerca.

    Se usa la media armónica ponderada de las puntuaciones (como al promediar
    velocidades): coincidir en el tono no compensa sonar a otra persona.
    """
    usable = [d for d in dims if d.reliable]
    total = sum(d.weight for d in usable)
    if not total:
        return 0.0
    return total / sum(d.weight / max(d.score, OVERALL_FLOOR) for d in usable)


def compare_voices(
    mine: VoiceProfile,
    target: VoiceProfile,
    melody: Optional[MelodyAlignment] = None,
    target_label: str = "",
) -> Comparison:
    """Compara dos perfiles y arma el plan de entrenamiento."""
    dims, advice = [], []
    for build in (_identity, _pitch, _resonance, _intonation, _clarity, _breathiness, _rhythm, _vowels, _brightness):
        dim, tip = build(mine, target)
        dims.append(dim)
        if tip is not None:
            # Lo que más pesa y más lejos está va primero. Una diferencia
            # pequeña en una dimensión de poco peso no merece un ejercicio.
            tip.priority = dim.weight * (100.0 - dim.score)
            if tip.priority >= MIN_PRIORITY:
                advice.append(tip)

    if melody is not None and melody.same_phrase:
        shape = max(0.0, melody.correlation)
        melody_score = 100.0 * shape
        # Con música, la curva de tono va y viene entre la voz y las notas: su forma ya no es la de la frase.
        background = _delicate_note(mine, target)
        dims.append(
            Dimension(
                key="melodia",
                name=tr("Melodía de la frase", "Sentence melody"),
                score=melody_score,
                weight=0.6,
                offset=0.0,
                low_label="",
                high_label="",
                mine_text=f"{melody_score:.0f} %",
                target_text="100 %",
                verdict=(
                    tr("Muy parecida", "Very similar")
                    if shape >= 0.8
                    else tr("Parecida", "Similar") if shape >= 0.55 else tr("Distinta", "Different")
                ),
                reliable=not background,
                note=background,
                rows=[
                    (tr("Parecido de la forma", "Shape similarity"), f"{melody_score:.0f} %", "100 %"),
                    (tr("Duración de la frase", "Sentence duration"), f"{melody.tempo_ratio * 100:.0f} %", "100 %"),
                ],
            )
        )
        if shape < 0.7 and not background:
            tip = coach.melody_advice(melody.correlation)
            tip.priority = 0.6 * (100.0 - melody_score)
            advice.append(tip)

    usable = [d for d in dims if d.reliable]
    overall = overall_score(dims)
    advice.sort(key=lambda a: a.priority, reverse=True)
    matched = [d.name for d in usable if d.score >= CLOSE_ENOUGH]

    warnings = []
    for who, prof in ((tr("Tu grabación", "Your recording"), mine), (tr("La voz objetivo", "Target voice"), target)):
        for note in prof.warnings:
            if not note.strip():
                continue
            warnings.append(tr(f"{who}: {note[0].lower()}{note[1:]}", f"{who}: {note}"))
    limited = ""
    if _background_note(mine, target, 2):
        counted = (
            tr("el tono y el ritmo", "pitch and rhythm")
            if any(d.key == "ritmo" for d in usable)
            else tr("el tono", "pitch")
        )
        limited = tr(
            f"Este número solo resume {counted}: el fondo no deja medir lo demás.",
            f"This score covers only {counted}. Background sound prevents other measurements.",
        )
    return Comparison(
        overall=overall,
        dimensions=dims,
        advice=advice,
        matched=matched,
        warnings=warnings,
        melody=melody,
        live_targets=LiveTargets.from_profile(target, target_label),
        limited=limited,
    )
