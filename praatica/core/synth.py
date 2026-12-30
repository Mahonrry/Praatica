"""Voz sintética con valores conocidos (sintetizador Klatt de Praat).

Sirve para dos cosas:

* comprobar el análisis contra una "verdad" exacta: aquí sabemos qué tono,
  qué formantes y qué ritmo tiene la señal, porque los fijamos nosotros;
* la demostración sin micrófono de la interfaz.

No pretende sonar natural: es un banco de pruebas, no una voz. Al final hay
también fondos de prueba (música, ruido y zumbido sintéticos) para comprobar
que el análisis nota cuándo la voz no está sola.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import parselmouth
from parselmouth.praat import call

# Formantes de referencia de las cinco vocales del español para un tracto
# vocal de ~17.5 cm. F1 y F2 son los promedios de hablantes masculinos de
# Bradlow (1995, J. Acoust. Soc. Am. 97); F3–F6 son valores típicos de tubo.
VOWELS_REF = {
    "i": (286.0, 2147.0, 2900.0, 3600.0, 4500.0, 5500.0),
    "e": (458.0, 1814.0, 2600.0, 3550.0, 4500.0, 5500.0),
    "a": (638.0, 1353.0, 2500.0, 3500.0, 4500.0, 5500.0),
    "o": (460.0, 1019.0, 2450.0, 3400.0, 4500.0, 5500.0),
    "u": (322.0, 992.0, 2350.0, 3350.0, 4500.0, 5500.0),
}
NEUTRAL_REF = (500.0, 1500.0, 2500.0, 3500.0, 4500.0, 5500.0)
_BANDWIDTHS = (70.0, 90.0, 130.0, 190.0, 250.0, 320.0)


@dataclass
class SynthVoice:
    """Señal sintetizada junto con los valores con los que se construyó."""

    samples: np.ndarray
    sample_rate: int
    f0_median: float
    tract_scale: float
    n_syllables: int
    speech_time: float
    vowel_sequence: str = ""
    formant_truth: list = field(default_factory=list)  # (t, F1..F4) en el centro de cada vocal

    @property
    def delta_f_truth(self) -> float:
        """ΔF (separación media entre formantes) de la señal construida."""
        w = np.array([0.5, 1.5, 2.5, 3.5])
        vals = [float(np.dot(w, f[1:5]) / np.dot(w, w)) for f in self.formant_truth]
        return float(np.median(vals))


def synth_vowel(
    vowel: str = "a",
    f0: float = 120.0,
    duration: float = 1.5,
    tract_scale: float = 1.0,
    breathiness_db: float | None = None,
    tilt_db: float = 0.0,
    flutter: float = 0.25,
) -> SynthVoice:
    """Una vocal sostenida. ``tract_scale`` > 1 acorta el tracto (formantes más altos)."""
    ref = NEUTRAL_REF if vowel == "neutra" else VOWELS_REF[vowel]
    formants = [f * tract_scale for f in ref]
    kg = call("Create KlattGrid", "v", 0.0, duration, len(formants), 0, 0, 0, 0, 0, 0)
    call(kg, "Add pitch point", 0.0, f0 * 1.03)
    call(kg, "Add pitch point", duration, f0 * 0.97)
    call(kg, "Add voicing amplitude point", 0.0, 0.0)
    call(kg, "Add voicing amplitude point", 0.04, 90.0)
    call(kg, "Add voicing amplitude point", duration - 0.05, 90.0)
    call(kg, "Add voicing amplitude point", duration, 0.0)
    call(kg, "Add flutter point", duration / 2, flutter)
    if tilt_db:
        call(kg, "Add spectral tilt point", duration / 2, tilt_db)
    if breathiness_db is not None:
        call(kg, "Add breathiness amplitude point", duration / 2, breathiness_db)
    for i, f in enumerate(formants, 1):
        call(kg, "Add oral formant frequency point", i, duration / 2, f)
        call(kg, "Add oral formant bandwidth point", i, duration / 2, _BANDWIDTHS[i - 1] * tract_scale**0.5)
    snd = call(kg, "To Sound")
    x = np.asarray(snd.values[0], dtype=np.float32)
    return SynthVoice(
        samples=x,
        sample_rate=int(round(snd.sampling_frequency)),
        f0_median=f0,
        tract_scale=tract_scale,
        n_syllables=1,
        speech_time=duration,
        vowel_sequence=vowel,
        formant_truth=[(duration / 2, *formants[:4])],
    )


def synth_speech(
    f0: float = 120.0,
    tract_scale: float = 1.0,
    n_syllables: int = 36,
    syllable_rate: float = 5.0,
    pitch_range_st: float = 4.0,
    vowels: str = "aeioueaoiaeueoia",
    pause_every: int = 9,
    pause_s: float = 0.45,
    breathiness_db: float | None = None,
    tilt_db: float = 0.0,
    vowel_reduction: float = 0.0,
    seed: int = 7,
) -> SynthVoice:
    """Pseudohabla: sílabas con vocales del español, pausas y entonación.

    ``pitch_range_st`` es la amplitud aproximada de la melodía (semitonos).
    ``vowel_reduction`` (0–1) acerca todas las vocales a la vocal neutra, lo
    que encoge el espacio vocálico sin cambiar el tamaño del tracto.
    """
    rng = np.random.default_rng(seed)
    syl = 1.0 / syllable_rate
    # Tiempos de cada sílaba, con una pausa cada ``pause_every`` sílabas.
    t = 0.15
    centers: list[float] = []
    phrase_bounds: list[tuple[float, float]] = []
    phrase_start = t
    for k in range(n_syllables):
        centers.append(t + syl / 2)
        t += syl
        end_of_phrase = (k + 1) % pause_every == 0 and k + 1 < n_syllables
        if end_of_phrase:
            phrase_bounds.append((phrase_start, t))
            t += pause_s
            phrase_start = t
    phrase_bounds.append((phrase_start, t))
    duration = t + 0.15

    n_formants = 6
    kg = call("Create KlattGrid", "v", 0.0, duration, n_formants, 0, 0, 0, 0, 0, 0)
    call(kg, "Add flutter point", duration / 2, 0.2)
    if tilt_db:
        call(kg, "Add spectral tilt point", duration / 2, tilt_db)
    if breathiness_db is not None:
        call(kg, "Add breathiness amplitude point", duration / 2, breathiness_db)

    # Melodía: declinación dentro de cada frase más acentos en algunas sílabas.
    half = pitch_range_st / 2.0
    f0_points: list[tuple[float, float]] = []
    for a, b in phrase_bounds:
        f0_points.append((a, f0 * 2 ** (0.45 * half / 12)))
        f0_points.append((b, f0 * 2 ** (-0.75 * half / 12)))
    for k, c in enumerate(centers):
        if k % 3 == 1:
            bump = half * (0.55 + 0.45 * rng.random())
            f0_points.append((c, f0 * 2 ** (bump / 12)))
        elif k % 3 == 2:
            f0_points.append((c + syl * 0.3, f0 * 2 ** (-0.35 * half / 12)))
    for tt, ff in sorted(f0_points):
        call(kg, "Add pitch point", tt, ff)

    # Envolvente de sonoridad: cada sílaba sube y baja; entre sílabas hay un
    # valle (la "consonante") y en las pausas la voz se apaga del todo.
    call(kg, "Add voicing amplitude point", 0.0, 0.0)
    truth = []
    seq = []
    for k, c in enumerate(centers):
        v = vowels[k % len(vowels)]
        seq.append(v)
        ref = np.array(VOWELS_REF[v])
        neutral = np.array(NEUTRAL_REF)
        target = (ref + vowel_reduction * (neutral - ref)) * tract_scale
        in_pause_before = any(abs((c - syl / 2) - a) < 1e-6 for a, _ in phrase_bounds)
        in_pause_after = any(abs((c + syl / 2) - b) < 1e-6 for _, b in phrase_bounds)
        left, right = c - syl / 2, c + syl / 2
        call(kg, "Add voicing amplitude point", left + 0.004, 0.0 if in_pause_before else 62.0)
        call(kg, "Add voicing amplitude point", left + syl * 0.22, 88.0)
        call(kg, "Add voicing amplitude point", c, 90.0)
        call(kg, "Add voicing amplitude point", right - syl * 0.22, 87.0)
        call(kg, "Add voicing amplitude point", right - 0.004, 0.0 if in_pause_after else 62.0)
        for i in range(n_formants):
            # La vocal ocupa el centro de la sílaba; los bordes transitan.
            call(kg, "Add oral formant frequency point", i + 1, c - syl * 0.2, float(target[i]))
            call(kg, "Add oral formant frequency point", i + 1, c + syl * 0.2, float(target[i]))
        truth.append((c, *[float(x) for x in target[:4]]))
    call(kg, "Add voicing amplitude point", duration, 0.0)
    for i in range(n_formants):
        call(kg, "Add oral formant bandwidth point", i + 1, duration / 2, _BANDWIDTHS[i] * tract_scale**0.5)

    snd = call(kg, "To Sound")
    x = np.asarray(snd.values[0], dtype=np.float32)
    peak = float(np.max(np.abs(x))) or 1.0
    x = (x / peak * 0.8).astype(np.float32)
    speech_time = sum(b - a for a, b in phrase_bounds)
    return SynthVoice(
        samples=x,
        sample_rate=int(round(snd.sampling_frequency)),
        f0_median=f0,
        tract_scale=tract_scale,
        n_syllables=n_syllables,
        speech_time=speech_time,
        vowel_sequence="".join(seq),
        formant_truth=truth,
    )


def synth_siren(
    f0: float = 110.0,
    span_st: float = 24.0,
    duration: float = 8.0,
    period: float = 3.5,
    vowel: str = "a",
    breath_every: float = 0.0,
) -> SynthVoice:
    """Una «sirena»: una vocal ligada que sube y baja ``span_st`` semitonos sin parar.

    Es lo que hace quien prueba hasta dónde le llega la voz. Recorre mucho más
    tono que nadie hablando, pero es una sola voz: sirve para comprobar que el
    análisis no la confunde con voz y música. Tal cual no deja un solo hueco;
    con ``breath_every`` se calla 0.3 s cada tantos segundos, para respirar.
    """
    formants = VOWELS_REF[vowel]
    kg = call("Create KlattGrid", "v", 0.0, duration, len(formants), 0, 0, 0, 0, 0, 0)
    for t in np.arange(0.0, duration + 1e-9, 0.02):
        up = 1.0 - abs((t / period) % 1.0 * 2.0 - 1.0)  # triángulo: 0 → 1 → 0 cada ``period`` segundos
        call(kg, "Add pitch point", float(t), float(f0 * 2.0 ** (span_st * up / 12.0)))
    amplitude = [(0.0, 0.0), (0.05, 90.0)]
    if breath_every > 0:
        for t in np.arange(breath_every, duration - 0.6, breath_every):
            amplitude += [(t - 0.06, 90.0), (t, 0.0), (t + 0.28, 0.0), (t + 0.34, 90.0)]
    for t, db in amplitude + [(duration - 0.06, 90.0), (duration, 0.0)]:
        call(kg, "Add voicing amplitude point", float(t), db)
    call(kg, "Add flutter point", duration / 2, 0.25)
    for i, f in enumerate(formants, 1):
        call(kg, "Add oral formant frequency point", i, duration / 2, f)
        call(kg, "Add oral formant bandwidth point", i, duration / 2, _BANDWIDTHS[i - 1])
    snd = call(kg, "To Sound")
    x = np.asarray(snd.values[0], dtype=np.float32)
    x = (x / (float(np.max(np.abs(x))) or 1.0) * 0.8).astype(np.float32)
    return SynthVoice(
        samples=x,
        sample_rate=int(round(snd.sampling_frequency)),
        f0_median=f0 * 2.0 ** (span_st / 24.0),
        tract_scale=1.0,
        n_syllables=1,
        speech_time=duration,
        vowel_sequence=vowel,
        formant_truth=[(duration / 2, *formants[:4])],
    )


# ---------------------------------------------------------------------------
# Fondos de prueba: para comprobar que el análisis nota cuándo la voz no está sola
# ---------------------------------------------------------------------------


def synth_music(seconds: float, sample_rate: int = 44100, seed: int = 0) -> np.ndarray:
    """Una «canción» de prueba: acordes, bajo, una melodía solista y batería.

    No pretende ser música de verdad; tiene lo que estorba al analizar una
    voz: notas con tono propio (la melodía suena en la zona de una voz
    cantada), golpes y algo sonando sin parar.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * sample_rate)
    out = np.zeros(n)
    beat = 60.0 / 104.0

    def tone(freq: float, start: float, length: float, amp: float, harmonics: int, vibrato: float = 0.0) -> None:
        i0, i1 = int(start * sample_rate), min(n, int((start + length) * sample_rate))
        if i1 <= i0:
            return
        t = np.arange(i1 - i0) / sample_rate
        phase = 2 * np.pi * freq * t + vibrato * np.sin(2 * np.pi * 5.5 * t)
        wave = sum(np.sin(k * phase) / k for k in range(1, harmonics + 1))
        envelope = np.minimum(1.0, t / 0.02) * np.clip((length - t) / 0.06, 0.0, 1.0)
        out[i0:i1] += amp * wave * envelope

    chords = [(261.6, 329.6, 392.0), (196.0, 246.9, 293.7), (220.0, 261.6, 329.6), (174.6, 220.0, 261.6)]  # do, sol, la menor, fa
    melody = [523.3, 587.3, 659.3, 587.3, 523.3, 440.0, 493.9, 392.0]
    for b in range(int(seconds / beat) + 1):
        start = b * beat
        chord = chords[(b // 4) % 4]
        for freq in chord:
            tone(freq, start, beat * 0.98, 0.10, 5)
        tone(chord[0] / 2, start, beat * 0.5, 0.30, 4)
        tone(melody[b % 8], start, beat * 0.9, 0.22, 8, vibrato=0.25)
        i0 = int(start * sample_rate)
        k = min(n - i0, int(0.12 * sample_rate))
        if k > 0:  # bombo
            t = np.arange(k) / sample_rate
            out[i0 : i0 + k] += 0.6 * np.sin(2 * np.pi * (110.0 * np.exp(-t * 30.0) + 45.0) * t) * np.exp(-t * 22.0)
        for offset in (0.0, 0.5):  # platillo
            j0 = int((start + offset * beat) * sample_rate)
            k = min(n - j0, int(0.04 * sample_rate))
            if k > 0:
                out[j0 : j0 + k] += 0.12 * rng.standard_normal(k) * np.exp(-np.arange(k) / sample_rate * 90.0)
    return (out / np.max(np.abs(out))).astype(np.float32)


def synth_noise(seconds: float, sample_rate: int = 44100, seed: int = 0, pink: bool = True) -> np.ndarray:
    """Ruido de fondo: rosa (como un ventilador o la calle) o blanco (como el soplido de un micrófono)."""
    n = int(seconds * sample_rate)
    noise = np.random.default_rng(seed).standard_normal(n)
    if pink:
        spectrum = np.fft.rfft(noise)
        freq = np.arange(spectrum.size, dtype=float)
        freq[0] = 1.0
        noise = np.fft.irfft(spectrum / np.sqrt(freq), n)
    return (noise / np.max(np.abs(noise))).astype(np.float32)


def synth_hum(seconds: float, sample_rate: int = 44100, freq: float = 60.0, seed: int = 0) -> np.ndarray:
    """Un zumbido constante: una frecuencia fija y sus armónicos, como el de la red eléctrica o una nota tenida."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    x = np.zeros(t.size)
    for harmonic, amplitude in ((1, 1.0), (2, 0.6), (3, 0.5), (4, 0.2), (5, 0.25), (7, 0.1)):
        x += amplitude * np.sin(2.0 * np.pi * freq * harmonic * t + rng.uniform(0.0, 2.0 * np.pi))
    x += 0.02 * rng.standard_normal(t.size)
    return x / np.max(np.abs(x))


def mix_background(voice: np.ndarray, background: np.ndarray, snr_db: float) -> np.ndarray:
    """La voz con un fondo ``snr_db`` decibelios más flojo que ella.

    El nivel de la voz se mide solo donde hay voz, y el del fondo en todo el
    tramo: 0 dB quiere decir «igual de fuerte que la voz mientras se habla».
    """
    x = np.asarray(voice, dtype=np.float64)
    bg = np.resize(np.asarray(background, dtype=np.float64), x.size)
    active = np.abs(x) > 0.04 * np.max(np.abs(x))
    gain = np.sqrt(np.mean(x[active] ** 2) / np.mean(bg**2)) / 10.0 ** (snr_db / 20.0)
    mixed = x + gain * bg
    return (mixed / max(1.0, float(np.max(np.abs(mixed))) / 0.98)).astype(np.float32)
