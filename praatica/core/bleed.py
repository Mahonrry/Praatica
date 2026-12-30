"""¿Se cuela en el micrófono lo que está sonando por los altavoces?

Cuando la voz objetivo suena mientras grabas (o mientras practicas en vivo) y
no llevas auriculares, el micrófono la recoge y se mezcla con tu voz. Para el
análisis serían dos voces a la vez, y eso no lo distingue de una sola.

Aquí se sabe exactamente qué sonó, así que basta con buscarlo en lo grabado:
la correlación cruzada con ponderación de fase (GCC-PHAT) da un pico agudo en
el retraso al que llega por el aire, aunque la habitación lo cambie de color y
le ponga eco. Una persona que imita la frase dice lo mismo, pero con otra onda:
eso no da pico.
"""

from __future__ import annotations

import numpy as np

RATE = 16000  # basta para la voz y hace el cálculo ligero
MAX_LAG_S = 1.0  # retraso máximo entre lo que se manda a los altavoces y lo que llega al micrófono
MAX_SECONDS = 20.0  # con unos segundos sobra para saberlo
BAND_HZ = (150.0, 5000.0)
# El pico, en desviaciones típicas sobre el resto. Sin nada colado sale de 5 a 12 (incluso imitando la
# frase al pie de la letra); con la voz objetivo 20 dB por debajo de la tuya y una habitación con eco,
# de 30 en adelante. Más flojo que eso ya casi no estorba al análisis.
BLEED_SCORE = 20.0


def _resample(x: np.ndarray, rate: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    if rate == RATE or x.size == 0:
        return x
    from .profile import make_sound

    return np.asarray(make_sound(x, rate).resample(float(RATE), 30).values[0])


def bleed_score(recorded: np.ndarray, recorded_rate: int, played: np.ndarray, played_rate: int, max_lag_s: float = MAX_LAG_S) -> float:
    """Cuánto destaca lo que sonó dentro de lo grabado (0 si no hay con qué comparar).

    ``recorded`` empieza a la vez que ``played`` o un poco antes: se busca
    ``played`` llegando con un retraso de 0 a ``max_lag_s`` segundos.
    """
    rec = _resample(recorded, recorded_rate)[: int(MAX_SECONDS * RATE)]
    ref = _resample(played, played_rate)[: int(MAX_SECONDS * RATE)]
    if rec.size < RATE // 2 or ref.size < RATE // 2 or not np.any(ref) or not np.any(rec):
        return 0.0
    n = 1 << int(np.ceil(np.log2(rec.size + ref.size)))
    spec = np.fft.rfft(rec, n) * np.conj(np.fft.rfft(ref, n))
    freqs = np.fft.rfftfreq(n, 1.0 / RATE)
    band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
    weight = np.zeros(spec.size)
    weight[band] = 1.0 / np.maximum(np.abs(spec[band]), 1e-12)
    corr = np.fft.irfft(spec * weight, n)
    lags = int(max_lag_s * RATE)
    window = corr[: lags + 1]  # lo grabado llega después de lo que sonó
    peak = float(np.max(window))
    # El resto de retrasos (también los «imposibles», negativos) dice cuánto sale por azar.
    rest = np.concatenate((corr[lags + 1 : n // 2], corr[n // 2 :]))
    spread = float(np.std(rest)) if rest.size else 0.0
    return peak / spread if spread > 0 else 0.0


def bleeds(recorded: np.ndarray, recorded_rate: int, played: np.ndarray, played_rate: int) -> bool:
    """¿Se oye en ``recorded`` lo que sonó en ``played``?"""
    return bleed_score(recorded, recorded_rate, played, played_rate) >= BLEED_SCORE
