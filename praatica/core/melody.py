"""Comparación de la melodía cuando las dos voces dicen la misma frase.

Dos personas nunca dicen una frase a la misma velocidad, así que antes de
comparar sus curvas de tono hay que saber qué instante de una corresponde a
qué instante de la otra. Eso lo resuelve la alineación temporal dinámica
(DTW) sobre los coeficientes cepstrales (MFCC) que calcula Praat: los MFCC
describen *qué sonido* se está diciendo, casi sin importar quién lo dice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import parselmouth

from .profile import VoiceProfile, make_sound

_MFCC_STEP = 0.01
_MFCC_RATE = 16000.0


@dataclass
class MelodyAlignment:
    """Curvas de tono de las dos voces sobre el reloj de la voz objetivo."""

    same_phrase: bool = False
    match_ratio: float = 1.0  # coste de alinear / coste de alinear al revés (menor = misma frase)
    correlation: float = 0.0  # parecido de forma de las dos melodías (−1…1)
    rmse_st: float = 0.0  # diferencia típica en semitonos
    tempo_ratio: float = 1.0  # duración mía / duración objetivo
    times_s: list = field(default_factory=list)
    target_st: list = field(default_factory=list)  # semitonos respecto a su mediana; None sin voz
    mine_st: list = field(default_factory=list)
    mine_times_s: list = field(default_factory=list)  # instante mío que corresponde a cada punto

    def to_dict(self) -> dict:
        return asdict(self)


def _features(samples: np.ndarray, sample_rate: float, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray]:
    """MFCC de Praat del tramo con habla, normalizados por coeficiente."""
    snd = make_sound(samples, sample_rate)
    start_s = max(0.0, start_s - 0.05)
    end_s = min(snd.duration, end_s + 0.05)
    snd = snd.extract_part(start_s, end_s, parselmouth.WindowShape.RECTANGULAR, 1.0, False)
    if abs(snd.sampling_frequency - _MFCC_RATE) > 1:
        snd = snd.resample(_MFCC_RATE, 50)
    # Solo los cinco primeros coeficientes: recogen la forma gruesa del
    # espectro (qué sonido es) y dejan fuera el detalle fino (quién lo dice).
    # Con 12 coeficientes la alineación sale igual, pero distingue peor una
    # frase repetida de una frase distinta.
    mfcc = snd.to_mfcc(number_of_coefficients=5, window_length=0.025, time_step=_MFCC_STEP)
    arr = np.asarray(mfcc.to_array())[1:].T  # (cuadros, 5), sin el coeficiente de energía
    times = np.asarray(mfcc.xs()) + start_s
    # Quitar media y escala por coeficiente borra casi todo lo que depende
    # de quién habla y de con qué micrófono (normalización cepstral).
    arr = (arr - arr.mean(axis=0)) / np.maximum(arr.std(axis=0), 1e-9)
    # Añadir la variación temporal ayuda a distinguir sonidos parecidos.
    delta = np.gradient(arr, axis=0)
    delta /= np.maximum(delta.std(axis=0), 1e-9)
    return times, np.hstack([arr, 0.5 * delta]).astype(np.float32)


def _dtw(a: np.ndarray, b: np.ndarray, band: float = 0.35) -> tuple[np.ndarray, np.ndarray, float]:
    """DTW clásico con banda de Sakoe-Chiba. Devuelve el camino y su coste medio."""
    n, m = a.shape[0], b.shape[0]
    cost = np.sqrt(
        np.maximum(0.0, (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T))
    ).astype(np.float64)
    # Fuera de la banda diagonal no se permite alinear: evita atajos absurdos.
    ii = np.arange(n)[:, None] / max(1, n - 1)
    jj = np.arange(m)[None, :] / max(1, m - 1)
    cost[np.abs(ii - jj) > band] = np.inf

    acc = np.full((n, m), np.inf)
    acc[0] = np.cumsum(np.where(np.isfinite(cost[0]), cost[0], np.inf))
    for i in range(1, n):
        c = cost[i]
        finite = np.isfinite(c)
        diag = np.concatenate(([np.inf], acc[i - 1, :-1]))
        tmp = np.minimum(acc[i - 1], diag) + c
        # El paso horizontal (acc[i, j-1] + c[j]) se resuelve de una vez con
        # sumas acumuladas en lugar de recorrer la fila elemento a elemento.
        cs = np.cumsum(np.where(finite, c, 0.0))
        run = np.minimum.accumulate(np.where(finite, tmp - cs, np.inf))
        acc[i] = np.where(finite, np.minimum(tmp, run + cs), np.inf)

    i, j = n - 1, m - 1
    pi, pj = [i], [j]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            step = int(np.argmin((acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])))
            if step == 0:
                i, j = i - 1, j - 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
        pi.append(i)
        pj.append(j)
    pi_a, pj_a = np.array(pi[::-1]), np.array(pj[::-1])
    mean_cost = float(acc[n - 1, m - 1] / len(pi_a)) if np.isfinite(acc[n - 1, m - 1]) else float("inf")
    return pi_a, pj_a, mean_cost


def _speech_bounds(profile: VoiceProfile) -> tuple[float, float]:
    f0 = np.asarray(profile.f0_hz)
    t = np.asarray(profile.times_s)
    level = np.asarray(profile.intensity_db)
    active = (f0 > 0) | (level > -25.0)
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return 0.0, profile.duration_s
    return float(t[idx[0]]), float(t[idx[-1]])


# ¿Dicen lo mismo? El coste de la alineación por sí solo no lo distingue
# (depende de cuánto se parezcan las dos voces), pero sí su cociente con el
# coste de alinear una de las grabaciones puesta al revés: si la frase es la
# misma, alinear al derecho sale claramente más barato. Calibrado con diez
# voces distintas leyendo el mismo texto (cociente entre 0.53 y 0.84, mediana
# 0.73) frente a pares con textos distintos (entre 0.90 y 0.97).
SAME_PHRASE_RATIO = 0.86


def align_melody(
    mine_samples: np.ndarray,
    mine_rate: float,
    mine: VoiceProfile,
    target_samples: np.ndarray,
    target_rate: float,
    target: VoiceProfile,
    max_seconds: float = 45.0,
) -> Optional[MelodyAlignment]:
    """Alinea mi grabación con la del objetivo y compara las dos melodías.

    Devuelve ``None`` si alguna grabación es demasiado larga para una frase.
    """
    t0, t1 = _speech_bounds(target)
    m0, m1 = _speech_bounds(mine)
    if t1 - t0 > max_seconds or m1 - m0 > max_seconds or t1 - t0 < 0.6 or m1 - m0 < 0.6:
        return None
    tt, fa = _features(target_samples, target_rate, t0, t1)
    mt, fb = _features(mine_samples, mine_rate, m0, m1)
    if fa.shape[0] < 20 or fb.shape[0] < 20:
        return None
    pi, pj, cost = _dtw(fa, fb)
    _, _, reversed_cost = _dtw(fa, fb[::-1])
    ratio = cost / reversed_cost if np.isfinite(reversed_cost) and reversed_cost > 0 else 1.0

    # Para cada cuadro del objetivo, el instante medio de mi voz que le toca.
    sums = np.zeros(fa.shape[0])
    counts = np.zeros(fa.shape[0])
    np.add.at(sums, pi, mt[pj])
    np.add.at(counts, pi, 1.0)
    mapped = sums / np.maximum(counts, 1.0)

    tf0 = np.asarray(target.f0_hz, dtype=float)
    mf0 = np.asarray(mine.f0_hz, dtype=float)
    t_grid = np.asarray(target.times_s)
    m_grid = np.asarray(mine.times_s)
    ti = np.clip(np.searchsorted(t_grid, tt), 0, len(t_grid) - 1)
    mi = np.clip(np.searchsorted(m_grid, mapped), 0, len(m_grid) - 1)
    t_hz, m_hz = tf0[ti], mf0[mi]
    t_st = np.where(t_hz > 0, 12.0 * np.log2(np.maximum(t_hz, 1.0) / target.f0_median_hz), np.nan)
    m_st = np.where(m_hz > 0, 12.0 * np.log2(np.maximum(m_hz, 1.0) / mine.f0_median_hz), np.nan)

    both = ~np.isnan(t_st) & ~np.isnan(m_st)
    corr, rmse = 0.0, 0.0
    if both.sum() >= 15:
        a, b = t_st[both], m_st[both]
        if a.std() > 1e-6 and b.std() > 1e-6:
            corr = float(np.corrcoef(a, b)[0, 1])
        rmse = float(np.sqrt(np.mean(((a - a.mean()) - (b - b.mean())) ** 2)))

    def clean(arr: np.ndarray) -> list:
        return [None if np.isnan(v) else float(round(v, 2)) for v in arr]

    return MelodyAlignment(
        same_phrase=bool(ratio < SAME_PHRASE_RATIO),
        match_ratio=float(round(ratio, 3)),
        correlation=corr,
        rmse_st=rmse,
        tempo_ratio=float((m1 - m0) / (t1 - t0)),
        times_s=[float(round(v, 3)) for v in tt],
        target_st=clean(t_st),
        mine_st=clean(m_st),
        mine_times_s=[float(round(v, 3)) for v in mapped],
    )
