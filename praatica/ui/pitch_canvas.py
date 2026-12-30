"""El lienzo del tono: tu voz como un trazo de tinta sobre papel pautado.

Cada línea horizontal es una nota natural (las teclas blancas del piano); las
de Do van más marcadas. El trazo avanza de derecha a izquierda como en un
registrador de papel continuo; su grosor sigue al volumen. La franja azul es
la zona de la voz objetivo: dentro de ella el trazo se ve a plena tinta y
fuera, más tenue. Mientras suena la voz objetivo, su propia curva corre por
el papel en azul, para seguirla o imitarla.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen

from ..core.notes import hz_to_midi, is_natural, midi_to_hz, note_and_cents, note_name
from ..i18n import tr
from .icons import paint_icon
from .theme import theme
from .widgets import ThemedWidget

LEFT = 54.0  # margen para los nombres de nota
RIGHT = 58.0  # margen para los hercios y la cabeza del trazo
TOP = 14.0
BOTTOM = 14.0


class PitchCanvas(ThemedWidget):
    SPAN_S = 8.0

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self._frames: deque = deque()  # (t, f0, nivel_dB)
        self._clock = (0.0, time.perf_counter())
        self._running = False
        self._low_midi, self._high_midi = 36.0, 72.0  # Do2–Do5
        self._view_low, self._view_high = 36.0, 72.0  # rango mostrado (se anima hacia el anterior)
        self._target: Optional[tuple] = None  # (bajo_hz, alto_hz, centro_hz)
        self._target_label = ""
        self._solfege = True
        self._gate_db = -55.0
        self._last_f0 = 0.0
        self._last_voiced_wall = 0.0
        self._message = ""
        self._hint_icon = "mic"
        self._fitted = False
        self._slack_since = 0.0
        self._guide: Optional[tuple] = None  # (tiempos, tono) de la voz objetivo
        self._guide_pos: Optional[float] = None  # por dónde va sonando (s), o None si no suena
        self._note = ""  # aviso breve al pie del papel
        self._note_warn = False

    # ------------------------------------------------------------------ datos

    def set_running(self, running: bool) -> None:
        self._running = running
        self.update()

    def set_message(self, text: str, icon: str = "mic") -> None:
        """Texto centrado cuando no hay trazo que mostrar."""
        self._message, self._hint_icon = text, icon
        self.update()

    def set_solfege(self, solfege: bool) -> None:
        self._solfege = solfege
        self.update()

    def set_note(self, text: str, warn: bool = False) -> None:
        """Una línea al pie del papel (por ejemplo, que se oye la voz objetivo por el micrófono)."""
        self._note, self._note_warn = text, warn
        self.update()

    def note(self) -> str:
        return self._note

    def set_target(self, low_hz: float, high_hz: float, centre_hz: float, label: str = "") -> None:
        self._target = (low_hz, high_hz, centre_hz)
        self._target_label = label
        self._fit_range()
        self.update()

    def clear_target(self) -> None:
        self._target = None
        self._fit_range()
        self.update()

    def target(self) -> Optional[tuple]:
        return self._target

    def set_guide(self, times, f0) -> None:
        """La curva de tono de la voz objetivo (tiempos en s desde su inicio, tono en Hz; 0 = sin voz)."""
        if times is None or f0 is None or len(times) == 0:
            self._guide = None
        else:
            self._guide = (np.asarray(times, dtype=float), np.asarray(f0, dtype=float))
        self._guide_pos = None
        self._fit_range()
        self.update()

    def set_guide_position(self, seconds: Optional[float]) -> None:
        """Por dónde va sonando la voz objetivo; ``None`` cuando no suena."""
        self._guide_pos = seconds
        self.update()

    def guide_f0_now(self) -> float:
        """El tono de la voz objetivo en este momento (0 si calla o no suena)."""
        if self._guide is None or self._guide_pos is None:
            return 0.0
        times, f0 = self._guide
        i = int(np.searchsorted(times, self._guide_pos))
        if i <= 0 or i > times.size:
            return 0.0
        return float(f0[i - 1]) if self._guide_pos - times[i - 1] < 0.03 else 0.0

    def clear(self) -> None:
        self._frames.clear()
        self._last_f0 = 0.0
        self._fitted = False
        self._fit_range()
        self.update()

    def snap_range(self) -> None:
        """Coloca el rango visible de golpe, sin animación (al abrir o al cambiar de objetivo)."""
        self._view_low, self._view_high = self._low_midi, self._high_midi

    def push(self, frames, t_audio: float, gate_db: float) -> None:
        """Añade cuadros nuevos; ``t_audio`` es el reloj del micrófono en este momento."""
        self._clock = (t_audio, time.perf_counter())
        self._gate_db = gate_db
        for f in frames:
            self._frames.append((f.t, f.f0, f.level_db))
            if f.f0 > 0:
                self._last_f0 = f.f0
                self._last_voiced_wall = time.perf_counter()
        limit = t_audio - self.SPAN_S - 1.0
        while self._frames and self._frames[0][0] < limit:
            self._frames.popleft()
        self._fit_range()

    def _fit_range(self) -> None:
        """Rango de notas visible: el justo para ver la voz y el objetivo con aire alrededor.

        Se amplía en cuanto algo se sale y solo se encoge cuando lleva un rato
        sobrando sitio, para que el papel no esté subiendo y bajando al hablar.
        """
        values = [hz_to_midi(f) for _, f, _ in self._frames if f > 0]
        if self._target:
            values += [hz_to_midi(self._target[0]), hz_to_midi(self._target[1])]
        if self._guide is not None:
            voiced = self._guide[1][self._guide[1] > 0]
            if voiced.size >= 10:
                values += [hz_to_midi(float(np.percentile(voiced, 2))), hz_to_midi(float(np.percentile(voiced, 98)))]
        if not values:
            self._low_midi, self._high_midi = 36.0, 72.0  # Do2–Do5
            return
        values.sort()
        lo = values[int(0.02 * (len(values) - 1))] - 5.0
        hi = values[int(0.98 * (len(values) - 1))] + 5.0
        if hi - lo < 22.0:  # nunca menos de casi dos octavas
            pad = (22.0 - (hi - lo)) / 2.0
            lo, hi = lo - pad, hi + pad
        lo, hi = math.floor(lo), math.ceil(hi)
        now = time.perf_counter()
        if lo < self._low_midi or hi > self._high_midi or self._low_midi == 36.0 and self._high_midi == 72.0 and not self._fitted:
            self._low_midi, self._high_midi = min(lo, self._low_midi) if self._fitted else lo, max(hi, self._high_midi) if self._fitted else hi
            self._fitted = True
            self._slack_since = now
        elif (lo - self._low_midi) + (self._high_midi - hi) > 8.0:
            if now - self._slack_since > 4.0:
                self._low_midi, self._high_midi = float(lo), float(hi)
                self._slack_since = now
        else:
            self._slack_since = now

    # ------------------------------------------------------------------ geometría

    def _plot(self) -> QRectF:
        return QRectF(LEFT, TOP, self.width() - LEFT - RIGHT, self.height() - TOP - BOTTOM)

    def _y(self, midi: float, plot: QRectF) -> float:
        span = self._view_high - self._view_low
        return plot.bottom() - (midi - self._view_low) / span * plot.height()

    def _now(self) -> float:
        t_audio, wall = self._clock
        if not self._running:
            return t_audio
        return t_audio + min(0.1, time.perf_counter() - wall)

    # ------------------------------------------------------------------ pintura

    def paintEvent(self, event) -> None:
        # El rango visible persigue al deseado con suavidad, sin saltos.
        self._view_low += (self._low_midi - self._view_low) * 0.18
        self._view_high += (self._high_midi - self._view_high) * 0.18

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self._plot()
        self._paint_staff(p, plot)
        if self._target:
            self._paint_target(p, plot)
        guiding = self._paint_guide(p, plot)
        now = self._now()
        has_trace = self._paint_ribbon(p, plot, now)
        if not has_trace and not guiding and self._message:
            self._paint_message(p, plot)
        self._paint_readout(p, plot)
        if self._note:
            self._paint_note(p, plot)
        p.end()

    def _paint_note(self, p: QPainter, plot: QRectF) -> None:
        font = theme.font(12, "medium" if self._note_warn else "regular")
        fm = QFontMetricsF(font)
        width = min(plot.width() - 24, fm.horizontalAdvance(self._note) + 28)
        box = QRectF(plot.center().x() - width / 2, plot.bottom() - 34, width, 26)
        p.setPen(QPen(theme.color("warn" if self._note_warn else "rule"), 1))
        p.setBrush(theme.color("sheet", 0.94))
        p.drawRoundedRect(box, 13, 13)
        p.setFont(font)
        p.setPen(theme.color("warn" if self._note_warn else "ink2"))
        text = fm.elidedText(self._note, Qt.TextElideMode.ElideRight, width - 24)
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_staff(self, p: QPainter, plot: QRectF) -> None:
        thin = QPen(theme.color("rule"), 1)
        strong = QPen(theme.color("rule_strong"), 1)
        note_font = theme.font(11, "medium")
        hz_font = theme.font(11, "regular", tabular=True)
        px_per_st = plot.height() / (self._view_high - self._view_low)
        last_label_y = 1e9
        for midi in range(int(math.floor(self._view_low)), int(math.ceil(self._view_high)) + 1):
            if not is_natural(midi):
                continue
            y = round(self._y(midi, plot)) + 0.5
            if y < plot.top() - 1 or y > plot.bottom() + 1:
                continue
            is_do = midi % 12 == 0
            p.setPen(strong if is_do else thin)
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            # Etiquetas: siempre los Do; Mi y Sol solo si hay sitio.
            wants = is_do or (midi % 12 in (4, 7) and px_per_st >= 8.0)
            if wants and last_label_y - y >= 13.0:
                hz = midi_to_hz(midi)
                p.setFont(note_font)
                p.setPen(theme.color("ink2" if is_do else "ink3"))
                p.drawText(QRectF(0, y - 9, LEFT - 10, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, note_name(hz, self._solfege))
                if is_do:
                    p.setFont(hz_font)
                    p.setPen(theme.color("ink3"))
                    p.drawText(QRectF(plot.right() + 10, y - 9, RIGHT - 12, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{hz:.0f} Hz")
                last_label_y = y

    def _paint_target(self, p: QPainter, plot: QRectF) -> None:
        low, high, centre = self._target
        y_hi = self._y(hz_to_midi(high), plot)
        y_lo = self._y(hz_to_midi(low), plot)
        band = QRectF(plot.left(), y_hi, plot.width(), y_lo - y_hi)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("target", 0.11))
        p.drawRect(band)
        edge = QPen(theme.color("target", 0.45), 1)
        p.setPen(edge)
        p.drawLine(QPointF(plot.left(), y_hi), QPointF(plot.right(), y_hi))
        p.drawLine(QPointF(plot.left(), y_lo), QPointF(plot.right(), y_lo))
        mid = QPen(theme.color("target", 0.75), 1.4)
        mid.setDashPattern([5, 5])
        p.setPen(mid)
        y_c = self._y(hz_to_midi(centre), plot)
        p.drawLine(QPointF(plot.left(), y_c), QPointF(plot.right(), y_c))
        # Rótulo de la franja, con una muestra de color al lado (el texto no lleva el color del dato).
        text = self._target_label or tr("Objetivo", "Target")
        text = tr(f"{text}: {low:.0f} a {high:.0f} Hz", f"{text}: {low:.0f}–{high:.0f} Hz")
        font = theme.font(11, "medium")
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text)
        inside = y_lo - y_hi >= 26
        box = QRectF(plot.right() - tw - 38, y_hi + 5 if inside else y_hi - 23, tw + 28, 18)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("sheet", 0.85))
        p.drawRoundedRect(box, 4, 4)
        p.setBrush(theme.color("target"))
        p.drawRoundedRect(QRectF(box.left() + 6, box.center().y() - 4, 8, 8), 2, 2)
        p.setFont(font)
        p.setPen(theme.color("ink2"))
        p.drawText(QRectF(box.left() + 20, box.top(), tw + 4, 18), Qt.AlignmentFlag.AlignVCenter, text)

    def _paint_guide(self, p: QPainter, plot: QRectF) -> bool:
        """La curva de la voz objetivo mientras suena: entra por la derecha a la vez que se oye."""
        if self._guide is None or self._guide_pos is None:
            return False
        times, f0 = self._guide
        pos = self._guide_pos
        px_per_s = plot.width() / self.SPAN_S
        keep = (times <= pos) & (times >= pos - self.SPAN_S - 0.3) & (f0 > 0)
        if not keep.any():
            return True
        t, f = times[keep], f0[keep]
        midi = 12.0 * np.log2(f / 440.0) + 69.0
        # Tramos seguidos, como en tu trazo: un hueco o un salto grande corta la línea.
        breaks = np.flatnonzero((np.diff(t) > 0.035) | (np.abs(np.diff(midi)) > 1.5)) + 1
        pen = QPen(theme.color("target", 0.9), 2.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.save()
        p.setClipRect(plot.adjusted(0, -TOP, 12, BOTTOM))
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for seg_t, seg_m in zip(np.split(t, breaks), np.split(midi, breaks)):
            if seg_t.size < 3:
                continue
            pts = [QPointF(plot.right() - (pos - a) * px_per_s, self._y(b, plot)) for a, b in zip(seg_t, seg_m)]
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
        if pos - t[-1] < 0.06:  # la cabeza, mientras la voz objetivo suena
            p.setPen(QPen(theme.color("sheet"), 2))
            p.setBrush(theme.color("target"))
            p.drawEllipse(QPointF(plot.right() - (pos - t[-1]) * px_per_s, self._y(midi[-1], plot)), 4.5, 4.5)
        p.restore()
        return True

    def _ribbon_runs(self, plot: QRectF, now: float) -> list:
        """Tramos de voz seguidos, como listas de (x, y, grosor)."""
        px_per_s = plot.width() / self.SPAN_S
        t_min = now - self.SPAN_S - 0.3
        raw, current, last_t = [], [], -10.0
        for t, f0, level in self._frames:
            if f0 <= 0 or t < t_min:
                continue
            midi = hz_to_midi(f0)
            # La voz no cambia de tono más rápido que ~1 semitono cada 10 ms:
            # un salto mayor es otro tramo (o un error del detector), no una
            # línea vertical que haya que dibujar.
            if current and (t - last_t > 0.035 or abs(midi - current[-1][1]) > 1.5 * max(1.0, (t - last_t) / 0.01)):
                raw.append(current)
                current = []
            current.append((t, midi, level))
            last_t = t
        if current:
            raw.append(current)
        newest = raw[-1] if raw else None
        # Un fragmento de menos de 30 ms no se oye como tono: fuera (salvo el que se está formando).
        raw = [run for run in raw if len(run) >= 3 or run is newest]
        if not raw:
            return []
        # El grosor es relativo al volumen reciente: lo más fuerte de los
        # últimos segundos es el trazo más grueso, sea cual sea la ganancia.
        levels = sorted(l for run in raw for _, _, l in run)
        loud_ref = levels[int(0.95 * (len(levels) - 1))]
        runs = []
        for run in raw:
            n = len(run)
            midi = [r[1] for r in run]
            if n >= 5:
                med = [sorted(midi[max(0, i - 2) : i + 3])[len(midi[max(0, i - 2) : i + 3]) // 2] for i in range(n)]
                midi = [(med[max(0, i - 1)] + med[i] + med[min(n - 1, i + 1)]) / 3.0 for i in range(n)]
            width = []
            for _, _, level in run:
                loud = (level - (loud_ref - 20.0)) / 18.0
                width.append(2.2 + 6.8 * max(0.0, min(1.0, loud)))
            if n >= 3:
                width = [sum(width[max(0, i - 2) : i + 3]) / len(width[max(0, i - 2) : i + 3]) for i in range(n)]
            runs.append(
                [(plot.right() - (now - t) * px_per_s, self._y(m, plot), w) for (t, _, _), m, w in zip(run, midi, width)]
            )
        return runs

    def _paint_ribbon(self, p: QPainter, plot: QRectF, now: float) -> bool:
        runs = self._ribbon_runs(plot, now)
        if not runs:
            return False

        def stroke(color: QColor) -> None:
            pen = QPen(color, 1.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            for run in runs:
                if len(run) == 1:
                    x, y, w = run[0]
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(color)
                    p.drawEllipse(QPointF(x, y), w / 2, w / 2)
                    continue
                for (x0, y0, w0), (x1, y1, w1) in zip(run, run[1:]):
                    pen.setWidthF((w0 + w1) / 2.0)
                    p.setPen(pen)
                    p.drawLine(QPointF(x0, y0), QPointF(x1, y1))

        clip = plot.adjusted(0, -TOP, 12, BOTTOM)
        p.save()
        p.setClipRect(clip)
        if self._target:
            low, high, _ = self._target
            y_hi = self._y(hz_to_midi(high), plot)
            y_lo = self._y(hz_to_midi(low), plot)
            # Fuera de la franja, tinta diluida; dentro, tinta plena. Los dos
            # tonos son opacos para que los segmentos no se oscurezcan al solaparse.
            stroke(theme.mix("sheet", "voice", 0.48))
            p.setClipRect(QRectF(0, y_hi, self.width(), y_lo - y_hi).intersected(clip))
            stroke(theme.color("voice"))
        else:
            stroke(theme.color("voice"))
        p.restore()

        # Cabeza del trazo: un punto con anillo del color del papel para que no se pierda.
        x, y, _w = runs[-1][-1]
        if self._running and time.perf_counter() - self._last_voiced_wall < 0.15 and x > plot.right() - 60:
            p.setPen(QPen(theme.color("sheet"), 2))
            p.setBrush(theme.color("voice"))
            p.drawEllipse(QPointF(x, y), 5.5, 5.5)
        return True

    def _paint_message(self, p: QPainter, plot: QRectF) -> None:
        font = theme.font(14, "regular")
        fm = QFontMetricsF(font)
        lines = self._message.split("\n")
        total = len(lines) * fm.height() + 44
        y = plot.center().y() - total / 2
        paint_icon(p, self._hint_icon, QRectF(plot.center().x() - 14, y, 28, 28), theme.color("ink3"))
        y += 44
        p.setFont(font)
        p.setPen(theme.color("ink2"))
        for line in lines:
            w = fm.horizontalAdvance(line)
            pad = QRectF(plot.center().x() - w / 2 - 8, y - 1, w + 16, fm.height() + 2)
            p.fillRect(pad, theme.color("sheet", 0.9))
            p.drawText(pad, Qt.AlignmentFlag.AlignCenter, line)
            y += fm.height()

    def _paint_readout(self, p: QPainter, plot: QRectF) -> None:
        """Lectura grande del tono actual, arriba a la izquierda del papel."""
        fresh = time.perf_counter() - self._last_voiced_wall < 0.25 and self._running
        guide_f0 = self.guide_f0_now()
        if guide_f0 > 0:
            # Mientras suena la voz objetivo, su tono de este momento, debajo del tuyo.
            name, _cents = note_and_cents(guide_f0, self._solfege)
            text = tr(f"Objetivo: {guide_f0:.0f} Hz · {name}", f"Target: {guide_f0:.0f} Hz · {name}")
            font = theme.font(13, "medium", tabular=True)
            fm = QFontMetricsF(font)
            box = QRectF(plot.left() + 6, plot.top() + 86, fm.horizontalAdvance(text) + 36, 24)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.color("sheet", 0.88))
            p.drawRoundedRect(box, 6, 6)
            p.setBrush(theme.color("target"))
            p.drawRoundedRect(QRectF(box.left() + 10, box.center().y() - 4, 8, 8), 2, 2)
            p.setFont(font)
            p.setPen(theme.color("ink2"))
            p.drawText(QRectF(box.left() + 24, box.top(), box.width() - 24, box.height()), Qt.AlignmentFlag.AlignVCenter, text)
        if self._last_f0 <= 0:
            return
        big = theme.font(38, "semibold", tabular=True)
        unit = theme.font(15, "medium")
        small = theme.font(13, "medium", tabular=True)
        fm = QFontMetricsF(big)
        number = f"{self._last_f0:.0f}"
        nw = fm.horizontalAdvance(number)
        name, cents = note_and_cents(self._last_f0, self._solfege)
        x0, y0 = plot.left() + 16, plot.top() + 10
        box = QRectF(x0 - 10, y0 - 4, max(nw + 42, 118) + 16, 74)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("sheet", 0.88))
        p.drawRoundedRect(box, 10, 10)
        p.setFont(big)
        p.setPen(theme.color("ink" if fresh else "ink3"))
        p.drawText(QPointF(x0, y0 + fm.ascent() - 2), number)
        p.setFont(unit)
        p.setPen(theme.color("ink2" if fresh else "ink3"))
        p.drawText(QPointF(x0 + nw + 6, y0 + fm.ascent() - 2), "Hz")
        p.setFont(small)
        p.setPen(theme.color("ink2" if fresh else "ink3"))
        sign = "+" if cents > 0 else "−" if cents < 0 else "±"
        p.drawText(QPointF(x0, y0 + fm.ascent() + 20), f"{name}  {sign}{abs(cents)} ¢")
