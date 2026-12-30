"""Gráficas de la comparación.

Dos colores con un solo significado en toda la aplicación: bermellón = tu voz,
azul = la voz objetivo. Las líneas miden 2 px, la cuadrícula es de trazo fino
y continuo, y los textos van siempre en tinta (el color lo lleva la marca que
tienen al lado, no la letra).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QFontMetricsF, QPainter, QPainterPath, QPen

from ..core.notes import hz_to_midi, midi_to_hz, note_name
from ..i18n import tr
from .theme import theme
from .widgets import ThemedWidget


class Legend(ThemedWidget):
    """Leyenda: una marca de color y su nombre en tinta."""

    def __init__(self, items: Sequence[tuple], parent=None) -> None:
        super().__init__(parent)
        self._items = list(items)  # (tono, texto, forma) con forma "line", "dot" o "tick"
        self.setFixedHeight(20)

    def set_items(self, items: Sequence[tuple]) -> None:
        self._items = list(items)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetricsF(theme.font(12, "medium"))
        return QSize(int(sum(fm.horizontalAdvance(t) + 42 for _, t, _ in self._items)), 20)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = theme.font(12, "medium")
        fm = QFontMetricsF(font)
        x = 0.0
        for tone, text, shape in self._items:
            colour = theme.color(tone)
            if shape == "line":
                pen = QPen(colour, 2)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(QPointF(x + 1, 10), QPointF(x + 17, 10))
            elif shape == "tick":
                p.setPen(QPen(colour, 2.5))
                p.drawLine(QPointF(x + 9, 3), QPointF(x + 9, 17))
            elif shape == "zone":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(theme.color(tone, 0.22))
                p.drawRoundedRect(QRectF(x + 1, 4, 16, 12), 3, 3)
            else:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(colour)
                p.drawEllipse(QPointF(x + 9, 10), 4.5, 4.5)
            p.setFont(font)
            p.setPen(theme.color("ink2"))
            w = fm.horizontalAdvance(text)
            p.drawText(QRectF(x + 24, 0, w + 4, 20), Qt.AlignmentFlag.AlignVCenter, text)
            x += w + 42
        p.end()


class DimensionRow(ThemedWidget):
    """Una dimensión de la voz: dónde estoy respecto al objetivo, en una escala con sus extremos."""

    def __init__(self, dimension, parent=None) -> None:
        super().__init__(parent)
        self.d = dimension
        self.setFixedHeight(58)
        self.setMinimumWidth(640)
        tip = "\n".join(
            tr(f"{name}: tú {mine}, objetivo {target}", f"{name} · You: {mine} · Target: {target}")
            for name, mine, target in dimension.rows
        )
        if dimension.note:
            tip += f"\n{dimension.note}"
        self.setToolTip(tip)
        self.setAccessibleName(tr(
            f"{dimension.name}: {dimension.verdict}. Tú {dimension.mine_text}, objetivo {dimension.target_text}.",
            f"{dimension.name}: {dimension.verdict}. You: {dimension.mine_text}. Target: {dimension.target_text}.",
        ))

    def paintEvent(self, event) -> None:
        d = self.d
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        name_w, text_w, score_w = 132.0, 250.0, 64.0
        ink = "ink" if d.reliable else "ink3"
        p.setFont(theme.font(14, "semibold"))
        p.setPen(theme.color(ink))
        p.drawText(QRectF(0, 6, name_w, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, d.name)

        left, right = name_w + 8, w - text_w - score_w - 26
        y = 18.0
        span = right - left
        has_scale = bool(d.low_label)
        if has_scale:
            centre = left + span / 2
            unit = span / 6.0  # la escala abarca de −3 a +3 «diferencias que se oyen»
            track = QPen(theme.color("rule_strong"), 2)
            track.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(track)
            p.drawLine(QPointF(left, y), QPointF(right, y))
            if d.reliable:
                # zona en la que la diferencia ya no se oye (puntuación ≥ 85)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(theme.color("target", 0.2))
                p.drawRoundedRect(QRectF(centre - 0.42 * unit, y - 8, 0.84 * unit, 16), 4, 4)
            p.setPen(QPen(theme.color("target" if d.reliable else "ink3"), 2.5))
            p.drawLine(QPointF(centre, y - 11), QPointF(centre, y + 11))
            if d.reliable:
                off = max(-3.0, min(3.0, d.offset))
                x = centre + off * unit
                p.setPen(QPen(theme.color("sheet"), 2))
                p.setBrush(theme.color("voice"))
                p.drawEllipse(QPointF(x, y), 7, 7)
                if abs(d.offset) > 3.0:  # fuera de escala: una flecha indica que sigue más allá
                    sign = 1 if d.offset > 0 else -1
                    path = QPainterPath()
                    path.moveTo(x + sign * 11, y - 4)
                    path.lineTo(x + sign * 15, y)
                    path.lineTo(x + sign * 11, y + 4)
                    pen = QPen(theme.color("voice"), 2)
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    p.setPen(pen)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPath(path)
            p.setFont(theme.font(11, "regular"))
            p.setPen(theme.color("ink3"))
            p.drawText(QRectF(left, y + 14, span / 2, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, d.low_label)
            p.drawText(QRectF(left + span / 2, y + 14, span / 2, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, d.high_label)
        else:
            # sin extremos (melodía): una barra de parecido
            bar = QRectF(left, y - 3, span, 6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.color("rule"))
            p.drawRoundedRect(bar, 3, 3)
            if d.reliable:
                p.setBrush(theme.color("voice"))
                p.drawRoundedRect(QRectF(left, y - 3, max(6.0, span * d.score / 100.0), 6), 3, 3)

        tx = right + 26
        p.setFont(theme.font(13, "medium"))
        p.setPen(theme.color(ink))
        verdict = d.verdict if d.reliable else tr("Sin medida fiable", "No reliable measurement")
        p.drawText(QRectF(tx, 6, text_w, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, verdict)
        p.setFont(theme.font(12, "regular", tabular=True))
        p.setPen(theme.color("ink3"))
        detail = (getattr(d, "detail", "") or tr(
            f"tú {d.mine_text}, objetivo {d.target_text}",
            f"You: {d.mine_text} · Target: {d.target_text}",
        )) if d.reliable else d.note
        fm = QFontMetricsF(p.font())
        p.drawText(QRectF(tx, 27, text_w + score_w, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, fm.elidedText(detail, Qt.TextElideMode.ElideRight, text_w + score_w))
        if d.reliable:
            p.setFont(theme.font(15, "semibold", tabular=True))
            p.setPen(theme.color("ink"))
            p.drawText(QRectF(w - score_w, 4, score_w, 22), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{d.score:.0f} %")
        p.end()


class RangeStrip(ThemedWidget):
    """Percentiles y mediana de F0 en la escala de notas."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(150)
        self._rows: list = []  # (nombre, tono, p2, p10, mediana, p90, p98)
        self._solfege = True
        self.setMouseTracking(True)

    def set_rows(self, rows: list) -> None:
        self._rows = rows
        if rows:
            self.setAccessibleName(
                "; ".join(
                    tr(
                        f"{name}: mediana {med:.0f} Hz, zona central de {p10:.0f} a {p90:.0f} Hz",
                        f"{name}: median {med:.0f} Hz, central range {p10:.0f} to {p90:.0f} Hz",
                    )
                    for name, _t, _a, p10, med, p90, _b in rows
                )
            )
        self.update()

    def set_solfege(self, solfege: bool) -> None:
        self._solfege = solfege
        self.update()

    def paintEvent(self, event) -> None:
        if not self._rows:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, right, top = 78.0, self.width() - 16.0, 8.0
        bottom = self.height() - 38.0
        lo = min(r[2] for r in self._rows)
        hi = max(r[6] for r in self._rows)
        m_lo = math.floor(hz_to_midi(lo) - 2)
        m_hi = math.ceil(hz_to_midi(hi) + 2)

        def x_of(hz: float) -> float:
            return left + (hz_to_midi(hz) - m_lo) / (m_hi - m_lo) * (right - left)

        # cuadrícula: una línea por cada Do y cada Sol, con nota y hercios
        p.setFont(theme.font(10.5, "regular", tabular=True))
        last_x = -1e9
        for midi in range(int(m_lo), int(m_hi) + 1):
            if midi % 12 not in (0, 4, 7):
                continue
            x = round(left + (midi - m_lo) / (m_hi - m_lo) * (right - left)) + 0.5
            p.setPen(QPen(theme.color("rule_strong" if midi % 12 == 0 else "rule"), 1))
            p.drawLine(QPointF(x, top), QPointF(x, bottom))
            if x - last_x >= 46 and left - 1 <= x <= right - 4:
                hz = midi_to_hz(midi)
                p.setPen(theme.color("ink2" if midi % 12 == 0 else "ink3"))
                p.drawText(QRectF(x - 30, bottom + 4, 60, 14), Qt.AlignmentFlag.AlignCenter, note_name(hz, self._solfege))
                p.setPen(theme.color("ink3"))
                p.drawText(QRectF(x - 30, bottom + 18, 60, 14), Qt.AlignmentFlag.AlignCenter, f"{hz:.0f} Hz")
                last_x = x
        n = len(self._rows)
        slot = (bottom - top) / n
        for i, (name, tone, p2, p10, med, p90, p98) in enumerate(self._rows):
            y = top + slot * (i + 0.5)
            p.setFont(theme.font(13, "medium"))
            p.setPen(theme.color("ink"))
            p.drawText(QRectF(0, y - 10, left - 12, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
            thin = QPen(theme.color(tone, 0.55), 2)
            thin.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(thin)
            p.drawLine(QPointF(x_of(p2), y), QPointF(x_of(p98), y))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.color(tone))
            p.drawRoundedRect(QRectF(x_of(p10), y - 6, x_of(p90) - x_of(p10), 12), 4, 4)
            xm = x_of(med)
            p.setPen(QPen(theme.color("sheet"), 2))
            p.setBrush(theme.color("ink"))
            p.drawEllipse(QPointF(xm, y), 5.5, 5.5)
            p.setFont(theme.font(12, "semibold", tabular=True))
            p.setPen(theme.color("ink"))
            text = f"{med:.0f} Hz"
            tw = QFontMetricsF(p.font()).horizontalAdvance(text)
            tx = min(max(xm - tw / 2, left), right - tw)
            p.drawText(QRectF(tx, y - 27, tw + 2, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        p.end()


class LineChart(ThemedWidget):
    """Líneas sobre un eje común, con cuadrícula fina y lectura al pasar el ratón."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.setMouseTracking(True)
        self._series: list = []  # (tono, nombre, x, y) con NaN donde la línea se corta
        self._x_ticks: list = []  # (valor, texto)
        self._y_ticks: list = []
        self._x_range = (0.0, 1.0)
        self._y_range = (0.0, 1.0)
        self._x_log = False
        self._x_fmt = "{:.1f}"
        self._y_fmt = "{:+.1f}"
        self._zero: Optional[float] = None  # línea de referencia horizontal
        self._hover_x: Optional[float] = None
        self._empty = ""

    def set_empty(self, text: str) -> None:
        self._empty = text
        self._series = []
        self.update()

    def set_data(self, series: list, x_range: tuple, y_range: tuple, x_ticks: list, y_ticks: list,
                 x_log: bool = False, x_fmt: str = "{:.1f}", y_fmt: str = "{:+.1f}", zero: Optional[float] = None) -> None:
        self._series = [(tone, name, np.asarray(x, dtype=float), np.asarray(y, dtype=float)) for tone, name, x, y in series]
        self._x_range, self._y_range = x_range, y_range
        self._x_ticks, self._y_ticks = x_ticks, y_ticks
        self._x_log, self._x_fmt, self._y_fmt, self._zero = x_log, x_fmt, y_fmt, zero
        self._empty = ""
        self.update()

    def _plot(self) -> QRectF:
        return QRectF(46, 8, self.width() - 60, self.height() - 34)

    def _px(self, x: float, plot: QRectF) -> float:
        a, b = self._x_range
        if self._x_log:
            f = (math.log(max(x, 1e-9)) - math.log(a)) / (math.log(b) - math.log(a))
        else:
            f = (x - a) / (b - a)
        return plot.left() + f * plot.width()

    def _py(self, y: float, plot: QRectF) -> float:
        a, b = self._y_range
        return plot.bottom() - (y - a) / (b - a) * plot.height()

    def _x_from_px(self, px: float, plot: QRectF) -> float:
        a, b = self._x_range
        f = (px - plot.left()) / max(1.0, plot.width())
        return math.exp(math.log(a) + f * (math.log(b) - math.log(a))) if self._x_log else a + f * (b - a)

    def mouseMoveEvent(self, event) -> None:
        plot = self._plot()
        px = event.position().x()
        self._hover_x = self._x_from_px(px, plot) if plot.left() <= px <= plot.right() and self._series else None
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover_x = None
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self._plot()
        if not self._series:
            p.setFont(theme.font(13, "regular"))
            p.setPen(theme.color("ink3"))
            p.drawText(QRectF(0, 0, self.width(), self.height()), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._empty)
            p.end()
            return
        tick_font = theme.font(10.5, "regular", tabular=True)
        p.setFont(tick_font)
        for value, text in self._y_ticks:
            y = round(self._py(value, plot)) + 0.5
            p.setPen(QPen(theme.color("rule"), 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(theme.color("ink3"))
            p.drawText(QRectF(0, y - 8, plot.left() - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
        for value, text in self._x_ticks:
            x = round(self._px(value, plot)) + 0.5
            p.setPen(QPen(theme.color("rule"), 1))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            p.setPen(theme.color("ink3"))
            p.drawText(QRectF(x - 30, plot.bottom() + 5, 60, 14), Qt.AlignmentFlag.AlignCenter, text)
        if self._zero is not None:
            y = round(self._py(self._zero, plot)) + 0.5
            p.setPen(QPen(theme.color("rule_strong"), 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        p.save()
        p.setClipRect(plot.adjusted(-1, -2, 1, 2))
        for tone, _name, xs, ys in self._series:
            path = QPainterPath()
            pen_down = False
            for x, y in zip(xs, ys):
                if y != y or x != x:
                    pen_down = False
                    continue
                pt = QPointF(self._px(x, plot), self._py(y, plot))
                if pen_down:
                    path.lineTo(pt)
                else:
                    path.moveTo(pt)
                    pen_down = True
            pen = QPen(theme.color(tone), 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        p.restore()

        if self._hover_x is not None:
            self._paint_hover(p, plot)
        p.end()

    def _paint_hover(self, p: QPainter, plot: QRectF) -> None:
        hx = self._hover_x
        px = self._px(hx, plot)
        p.setPen(QPen(theme.color("ink3"), 1))
        p.drawLine(QPointF(px, plot.top()), QPointF(px, plot.bottom()))
        lines = [self._x_fmt.format(hx)]
        marks = [None]
        for tone, name, xs, ys in self._series:
            if xs.size == 0:
                continue
            i = int(np.argmin(np.abs(xs - hx)))
            if ys[i] == ys[i] and abs(self._px(xs[i], plot) - px) < 14:
                lines.append(f"{name}: {self._y_fmt.format(ys[i])}")
                marks.append(tone)
                p.setPen(QPen(theme.color("sheet"), 2))
                p.setBrush(theme.color(tone))
                p.drawEllipse(QPointF(self._px(xs[i], plot), self._py(ys[i], plot)), 4.5, 4.5)
        font = theme.font(11.5, "medium", tabular=True)
        fm = QFontMetricsF(font)
        w = max(fm.horizontalAdvance(t) for t in lines) + 34
        h = len(lines) * 17 + 10
        x = px + 12 if px + 12 + w < self.width() else px - 12 - w
        box = QRectF(x, plot.top() + 4, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("ink"))
        p.drawRoundedRect(box, 6, 6)
        p.setFont(font)
        for k, (text, tone) in enumerate(zip(lines, marks)):
            y = box.top() + 5 + k * 17
            if tone:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(theme.color(tone))
                p.drawEllipse(QPointF(box.left() + 13, y + 8.5), 4, 4)
            p.setPen(theme.color("paper"))
            p.drawText(QRectF(box.left() + (24 if tone else 10), y, w - 20, 17), Qt.AlignmentFlag.AlignVCenter, text)


class Sparkline(ThemedWidget):
    """Parecido de los últimos intentos: una línea pequeña con el último punto resaltado."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._values: list = []
        self.setFixedHeight(44)
        self.setMinimumWidth(160)

    def set_values(self, values: list) -> None:
        self._values = list(values)[-12:]
        self.setAccessibleName(
            tr("Parecido de los últimos intentos: ", "Similarity on recent attempts: ")
            + ", ".join(f"{v:.0f} %" for v in self._values)
        )
        self.update()

    def paintEvent(self, event) -> None:
        v = self._values
        if len(v) < 2:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width() - 46, self.height() - 12
        lo, hi = min(v), max(v)
        if hi - lo < 10:
            mid = (hi + lo) / 2
            lo, hi = mid - 5, mid + 5
        pts = [QPointF(6 + w * i / (len(v) - 1), 6 + h * (1 - (x - lo) / (hi - lo))) for i, x in enumerate(v)]
        pen = QPen(theme.color("ink3"), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
        p.setPen(QPen(theme.color("sheet"), 2))
        p.setBrush(theme.color("voice"))
        p.drawEllipse(pts[-1], 5, 5)
        p.setFont(theme.font(12, "semibold", tabular=True))
        p.setPen(theme.color("ink"))
        p.drawText(QRectF(pts[-1].x() + 9, pts[-1].y() - 9, 40, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{v[-1]:.0f}")
        p.end()
