"""Carta de vocales: dónde cae cada vocal según sus dos primeros formantes.

Sigue la convención de la fonética: F1 crece hacia abajo (boca más abierta) y
F2 crece hacia la izquierda (lengua más adelante), de modo que la carta
coincide con la posición de la lengua vista de perfil: «i» arriba a la
izquierda, «u» arriba a la derecha, «a» abajo.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QPainter, QPainterPath, QPen

from ..core.live import VOWEL_SPREAD, VOWEL_TARGETS
from ..i18n import tr
from .theme import theme
from .widgets import ThemedWidget

_PAD_L, _PAD_R, _PAD_T, _PAD_B = 54.0, 14.0, 12.0, 34.0


class VowelChart(ThemedWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 220)
        self._scale = 1090.0  # ΔF con la que se colocan las zonas de las vocales
        self._view_scale = 1090.0
        self._zones = True
        self._zone_label = ""
        self._trail: deque = deque(maxlen=36)
        self._segment = 0
        self._active = ""
        self._mine: Optional[np.ndarray] = None  # nubes fijas (comparación)
        self._target: Optional[np.ndarray] = None
        self._range: Optional[tuple] = None  # (f1_min, f1_max, f2_min, f2_max) si es fijo
        self._hover: Optional[QPointF] = None
        self.setMouseTracking(True)

    # ------------------------------------------------------------------ datos

    def set_scale(self, delta_f: float, label: str = "") -> None:
        """Coloca las zonas de las vocales para un tracto con esta ΔF."""
        if delta_f > 0:
            self._scale = float(delta_f)
            self._zone_label = label
            self.update()

    def set_live(self, f1: float, f2: float, vowel: str = "") -> None:
        if self._trail:
            last1, last2, _ = self._trail[-1]
            # un salto grande de un cuadro al siguiente es otra vocal, no un deslizamiento
            if abs(math.log(f1 / last1)) > 0.22 or abs(math.log(f2 / last2)) > 0.22:
                self._segment += 1
        self._trail.append((f1, f2, self._segment))
        self._active = vowel
        self.update()

    def break_trail(self) -> None:
        """El siguiente punto no se une con una línea al anterior (hubo un silencio en medio)."""
        self._segment += 1

    def fade_live(self) -> None:
        """Sin voz: el rastro se va borrando."""
        if self._trail:
            self._trail.popleft()
            if not self._trail:
                self._active = ""
            self.update()

    def clear_live(self) -> None:
        self._trail.clear()
        self._active = ""
        self.update()

    def set_clouds(self, mine: Optional[tuple], target: Optional[tuple]) -> None:
        """Puntos fijos de cada voz, uno por sílaba: (lista F1, lista F2)."""
        self._mine = np.column_stack(mine) if mine and len(mine[0]) else None
        self._target = np.column_stack(target) if target and len(target[0]) else None
        clouds = [c for c in (self._mine, self._target) if c is not None]
        if clouds:
            pts = np.vstack(clouds)
            f1_lo, f1_hi = np.percentile(pts[:, 0], [1, 99])
            f2_lo, f2_hi = np.percentile(pts[:, 1], [1, 99])
            self._range = (f1_lo * 0.82, f1_hi * 1.15, f2_lo * 0.85, f2_hi * 1.12)
        else:
            self._range = None
        self._zones = not clouds
        self.update()

    # ------------------------------------------------------------------ geometría

    def _plot(self) -> QRectF:
        return QRectF(_PAD_L, _PAD_T, self.width() - _PAD_L - _PAD_R, self.height() - _PAD_T - _PAD_B)

    def _limits(self) -> tuple:
        if self._range:
            return self._range
        s = self._view_scale
        return (0.2 * s, 0.95 * s, 0.56 * s, 2.75 * s)

    def _xy(self, f1: float, f2: float, plot: QRectF) -> QPointF:
        f1_lo, f1_hi, f2_lo, f2_hi = self._limits()
        x = plot.left() + (math.log(f2_hi) - math.log(max(f2, 1.0))) / (math.log(f2_hi) - math.log(f2_lo)) * plot.width()
        y = plot.top() + (math.log(max(f1, 1.0)) - math.log(f1_lo)) / (math.log(f1_hi) - math.log(f1_lo)) * plot.height()
        return QPointF(x, y)

    # ------------------------------------------------------------------ pintura

    def paintEvent(self, event) -> None:
        self._view_scale += (self._scale - self._view_scale) * 0.15
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self._plot()
        self._paint_grid(p, plot)
        if self._zones:
            self._paint_zones(p, plot)
        if self._target is not None:
            self._paint_cloud(p, plot, self._target, "target")
        if self._mine is not None:
            self._paint_cloud(p, plot, self._mine, "voice")
        self._paint_live(p, plot)
        p.end()

    def _paint_grid(self, p: QPainter, plot: QRectF) -> None:
        f1_lo, f1_hi, f2_lo, f2_hi = self._limits()
        tick_font = theme.font(10.5, "regular", tabular=True)
        p.setFont(tick_font)
        for f1 in (200, 300, 400, 500, 700, 1000):
            if f1_lo * 1.04 < f1 < f1_hi * 0.97:
                y = round(self._xy(f1, f2_lo, plot).y()) + 0.5
                p.setPen(QPen(theme.color("rule"), 1))
                p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
                p.setPen(theme.color("ink3"))
                p.drawText(QRectF(0, y - 8, _PAD_L - 7, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(f1))
        for f2 in (600, 800, 1000, 1500, 2000, 3000):
            if f2_lo * 1.06 < f2 < f2_hi * 0.95:
                x = round(self._xy(f1_lo, f2, plot).x()) + 0.5
                p.setPen(QPen(theme.color("rule"), 1))
                p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
                p.setPen(theme.color("ink3"))
                p.drawText(QRectF(x - 24, plot.bottom() + 3, 48, 14), Qt.AlignmentFlag.AlignCenter, str(f2))
        p.setPen(QPen(theme.color("rule_strong"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(plot.adjusted(0.5, 0.5, -0.5, -0.5))
        # Qué significa cada eje, en términos de la boca.
        p.setFont(theme.font(10.5, "medium"))
        p.setPen(theme.color("ink3"))
        base = plot.bottom() + 18
        p.drawText(QRectF(plot.left(), base, plot.width() / 2, 14),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, tr("lengua adelante", "tongue forward"))
        p.drawText(QRectF(plot.center().x(), base, plot.width() / 2, 14),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tr("lengua atrás", "tongue back"))
        p.save()
        p.translate(9, plot.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-plot.height() / 2, -7, plot.height() / 2 - 16, 14),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, tr("boca abierta", "mouth open"))
        p.drawText(QRectF(16, -7, plot.height() / 2 - 16, 14),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tr("cerrada", "closed"))
        p.restore()

    def _ellipse_path(self, plot: QRectF, c1: float, c2: float, r1: float, r2: float) -> QPainterPath:
        path = QPainterPath()
        for k in range(49):
            a = 2 * math.pi * k / 48
            pt = self._xy(c1 + r1 * math.sin(a), c2 + r2 * math.cos(a), plot)
            path.lineTo(pt) if k else path.moveTo(pt)
        path.closeSubpath()
        return path

    def _paint_zones(self, p: QPainter, plot: QRectF) -> None:
        s = self._view_scale
        p.save()
        p.setClipRect(plot)
        letter_font = theme.phonetic_font(21, italic=True)
        fm = QFontMetricsF(letter_font)
        tone = "target" if self._zone_label else "ink3"
        for vowel, (t1, t2) in VOWEL_TARGETS.items():
            sd1, sd2 = VOWEL_SPREAD[vowel]
            path = self._ellipse_path(plot, t1 * s, t2 * s, 1.5 * sd1 * s, 1.5 * sd2 * s)
            active = vowel == self._active
            p.setPen(QPen(theme.color(tone, 0.75 if active else 0.4), 1.5 if active else 1))
            p.setBrush(theme.color(tone, 0.14 if active else 0.06))
            p.drawPath(path)
            centre = self._xy(t1 * s, t2 * s, plot)
            p.setFont(letter_font)
            p.setPen(theme.color("ink" if active else "ink3"))
            w = fm.horizontalAdvance(vowel)
            p.drawText(QPointF(centre.x() - w / 2, centre.y() + fm.ascent() / 2 - 3), vowel)
        p.restore()

    def _paint_cloud(self, p: QPainter, plot: QRectF, pts: np.ndarray, tone: str) -> None:
        p.save()
        p.setClipRect(plot)
        # puntos con anillo del color del papel para que se distingan al solaparse
        p.setPen(QPen(theme.color("sheet"), 1.2))
        p.setBrush(theme.color(tone, 0.8))
        for f1, f2 in pts:
            p.drawEllipse(self._xy(f1, f2, plot), 3.6, 3.6)
        if pts.shape[0] >= 8:
            # Elipse que abarca el grueso de los puntos (1.5 desviaciones), en escala logarítmica.
            logs = np.log(pts)
            centre = logs.mean(axis=0)
            cov = np.cov(logs.T)
            vals, vecs = np.linalg.eigh(cov)
            path = QPainterPath()
            for k in range(49):
                a = 2 * math.pi * k / 48
                v = centre + 1.5 * (math.cos(a) * math.sqrt(max(vals[0], 0)) * vecs[:, 0] + math.sin(a) * math.sqrt(max(vals[1], 0)) * vecs[:, 1])
                pt = self._xy(math.exp(v[0]), math.exp(v[1]), plot)
                path.lineTo(pt) if k else path.moveTo(pt)
            path.closeSubpath()
            p.setPen(QPen(theme.color(tone), 2))
            p.setBrush(theme.color(tone, 0.07))
            p.drawPath(path)
        p.restore()

    def _paint_live(self, p: QPainter, plot: QRectF) -> None:
        if not self._trail:
            return
        p.save()
        p.setClipRect(plot.adjusted(-6, -6, 6, 6))
        pts = [self._xy(f1, f2, plot) for f1, f2, _ in self._trail]
        n = len(pts)
        # Estela de cometa: puntos cada vez más pequeños y tenues hacia atrás.
        p.setPen(Qt.PenStyle.NoPen)
        for i, pt in enumerate(pts[:-1]):
            age = (i + 1) / n
            p.setBrush(theme.color("voice", 0.05 + 0.4 * age * age))
            p.drawEllipse(pt, 1.5 + 3.0 * age, 1.5 + 3.0 * age)
        p.setPen(QPen(theme.color("sheet"), 2))
        p.setBrush(theme.color("voice"))
        p.drawEllipse(pts[-1], 6.5, 6.5)
        p.restore()
