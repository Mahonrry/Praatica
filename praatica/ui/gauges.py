"""Medidores del modo En vivo: resonancia, claridad y volumen."""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QPainter, QPen

from ..i18n import tr
from .theme import theme
from .widgets import ThemedWidget

VTL_DARK, VTL_CLEAR = 20.0, 12.0  # extremos de la escala, en cm


class ResonanceGauge(ThemedWidget):
    """Dónde está la resonancia entre «oscura» (tracto largo) y «clara» (tracto corto)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(92)
        self.setMinimumWidth(220)
        self._value = float("nan")  # cm, ya suavizado
        self._shown = float("nan")  # posición animada
        self._target = 0.0
        self._average = 0.0

    def set_value(self, vtl_cm: float) -> None:
        self._value = vtl_cm
        self.update()

    def set_target(self, vtl_cm: float) -> None:
        self._target = vtl_cm
        self.update()

    def set_average(self, vtl_cm: float) -> None:
        """Mediana de la sesión: una marca discreta que no baila con cada vocal."""
        self._average = vtl_cm
        self.update()

    @staticmethod
    def _frac(vtl_cm: float) -> float:
        # escala logarítmica: un mismo porcentaje de cambio ocupa lo mismo en toda la barra
        f = (math.log(VTL_DARK) - math.log(vtl_cm)) / (math.log(VTL_DARK) - math.log(VTL_CLEAR))
        return max(0.0, min(1.0, f))

    def paintEvent(self, event) -> None:
        if self._value == self._value:
            self._shown = self._value if self._shown != self._shown else self._shown + (self._value - self._shown) * 0.2
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        # título y lectura
        p.setFont(theme.font(13, "semibold"))
        p.setPen(theme.color("ink"))
        p.drawText(QRectF(0, 0, w / 2, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, tr("Resonancia", "Resonance"))
        has = self._value == self._value
        value_font = theme.font(13, "semibold", tabular=True)
        p.setFont(value_font)
        text = f"{self._shown:.1f} cm" if has else "—"
        p.setPen(theme.color("ink" if has else "ink3"))
        p.drawText(QRectF(w / 2, 0, w / 2, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)

        left, right, y = 6.0, w - 6.0, 46.0
        span = right - left
        track = QPen(theme.color("rule_strong"), 2)
        track.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(track)
        p.drawLine(QPointF(left, y), QPointF(right, y))
        # marcas cada 2 cm
        p.setFont(theme.font(10.5, "regular", tabular=True))
        for cm in (18, 16, 14):
            x = left + self._frac(cm) * span
            p.setPen(QPen(theme.color("rule_strong"), 1))
            p.drawLine(QPointF(x, y - 4), QPointF(x, y + 4))
            p.setPen(theme.color("ink3"))
            p.drawText(QRectF(x - 20, y + 8, 40, 14), Qt.AlignmentFlag.AlignCenter, str(cm))
        if self._target > 0:
            # zona de «ya coincide»: ±3 % alrededor del objetivo
            x0 = left + self._frac(self._target * 1.03) * span
            x1 = left + self._frac(self._target / 1.03) * span
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.color("target", 0.22))
            p.drawRoundedRect(QRectF(x0, y - 9, x1 - x0, 18), 4, 4)
            xt = left + self._frac(self._target) * span
            p.setPen(QPen(theme.color("target"), 2.5))
            p.drawLine(QPointF(xt, y - 12), QPointF(xt, y + 12))
        if self._average > 0:
            xa = left + self._frac(self._average) * span
            p.setPen(QPen(theme.color("ink2"), 1.5))
            p.drawLine(QPointF(xa, y - 9), QPointF(xa, y - 3))
        if has:
            xv = left + self._frac(self._shown) * span
            p.setPen(QPen(theme.color("sheet"), 2))
            p.setBrush(theme.color("voice"))
            p.drawEllipse(QPointF(xv, y), 7, 7)
        p.setFont(theme.font(11, "medium"))
        p.setPen(theme.color("ink3"))
        p.drawText(QRectF(0, 72, 80, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, tr("oscura", "dark"))
        p.drawText(QRectF(w - 80, 72, 80, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tr("clara", "bright"))
        p.end()


class BarGauge(ThemedWidget):
    """Barra con título y lectura: claridad (dB de armónicos sobre ruido) o volumen."""

    def __init__(self, title: str, low: float, high: float, unit: str = "dB", parent=None) -> None:
        super().__init__(parent)
        self._title, self._low, self._high, self._unit = title, low, high, unit
        self._value = float("nan")
        self._shown = low
        self._peak = low
        self._alert = False
        self._note = ""
        self.setFixedHeight(44)
        self.setMinimumWidth(200)

    def set_value(self, value: float, alert: bool = False, note: str = "") -> None:
        self._value = value
        self._alert = alert
        self._note = note
        self.update()

    def paintEvent(self, event) -> None:
        has = self._value == self._value
        target = self._value if has else self._low
        self._shown += (target - self._shown) * 0.3
        self._peak = max(self._shown, self._peak - (self._high - self._low) * 0.006)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        p.setFont(theme.font(13, "semibold"))
        p.setPen(theme.color("ink"))
        p.drawText(QRectF(0, 0, w / 2, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._title)
        p.setFont(theme.font(13, "semibold", tabular=True))
        if self._note:
            p.setPen(theme.color("bad" if self._alert else "ink2"))
            text = self._note
        else:
            p.setPen(theme.color("ink" if has else "ink3"))
            text = f"{self._value:.0f} {self._unit}" if has else "—"
        p.drawText(QRectF(w / 2, 0, w / 2, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
        bar = QRectF(0, 30, w, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("rule"))
        p.drawRoundedRect(bar, 3, 3)
        frac = max(0.0, min(1.0, (self._shown - self._low) / (self._high - self._low)))
        if frac > 0.01:
            p.setBrush(theme.color("bad" if self._alert else "ink2"))
            p.drawRoundedRect(QRectF(0, 30, max(6.0, frac * w), 6), 3, 3)
        peak = max(0.0, min(1.0, (self._peak - self._low) / (self._high - self._low)))
        if peak > 0.02:
            p.setBrush(theme.color("ink"))
            p.drawRect(QRectF(min(w - 2, peak * w - 1), 28, 2, 10))
        p.end()
