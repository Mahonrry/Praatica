"""Forma de onda con un tramo seleccionable y cursor de reproducción."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen

from .theme import theme
from .widgets import ThemedWidget

HANDLE = 9.0  # ancho sensible de cada borde de la selección
MAX_SELECTION_S = 60.0
MIN_SELECTION_S = 1.5


def best_window(samples: np.ndarray, sample_rate: int, seconds: float = 30.0) -> tuple[float, float]:
    """El tramo de ``seconds`` con más voz dentro de un audio largo."""
    total = samples.size / sample_rate
    if total <= seconds:
        return 0.0, total
    hop = max(1, int(0.1 * sample_rate))
    n = samples.size // hop
    rms = np.sqrt(np.mean(samples[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    ref = np.percentile(rms, 95) if rms.size else 0.0
    active = (rms > ref * 0.08).astype(np.float64)
    win = int(seconds / 0.1)
    sums = np.convolve(active, np.ones(win), mode="valid")
    start = int(np.argmax(sums)) * 0.1
    return float(start), float(min(total, start + seconds))


class Waveform(ThemedWidget):
    selection_changed = Signal(float, float)  # al soltar el ratón
    seek = Signal(float)  # clic para escuchar desde ahí

    def __init__(self, tone: str = "voice", parent=None) -> None:
        super().__init__(parent)
        self._tone = tone
        self._samples: Optional[np.ndarray] = None
        self._rate = 1
        self._duration = 0.0
        self._env: Optional[np.ndarray] = None  # picos por columna de píxel
        self._env_width = 0
        self._sel = (0.0, 0.0)
        self._selectable = True
        self._playhead: Optional[float] = None
        self._drag = ""  # "", "left", "right", "move"
        self._drag_origin = (0.0, 0.0, 0.0)
        self._moved = False
        self.setMinimumHeight(74)
        self.setMouseTracking(True)

    # ------------------------------------------------------------------ datos

    def set_audio(self, samples: Optional[np.ndarray], sample_rate: int = 1, selection: Optional[tuple] = None) -> None:
        self._samples = samples
        self._rate = max(1, int(sample_rate))
        self._duration = samples.size / self._rate if samples is not None else 0.0
        self._env = None
        self._sel = selection if selection else (0.0, self._duration)
        self._playhead = None
        self.update()

    def set_selectable(self, selectable: bool) -> None:
        self._selectable = selectable
        self.update()

    def selection(self) -> tuple[float, float]:
        return self._sel

    def set_playhead(self, seconds: Optional[float]) -> None:
        if seconds != self._playhead:
            self._playhead = seconds
            self.update()

    @property
    def duration(self) -> float:
        return self._duration

    # ------------------------------------------------------------------ geometría

    def _area(self) -> QRectF:
        return QRectF(1, 2, self.width() - 2, self.height() - 20)

    def _x(self, t: float) -> float:
        a = self._area()
        return a.left() + (t / self._duration if self._duration else 0.0) * a.width()

    def _t(self, x: float) -> float:
        a = self._area()
        return float(np.clip((x - a.left()) / max(1.0, a.width()), 0.0, 1.0)) * self._duration

    def _envelope(self, width: int) -> np.ndarray:
        if self._env is not None and self._env_width == width:
            return self._env
        s = self._samples
        if s is None or s.size == 0 or width <= 0:
            self._env = np.zeros(max(1, width))
        else:
            edges = np.linspace(0, s.size, width + 1).astype(int)
            idx = np.minimum(edges[:-1], s.size - 1)
            # máximo absoluto por columna (reduceat lo hace sin recorrer en Python)
            self._env = np.maximum.reduceat(np.abs(s), idx)
            peak = float(self._env.max())
            if peak > 0:
                self._env = self._env / peak
        self._env_width = width
        return self._env

    # ------------------------------------------------------------------ ratón

    def _zone(self, x: float) -> str:
        if not self._selectable or self._duration <= 0:
            return ""
        x0, x1 = self._x(self._sel[0]), self._x(self._sel[1])
        if abs(x - x0) <= HANDLE:
            return "left"
        if abs(x - x1) <= HANDLE:
            return "right"
        if x0 < x < x1 and (self._sel[1] - self._sel[0]) < self._duration - 0.05:
            return "move"
        return ""

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if not self._drag:
            zone = self._zone(x)
            self.setCursor(
                Qt.CursorShape.SizeHorCursor if zone in ("left", "right") else Qt.CursorShape.OpenHandCursor if zone == "move" else Qt.CursorShape.PointingHandCursor
            )
            return
        self._moved = True
        t = self._t(x)
        a, b = self._sel
        if self._drag == "left":
            a = min(t, b - MIN_SELECTION_S)
            a = max(a, b - MAX_SELECTION_S, 0.0)
        elif self._drag == "right":
            b = max(t, a + MIN_SELECTION_S)
            b = min(b, a + MAX_SELECTION_S, self._duration)
        else:
            t0, a0, b0 = self._drag_origin
            shift = float(np.clip(t - t0, -a0, self._duration - b0))
            a, b = a0 + shift, b0 + shift
        self._sel = (a, b)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._duration <= 0:
            return
        x = event.position().x()
        self._drag = self._zone(x)
        self._moved = False
        self._drag_origin = (self._t(x), self._sel[0], self._sel[1])
        if self._drag == "move":
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        drag, self._drag = self._drag, ""
        if drag and self._moved:
            self.selection_changed.emit(*self._sel)
        elif self._duration > 0:
            self.seek.emit(self._t(event.position().x()))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    # ------------------------------------------------------------------ pintura

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = self._area()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("sheet_alt"))
        p.drawRoundedRect(area, 8, 8)
        if self._samples is None or self._duration <= 0:
            p.end()
            return
        width = int(area.width())
        env = self._envelope(width)
        mid = area.center().y()
        half = area.height() / 2 - 5
        x0, x1 = self._x(self._sel[0]), self._x(self._sel[1])
        full = (self._sel[1] - self._sel[0]) >= self._duration - 0.05
        if not full:
            p.setBrush(theme.color(self._tone, 0.10))
            p.drawRect(QRectF(x0, area.top(), x1 - x0, area.height()))
        strong = QPen(theme.color(self._tone), 1)
        faint = QPen(theme.mix("sheet_alt", "ink3", 0.55), 1)
        for i in range(0, width, 2):
            x = area.left() + i + 0.5
            h = max(1.0, float(env[i]) * half)
            p.setPen(strong if x0 <= x <= x1 else faint)
            p.drawLine(QPointF(x, mid - h), QPointF(x, mid + h))
        if self._selectable and not full or self._selectable and self._duration > MAX_SELECTION_S:
            for x in (x0, x1):
                p.setPen(QPen(theme.color(self._tone), 2))
                p.drawLine(QPointF(x, area.top() + 1), QPointF(x, area.bottom() - 1))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(theme.color(self._tone))
                p.drawRoundedRect(QRectF(x - 3.5, mid - 11, 7, 22), 3.5, 3.5)
        if self._playhead is not None:
            xp = self._x(self._playhead)
            p.setPen(QPen(theme.color("ink"), 1.5))
            p.drawLine(QPointF(xp, area.top()), QPointF(xp, area.bottom()))
        # regla de tiempo
        p.setFont(theme.font(10.5, "regular", tabular=True))
        p.setPen(theme.color("ink3"))
        step = next(s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600) if self._duration / s <= 8)
        t = 0.0
        while t <= self._duration + 1e-6:
            x = self._x(t)
            text = f"{int(t) // 60}:{int(t) % 60:02d}"
            align = Qt.AlignmentFlag.AlignLeft if t == 0 else Qt.AlignmentFlag.AlignHCenter
            rect = QRectF(x if t == 0 else x - 20, area.bottom() + 3, 40, 14)
            if rect.right() <= self.width():
                p.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, text)
            t += step
        p.end()
