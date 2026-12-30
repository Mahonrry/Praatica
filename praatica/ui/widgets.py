"""Piezas de interfaz que se repiten: tarjetas, selector de modo, botones redondos, medidores."""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QEasingCurve, QEvent, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from .icons import paint_icon
from .theme import theme


def label(text: str = "", role: str = "body", wrap: bool = False) -> QLabel:
    """Etiqueta con uno de los estilos de texto del tema."""
    # Nombres de archivos y mensajes de error pueden contener etiquetas de HTML.
    lab = QLabel()
    lab.setTextFormat(Qt.TextFormat.PlainText)
    lab.setText(text)
    lab.setProperty("role", role)
    lab.setWordWrap(wrap)
    if wrap:
        lab.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
    return lab


class Card(QFrame):
    """Hoja de papel sobre la mesa: fondo liso, borde fino, sin sombra."""

    def __init__(self, parent: Optional[QWidget] = None, padding: int = 18) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(padding, padding, padding, padding)
        self.body.setSpacing(12)


def rule() -> QFrame:
    line = QFrame()
    line.setObjectName("rule")
    line.setFixedHeight(1)
    return line


class ThemedWidget(QWidget):
    """Base de los componentes pintados a mano: se repintan al cambiar el tema."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._keyboard_focus = False
        theme.changed.connect(self.update)

    def focusInEvent(self, event) -> None:
        # El anillo de foco solo se enseña a quien navega con el teclado.
        self._keyboard_focus = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
            Qt.FocusReason.ShortcutFocusReason,
        )
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:
        self._keyboard_focus = False
        self.update()
        super().focusOutEvent(event)

    def shows_focus(self) -> bool:
        return self.hasFocus() and self._keyboard_focus


class Combo(QComboBox):
    """Desplegable con la flecha pintada a mano (la hoja de estilo quita la nativa)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        theme.changed.connect(self.update)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        tone = "ink2" if self.isEnabled() else "ink3"
        paint_icon(p, "chevron-down", QRectF(self.width() - 26, self.height() / 2 - 8, 16, 16), theme.color(tone))
        p.end()


class SegmentedControl(ThemedWidget):
    """Selector de opciones excluyentes (los dos modos de la aplicación, por ejemplo)."""

    changed = Signal(int)

    def __init__(self, options: list[str], parent: Optional[QWidget] = None, height: int = 36, font_size: int = 13) -> None:
        super().__init__(parent)
        self._options = options
        self._index = 0
        self._pos = 0.0  # posición animada de la pastilla
        self._hover = -1
        self._font_size = font_size
        self._h = height
        self.setFixedHeight(height)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self.setAccessibleName(" / ".join(options))

    def _widths(self) -> list[float]:
        fm = QFontMetricsF(theme.font(self._font_size, "medium"))
        return [fm.horizontalAdvance(o) + 32 for o in self._options]

    def sizeHint(self) -> QSize:
        return QSize(int(sum(self._widths()) + 6), self._h)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def index(self) -> int:
        return self._index

    def set_index(self, index: int, animate: bool = True, emit: bool = False) -> None:
        index = max(0, min(len(self._options) - 1, index))
        if index == self._index:
            return
        self._index = index
        if animate and self.isVisible():
            self._anim.stop()
            self._anim.setStartValue(self._pos)
            self._anim.setEndValue(float(index))
            self._anim.start()
        else:
            self._pos = float(index)
            self.update()
        if emit:
            self.changed.emit(index)

    def _on_anim(self, value) -> None:
        self._pos = float(value)
        self.update()

    def _rects(self) -> list[QRectF]:
        x, rects = 3.0, []
        for w in self._widths():
            rects.append(QRectF(x, 3, w, self._h - 6))
            x += w
        return rects

    def _hit(self, pos) -> int:
        for i, r in enumerate(self._rects()):
            if r.contains(pos):
                return i
        return -1

    def mousePressEvent(self, event) -> None:
        i = self._hit(event.position())
        if i >= 0:
            self.set_index(i, emit=True)

    def mouseMoveEvent(self, event) -> None:
        h = self._hit(event.position())
        if h != self._hover:
            self._hover = h
            self.update()

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.set_index(self._index - 1, emit=True)
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.set_index(self._index + 1, emit=True)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rects = self._rects()
        outer = QRectF(0.5, 0.5, sum(r.width() for r in rects) + 5, self._h - 1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("rule"))
        p.drawRoundedRect(outer, 10, 10)
        # pastilla animada entre dos posiciones
        lo = int(math.floor(self._pos))
        hi = min(len(rects) - 1, lo + 1)
        t = self._pos - lo
        a, b = rects[lo], rects[hi]
        pill = QRectF(a.x() + (b.x() - a.x()) * t, a.y(), a.width() + (b.width() - a.width()) * t, a.height())
        p.setBrush(theme.color("sheet"))
        p.drawRoundedRect(pill, 8, 8)
        if self.shows_focus():
            p.setPen(QPen(theme.color("target"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(outer.adjusted(1, 1, -1, -1), 9, 9)
        for i, (r, text) in enumerate(zip(rects, self._options)):
            active = i == self._index
            p.setFont(theme.font(self._font_size, "semibold" if active else "medium"))
            p.setPen(theme.color("ink" if active or i == self._hover else "ink2"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
        p.end()


class RoundButton(ThemedWidget):
    """Botón circular con icono: reproducir, detener, grabar."""

    clicked = Signal()

    def __init__(self, icon: str, diameter: int = 40, kind: str = "plain", tooltip: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._icon = icon
        self._kind = kind  # "plain", "solid", "voice", "target"
        self._d = diameter
        self._hover = False
        self._down = False
        self._pulse = 0.0
        self.setFixedSize(diameter + 8, diameter + 8)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        if tooltip:
            self.setToolTip(tooltip)
            self.setAccessibleName(tooltip)

    def set_icon(self, icon: str) -> None:
        if icon != self._icon:
            self._icon = icon
            self.update()

    def set_kind(self, kind: str) -> None:
        if kind != self._kind:
            self._kind = kind
            self.update()

    def set_pulse(self, value: float) -> None:
        """Halo que respira alrededor del botón (0–1); se usa mientras se graba."""
        self._pulse = value
        self.update()

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover = False
        self._down = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._down = True
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        was_down, self._down = self._down, False
        self.update()
        if was_down and self.rect().contains(event.position().toPoint()) and self.isEnabled():
            self.clicked.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.isEnabled():
            self.clicked.emit()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QPointF(self.width() / 2, self.height() / 2)
        r = self._d / 2
        enabled = self.isEnabled()
        if self._kind == "voice":
            fill, fg, border = theme.color("voice"), QColor("#FFFFFF"), None
        elif self._kind == "target":
            fill, fg, border = theme.color("target"), QColor("#FFFFFF"), None
        elif self._kind == "solid":
            fill, fg, border = theme.color("ink"), theme.color("paper"), None
        else:
            fill, fg, border = theme.color("sheet"), theme.color("ink"), theme.color("rule_strong")
        if not enabled:
            fill, fg, border = theme.color("sheet_alt"), theme.color("ink3"), theme.color("rule")
        if self._pulse > 0 and enabled:
            halo = QColor(fill)
            halo.setAlphaF(0.22 * (1.0 - self._pulse))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo)
            p.drawEllipse(c, r + 4 * self._pulse, r + 4 * self._pulse)
        if self._hover and enabled:
            fill = fill.lighter(112) if self._kind != "plain" else theme.color("sheet_alt")
        if self._down:
            r -= 1
        p.setPen(QPen(border, 1) if border else Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawEllipse(c, r, r)
        if self.shows_focus():
            p.setPen(QPen(theme.color("target"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r + 2.5, r + 2.5)
        s = self._d * 0.5
        paint_icon(p, self._icon, QRectF(c.x() - s / 2, c.y() - s / 2, s, s), fg)
        p.end()


class LevelMeter(ThemedWidget):
    """Medidor de nivel del micrófono, de −60 dB a 0 dB, con marca de pico."""

    def __init__(self, parent: Optional[QWidget] = None, height: int = 6) -> None:
        super().__init__(parent)
        self._db = -100.0
        self._peak_db = -100.0
        self._clip = False
        self.setFixedHeight(height)
        self.setMinimumWidth(60)

    def set_level(self, db: float, clipping: bool = False) -> None:
        self._db = db
        # el pico cae despacio para que dé tiempo a verlo
        self._peak_db = max(db, self._peak_db - 0.6)
        self._clip = clipping
        self.update()

    @staticmethod
    def _frac(db: float) -> float:
        return max(0.0, min(1.0, (db + 60.0) / 60.0))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h, w = self.height(), self.width()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("rule"))
        p.drawRoundedRect(QRectF(0, 0, w, h), h / 2, h / 2)
        fill = self._frac(self._db) * w
        if fill > 1:
            p.setBrush(theme.color("bad" if self._clip else "ink2"))
            p.drawRoundedRect(QRectF(0, 0, max(fill, h), h), h / 2, h / 2)
        peak = self._frac(self._peak_db) * w
        if peak > 2:
            p.setBrush(theme.color("ink"))
            p.drawRect(QRectF(min(w - 2, peak - 1), 0, 2, h))
        p.end()


class StatusChip(ThemedWidget):
    """Estado con icono y texto (nunca solo color): «En zona», «Saturando»…"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._text = ""
        self._icon = ""
        self._tone = "ink3"
        self.setFixedHeight(26)

    def set_state(self, text: str, icon: str = "", tone: str = "ink3") -> None:
        if (text, icon, tone) != (self._text, self._icon, self._tone):
            self._text, self._icon, self._tone = text, icon, tone
            self.updateGeometry()
            self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetricsF(theme.font(12, "medium"))
        w = fm.horizontalAdvance(self._text) + (22 if self._icon else 0) + 20
        return QSize(int(w) if self._text else 0, 26)

    def paintEvent(self, event) -> None:
        if not self._text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.sizeHint().width()
        tone = theme.color(self._tone)
        bg = QColor(tone)
        bg.setAlphaF(0.12)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(0, 0, w, 26), 13, 13)
        x = 10.0
        if self._icon:
            paint_icon(p, self._icon, QRectF(x - 1, 5, 16, 16), tone)
            x += 20
        p.setFont(theme.font(12, "medium"))
        p.setPen(tone)
        p.drawText(QRectF(x, 0, w - x - 8, 26), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._text)
        p.end()


class Spinner(ThemedWidget):
    """Arco que gira mientras se analiza, con el avance real como arco de fondo."""

    def __init__(self, parent: Optional[QWidget] = None, size: int = 44) -> None:
        super().__init__(parent)
        self._angle = 0.0
        self._fraction = 0.0
        self.setFixedSize(size, size)

    def set_fraction(self, fraction: float) -> None:
        self._fraction = max(0.0, min(1.0, fraction))
        self.update()

    def advance(self, degrees: float = 8.0) -> None:
        self._angle = (self._angle + degrees) % 360.0
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(4, 4, self.width() - 8, self.height() - 8)
        pen = QPen(theme.color("rule"), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawEllipse(r)
        pen.setColor(theme.color("ink"))
        p.setPen(pen)
        span = max(20.0, 360.0 * self._fraction)
        p.drawArc(r, int((90 - self._angle) * 16), int(-span * 16) if self._fraction > 0 else int(-70 * 16))
        p.end()


class VScroll(QScrollArea):
    """Área con desplazamiento vertical cuyo contenido mide justo lo que ocupa.

    Qt calcula mal la altura de un contenido con textos que hacen salto de
    línea (reserva de más y deja un hueco al final). Aquí la altura se pide al
    propio diseño para el ancho real de la ventana.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._content: Optional[QWidget] = None
        self._fitting = False

    def set_content(self, content: QWidget) -> None:
        self._content = content
        self.setWidget(content)
        content.installEventFilter(self)
        self.fit()

    def fit(self) -> None:
        content = self._content
        if content is None or self._fitting or content.layout() is None:
            return
        self._fitting = True
        try:
            width = self.viewport().width()
            layout = content.layout()
            height = layout.totalHeightForWidth(width) if layout.hasHeightForWidth() else layout.sizeHint().height()
            height = max(height, self.viewport().height())
            if content.width() != width or content.height() != height:
                content.resize(width, height)
        finally:
            self._fitting = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit()

    def eventFilter(self, obj, event) -> bool:
        if obj is self._content and event.type() == QEvent.Type.LayoutRequest:
            QTimer.singleShot(0, self.fit)
        return super().eventFilter(obj, event)


def elide(text: str, font, width: float) -> str:
    """Recorta un texto con puntos suspensivos para que quepa en ``width``."""
    return QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideMiddle, width)


def rounded_path(rect: QRectF, radius: float) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    return path
