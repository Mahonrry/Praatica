"""Iconos dibujados con trazos, en una rejilla de 24 × 24.

Se pintan con QPainter en vez de cargarse de archivos: así toman el color del
tema y se ven nítidos a cualquier escala de pantalla.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def _pen(color: QColor, width: float = 1.8) -> QPen:
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def paint_icon(p: QPainter, name: str, rect: QRectF, color: QColor) -> None:
    """Pinta el icono ``name`` ajustado a ``rect``."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(rect.x(), rect.y())
    p.scale(rect.width() / 24.0, rect.height() / 24.0)
    p.setPen(_pen(color))
    p.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath()

    if name == "mic":
        p.drawRoundedRect(QRectF(9, 3, 6, 11), 3, 3)
        path.moveTo(5.5, 11.5)
        path.cubicTo(5.5, 19.5, 18.5, 19.5, 18.5, 11.5)
        p.drawPath(path)
        p.drawLine(QPointF(12, 17.5), QPointF(12, 21))
        p.drawLine(QPointF(8.5, 21), QPointF(15.5, 21))
    elif name == "play":
        path.moveTo(8, 5.5)
        path.lineTo(18.5, 12)
        path.lineTo(8, 18.5)
        path.closeSubpath()
        p.setBrush(color)
        p.drawPath(path)
    elif name == "stop":
        p.setBrush(color)
        p.drawRoundedRect(QRectF(6.5, 6.5, 11, 11), 2, 2)
    elif name == "record":
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12, 12), 6.5, 6.5)
    elif name == "check":
        path.moveTo(5.5, 12.5)
        path.lineTo(10, 17)
        path.lineTo(18.5, 7.5)
        p.setPen(_pen(color, 2.2))
        p.drawPath(path)
    elif name == "alert":
        path.moveTo(12, 4)
        path.lineTo(21, 19.5)
        path.lineTo(3, 19.5)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(12, 10), QPointF(12, 14))
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12, 16.8), 1.1, 1.1)
    elif name == "info":
        p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
        p.drawLine(QPointF(12, 11), QPointF(12, 16.5))
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12, 7.8), 1.1, 1.1)
    elif name == "sun":
        p.drawEllipse(QPointF(12, 12), 4, 4)
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0), (0.707, 0.707), (-0.707, 0.707), (0.707, -0.707), (-0.707, -0.707)):
            p.drawLine(QPointF(12 + dx * 7, 12 + dy * 7), QPointF(12 + dx * 9, 12 + dy * 9))
    elif name == "moon":
        path.moveTo(19.5, 13.5)
        path.cubicTo(16, 15.5, 9, 13, 10.5, 4.5)
        path.cubicTo(3.5, 6.5, 3, 17, 10.5, 19.5)
        path.cubicTo(14.5, 20.8, 18.5, 18, 19.5, 13.5)
        p.drawPath(path)
    elif name == "upload":
        p.drawLine(QPointF(12, 15.5), QPointF(12, 4.5))
        path.moveTo(7.5, 9)
        path.lineTo(12, 4.5)
        path.lineTo(16.5, 9)
        p.drawPath(path)
        path2 = QPainterPath()
        path2.moveTo(4.5, 15)
        path2.lineTo(4.5, 19.5)
        path2.lineTo(19.5, 19.5)
        path2.lineTo(19.5, 15)
        p.drawPath(path2)
    elif name == "refresh":
        path.moveTo(19, 12)
        path.cubicTo(19, 16.5, 15.5, 19.5, 12, 19.5)
        path.cubicTo(7.5, 19.5, 4.5, 16, 4.5, 12)
        path.cubicTo(4.5, 8, 8, 4.5, 12, 4.5)
        path.cubicTo(14.5, 4.5, 16.5, 5.6, 18, 7.5)
        p.drawPath(path)
        path2 = QPainterPath()
        path2.moveTo(18.5, 3.5)
        path2.lineTo(18.5, 8)
        path2.lineTo(14, 8)
        p.drawPath(path2)
    elif name == "close":
        p.drawLine(QPointF(6.5, 6.5), QPointF(17.5, 17.5))
        p.drawLine(QPointF(17.5, 6.5), QPointF(6.5, 17.5))
    elif name == "chevron-down":
        path.moveTo(6.5, 9.5)
        path.lineTo(12, 15)
        path.lineTo(17.5, 9.5)
        p.drawPath(path)
    elif name == "arrow-up":
        p.drawLine(QPointF(12, 19), QPointF(12, 5.5))
        path.moveTo(6.5, 11)
        path.lineTo(12, 5.5)
        path.lineTo(17.5, 11)
        p.drawPath(path)
    elif name == "arrow-down":
        p.drawLine(QPointF(12, 5), QPointF(12, 18.5))
        path.moveTo(6.5, 13)
        path.lineTo(12, 18.5)
        path.lineTo(17.5, 13)
        p.drawPath(path)
    elif name == "chevron-right":
        path.moveTo(9.5, 6.5)
        path.lineTo(15, 12)
        path.lineTo(9.5, 17.5)
        p.drawPath(path)
    elif name == "target":
        p.drawEllipse(QPointF(12, 12), 8, 8)
        p.drawEllipse(QPointF(12, 12), 3.2, 3.2)
    elif name == "wave":
        for x, h in ((4, 3), (8, 7), (12, 10), (16, 6), (20, 3)):
            p.drawLine(QPointF(x, 12 - h / 2 * 1.4), QPointF(x, 12 + h / 2 * 1.4))
    elif name == "trash":
        p.drawLine(QPointF(5, 7), QPointF(19, 7))
        path.moveTo(7, 7)
        path.lineTo(8, 20)
        path.lineTo(16, 20)
        path.lineTo(17, 7)
        p.drawPath(path)
        path2 = QPainterPath()
        path2.moveTo(9.5, 7)
        path2.lineTo(9.5, 4.5)
        path2.lineTo(14.5, 4.5)
        path2.lineTo(14.5, 7)
        p.drawPath(path2)
    elif name == "ear":
        path.moveTo(7, 10)
        path.cubicTo(7, 3, 17.5, 3, 17.5, 10)
        path.cubicTo(17.5, 14, 14, 14.5, 14, 17.5)
        path.cubicTo(14, 21, 9, 21, 8.5, 18)
        p.drawPath(path)
        path2 = QPainterPath()
        path2.moveTo(10, 10.5)
        path2.cubicTo(10, 7, 14.5, 7, 14.5, 10.5)
        p.drawPath(path2)
    p.restore()


def make_icon(name: str, color: QColor, size: int = 20) -> QIcon:
    """Icono para botones de Qt, nítido en pantallas de alta densidad."""
    scale = 3
    pix = QPixmap(size * scale, size * scale)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    paint_icon(p, name, QRectF(0, 0, size * scale, size * scale), color)
    p.end()
    pix.setDevicePixelRatio(scale)
    return QIcon(pix)
