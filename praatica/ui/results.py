"""Panel de resultados de la comparación: parecido, plan de práctica y gráficas."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ..i18n import tr
from ..core.compare import Comparison
from ..core.profile import VoiceProfile
from .charts import DimensionRow, Legend, LineChart, RangeStrip, Sparkline
from .icons import paint_icon
from .theme import theme
from .vowel_chart import VowelChart
from .widgets import Card, ThemedWidget, label, rule


def _lead_html(text: str) -> str:
    """Pone en negrita la primera frase de un paso («Encuentra la nota.»)."""
    head, sep, tail = text.partition(". ")
    if not sep or len(head) > 34:
        return text
    return f"<span style=\"{theme.css_font('semibold')} color:{theme.p.ink};\">{head}.</span> {tail}"


class IconLine(QWidget):
    """Una línea de texto con un icono delante (avisos, cosas ya conseguidas)."""

    def __init__(self, icon: str, text: str, tone: str = "ink2", role: str = "body") -> None:
        super().__init__()
        self._icon, self._tone = icon, tone
        lay = QHBoxLayout(self)
        lay.setContentsMargins(26, 0, 0, 0)
        self._label = label(text, role, wrap=True)
        lay.addWidget(self._label)
        theme.changed.connect(self.update)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        paint_icon(p, self._icon, QRectF(0, 1, 18, 18), theme.color(self._tone))
        p.end()


class NumberBadge(ThemedWidget):
    def __init__(self, number: int) -> None:
        super().__init__()
        self._n = number
        self.setFixedSize(26, 26)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.color("ink"))
        p.drawEllipse(QRectF(1, 1, 24, 24))
        p.setFont(theme.font(13, "semibold"))
        p.setPen(theme.color("paper"))
        p.drawText(QRectF(1, 1, 24, 24), Qt.AlignmentFlag.AlignCenter, str(self._n))
        p.end()


class AdviceItem(QWidget):
    """Un consejo del plan: qué pasa, y los ejercicios al desplegarlo."""

    def __init__(self, number: int, advice, expanded: bool) -> None:
        super().__init__()
        self._advice = advice
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        row.addWidget(NumberBadge(number), 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        title = label(advice.title, "heading")
        head.addWidget(title)
        head.addStretch(1)
        self._toggle = QPushButton()
        self._toggle.setProperty("kind", "quiet")
        self._toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle.clicked.connect(lambda: self.set_expanded(not self._body.isVisible()))
        head.addWidget(self._toggle)
        col.addLayout(head)
        col.addWidget(label(advice.summary, "body", wrap=True))

        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 4, 0, 2)
        body.setSpacing(7)
        self._steps = []
        for step in advice.steps:
            lab = label("", "body", wrap=True)
            lab.setTextFormat(Qt.TextFormat.RichText)
            self._steps.append((lab, step))
            body.addWidget(lab)
        if advice.live_tip:
            tip = tr(
                "En vivo: " + advice.live_tip[0].lower() + advice.live_tip[1:],
                "Live practice: " + advice.live_tip,
            )
            body.addWidget(IconLine("mic", tip, "ink3", "muted"))
        if advice.caution:
            body.addWidget(IconLine("alert", advice.caution, "warn", "warn"))
        col.addWidget(self._body)
        row.addLayout(col, 1)
        theme.changed.connect(self._retint)
        self._retint()
        self.set_expanded(expanded)

    def _retint(self) -> None:
        for lab, step in self._steps:
            lab.setText(_lead_html(step))

    def set_expanded(self, expanded: bool) -> None:
        self._body.setVisible(expanded)
        self._toggle.setText(tr("Ocultar ejercicios", "Hide exercises") if expanded else tr("Ver ejercicios", "Show exercises"))


class Hero(ThemedWidget):
    """El parecido global, en grande."""

    def __init__(self) -> None:
        super().__init__()
        self._value = 0.0
        self.setFixedHeight(84)
        self.setMinimumWidth(200)

    def set_value(self, value: float) -> None:
        self._value = value
        self.setAccessibleName(tr(
            f"Parecido global: {value:.0f} por ciento",
            f"Overall similarity: {value:.0f} percent",
        ))
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        font = theme.font(72, "semibold")
        p.setFont(font)
        p.setPen(theme.color("ink"))
        text = f"{self._value:.0f}"
        w = p.fontMetrics().horizontalAdvance(text)
        p.drawText(QRectF(0, 0, w + 4, 84), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        p.setFont(theme.font(28, "medium"))
        p.setPen(theme.color("ink2"))
        p.drawText(QRectF(w + 8, 22, 60, 50), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "%")
        p.end()


def _smooth(values: np.ndarray, n: int = 3) -> np.ndarray:
    return np.convolve(values, np.ones(n) / n, mode="same") if values.size >= n else values


def _tidy_contour(values: np.ndarray, step_s: float = 0.01) -> np.ndarray:
    """Curva de tono para dibujar: sin picos sueltos y con los huecos cortos unidos.

    Los cálculos usan la curva original; esto es solo para que el dibujo se
    lea como una melodía y no como un sismógrafo.
    """
    y = np.array(values, dtype=float)
    n = y.size
    if n < 7:
        return y
    voiced = ~np.isnan(y)
    idx = np.flatnonzero(voiced)
    if idx.size < 5:
        return y
    # 1) mediana de 7 cuadros sobre los tramos con voz (quita saltos de un par de cuadros)
    med = y.copy()
    for i in idx:
        window = y[max(0, i - 3) : i + 4]
        window = window[~np.isnan(window)]
        med[i] = np.median(window)
    # 2) une los huecos de menos de 0.12 s (consonantes sordas) interpolando
    out = med.copy()
    max_gap = int(0.12 / step_s)
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap and abs(med[b] - med[a]) < 4.0:
            out[a + 1 : b] = np.interp(np.arange(a + 1, b), [a, b], [med[a], med[b]])
    # 3) media móvil corta
    filled = ~np.isnan(out)
    kernel = np.ones(5) / 5.0
    num = np.convolve(np.where(filled, out, 0.0), kernel, mode="same")
    den = np.convolve(filled.astype(float), kernel, mode="same")
    smooth = np.where(filled & (den > 0), num / np.maximum(den, 1e-9), np.nan)
    # 4) un tramo de menos de 50 ms aislado no es melodía
    run_start = None
    for i in range(n + 1):
        on = i < n and not np.isnan(smooth[i])
        if on and run_start is None:
            run_start = i
        elif not on and run_start is not None:
            if i - run_start < 5:
                smooth[run_start:i] = np.nan
            run_start = None
    return smooth


class ResultsPanel(QWidget):
    """Todo lo que se muestra cuando ya hay comparación."""

    train_requested = Signal()
    identity_requested = Signal()  # «Medir también la identidad»

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._solfege = True
        self._range_strip: Optional[RangeStrip] = None
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(0, 0, 0, 0)
        self.root.setSpacing(16)

    def set_solfege(self, solfege: bool) -> None:
        self._solfege = solfege
        if self._range_strip is not None:
            self._range_strip.set_solfege(solfege)

    def clear(self) -> None:
        while self.root.count():
            item = self.root.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                _clear_layout(item.layout())
        self._range_strip = None

    def show_comparison(self, c: Comparison, mine: VoiceProfile, target: VoiceProfile, history: list) -> None:
        self.clear()
        if c.warnings:
            box = Card(padding=14)
            box.body.setSpacing(6)
            for note in c.warnings:
                box.body.addWidget(IconLine("alert", note, "warn", "body"))
            self.root.addWidget(box)

        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(self._hero_card(c, history), 0)
        top.addWidget(self._plan_card(c), 1)
        self.root.addLayout(top)
        self.root.addWidget(self._dimensions_card(c))

        grid = QGridLayout()
        grid.setSpacing(16)
        grid.addWidget(self._pitch_card(c, mine, target), 0, 0)
        grid.addWidget(self._melody_card(c, mine, target), 0, 1)
        grid.addWidget(self._timbre_card(c, mine, target), 1, 0)
        grid.addWidget(self._vowel_card(c, mine, target), 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.root.addLayout(grid)
        self.root.addWidget(self._table_card(c))

    def show_imitation(self, c: Comparison, mine, target, history: list) -> None:
        """Resultado del modo Imitar: el parecido, qué practicar, cada dimensión y las dos curvas."""
        from ..core.imitation import level_contour, pitch_contour

        self.clear()
        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(
            self._hero_card(
                c,
                history,
                tr("Parecido con el sonido", "Sound similarity"),
                tr(
                    "Es una guía: compara tono (valiendo otra octava), forma de la melodía y del volumen, "
                    "duración y brillo. "
                    "Lo que está más lejos cuenta más.",
                    "This guide compares pitch (allowing for octave shifts), melody and volume contours, "
                    "duration and brightness. Larger differences count more.",
                ),
            ),
            0,
        )
        top.addWidget(self._plan_card(c), 1)
        self.root.addLayout(top)
        self.root.addWidget(self._dimensions_card(c, tr(
            "Tu imitación frente al sonido",
            "Your imitation and the sound",
        )))
        grid = QGridLayout()
        grid.setSpacing(16)
        x = np.linspace(0.0, 100.0, 60)
        a, b = pitch_contour(target), pitch_contour(mine)
        chart = LineChart()
        if a is not None and b is not None:
            card = self._chart_card(
                tr("Melodía", "Melody"),
                tr(
                    "Cómo sube y baja el tono respecto a la mediana de cada sonido.",
                    "How pitch rises and falls relative to each sound’s median pitch.",
                ),
                [("voice", tr("Tú", "You"), "line"), ("target", tr("Sonido", "Sound"), "line")],
            )
            span = float(max(3.0, np.max(np.abs(np.concatenate((a, b)))) * 1.15))
            step = 1 if span <= 4 else 2 if span <= 8 else 4
            ticks = [(v, f"{v:+d}" if v else "0") for v in range(-int(span // step) * step, int(span // step) * step + 1, step)]
            chart.set_data(
                [("target", tr("Sonido", "Sound"), x, a), ("voice", tr("Tú", "You"), x, b)],
                (0.0, 100.0),
                (-span, span),
                [(v, f"{v:.0f} %") for v in (0, 25, 50, 75, 100)],
                ticks,
                x_fmt="{:.0f} %",
                y_fmt="{:+.1f} st",
                zero=0.0,
            )
        else:
            card = self._chart_card(
                tr("Melodía", "Melody"),
                tr(
                    "Uno de los dos sonidos casi no tiene tono: aquí no hay melodía que comparar.",
                    "One sound has too little pitch to compare melodies.",
                ),
            )
        card.body.addWidget(chart, 1)
        grid.addWidget(card, 0, 0)
        level = self._chart_card(
            tr("Volumen", "Volume"),
            tr("Cómo arranca, crece y se apaga cada sonido.", "How each sound starts, builds and fades."),
            [("voice", tr("Tú", "You"), "line"), ("target", tr("Sonido", "Sound"), "line")],
        )
        vol = LineChart()
        vol.set_data(
            [
                ("target", tr("Sonido", "Sound"), x, level_contour(target)),
                ("voice", tr("Tú", "You"), x, level_contour(mine)),
            ],
            (0.0, 100.0),
            (-30.0, 0.0),
            [(v, f"{v:.0f} %") for v in (0, 25, 50, 75, 100)],
            [(v, f"{v}") for v in (-30, -20, -10, 0)],
            x_fmt="{:.0f} %",
            y_fmt="{:.0f} dB",
        )
        level.body.addWidget(vol, 1)
        grid.addWidget(level, 0, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.root.addLayout(grid)

    # ------------------------------------------------------------------ tarjetas

    def _hero_card(
        self,
        c: Comparison,
        history: list,
        title: str = tr("Parecido con la voz objetivo", "Target voice similarity"),
        footer: str = "",
    ) -> Card:
        card = Card(padding=20)
        card.setFixedWidth(300)
        card.body.setSpacing(8)
        card.body.addWidget(label(title, "strong"))
        hero = Hero()
        hero.set_value(c.overall)
        card.body.addWidget(hero)
        if c.matched:
            names = [n.lower() for n in c.matched]
            listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + tr(" y ", " and ") + names[-1]
            verb = tr("Ya coincide", "Already matching") if len(names) == 1 else tr("Ya coinciden", "Already matching")
            card.body.addWidget(IconLine("check", f"{verb}: {listed}.", "good", "body"))
        else:
            card.body.addWidget(label(tr(
                "Todavía no coincide ninguna dimensión: es lo normal al empezar.",
                "No matches yet. That’s normal when you’re starting out.",
            ), "body", wrap=True))
        if c.limited:
            card.body.addWidget(label(c.limited, "muted", wrap=True))
        card.body.addSpacing(6)
        train = QPushButton(tr("Practicar en vivo con este objetivo", "Practice live with this target"))
        train.setProperty("kind", "primary")
        train.setCursor(Qt.CursorShape.PointingHandCursor)
        train.setToolTip(tr(
            "Abre el modo En vivo con la franja de tono y la resonancia de esta voz como objetivo.",
            "Open Live mode with this voice’s pitch range and resonance as your targets.",
        ))
        train.clicked.connect(self.train_requested.emit)
        card.body.addWidget(train)
        if len(history) >= 2:
            card.body.addSpacing(10)
            card.body.addWidget(label(tr(
                "Tus últimos intentos con esta voz",
                "Recent attempts with this voice",
            ), "muted"))
            spark = Sparkline()
            spark.set_values(history)
            card.body.addWidget(spark)
        card.body.addStretch(1)
        card.body.addWidget(
            label(
                footer
                or tr(
                    "Índice orientativo de las medidas disponibles. Las mayores diferencias pesan más. "
                    "Compara la misma frase con el mismo micrófono y volumen. El porcentaje no predice qué "
                    "oirá otra persona.",
                    "This score summarizes the available measures. Larger differences count more. Compare "
                    "the same sentence using the same mic and volume. The percentage can’t predict what "
                    "someone else will hear.",
                ),
                "muted",
                wrap=True,
            )
        )
        return card

    def _plan_card(self, c: Comparison) -> Card:
        card = Card(padding=20)
        card.body.setSpacing(14)
        card.body.addWidget(label(tr("Qué practicar primero", "What to practice first"), "title"))
        if not c.advice:
            card.body.addWidget(
                label(tr(
                    "Tu voz ya está muy cerca de la voz objetivo en todo lo que puedo medir. Sigue "
                    "practicando para que salga sola.",
                    "You’re close to the target on every measure available. Keep practicing until it feels natural.",
                ), "body", wrap=True)
            )
        for i, advice in enumerate(c.advice[:4]):
            if i:
                card.body.addWidget(rule())
            card.body.addWidget(AdviceItem(i + 1, advice, expanded=(i == 0)))
        card.body.addStretch(1)
        return card

    def _dimensions_card(
        self, c: Comparison, title: str = tr("Tu voz frente al objetivo", "Your voice and the target")
    ) -> Card:
        card = Card(padding=20)
        card.body.setSpacing(4)
        head = QHBoxLayout()
        head.addWidget(label(title, "title"))
        head.addStretch(1)
        head.addWidget(Legend(
            [
                ("voice", tr("Tú", "You"), "dot"),
                ("target", tr("Objetivo", "Target"), "tick"),
                ("target", tr("Zona de parecido", "Match zone"), "zone"),
            ],
        ))
        card.body.addLayout(head)
        caption = label(tr("parecido", "similarity"), "muted")
        caption.setAlignment(Qt.AlignmentFlag.AlignRight)
        card.body.addWidget(caption)
        for i, d in enumerate(c.dimensions):
            if i:
                card.body.addWidget(rule())
            card.body.addWidget(DimensionRow(d))
            if d.missing == "huella":
                card.body.addWidget(self._identity_offer())
        return card

    def _identity_offer(self) -> QWidget:
        """Sin el medidor de identidad: qué aporta y el botón para tenerlo."""
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 8)
        row.setSpacing(12)
        text = label(
            tr(
                "El modelo compara huellas acústicas de las grabaciones. La similitud depende también del micrófono "
                "y no acredita la identidad de una persona.",
                "The model compares voiceprints from the recordings. The mic also affects similarity. The "
                "result can’t verify a person’s identity.",
            ),
            "muted",
            wrap=True,
        )
        row.addWidget(text, 1)
        button = QPushButton(tr("Medir también la identidad", "Compare identity too"))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(self.identity_requested.emit)
        row.addWidget(button, 0)
        return box

    def _chart_card(self, title: str, takeaway: str, legend: Optional[list] = None) -> Card:
        card = Card(padding=18)
        card.body.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(label(title, "heading"))
        head.addStretch(1)
        if legend:
            head.addWidget(Legend(legend))
        card.body.addLayout(head)
        card.body.addWidget(label(takeaway, "body", wrap=True))
        return card

    def _pitch_card(self, c: Comparison, mine: VoiceProfile, target: VoiceProfile) -> Card:
        d = c.dimension("tono")
        st = 12.0 * math.log2(mine.f0_median_hz / target.f0_median_hz)
        if abs(st) < 0.5:
            takeaway = tr(
                "Las medianas del tono difieren en menos de medio semitono.",
                "The median pitches differ by less than half a semitone.",
            )
        else:
            takeaway = tr(
                f"La mediana de tu tono está {abs(st):.1f} semitonos por {'encima' if st > 0 else 'debajo'} "
                f"del objetivo.",
                f"Your median pitch is {abs(st):.1f} semitones {'above' if st > 0 else 'below'} the target.",
            )
        card = self._chart_card(tr("Tono", "Pitch"), takeaway)
        strip = RangeStrip()
        strip.set_solfege(self._solfege)
        strip.set_rows(
            [
                (tr("Tú", "You"), "voice", mine.f0_min_hz, mine.f0_p10_hz, mine.f0_median_hz, mine.f0_p90_hz, mine.f0_max_hz),
                (tr("Objetivo", "Target"), "target", target.f0_min_hz, target.f0_p10_hz, target.f0_median_hz, target.f0_p90_hz, target.f0_max_hz),
            ]
        )
        self._range_strip = strip
        card.body.addWidget(strip, 1)
        card.body.addWidget(label(tr(
            "El punto marca la mediana. La barra cubre el 80 % central de los tonos detectados (P10–P90). "
            "Muestra la variación de esta toma, no el margen de error.",
            "The dot marks the median. The bar covers the middle 80% of detected pitches (P10–P90). It "
            "shows pitch variation in this take. It isn’t a margin of error.",
        ), "muted", wrap=True))
        return card

    def _melody_card(self, c: Comparison, mine: VoiceProfile, target: VoiceProfile) -> Card:
        chart = LineChart()
        m = c.melody
        d = c.dimension("melodia")
        trusted = d is None or d.reliable  # con fondo claro la melodía no se compara punto por punto
        if m is not None and m.same_phrase and trusted:
            shape = max(0.0, m.correlation) * 100
            card = self._chart_card(
                tr("Melodía de la frase", "Sentence melody"),
                tr(
                    f"La forma de tu melodía se parece un {shape:.0f} % a la del objetivo.",
                    f"Your melody’s shape is {shape:.0f}% similar to the target’s.",
                ),
                [("voice", tr("Tú", "You"), "line"), ("target", tr("Objetivo", "Target"), "line")],
            )
            t = np.asarray(m.times_s, dtype=float)
            a = np.array([np.nan if v is None else v for v in m.target_st], dtype=float)
            b = np.array([np.nan if v is None else v for v in m.mine_st], dtype=float)
            t = t - t[0]
            a, b = _tidy_contour(a), _tidy_contour(b)
            both = np.concatenate((a[~np.isnan(a)], b[~np.isnan(b)]))
            span = float(max(4.0, np.percentile(np.abs(both), 99) * 1.15)) if both.size else 6.0
            step = 2 if span <= 6 else 4 if span <= 12 else 6
            y_ticks = [(v, f"{v:+d}" if v else "0") for v in range(-int(span // step) * step, int(span // step) * step + 1, step)]
            chart.set_data(
                [("target", tr("Objetivo", "Target"), t, a), ("voice", tr("Tú", "You"), t, b)],
                (0.0, float(t[-1])),
                (-span, span),
                _time_ticks(float(t[-1])),
                y_ticks,
                x_fmt="{:.1f} s",
                y_fmt="{:+.1f} st",
                zero=0.0,
            )
            note = tr(
                "Semitonos respecto a la mediana de cada voz. Tu curva está ajustada al ritmo del objetivo.",
                "Semitones relative to each voice’s median pitch. Your line is aligned to the target’s timing.",
            )
        else:
            card = self._chart_card(
                tr("Melodía", "Melody"),
                tr("Así se mueve el tono en cada grabación. ", "Here’s how pitch changes in each recording. ")
                + (
                    tr(
                        "Para comparar la melodía punto por punto, graba la misma frase que el objetivo.",
                        "Record the same sentence as the target to compare melodies point by point.",
                    )
                    if trusted
                    else tr(
                        "Para comparar la melodía punto por punto hace falta que las dos grabaciones estén limpias.",
                        "Both recordings need clear audio to compare melodies point by point.",
                    )
                ),
                [("voice", tr("Tú", "You"), "line"), ("target", tr("Objetivo", "Target"), "line")],
            )
            ref = target.f0_median_hz
            series, t_max, values = [], 0.0, []
            for tone, name, prof in (("target", tr("Objetivo", "Target"), target), ("voice", tr("Tú", "You"), mine)):
                t = np.asarray(prof.times_s, dtype=float)
                f = prof.f0_array()
                voiced = np.flatnonzero(~np.isnan(f))
                if voiced.size == 0:
                    continue
                t = t - t[voiced[0]]
                st = _tidy_contour(12.0 * np.log2(f / ref))
                series.append((tone, name, t, st))
                t_max = max(t_max, float(t[voiced[-1]]))
                values.append(st[~np.isnan(st)])
            allv = np.concatenate(values) if values else np.array([0.0])
            lo, hi = float(np.percentile(allv, 1)) - 1.5, float(np.percentile(allv, 99)) + 1.5
            step = 4 if hi - lo <= 24 else 6
            y_ticks = [(v, f"{v:+d}" if v else "0") for v in range(int(math.ceil(lo / step)) * step, int(hi) + 1, step)]
            chart.set_data(series, (0.0, max(1.0, t_max)), (lo, hi), _time_ticks(t_max), y_ticks, x_fmt="{:.1f} s", y_fmt="{:+.1f} st", zero=0.0)
            note = tr(
                "Semitonos respecto a la mediana del tono de la voz objetivo.",
                "Semitones relative to the target voice’s median pitch.",
            )
        chart.setAccessibleName(tr(
            "Curvas de tono de las dos grabaciones a lo largo del tiempo.",
            "Pitch contours of both recordings over time.",
        ))
        card.body.addWidget(chart, 1)
        card.body.addWidget(label(note, "muted", wrap=True))
        return card

    def _timbre_card(self, c: Comparison, mine: VoiceProfile, target: VoiceProfile) -> Card:
        d = c.dimension("brillo")
        if d is not None and not d.reliable and tr("fondo", "background") in d.note:
            takeaway = d.note + tr(
                " Su timbre se mezcla con el de la voz, así que no se puede comparar bien.",
                " It blends with the voice, making it hard to compare timbre.",
            )
        elif d is None or not d.reliable:
            takeaway = tr(
                "Las dos grabaciones no tienen la misma calidad de audio, así que su timbre no se puede "
                "comparar bien.",
                "The recordings differ in audio quality, so it’s hard to compare timbre.",
            )
        elif d.verdict == tr("Igual", "Same"):
            takeaway = tr(
                "Tu timbre reparte la energía entre graves y agudos igual que el del objetivo.",
                "Your voice has the same balance of high and low frequencies as the target.",
            )
        else:
            takeaway = tr(
                f"Tu timbre es {d.verdict.lower()} que el del objetivo.",
                f"Your voice sounds {d.verdict.lower()} than the target.",
            )
        card = self._chart_card(
            tr("Timbre", "Timbre"),
            takeaway,
            [("voice", tr("Tú", "You"), "line"), ("target", tr("Objetivo", "Target"), "line")],
        )
        chart = LineChart()
        top_hz = min(8000.0, mine.bandwidth_hz, target.bandwidth_hz)
        series, values = [], []
        for tone, name, prof in (("target", tr("Objetivo", "Target"), target), ("voice", tr("Tú", "You"), mine)):
            f = np.asarray(prof.ltas_freq_hz, dtype=float)
            db = _smooth(np.asarray(prof.ltas_db, dtype=float))
            keep = (f >= 100.0) & (f <= max(1000.0, top_hz) - 150.0)  # el último tramo es borde del análisis
            series.append((tone, name, f[keep], db[keep]))
            values.append(db[keep])
        allv = np.concatenate(values) if values else np.array([0.0])
        lo = max(-70.0, float(np.percentile(allv, 2)) - 4.0)
        hi = float(allv.max()) + 4.0
        y_ticks = [(v, f"{v:+d}" if v else "0") for v in range(int(math.ceil(lo / 10)) * 10, int(hi) + 1, 10)]
        x_ticks = [(v, t) for v, t in ((100, "100"), (200, "200"), (500, "500"), (1000, "1 k"), (2000, "2 k"), (4000, "4 k"), (8000, "8 k")) if v <= max(1000.0, top_hz)]
        chart.set_data(series, (100.0, max(1000.0, top_hz)), (lo, hi), x_ticks, y_ticks, x_log=True, x_fmt="{:.0f} Hz", y_fmt="{:+.0f} dB", zero=None)
        chart.setAccessibleName(tr(
            "Espectro medio de las dos voces, de 100 a 8000 hercios.",
            "Average spectrum of both voices from 100 to 8,000 hertz.",
        ))
        card.body.addWidget(chart, 1)
        card.body.addWidget(
            label(tr(
                "Energía media por frecuencia (Hz), en dB respecto al nivel medio de cada voz. Depende del "
                "micrófono: compara grabaciones hechas con el mismo.",
                "Average energy by frequency (Hz), in dB relative to each voice’s average level. Use the "
                "same mic for both recordings because it affects the result.",
            ), "muted", wrap=True)
        )
        return card

    def _vowel_card(self, c: Comparison, mine: VoiceProfile, target: VoiceProfile) -> Card:
        d = c.dimension("vocales")
        if d is not None and not d.reliable and tr("fondo", "background") in d.note:
            takeaway = d.note + tr(
                " Así no puedo situar bien las vocales.",
                " This makes it hard to locate the vowels.",
            )
        elif d is None or not d.reliable:
            takeaway = tr(
                "Hacen falta frases más largas para comparar bien las vocales.",
                "Use longer sentences for a reliable vowel comparison.",
            )
        elif d.verdict == tr("Igual", "Same"):
            takeaway = tr(
                "Tus vocales ocupan un espacio parecido al de la voz objetivo.",
                "Your vowel space is similar to the target’s.",
            )
        elif d.offset < 0:
            takeaway = tr(
                "Tus vocales se parecen más entre sí que las del objetivo: su mancha es más pequeña.",
                "Your vowels are closer together than the target’s. They form a smaller cluster.",
            )
        else:
            takeaway = tr(
                "Marcas las vocales más que el objetivo: tu mancha es más grande.",
                "Your vowels are more distinct than the target’s. They form a larger cluster.",
            )
        card = self._chart_card(
            tr("Vocales", "Vowels"),
            takeaway,
            [("voice", tr("Tú", "You"), "dot"), ("target", tr("Objetivo", "Target"), "dot")],
        )
        chart = VowelChart()
        chart.setMinimumHeight(250)
        chart.set_clouds((mine.vowel_f1, mine.vowel_f2), (target.vowel_f1, target.vowel_f2))
        chart.setAccessibleName(tr(
            "Primer y segundo formante de cada sílaba, para las dos voces.",
            "First and second formants of each syllable for both voices.",
        ))
        card.body.addWidget(chart, 1)
        card.body.addWidget(
            label(tr(
                "Cada punto es una sílaba (F1 en vertical y F2 en horizontal, en Hz). Si tu mancha está "
                "desplazada respecto a la azul, la diferencia es de resonancia.",
                "Each dot represents a syllable. F1 is vertical and F2 is horizontal, both in Hz. A shift "
                "from the blue cluster indicates a difference in resonance.",
            ), "muted", wrap=True)
        )
        return card

    def _table_card(self, c: Comparison) -> Card:
        card = Card(padding=20)
        card.body.setSpacing(10)
        card.body.addWidget(label(tr("Todas las medidas", "All measurements"), "title"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(6)
        for col, text in enumerate((tr("Medida", "Measure"), tr("Tú", "You"), tr("Objetivo", "Target"))):
            grid.addWidget(label(text, "muted"), 0, col)
        row = 1
        for d in c.dimensions:
            head = label(d.name + ("" if d.reliable else tr("  (sin medida fiable)", "  (no reliable measurement)")), "strong")
            grid.addWidget(head, row, 0, 1, 3)
            row += 1
            for name, mine, target in d.rows:
                grid.addWidget(label(name, "body"), row, 0)
                a, b = label(mine, "body"), label(target, "body")
                for lab in (a, b):
                    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                grid.addWidget(a, row, 1)
                grid.addWidget(b, row, 2)
                row += 1
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        card.body.addLayout(grid)
        return card


def _time_ticks(seconds: float) -> list:
    step = next(s for s in (0.5, 1, 2, 5, 10, 20) if seconds / s <= 9)
    ticks, t = [], 0.0
    while t <= seconds + 1e-6:
        ticks.append((t, f"{t:g} s"))
        t += step
    return ticks


def _clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().deleteLater()
        elif item.layout():
            _clear_layout(item.layout())
