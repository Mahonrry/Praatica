"""Modo Pronunciar: lees un texto (o imitas una grabación) y se mira cada sonido."""

from __future__ import annotations

import os
import sys
from collections import Counter
from typing import Optional

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..audio.engine import AudioEngine, AudioError
from ..core import phrases, pronunciation, worker
from ..core.phone_tips import describe, tip
from ..i18n import tr
from .compare_view import ComponentDialog, VoiceCard, _download_text
from .results import NumberBadge
from .theme import theme
from .widgets import Card, Combo, SegmentedControl, Spinner, ThemedWidget, VScroll, label, rule

MAX_RECORD_S = 30.0
MIN_RECORD_S = 0.4
FAIR = 20.0  # por debajo de esto, un sonido se marca en rojo; entre esto y GOOD, en ámbar


def tone(score: float) -> str:
    if score >= pronunciation.GOOD:
        return "good"
    return "warn" if score >= FAIR else "bad"


def pronunciation_dialog(download_mb: int, parent=None) -> ComponentDialog:
    return ComponentDialog(
        tr("Practicar la pronunciación", "Practice pronunciation"),
        [
            (
                tr(
                    "Para saber qué sonidos dices uso un modelo de reconocimiento de fonemas de Meta (wav2vec2 XLSR-53), "
                    "entrenado con voces de decenas de idiomas. Lo que deberías decir lo saca eSpeak NG, que sabe cómo se "
                    "pronuncian más de cien idiomas.",
                    "Praatica uses Meta’s phoneme recognition model (wav2vec2 XLSR-53), trained on voices "
                    "in dozens of languages, to identify the sounds you make. eSpeak NG provides the "
                    "expected pronunciation and supports over a hundred languages.",
                ),
                "body",
            ),
            (_download_text(download_mb), "body"),
            (
                tr(
                    "Es una guía, no un examen: se equivoca a veces, sobre todo con ruido o con frases muy cortas, y no "
                    "juzga la entonación ni el acento en conjunto, solo cada sonido.",
                    "Use this as a guide. The model can make mistakes, especially with background noise "
                    "or very short phrases. It assesses individual sounds only. It doesn’t judge your "
                    "intonation or overall accent.",
                ),
                "muted",
            ),
        ],
        tr("Descargar", "Download"),
        parent,
    )


# ---------------------------------------------------------------------------
# Las palabras, como fichas de colores
# ---------------------------------------------------------------------------


class WordFlow(ThemedWidget):
    """Las palabras de la frase, una ficha por palabra, con su pronunciación debajo."""

    word_clicked = Signal(int)

    PAD_X, PAD_Y, GAP = 12, 8, 8

    def __init__(self) -> None:
        super().__init__()
        self._words: list = []
        self._selected = -1
        self._rects: list[QRectF] = []
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def set_words(self, words: list) -> None:
        self._words = list(words)
        self._selected = -1
        self.updateGeometry()
        self.update()

    def set_selected(self, index: int) -> None:
        self._selected = index
        self.update()

    def _chip_size(self, word) -> QSize:
        from PySide6.QtGui import QFontMetrics

        top = QFontMetrics(theme.font(17, "medium")).horizontalAdvance(word.text)
        bottom = QFontMetrics(theme.phonetic_font(14)).horizontalAdvance(self._ipa(word))
        return QSize(int(max(top, bottom)) + 2 * self.PAD_X, 58)

    @staticmethod
    def _ipa(word) -> str:
        return "".join(p.phone for p in word.phones)

    def _layout(self, width: int) -> int:
        self._rects = []
        x = y = 0
        for w in self._words:
            s = self._chip_size(w)
            if x > 0 and x + s.width() > width:
                x, y = 0, y + s.height() + self.GAP
            self._rects.append(QRectF(x, y, s.width(), s.height()))
            x += s.width() + self.GAP
        return (y + 58) if self._words else 0

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._layout(width)

    def sizeHint(self) -> QSize:
        return QSize(600, self._layout(max(200, self.width())))

    def resizeEvent(self, event) -> None:
        self._layout(self.width())
        super().resizeEvent(event)

    def mousePressEvent(self, event) -> None:
        for i, r in enumerate(self._rects):
            if r.contains(event.position()):
                self.word_clicked.emit(i)
                return

    def paintEvent(self, event) -> None:
        self._layout(self.width())
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, (w, r) in enumerate(zip(self._words, self._rects)):
            color = theme.color(tone(w.worst))
            path = QPainterPath()
            path.addRoundedRect(r.adjusted(1, 1, -1, -1), 10, 10)
            fill = theme.color(tone(w.worst))
            fill.setAlpha(26 if i != self._selected else 60)
            p.fillPath(path, fill)
            p.setPen(QPen(color, 2.2 if i == self._selected else 1.2))
            p.drawPath(path)
            p.setPen(theme.color("ink"))
            p.setFont(theme.font(17, "medium"))
            p.drawText(r.adjusted(0, 6, 0, -26), Qt.AlignmentFlag.AlignCenter, w.text)
            p.setPen(theme.color("ink2"))
            p.setFont(theme.phonetic_font(14))
            p.drawText(r.adjusted(0, 30, 0, -4), Qt.AlignmentFlag.AlignCenter, self._ipa(w))
        p.end()


class PhoneStrip(ThemedWidget):
    """Los sonidos de una palabra, cada uno con su barra de nota."""

    def __init__(self) -> None:
        super().__init__()
        self._phones: list = []
        self.setFixedHeight(84)

    def set_phones(self, phones: list) -> None:
        self._phones = list(phones)
        self.update()

    def paintEvent(self, event) -> None:
        if not self._phones:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cell = min(76.0, (self.width() - 4) / len(self._phones))
        for i, ph in enumerate(self._phones):
            x = 2 + i * cell
            box = QRectF(x + 3, 2, cell - 6, 50)
            path = QPainterPath()
            path.addRoundedRect(box, 8, 8)
            col = theme.color(tone(ph.score))
            fill = theme.color(tone(ph.score))
            fill.setAlpha(30)
            p.fillPath(path, fill)
            p.setPen(QPen(col, 1.2))
            p.drawPath(path)
            p.setPen(theme.color("ink"))
            p.setFont(theme.phonetic_font(22))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, ph.phone)
            p.setPen(col)
            p.setFont(theme.font(12, "medium", tabular=True))
            p.drawText(QRectF(x, 56, cell, 18), Qt.AlignmentFlag.AlignCenter, f"{ph.score:.0f}")
        p.end()


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------


class PronunciationResults(Card):
    """La nota, las palabras y, al elegir una, sus sonidos con consejos."""

    listen_word = Signal(str)  # texto que leer con la voz sintética
    play_segment = Signal(float, float)  # tramo de tu grabación

    def __init__(self) -> None:
        super().__init__(padding=20)
        self.body.setSpacing(12)
        self._result: Optional[pronunciation.Assessment] = None
        self._imitating = False

        head = QHBoxLayout()
        head.setSpacing(16)
        self.score = label("", "")
        self.score.setObjectName("bigScore")  # la hoja de estilo manda sobre setFont: el tamaño va aquí
        self.score.setStyleSheet(f"QLabel#bigScore {{ {theme.css_font('semibold')} font-size: 44px; }}")
        self.score.setMinimumWidth(80)
        head.addWidget(self.score, 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(4)
        self.verdict = label("", "heading", wrap=True)
        self.detail = label("", "body", wrap=True)
        col.addWidget(self.verdict)
        col.addWidget(self.detail)
        head.addLayout(col, 1)
        self.body.addLayout(head)

        self.focus = label("", "body", wrap=True)
        self.body.addWidget(self.focus)
        self.body.addWidget(rule())
        self.body.addWidget(label(tr(
            "Toca una palabra para ver sus sonidos.",
            "Select a word to see its sounds.",
        ), "muted"))
        self.words = WordFlow()
        self.words.word_clicked.connect(self.select_word)
        self.body.addWidget(self.words)

        self.word_box = QWidget()
        wb = QVBoxLayout(self.word_box)
        wb.setContentsMargins(0, 6, 0, 0)
        wb.setSpacing(8)
        row = QHBoxLayout()
        self.word_title = label("", "heading")
        row.addWidget(self.word_title)
        row.addStretch(1)
        self.listen_btn = QPushButton(tr("Escuchar cómo se dice", "Hear the pronunciation"))
        self.listen_btn.setToolTip(tr(
            "Con una voz sintética (eSpeak NG): suena robótica, pero los sonidos son los esperados.",
            "The synthetic voice (eSpeak NG) sounds robotic, but it demonstrates the expected sounds.",
        ))
        self.listen_btn.clicked.connect(self._listen)
        row.addWidget(self.listen_btn)
        self.mine_btn = QPushButton(tr("Cómo lo dije yo", "Hear my version"))
        self.mine_btn.clicked.connect(self._play_mine)
        row.addWidget(self.mine_btn)
        wb.addLayout(row)
        self.strip = PhoneStrip()
        wb.addWidget(self.strip)
        self.advice = label("", "body", wrap=True)
        self.advice.setTextFormat(Qt.TextFormat.RichText)
        wb.addWidget(self.advice)
        self.body.addWidget(self.word_box)

        self.heard = label("", "muted", wrap=True)
        self.heard.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.heard)
        self._word_index = -1
        self.hide()

    def clear(self) -> None:
        self._result = None
        self.hide()

    def show_result(self, result: pronunciation.Assessment, imitating: bool = False) -> None:
        self._result, self._imitating = result, imitating
        phones = result.phones
        if not phones:
            self.clear()
            return
        good = sum(p.ok for p in phones)
        self.score.setText(f"{result.score:.0f}")
        share = good / len(phones)
        if share >= 0.9:
            self.verdict.setText(tr(
                "¡Muy bien! Casi todos los sonidos se oyen como deben.",
                "Great job! Almost every sound matched.",
            ))
        elif share >= 0.7:
            self.verdict.setText(tr(
                "Bien. Hay algunos sonidos que pulir.",
                "Good work. A few sounds need more practice.",
            ))
        elif share >= 0.45:
            self.verdict.setText(tr(
                "Vas por buen camino, pero varios sonidos se oyen distintos.",
                "You’re on the right track. Several sounds came out differently.",
            ))
        else:
            self.verdict.setText(tr(
                "Muchos sonidos se oyen distintos. Prueba más despacio, una palabra cada vez.",
                "Many sounds came out differently. Try slowing down and saying one word at a time.",
            ))
        unit = "sound" if len(phones) == 1 else "sounds"
        self.detail.setText(tr(
            f"{good} de {len(phones)} sonidos bien. La nota (de 0 a 100) es la media de lo seguro que está el oído "
            "de que dijiste cada sonido.",
            f"{good} of {len(phones)} {unit} matched. The score (0–100) reflects the model’s average "
            "confidence that you pronounced each expected sound.",
        ))
        self.focus.setText(self._focus_text(result))
        self.focus.setVisible(bool(self.focus.text()))
        self.words.set_words(result.words)
        self.heard.setText(tr(
            f"Lo que oí, sonido a sonido: {result.heard}",
            f"What I heard, sound by sound: {result.heard}",
        ) if result.heard else "")
        self.show()
        worst = min(range(len(result.words)), key=lambda i: result.words[i].worst)
        self.select_word(worst if not result.words[worst].ok else 0)

    def _focus_text(self, result: pronunciation.Assessment) -> str:
        """Los sonidos que más fallan, juntando todas las veces que aparecen."""
        misses = Counter(p.phone for p in result.phones if not p.ok)
        if not misses:
            return ""
        parts = []
        for phone, n in misses.most_common(3):
            times = tr("vez", "time") if n == 1 else tr("veces", "times")
            parts.append(f"{describe(phone)}, {n} {times}")
        return tr("Lo que más trabajar: ", "Focus on these sounds: ") + "; ".join(parts) + "."

    def select_word(self, index: int) -> None:
        if self._result is None or not (0 <= index < len(self._result.words)):
            return
        self._word_index = index
        self.words.set_selected(index)
        w = self._result.words[index]
        self.word_title.setText(w.text if not self._imitating else tr(f"Trozo {index + 1}", f"Section {index + 1}"))
        self.strip.set_phones(w.phones)
        self.listen_btn.setVisible(not self._imitating)
        lines = []
        for ph in w.phones:
            if ph.ok:
                continue
            how, mouth = tip(ph.phone)
            name = f"<b>/{ph.phone}/</b>" + (f" ({how})" if how else "")
            if ph.heard:
                heard_how, _ = tip(ph.heard)
                said = tr(
                    f"se oyó más bien /{ph.heard}/",
                    f"sounded more like /{ph.heard}/",
                ) + (f" ({heard_how})" if heard_how else "")
            else:
                said = tr("casi no se oyó", "barely audible")
            lines.append(f"{name}: {said}." + (f" {mouth}" if mouth else ""))
        if len(lines) > 6:
            more = len(lines) - 6
            lines = lines[:6] + [tr(
                f"…y {more} sonidos más.",
                "…and 1 more sound." if more == 1 else f"…and {more} more sounds.",
            )]
        self.advice.setText("<br>".join(lines) if lines else tr(
            "Todos los sonidos de esta palabra se oyen bien.",
            "Every sound in this word matched.",
        ))

    def _listen(self) -> None:
        if self._result is not None and 0 <= self._word_index < len(self._result.words):
            self.listen_word.emit(self._result.words[self._word_index].text)

    def _play_mine(self) -> None:
        if self._result is not None and 0 <= self._word_index < len(self._result.words):
            phones = self._result.words[self._word_index].phones
            if phones:
                self.play_segment.emit(max(0.0, phones[0].start - 0.08), phones[-1].end + 0.12)


# ---------------------------------------------------------------------------
# La pantalla
# ---------------------------------------------------------------------------


class _Audio:
    def __init__(self) -> None:
        self.samples: Optional[np.ndarray] = None
        self.rate = 0
        self.name = ""
        self.job: Optional[int] = None
        self.loading_name = ""


class PronounceView(QWidget):
    SOURCES = [
        tr("Escribir un texto", "Type text"),
        tr("Frases de práctica", "Practice phrases"),
        tr("Imitar una grabación", "Imitate a recording"),
    ]

    def __init__(self, engine: AudioEngine, service: worker.AnalysisService, parent=None) -> None:
        super().__init__(parent)
        self.engine, self.service = engine, service
        self.mine, self.target = _Audio(), _Audio()
        self.target_words: Optional[list] = None
        self._device_index: Optional[int] = None
        self._recording = False
        self._pulse = 0.0
        self._prepare_job: Optional[int] = None
        self._assess_job: Optional[int] = None
        self._assessed_for: tuple = ()
        self._history: list = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = VScroll()
        outer.addWidget(scroll)
        self._scroll = scroll
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(20, 6, 20, 24)
        lay.setSpacing(16)

        lay.addWidget(self._install_card())
        lay.addWidget(self._source_card())

        self.mine_card = VoiceCard(
            "mine",
            2,
            tr("Tu voz", "Your voice"),
            texts={
                "record": tr("Grabar mi voz", "Record my voice"),
                "hint": tr(
                    "Lee la frase en voz alta, a tu ritmo, en un sitio sin ruido.",
                    "Read the phrase aloud at your own pace in a quiet place.",
                ),
            },
        )
        cards = QHBoxLayout()
        cards.setSpacing(16)
        cards.addWidget(self.target_card, 1)
        cards.addWidget(self.mine_card, 1)
        lay.addLayout(cards)
        self.mine_card.record_clicked.connect(self.start_recording)
        self.mine_card.stop_clicked.connect(self.finish_recording)
        self.mine_card.file_chosen.connect(lambda path: self.import_file(self.mine, path))
        self.mine_card.play_clicked.connect(lambda start: self._toggle_play(self.mine, "pron-mine", self.mine_card))
        self.mine_card.discard_clicked.connect(self._discard_mine)

        self.status = label("", "muted", wrap=True)
        lay.addWidget(self.status)
        self.results = PronunciationResults()
        self.results.listen_word.connect(lambda text: self.speak(text))
        self.results.play_segment.connect(self._play_mine_segment)
        lay.addWidget(self.results)
        lay.addStretch(1)
        scroll.set_content(content)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(350)
        self._preview_timer.timeout.connect(self._update_preview)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._refresh_install()
        self._set_source(0)

    # ------------------------------------------------------------------ tarjetas

    def _install_card(self) -> Card:
        card = Card(padding=18)
        card.body.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(label(tr("El oído de pronunciación", "Pronunciation model"), "heading"))
        head.addStretch(1)
        self._install_spinner = Spinner(size=22)
        self._install_spinner.hide()
        head.addWidget(self._install_spinner)
        card.body.addLayout(head)
        self._install_text = label(
            tr(
                "Para escuchar cada sonido que dices hace falta descargar un modelo de reconocimiento de fonemas y eSpeak NG, "
                "una vez. Funciona con muchos idiomas y, después, sin internet.",
                "To analyze each sound you make, download the phoneme recognition model and eSpeak NG. "
                "This is a one-time download. After that, you can practice in many languages offline.",
            ),
            "body",
            wrap=True,
        )
        card.body.addWidget(self._install_text)
        self._install_btn = QPushButton(tr("Descargar", "Download"))
        self._install_btn.setProperty("kind", "primary")
        self._install_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._install_btn.clicked.connect(self.install)
        card.body.addWidget(self._install_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self._install_card_widget = card
        return card

    def _source_card(self) -> Card:
        card = Card(padding=18)
        card.body.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(12)
        self.source_badge = NumberBadge(1)
        head.addWidget(self.source_badge)
        self.source_title = label(tr("Qué vas a decir", "What you’ll say"), "heading")
        head.addWidget(self.source_title)
        head.addStretch(1)
        self.language_label = label(tr("Idioma", "Language"), "muted")
        head.addWidget(self.language_label)
        self.language = Combo()
        self.language.setAccessibleName(tr("Idioma", "Language"))
        for key, name, _ in pronunciation.LANGUAGES:
            self.language.addItem(name, key)
        self.language.currentIndexChanged.connect(self._language_changed)
        head.addWidget(self.language)
        card.body.addLayout(head)

        self.source = SegmentedControl(self.SOURCES, height=32, font_size=12)
        self.source.changed.connect(self._set_source)
        card.body.addWidget(self.source, 0, Qt.AlignmentFlag.AlignLeft)

        # Escribir y Frases comparten el cuadro de texto; Imitar solo lleva una explicación
        # (la grabación que imitar va abajo, junto a «Tu voz»).
        text_page = QWidget()
        tl = QVBoxLayout(text_page)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(10)
        self.phrase_box = QWidget()
        self._phrase_grid = QGridLayout(self.phrase_box)
        self._phrase_grid.setContentsMargins(0, 0, 0, 0)
        self._phrase_grid.setHorizontalSpacing(8)
        self._phrase_grid.setVerticalSpacing(8)
        tl.addWidget(self.phrase_box)
        self.phrase_focus = label("", "body", wrap=True)
        tl.addWidget(self.phrase_focus)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText(tr("Escribe aquí la frase que vas a leer…", "Type the phrase you’ll read aloud…"))
        self.text.setFixedHeight(76)
        self.text.setFont(theme.font(16))
        self.text.textChanged.connect(self._text_changed)
        tl.addWidget(self.text)
        prev = QHBoxLayout()
        self.preview = label("", "body", wrap=True)
        self.preview.setFont(theme.phonetic_font(16))
        self.preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        prev.addWidget(self.preview, 1)
        self.speak_btn = QPushButton(tr("Escuchar cómo se dice", "Hear the pronunciation"))
        self.speak_btn.setToolTip(tr(
            "Con una voz sintética (eSpeak NG): suena robótica, pero los sonidos son los esperados.",
            "The synthetic voice (eSpeak NG) sounds robotic, but it demonstrates the expected sounds.",
        ))
        self.speak_btn.clicked.connect(lambda: self.speak(self.text.toPlainText()))
        prev.addWidget(self.speak_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.slow_btn = QPushButton(tr("Más despacio", "Slower"))
        self.slow_btn.clicked.connect(lambda: self.speak(self.text.toPlainText(), slow=True))
        prev.addWidget(self.slow_btn, 0, Qt.AlignmentFlag.AlignTop)
        tl.addLayout(prev)
        self.text_page = text_page
        card.body.addWidget(text_page)
        self.imitate_note = label(
            tr(
                "Pon abajo una grabación de alguien diciendo una frase (en cualquier idioma) y repítela. "
                "Compararé tus sonidos con los suyos, uno a uno.",
                "Add a recording below of someone saying a phrase in any language, then repeat it. "
                "I’ll compare your sounds to theirs, one by one.",
            ),
            "body",
            wrap=True,
        )
        card.body.addWidget(self.imitate_note)

        self.target_card = VoiceCard(
            "target",
            1,
            tr("La grabación que imitar", "Recording to imitate"),
            texts={
                "empty": tr(
                    "Arrastra aquí un audio con alguien diciendo la frase que quieres imitar",
                    "Drop a recording here of someone saying the phrase you want to imitate",
                ),
                "hint": tr(
                    "Mejor una frase corta y clara, sin música, de dos a quince segundos.",
                    "Choose a short, clear phrase with no music, about 2 to 15 seconds long.",
                ),
                "change": tr("Otro archivo", "Choose another file"),
            },
        )
        self.target_card.train_btn.hide()
        self.target_card.file_chosen.connect(lambda path: self.import_file(self.target, path))
        self.target_card.play_clicked.connect(lambda start: self._toggle_play(self.target, "pron-target", self.target_card))
        self.target_card.discard_clicked.connect(self._discard_target)
        return card

    # ------------------------------------------------------------------ instalación

    def ready(self) -> bool:
        return pronunciation.is_ready()

    def _refresh_install(self) -> None:
        ready = self.ready()
        working = self._prepare_job is not None
        self._install_card_widget.setVisible(not ready or working)
        self._install_btn.setVisible(not ready and not working)
        if not ready and not working:
            mb = pronunciation.download_size_mb()
            self._install_btn.setText(tr(f"Descargar ({mb} MB)", f"Download ({mb} MB)"))
        for w in (self.speak_btn, self.slow_btn):
            w.setEnabled(ready)
        self._update_preview()

    def install(self) -> None:
        if self._prepare_job is not None or self.ready():
            return
        if pronunciation_dialog(pronunciation.download_size_mb(), self).exec() != QDialog.DialogCode.Accepted:
            return
        self._prepare_job = self.service.submit(worker.job_prepare_components, ["pronunciacion"], sys.executable)
        self._install_spinner.show()
        self._install_text.setText(tr("Descargando… (solo esta vez)", "Downloading… (one-time setup)"))
        self._refresh_install()

    # ------------------------------------------------------------------ qué decir

    def language_key(self) -> str:
        return self.language.currentData() or "en-us"

    def _set_source(self, index: int) -> None:
        self.source.set_index(index, animate=False)
        imitating = index == 2
        self.text_page.setVisible(not imitating)
        self.imitate_note.setVisible(imitating)
        self.target_card.setVisible(imitating)
        self.source_badge.setVisible(not imitating)  # la grabación que imitar ya es la «1»
        self.source_title.setText(
            tr("Qué vas a practicar", "What you’ll practice") if imitating else tr("Qué vas a decir", "What you’ll say")
        )
        self.language.setVisible(not imitating)
        self.language_label.setVisible(not imitating)
        self.phrase_box.setVisible(index == 1)
        self.phrase_focus.setVisible(index == 1 and bool(self.phrase_focus.text()))
        if index == 1:
            self._fill_phrases()
        self._maybe_assess()

    def _language_changed(self) -> None:
        if self.source.index() == 1:
            self._fill_phrases()
        self._update_preview()
        self._maybe_assess()

    def _fill_phrases(self) -> None:
        while self._phrase_grid.count():
            w = self._phrase_grid.takeAt(0).widget()
            if w:
                w.deleteLater()
        items = phrases.for_language(self.language_key())
        if not items:
            note = label(tr(
                "Para este idioma todavía no hay frases de práctica: escribe tú una.",
                "There are no practice phrases for this language yet. Type your own.",
            ), "muted", wrap=True)
            self._phrase_grid.addWidget(note, 0, 0)
            return
        for i, ph in enumerate(items):
            b = QPushButton(ph.text if len(ph.text) <= 44 else ph.text[:42] + "…")
            b.setToolTip(f"{ph.text}\n\n{ph.focus}")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _=False, p=ph: self.choose_phrase(p))
            self._phrase_grid.addWidget(b, i // 2, i % 2)
        self._phrase_grid.setColumnStretch(2, 1)

    def choose_phrase(self, phrase: phrases.Phrase) -> None:
        self.text.setPlainText(phrase.text)
        self.phrase_focus.setText(tr("Practicas: ", "You’re practicing: ") + phrase.focus)
        self.phrase_focus.setVisible(True)

    def _text_changed(self) -> None:
        if self.source.index() != 2:
            self._clear_assessment()
        self._preview_timer.start()

    def _update_preview(self) -> None:
        text = self.text.toPlainText().strip()
        if not text:
            self.preview.setText("")
            return
        if not self.ready():
            self.preview.setText("")
            return
        try:
            words = pronunciation.expected_words(text, self.language_key())
            self.preview.setText("/" + " ".join("".join(w.phones) for w in words) + "/")
        except pronunciation.UnreadableText as exc:
            self.preview.setText(tr(
                "En japonés solo sé leer hiragana y katakana: escribe «" + "», «".join(exc.words) + "» en kana.",
                "For Japanese, I can only read hiragana and katakana. Write “" + "”, “".join(exc.words) + "” in kana.",
            ))
        except Exception as exc:
            self.preview.setText(str(exc))
        self._maybe_assess()

    def speak(self, text: str, slow: bool = False) -> None:
        text = text.strip()
        if not text or not self.ready():
            return
        try:
            samples, rate = pronunciation.speak(text, self.language_key(), slow=slow)
            if samples.size:
                self._stop_playback()
                self.engine.play(samples, rate, tag="pron-voz")
        except (AudioError, pronunciation.PhonemizerError) as exc:
            self.status.setText(str(exc))

    # ------------------------------------------------------------------ audio

    def set_device(self, index: Optional[int]) -> None:
        self._device_index = index

    def import_file(self, side: _Audio, path: str) -> None:
        if self._recording:
            return
        self._stop_playback()
        if side.job is not None:
            self.service.cancel(side.job)
        side.loading_name = os.path.basename(path)
        side.job = self.service.submit(worker.job_load_audio, path)
        self._card(side).show_loading(tr("Leyendo ", "Reading ") + side.loading_name)

    def _card(self, side: _Audio) -> VoiceCard:
        return self.mine_card if side is self.mine else self.target_card

    def _set_audio(self, side: _Audio, samples: np.ndarray, rate: int, name: str) -> None:
        side.samples, side.rate, side.name = samples, rate, name
        card = self._card(side)
        card.show_full_audio(samples, rate, name)
        if side is self.mine or self.source.index() == 2:
            self._clear_assessment()
        if side is self.target:
            self.target_words = None
            if self.ready():
                side.job = self.service.submit(worker.job_pronunciation_target, samples, rate, pronunciation.model_path())
                card.set_busy(0.0, tr("Escuchando los sonidos", "Listening to the sounds"))
            else:
                card.set_summary(tr(
                    "Descarga arriba el oído de pronunciación para escuchar sus sonidos.",
                    "Download the pronunciation model above to analyze the sounds in this recording.",
                ), warn=True)
        else:
            self._maybe_assess()

    def _discard_mine(self, error: str = "") -> None:
        if self._recording:
            return
        self._stop_playback()
        if self.mine.job is not None:
            self.service.cancel(self.mine.job)
        self.mine = _Audio()
        self._clear_assessment()
        self.mine_card.show_empty(error)

    def _discard_target(self) -> None:
        self._stop_playback()
        if self.target.job is not None:
            self.service.cancel(self.target.job)
        self.target, self.target_words = _Audio(), None
        if self.source.index() == 2:
            self._clear_assessment()
        self.target_card.show_empty()

    def start_recording(self) -> None:
        if self._recording:
            return
        self._stop_playback()
        try:
            self.engine.open_input(self._device_index, low_latency=False)
            self.engine.start_recording(MAX_RECORD_S)
        except AudioError as exc:
            self.engine.close_input()
            if self.mine.samples is None:
                self.mine_card.show_empty(str(exc))
            else:
                self.mine_card.set_summary(str(exc), warn=True)
            return
        if self.mine.job is not None:
            self.service.cancel(self.mine.job)
            self.mine.job = None
        if self._assess_job is not None:
            self._clear_assessment()
        self._recording = True
        self.mine_card.show_recording()

    def finish_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        samples, rate = self.engine.stop_recording()
        self.engine.close_input()
        if samples.size < MIN_RECORD_S * max(1, rate) or float(np.max(np.abs(samples))) < 1e-4:
            self._discard_mine(tr(
                "No se oyó nada. Comprueba el micrófono e inténtalo otra vez.",
                "No sound detected. Check your microphone and try again.",
            ))
            return
        self._set_audio(self.mine, samples, rate, tr("Tu voz", "Your voice"))

    def toggle_recording(self) -> None:
        if self._recording:
            self.finish_recording()
        else:
            self.start_recording()

    def _toggle_play(self, side: _Audio, tag: str, card: VoiceCard) -> None:
        if side.samples is None or self._recording:
            return
        if self.engine.playing and self.engine.play_tag == tag:
            self._stop_playback()
            return
        try:
            self.engine.play(side.samples, side.rate, tag=tag)
        except AudioError as exc:
            card.set_summary(str(exc), warn=True)

    def _play_mine_segment(self, start: float, end: float) -> None:
        m = self.mine
        if m.samples is None:
            return
        a, b = int(start * m.rate), int(end * m.rate)
        try:
            self._stop_playback()
            self.engine.play(m.samples[a:b], m.rate, tag="pron-trozo")
        except AudioError as exc:
            self.status.setText(str(exc))

    def _stop_playback(self) -> None:
        self.engine.stop_playback()
        self.mine_card.set_playing(False)
        self.target_card.set_playing(False)

    def _tick(self) -> None:
        if self._recording:
            self._pulse = (self._pulse + 0.03) % 1.0
            level_db, peak = self.engine.level()
            self.mine_card.update_recording(self.engine.recorded_seconds, level_db, peak >= 0.985, self._pulse)
            if not self.engine.recording:
                self.finish_recording()
        for side, tag in ((self.mine, "pron-mine"), (self.target, "pron-target")):
            playing = self.engine.playing and self.engine.play_tag == tag
            self._card(side).set_playing(playing, self.engine.playback_seconds if playing else None)
        if self._install_spinner.isVisible():
            self._install_spinner.advance()

    # ------------------------------------------------------------------ evaluar

    def _clear_assessment(self) -> None:
        """Una respuesta tardía ya no describe el audio o la frase que se ven."""
        if self._assess_job is not None:
            self.service.cancel(self._assess_job)
            self._assess_job = None
            self.mine_card.set_summary("")
        self._assessed_for = ()
        self.results.clear()
        self.status.clear()

    def _request(self) -> Optional[tuple]:
        """Lo que hay que evaluar ahora mismo, o None si falta algo."""
        if self._recording or self.mine.samples is None or not self.ready():
            return None
        if self.source.index() == 2:
            if not self.target_words:
                return None
            return ("imitar", id(self.mine.samples), id(self.target_words))
        text = self.text.toPlainText().strip()
        if not text:
            return None
        return ("texto", id(self.mine.samples), text, self.language_key())

    def _maybe_assess(self) -> None:
        request = self._request()
        if request == self._assessed_for:
            return
        self._clear_assessment()
        if request is None:
            if self.mine.samples is not None and not self.ready():
                self.status.setText(tr(
                    "Descarga arriba el oído de pronunciación para evaluar tu grabación.",
                    "Download the pronunciation model above to assess your recording.",
                ))
            elif self.mine.samples is not None and self.source.index() != 2 and not self._recording:
                self.status.setText(tr(
                    "Escribe o elige arriba la frase que leíste.",
                    "Use the box above to type or select the phrase you read.",
                ))
            return
        self._assessed_for = request
        m = self.mine
        if request[0] == "imitar":
            self._assess_job = self.service.submit(
                worker.job_pronunciation, m.samples, m.rate, pronunciation.model_path(), "", "", list(self.target_words)
            )
        else:
            self._assess_job = self.service.submit(
                worker.job_pronunciation, m.samples, m.rate, pronunciation.model_path(), request[3], request[2]
            )
        self.mine_card.set_busy(0.0, tr("Escuchando tu pronunciación", "Listening to your pronunciation"))
        self.status.setText("")

    def handle_job(self, event: worker.JobEvent) -> bool:
        if event.job_id == self._prepare_job:
            if event.kind == "progress":
                self._install_text.setText(event.message or tr("Descargando…", "Downloading…"))
                return True
            self._prepare_job = None
            self._install_spinner.hide()
            if event.kind == "error":
                self._install_text.setText(event.message)
            self._refresh_install()
            if self.ready() and self.target.samples is not None and self.target_words is None and self.target.job is None:
                self._set_audio(self.target, self.target.samples, self.target.rate, self.target.name)
            self._maybe_assess()
            return True
        if event.job_id == self._assess_job:
            if event.kind == "progress":
                self.mine_card.set_busy(event.fraction, event.message)
                return True
            self._assess_job = None
            self.mine_card.set_summary("")
            if event.kind == "error":
                self._assessed_for = ()
                if not self.ready():
                    self._refresh_install()
                self.status.setText(event.message)
                return True
            result: pronunciation.Assessment = event.result
            if not result.phones:
                self.status.setText(" ".join(result.notes) or tr(
                    "No pude evaluar esta grabación.",
                    "Couldn’t assess this recording.",
                ))
                return True
            self._history.append(round(result.score))
            self.status.setText(
                tr("Intentos: ", "Attempts: ") + " → ".join(str(s) for s in self._history[-6:])
                if len(self._history) > 1 else ""
            )
            self.results.show_result(result, imitating=self.source.index() == 2)
            QTimer.singleShot(60, lambda: self._scroll.ensureWidgetVisible(self.results, 0, 40))
            return True
        for side in (self.mine, self.target):
            if event.job_id != side.job:
                continue
            if event.kind == "progress":
                return True
            side.job = None
            card = self._card(side)
            if isinstance(event.result, tuple):  # archivo leído
                samples, rate = event.result
                self._set_audio(side, samples, rate, side.loading_name)
            elif event.kind == "error":
                if side is self.target and not self.ready():
                    self._refresh_install()
                if side.samples is None:
                    card.show_empty(event.message)
                else:
                    card.show_full_audio(side.samples, side.rate, side.name)
                    card.set_summary(event.message, warn=True)
            else:  # los sonidos de la grabación que imitar
                self.target_words = event.result
                n = sum(len(w.phones) for w in self.target_words)
                if n:
                    ipa = " ".join("".join(w.phones) for w in self.target_words)
                    unit = "sound" if n == 1 else "sounds"
                    card.set_summary(tr(f"Oigo {n} sonidos: /{ipa}/", f"I hear {n} {unit}: /{ipa}/"))
                else:
                    card.set_summary(tr(
                        "No oigo habla en esta grabación.",
                        "I couldn’t detect any speech in this recording.",
                    ), warn=True)
                self._maybe_assess()
            return True
        return False

    # ------------------------------------------------------------------ al salir

    def stop_audio(self) -> None:
        self._stop_playback()
        if self._recording:
            self._recording = False
            self.engine.stop_recording()
            self.engine.close_input()
            if self.mine.samples is None:
                self.mine_card.show_empty()
            else:
                self.mine_card.show_full_audio(self.mine.samples, self.mine.rate, self.mine.name)

    def shutdown(self) -> None:
        self._timer.stop()
        self.stop_audio()
