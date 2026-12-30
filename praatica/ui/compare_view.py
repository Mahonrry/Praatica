"""Modo Comparar: una voz objetivo, tu voz, y qué practicar para acercarte."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from html import escape
from typing import Optional

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from ..i18n import tr
from ..audio.engine import AudioEngine, AudioError
from ..core import separator, voiceprint, worker
from ..core.audio_io import file_dialog_filter
from ..core.bleed import bleeds
from ..core.compare import LiveTargets, compare_voices
from ..core.notes import note_name
from ..core.profile import ANALYSIS_VERSION, BACKGROUND_TAKEN_FOR_VOICE, BACKGROUND_TOO_LOUD, VoiceProfile, background_level
from ..core.paths import settings_path
from ..core.store import Store
from .icons import paint_icon
from .results import NumberBadge, ResultsPanel
from .theme import theme
from .waveform import MAX_SELECTION_S, Waveform, best_window
from .widgets import Card, LevelMeter, RoundButton, Spinner, ThemedWidget, VScroll, elide, label, rule

MAX_RECORD_S = 60.0
MIN_RECORD_S = 2.0
MELODY_MAX_S = 45.0
GUIDE_TAG = "guia"  # la voz objetivo sonando mientras grabas
BLEED_NOTE = tr(
    "Se oye la voz objetivo dentro de tu grabación: el micrófono la recogió de los altavoces y se mezcla con tu voz. "
    "Usa auriculares, o graba sin oírla.",
    "Your mic picked up the target voice from the speakers, mixing it with yours. Use headphones or "
    "record without playing the target.",
)
BACKGROUND_REFUSALS = (BACKGROUND_TOO_LOUD, BACKGROUND_TAKEN_FOR_VOICE)
# En la voz objetivo, al no poder medirla por el fondo, se ofrece quitar la música: el aviso lo dice.
TARGET_REFUSALS = {
    BACKGROUND_TOO_LOUD: tr(
        "El fondo (música, ruido o eco) suena casi tan fuerte como la voz y así no puedo medirla. "
        "Si es música, puedo quitarla; si no, marca un tramo en el que la voz suene sola, o usa otro audio.",
        "The background music, noise or echo is almost as loud as the voice, so I can’t measure it. I "
        "can remove music. Otherwise, select a section with just the voice or try another recording.",
    ),
    BACKGROUND_TAKEN_FOR_VOICE: tr(
        "Además de la voz suena algo con tono propio (música, un instrumento o un zumbido) y así mediría las dos cosas "
        "a la vez. Si es música, puedo quitarla; si no, marca un tramo en el que la voz suene sola, o usa otro audio.",
        "Another pitched sound, such as music, an instrument or a hum, would be measured along with "
        "the voice. I can remove music. Otherwise, select a section with just the voice or try "
        "another recording.",
    ),
}
# Forma parte del nombre guardado y de la clave del historial en ambos idiomas.
SEPARATED_MARK = " (voz separada)"
SEPARATED_STILL_MIXED = tr(
    "Ni separada de la música queda una sola voz: puede que hable o cante alguien más a la vez (coros, otra persona). "
    "Vuelve al original y marca un tramo donde hable sola, o usa otro audio.",
    "More than one voice may still be speaking or singing after removing the music. Go back to the "
    "original and select a section with just one voice, or try another recording.",
)


def separated_name(name: str) -> str:
    """Nombre de la voz separada de la música: «entrevista.mp4» → «entrevista (voz separada).wav»."""
    return os.path.splitext(name)[0] + SEPARATED_MARK + ".wav"


def is_separated(name: str) -> bool:
    return os.path.splitext(name)[0].endswith(SEPARATED_MARK)


@dataclass
class Slot:
    """Una de las dos voces de la comparación y lo que se sabe de ella."""

    kind: str  # "target" o "mine"
    samples: Optional[np.ndarray] = None
    rate: int = 0
    name: str = ""
    selection: tuple = (0.0, 0.0)
    profile: Optional[VoiceProfile] = None
    load_job: Optional[int] = None
    profile_job: Optional[int] = None
    sep_job: Optional[int] = None  # preparando el separador o separando la voz de la música
    loading_name: str = ""  # el archivo que se está leyendo
    note: str = ""  # aviso propio de esta grabación, que se añade al resumen
    error: str = ""  # por qué no se pudo medir, si no se pudo
    original: Optional[tuple] = None  # (muestras, frecuencia, nombre, tramo, inicio) antes de separar la voz
    voiceprint_tried: bool = False  # ya se intentó sacar la huella de este perfil
    origin_s: float = 0.0  # segundo del archivo original donde empieza la copia recortada

    @property
    def display_name(self) -> str:
        """Traduce solo la marca que Praatica añade al separar la voz objetivo."""
        if self.kind == "target" and self.name.endswith(SEPARATED_MARK + ".wav"):
            base = self.name.removesuffix(SEPARATED_MARK + ".wav")
            return base + tr(SEPARATED_MARK, " (isolated voice)") + ".wav"
        return self.name

    def source_selection(self) -> tuple[float, float]:
        """El historial identifica el tramo por su posición en el archivo de origen."""
        a, b = self.selection
        return self.origin_s + a, self.origin_s + b

    def segment(self) -> np.ndarray:
        a, b = self.selection
        return self.samples[int(a * self.rate) : int(b * self.rate)]


class ComponentDialog(QDialog):
    """Antes de descargar un componente: qué es, cuánto ocupa y qué pasa con el audio."""

    def __init__(self, title: str, texts: list, action: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(540)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 24, 26, 22)
        lay.setSpacing(12)
        lay.addWidget(label(title, "title"))
        for text, role in texts:
            lay.addWidget(label(text, role, wrap=True))
        lay.addWidget(rule())
        row = QHBoxLayout()
        row.addStretch(1)
        later = QPushButton(tr("Ahora no", "Not now"))
        later.clicked.connect(self.reject)
        row.addWidget(later)
        go = QPushButton(action)
        go.setProperty("kind", "primary")
        go.setDefault(True)
        go.clicked.connect(self.accept)
        row.addWidget(go)
        lay.addLayout(row)


def _download_text(mb: int) -> str:
    return (
        tr(
            f"No viene con Praatica: hay que descargarlo una vez, unos {mb} MB, y queda guardado en su carpeta. "
            "Después funciona sin internet, y todo ocurre en tu equipo: el audio no se envía a ningún sitio.",
            f"This tool is a one-time download of about {mb} MB saved in Praatica’s folder. It then works "
            f"offline. Processing stays on your computer and your audio is never sent anywhere.",
        )
    )


def separator_dialog(download_mb: int, parent=None) -> ComponentDialog:
    return ComponentDialog(
        tr("Separar la voz de la música", "Separate voice from music"),
        [
            (
                tr(
                    "Para quitar la música de fondo uso un separador de pistas, como los que sirven para "
                    "hacer karaokes "
                    "(el modelo UVR-MDX-NET, del proyecto Ultimate Vocal Remover).",
                    "To remove background music, I use a track separator like those used to make karaoke "
                    "tracks. It uses the UVR-MDX-NET model from the Ultimate Vocal Remover project.",
                ),
                "body",
            ),
            (_download_text(download_mb), "body"),
            (
                tr(
                    "Separar tarda más o menos lo que dura el tramo marcado. Funciona mejor con música instrumental: "
                    "si en la canción canta alguien más, esa voz también se queda.",
                    "Separation takes about as long as the selection lasts. It works best with "
                    "instrumental music. Other singing voices will remain.",
                ),
                "muted",
            ),
        ],
        tr("Descargar y separar", "Download and separate"),
        parent,
    )


def identity_dialog(download_mb: int, parent=None) -> ComponentDialog:
    return ComponentDialog(
        tr("Medir la identidad de la voz", "Compare voice identity"),
        [
            (
                tr(
                    "El modelo ResNet34 de WeSpeaker, entrenado con VoxCeleb, compara las huellas acústicas "
                    "de las dos voces. "
                    "El parecido estimado no acredita la identidad de una persona.",
                    "WeSpeaker’s ResNet34 model, trained on VoxCeleb, compares the two voiceprints. The "
                    "estimated similarity can’t verify anyone’s identity.",
                ),
                "body",
            ),
            (_download_text(download_mb), "body"),
            (
                tr(
                    "Depende algo del micrófono y de la sala: compara grabaciones hechas en condiciones parecidas.",
                    "The mic and room can affect the result. Compare recordings made in similar conditions.",
                ),
                "muted",
            ),
        ],
        tr("Descargar y medir", "Download and compare"),
        parent,
    )


class DropHint(ThemedWidget):
    """Icono grande del estado vacío."""

    def __init__(self, icon: str) -> None:
        super().__init__()
        self._icon = icon
        self.setFixedSize(40, 40)

    def paintEvent(self, event) -> None:
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainter

        p = QPainter(self)
        paint_icon(p, self._icon, QRectF(6, 6, 28, 28), theme.color("ink3"))
        p.end()


class VoiceCard(Card):
    """Tarjeta de una voz: vacía, cargando, grabando o con su forma de onda."""

    file_chosen = Signal(str)
    record_clicked = Signal()
    stop_clicked = Signal()
    play_clicked = Signal(float)  # segundo desde el que reproducir (−1 = desde el inicio del tramo)
    selection_changed = Signal()
    train_clicked = Signal()
    discard_clicked = Signal()
    guide_toggled = Signal(bool)  # oír la voz objetivo mientras grabo
    separate_clicked = Signal()  # separar la voz de la música (solo en la voz objetivo)
    restore_clicked = Signal()  # volver al audio de antes de separar
    cancel_separate_clicked = Signal()

    def __init__(self, kind: str, number: int, title: str, texts: Optional[dict] = None) -> None:
        super().__init__(padding=18)
        self.kind = kind
        self._texts = texts or {}  # para usar la tarjeta con otros textos (modo Imitar)
        self.setAcceptDrops(True)
        self.setMinimumHeight(262)
        # Las dos tarjetas, siempre de la misma altura: la que tenga más que enseñar marca la de las dos.
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self._drag_over = False
        self.body.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(NumberBadge(number))
        head.addWidget(label(title, "heading"))
        head.addStretch(1)
        self._head_buttons = QHBoxLayout()
        self._head_buttons.setSpacing(4)
        head.addLayout(self._head_buttons)
        self.body.addLayout(head)

        self._stack = QStackedLayout()
        self._stack.addWidget(self._page_empty())
        self._stack.addWidget(self._page_loading())
        self._stack.addWidget(self._page_recording())
        self._stack.addWidget(self._page_audio())
        self.body.addLayout(self._stack, 1)

    # ------------------------------------------------------------------ páginas

    def _guide_check(self) -> QCheckBox:
        box = QCheckBox(tr("Oír la voz objetivo mientras grabo", "Play the target voice while I record"))
        box.setCursor(Qt.CursorShape.PointingHandCursor)
        box.setToolTip(
            tr(
                "Al grabar, suena a la vez el tramo marcado de la voz objetivo, para imitarla.\n"
                "Usa auriculares: si suena por los altavoces, el micrófono también la recoge.",
                "The selected part of the target plays while you record so you can imitate it.\nUse "
                "headphones to keep your mic from picking up the speakers.",
            )
        )
        box.toggled.connect(self.guide_toggled.emit)
        box.hide()
        return box

    def set_guide(self, available: bool, checked: bool) -> None:
        """Muestra u oculta la opción de oír la voz objetivo al grabar (solo en «Tu voz»)."""
        for box in (getattr(self, "guide_check_empty", None), getattr(self, "guide_check_audio", None)):
            if box is None:
                continue
            box.blockSignals(True)
            box.setChecked(checked)
            box.blockSignals(False)
            box.setVisible(available)

    def _quiet(self, text: str, slot) -> QPushButton:
        b = QPushButton(text)
        b.setProperty("kind", "quiet")
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(slot)
        return b

    def _page_empty(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(8)
        lay.addStretch(1)
        if self.kind == "target":
            lay.addWidget(DropHint("upload"), 0, Qt.AlignmentFlag.AlignHCenter)
            text = label(self._texts.get("empty", tr(
                "Arrastra aquí un audio o un video con la voz a la que quieres acercarte",
                "Drag an audio or video file with your target voice here",
            )), "strong", wrap=True)
            text.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            lay.addWidget(text)
            choose = QPushButton(tr("Elegir archivo", "Choose file"))
            choose.setCursor(Qt.CursorShape.PointingHandCursor)
            choose.clicked.connect(self.choose_file)
            lay.addWidget(choose, 0, Qt.AlignmentFlag.AlignHCenter)
            hint = self._texts.get("hint", tr(
                "Bastan de 10 a 30 segundos de habla clara. Si tiene música de fondo, puedo quitarla.",
                "10 to 30 seconds of clear speech is enough. I can remove background music.",
            ))
        else:
            self._rec_btn = RoundButton("record", 60, "voice", tr(
                "Grabar mi voz (barra espaciadora)",
                "Record my voice (space bar)",
            ))
            self._rec_btn.clicked.connect(self.record_clicked.emit)
            lay.addWidget(self._rec_btn, 0, Qt.AlignmentFlag.AlignHCenter)
            text = label(self._texts.get("record", tr("Grabar mi voz", "Record my voice")), "strong")
            text.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            lay.addWidget(text)
            other = self._quiet(tr("o importar una grabación", "or import a recording"), self.choose_file)
            lay.addWidget(other, 0, Qt.AlignmentFlag.AlignHCenter)
            self.guide_check_empty = self._guide_check()
            lay.addWidget(self.guide_check_empty, 0, Qt.AlignmentFlag.AlignHCenter)
            hint = self._texts.get("hint", tr(
                "Si puedes, di la misma frase que la voz objetivo: así también comparo la melodía.",
                "If you can, say the same sentence as the target so I can compare the melody too.",
            ))
        self._empty_hint = label(hint, "muted", wrap=True)
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self._empty_hint)
        self._empty_error = label("", "warn", wrap=True)
        self._empty_error.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._empty_error.hide()
        lay.addWidget(self._empty_error)
        lay.addStretch(1)
        return page

    def _page_loading(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addStretch(1)
        self._load_spinner = Spinner(size=40)
        lay.addWidget(self._load_spinner, 0, Qt.AlignmentFlag.AlignHCenter)
        self._load_text = label(tr("Leyendo el archivo", "Reading file"), "body")
        self._load_text.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self._load_text)
        lay.addStretch(1)
        return page

    def _page_recording(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setSpacing(8)
        lay.addStretch(1)
        self._stop_btn = RoundButton("stop", 60, "voice", tr("Terminar la grabación", "Stop recording"))
        self._stop_btn.clicked.connect(self.stop_clicked.emit)
        lay.addWidget(self._stop_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        self._rec_time = QLabel("0:00")
        self._rec_time.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self._rec_time)
        meter_row = QHBoxLayout()
        meter_row.addStretch(1)
        self._rec_meter = LevelMeter()
        self._rec_meter.setFixedWidth(220)
        meter_row.addWidget(self._rec_meter)
        meter_row.addStretch(1)
        lay.addLayout(meter_row)
        self._rec_hint = label(tr(
            f"Pulsa el botón para terminar. Máximo {MAX_RECORD_S:.0f} segundos.",
            f"Press the button to stop. Limit {MAX_RECORD_S:.0f} seconds.",
        ), "muted")
        self._rec_hint.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self._rec_hint)
        self._rec_note = label("", "muted", wrap=True)
        self._rec_note.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._rec_note.hide()
        lay.addWidget(self._rec_note)
        lay.addStretch(1)
        theme.changed.connect(self._restyle)
        self._restyle()
        return page

    def _restyle(self) -> None:
        # La hoja de estilo general fija el tamaño de las etiquetas: aquí hay que pedirlo también por hoja.
        font = theme.font(28, "semibold", tabular=True)
        self._rec_time.setFont(font)
        self._rec_time.setStyleSheet(f"{theme.css_font('semibold')} font-size: 28px; color: {theme.p.ink};")

    def _page_audio(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        info = QHBoxLayout()
        info.setSpacing(8)
        self._name = label("", "strong")
        self._name.setMinimumWidth(60)
        self._duration = label("", "muted")
        info.addWidget(self._name, 0)
        info.addWidget(self._duration, 0)
        info.addStretch(1)
        lay.addLayout(info)
        self.wave = Waveform("target" if self.kind == "target" else "voice")
        self.wave.selection_changed.connect(lambda *_: self.selection_changed.emit())
        self.wave.seek.connect(self.play_clicked.emit)
        lay.addWidget(self.wave, 1)
        self._sel_hint = label("", "muted", wrap=True)
        self._sel_hint.hide()
        lay.addWidget(self._sel_hint)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        self.play_btn = RoundButton("play", 34, "plain", tr("Escuchar", "Listen"))
        self.play_btn.clicked.connect(lambda: self.play_clicked.emit(-1.0))
        bottom.addWidget(self.play_btn)
        text_col = QVBoxLayout()
        text_col.setSpacing(3)
        self._summary = label("", "body", wrap=True)
        self._progress = QProgressBar()
        self._progress.setRange(0, 1000)
        self._progress.setTextVisible(False)
        self._progress.hide()
        text_col.addWidget(self._summary)
        text_col.addWidget(self._progress)
        bottom.addLayout(text_col, 1)
        if self.kind == "target":
            self.train_btn = QPushButton(tr("Practicar en vivo", "Practice live"))
            self.train_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.train_btn.setToolTip(tr(
                "Lleva esta voz al modo En vivo como objetivo de tono y resonancia.",
                "Use this voice as your pitch and resonance target in Live mode.",
            ))
            self.train_btn.clicked.connect(self.train_clicked.emit)
            self.train_btn.setEnabled(False)
            bottom.addWidget(self.train_btn)
        lay.addLayout(bottom)
        if self.kind == "mine":
            self.guide_check_audio = self._guide_check()
            lay.addWidget(self.guide_check_audio, 0, Qt.AlignmentFlag.AlignLeft)
        else:
            lay.addWidget(self._separation_row())
        return page

    def _separation_row(self) -> QWidget:
        """Separar la voz de la música: se ofrece cuando hay algo de fondo."""
        self._sep_row = QWidget()
        row = QHBoxLayout(self._sep_row)
        row.setContentsMargins(0, 2, 0, 0)
        row.setSpacing(10)
        self.sep_btn = QPushButton(tr("Separar la voz de la música", "Separate voice from music"))
        self.sep_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sep_btn.setToolTip(
            tr(
                "Quita la música de fondo con un separador de pistas, para medir solo la voz.\n"
                "Todo ocurre en tu equipo; la primera vez hay que descargarlo.",
                "Remove background music with a track separator to measure just the voice.\nEverything "
                "runs on your computer after a one-time download.",
            )
        )
        self.sep_btn.clicked.connect(self.separate_clicked.emit)
        row.addWidget(self.sep_btn, 0)
        # Sin fondo detectado, la misma opción, discreta: la música no siempre se nota.
        self._sep_quiet = self._quiet(tr(
            "Separar la voz de la música",
            "Separate voice from music",
        ), self.separate_clicked.emit)
        self._sep_quiet.setToolTip(self.sep_btn.toolTip())
        row.addWidget(self._sep_quiet, 0)
        self._sep_cancel = self._quiet(tr("Cancelar", "Cancel"), self.cancel_separate_clicked.emit)
        row.addWidget(self._sep_cancel, 0)
        self._sep_text = label("", "muted", wrap=True)
        row.addWidget(self._sep_text, 100)
        self._sep_restore = self._quiet(tr("Volver al original", "Back to original"), self.restore_clicked.emit)
        self._sep_restore.setToolTip(tr(
            "Vuelve al audio tal como era, con la música.",
            "Restore the original audio with the music.",
        ))
        row.addWidget(self._sep_restore, 0)
        row.addStretch(1)  # sin texto, los botones no se estiran
        self._sep_row.hide()
        return self._sep_row

    def set_separation(self, state: str, refused: bool = False) -> None:
        """Estado de la separación: "" (nada), "offer" (hay fondo), "maybe" (no se notó fondo), "working" o "done"."""
        if self.kind != "target":
            return
        texts = {
            "offer": tr(
                "Tarda más o menos lo que dura el tramo marcado.",
                "This takes about as long as the selection lasts.",
            )
            if refused
            else tr(
                "Si lo de fondo es música, la quito para comparar también lo demás.",
                "If the background is music, I can remove it to compare the other measures too.",
            ),
            "maybe": tr(
                "Por si tiene música de fondo y no la noté.",
                "Use this if I missed any background music.",
            ),
            "done": tr(
                "Es la voz separada de la música. Si alguien cantaba de fondo, su voz sigue ahí.",
                "The music has been removed. Any backing vocals are still there.",
            ),
        }
        self._sep_state = state
        self._sep_row.setVisible(bool(state))
        self.sep_btn.setVisible(state == "offer")
        self._sep_quiet.setVisible(state == "maybe")
        self._sep_restore.setVisible(state == "done")
        self._sep_cancel.setVisible(state == "working")
        self._sep_text.setText(texts.get(state, ""))
        self._sep_text.setVisible(state in texts)

    @property
    def separation_state(self) -> str:
        return getattr(self, "_sep_state", "") if self.kind == "target" else ""

    # ------------------------------------------------------------------ estados

    def _set_head_buttons(self, buttons: list) -> None:
        while self._head_buttons.count():
            w = self._head_buttons.takeAt(0).widget()
            if w:
                w.deleteLater()
        for b in buttons:
            self._head_buttons.addWidget(b)

    def show_empty(self, error: str = "") -> None:
        self.wave.set_audio(None)
        self._name.clear()
        self._name.setToolTip("")
        self._load_text.clear()
        self._summary.clear()
        self._progress.hide()
        self._empty_error.setText(error)
        self._empty_error.setVisible(bool(error))
        self._set_head_buttons([])
        self._stack.setCurrentIndex(0)

    def show_loading(self, text: str) -> None:
        self._load_text.setText(text)
        self._set_head_buttons([])
        self._stack.setCurrentIndex(1)

    def show_recording(self) -> None:
        self._rec_time.setText("0:00")
        self._stop_btn.setToolTip(tr("Terminar la grabación", "Stop recording"))
        self._stop_btn.set_icon("stop")
        self._stop_btn.set_pulse(0.0)
        self.set_recording_note("")
        self._set_head_buttons([])
        self._stack.setCurrentIndex(2)

    def set_recording_note(self, text: str) -> None:
        self._rec_note.setText(text)
        self._rec_note.setVisible(bool(text))

    def update_recording(self, seconds: float, level_db: float, clipping: bool, pulse: float) -> None:
        self._rec_time.setText(f"{int(seconds) // 60}:{int(seconds) % 60:02d}")
        self._rec_meter.set_level(level_db, clipping)
        self._stop_btn.set_pulse(pulse)
        self._rec_hint.setText(
            tr(
                "Estás saturando el micrófono: aléjate un poco o baja el volumen de entrada.",
                "Your mic is clipping. Move back a little or lower the input volume.",
            )
            if clipping
            else tr(
                f"Pulsa el botón para terminar. Máximo {MAX_RECORD_S:.0f} segundos.",
                f"Press the button to stop. Limit {MAX_RECORD_S:.0f} seconds.",
            )
        )

    def show_audio(self, samples: np.ndarray, rate: int, name: str, selection: tuple) -> None:
        total = samples.size / rate
        self._name.setText(elide(name, theme.font(13, "medium"), 300))
        self._name.setToolTip(f"<qt>{escape(name)}</qt>")
        self._duration.setText(f"{int(total) // 60}:{int(total) % 60:02d}")
        self.wave.set_audio(samples, rate, selection)
        self.wave.set_selectable(True)
        trimmed = (selection[1] - selection[0]) < total - 0.05
        self._sel_hint.setVisible(trimmed)
        if trimmed:
            self._sel_hint.setText(
                tr(
                    f"Analizo el tramo marcado ({selection[1] - selection[0]:.0f} s, el que tiene más voz). "
                    f"Arrastra sus bordes para cambiarlo.",
                    f"I’ll analyze the selected {selection[1] - selection[0]:.0f} s with the most speech. "
                    f"Drag the edges to adjust.",
                )
            )
        if self.kind == "target":
            self._set_head_buttons(
                [
                    self._quiet(self._texts.get("change", tr("Cambiar de voz", "Change voice")), self.choose_file),
                    self._quiet(tr("Quitar", "Remove"), self.discard_clicked.emit),
                ]
            )
        else:
            self._set_head_buttons(
                [
                    self._quiet(tr("Grabar de nuevo", "Record again"), self.record_clicked.emit),
                    self._quiet(tr("Importar", "Import"), self.choose_file),
                    self._quiet(tr("Quitar", "Remove"), self.discard_clicked.emit),
                ]
            )
        self._summary.setText("")
        self._progress.hide()
        self._stack.setCurrentIndex(3)

    def show_full_audio(self, samples: np.ndarray, rate: int, name: str) -> None:
        """Imitar y Pronunciar usan el audio entero, sin selección de tramo."""
        self.show_audio(samples, rate, name, (0.0, samples.size / rate))
        self.wave.set_selectable(False)

    def set_busy(self, fraction: float, text: str) -> None:
        self._progress.show()
        self._progress.setValue(int(fraction * 1000))
        self._summary.setProperty("role", "muted")
        self._summary.setText(text)
        self._repolish(self._summary)

    def set_summary(self, text: str, warn: bool = False) -> None:
        self._progress.hide()
        self._summary.setProperty("role", "warn" if warn else "body")
        self._summary.setText(text)
        self._repolish(self._summary)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def spin(self) -> None:
        self._load_spinner.advance()

    def set_playing(self, playing: bool, position: Optional[float] = None) -> None:
        self.play_btn.set_icon("stop" if playing else "play")
        self.play_btn.setToolTip(tr("Detener", "Stop") if playing else tr("Escuchar", "Listen"))
        self.wave.set_playhead(position if playing else None)

    # ------------------------------------------------------------------ archivos

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Elegir un audio o un video", "Choose an audio or video file"),
            "",
            file_dialog_filter(),
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if path:
            self.file_chosen.emit(path)

    def dragEnterEvent(self, event) -> None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if urls and urls[0].isLocalFile():
            event.acceptProposedAction()
            self._drag_over = True
            self.setStyleSheet(f"QFrame#card {{ border: 2px solid {theme.p.target}; }}")

    def dragLeaveEvent(self, event) -> None:
        self._drag_over = False
        self.setStyleSheet("")

    def dropEvent(self, event) -> None:
        self._drag_over = False
        self.setStyleSheet("")
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            self.file_chosen.emit(urls[0].toLocalFile())
            event.acceptProposedAction()


class CompareView(QWidget):
    train_requested = Signal(object)  # LiveTargets
    target_changed = Signal()

    def __init__(self, engine: AudioEngine, service: worker.AnalysisService, store: Optional[Store] = None, parent=None) -> None:
        super().__init__(parent)
        self.engine, self.service = engine, service
        self.store = store or Store()
        self.target = Slot("target")
        self.mine = Slot("mine")
        self._melody_job: Optional[int] = None
        self._device_index: Optional[int] = None
        self._solfege = True
        self._recording = False
        self._guide_audio: Optional[tuple] = None  # (muestras, frecuencia) de la voz objetivo que sonó al grabar
        self._settings = QSettings(settings_path(), QSettings.Format.IniFormat)
        self._guide_on = self._settings.value("oir_objetivo_al_grabar", False, type=bool)
        self._pulse = 0.0
        self._comparison = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = VScroll()
        outer.addWidget(scroll)
        content = QWidget()
        self._scroll = scroll
        lay = QVBoxLayout(content)
        lay.setContentsMargins(20, 6, 20, 24)
        lay.setSpacing(16)

        cards = QHBoxLayout()
        cards.setSpacing(16)
        self.target_card = VoiceCard("target", 1, tr("La voz a la que quieres llegar", "Target voice"))
        self.mine_card = VoiceCard("mine", 2, tr("Tu voz", "Your voice"))
        cards.addWidget(self.target_card, 1)
        cards.addWidget(self.mine_card, 1)
        lay.addLayout(cards)

        self._status_row = QWidget()
        status = QHBoxLayout(self._status_row)
        status.setContentsMargins(4, 2, 4, 2)
        status.setSpacing(12)
        self._status_spinner = Spinner(size=30)
        self._status_text = label("", "body", wrap=True)
        status.addWidget(self._status_spinner)
        status.addWidget(self._status_text, 1)
        lay.addWidget(self._status_row)

        self._intro = self._intro_card()
        lay.addWidget(self._intro)

        self.results = ResultsPanel()
        self.results.train_requested.connect(self._emit_train)
        self.results.identity_requested.connect(self.enable_identity)
        self._identity_job: Optional[int] = None  # preparando el medidor de identidad
        self._vp_jobs: dict = {}  # huellas pendientes: trabajo -> "target" / "mine"
        lay.addWidget(self.results)
        lay.addStretch(1)
        scroll.set_content(content)

        # La voz se busca al pulsar, no al conectar: «Quitar» la cambia por una nueva.
        for card, kind in ((self.target_card, "target"), (self.mine_card, "mine")):
            card.file_chosen.connect(lambda path, k=kind: self.import_file(self._slot(k), path))
            card.selection_changed.connect(lambda k=kind: self._selection_changed(self._slot(k)))
            card.play_clicked.connect(lambda start, k=kind: self._toggle_play(self._slot(k), start))
        self.mine_card.record_clicked.connect(self.start_recording)
        self.mine_card.stop_clicked.connect(self.finish_recording)
        self.mine_card.discard_clicked.connect(self._discard_mine)
        self.mine_card.guide_toggled.connect(self._set_guide)
        self.target_card.train_clicked.connect(self._emit_train)
        self.target_card.discard_clicked.connect(self._discard_target)
        self.target_card.separate_clicked.connect(self.separate_target)
        self.target_card.restore_clicked.connect(self.restore_original)
        self.target_card.cancel_separate_clicked.connect(self.cancel_separation)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._set_status("")
        QTimer.singleShot(0, self._restore_target)

    # ------------------------------------------------------------------ utilidades

    def _intro_card(self) -> Card:
        """Qué se va a comparar, para que el resultado no sea una sorpresa."""
        card = Card(padding=20)
        card.body.setSpacing(12)
        card.body.addWidget(label(tr("Lo que voy a comparar", "What I’ll compare"), "heading"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(36)
        grid.setVerticalSpacing(12)
        items = [
            (tr("Tono", "Pitch"), tr(
                "Lo agudo o grave que suena la voz, y en qué zona se mueve al hablar.",
                "How high or low the voice sounds and its usual range in speech.",
            )),
            (tr("Resonancia", "Resonance"), tr(
                "Si la voz suena clara u oscura. Depende de la forma de la boca y la garganta, no del tono.",
                "How light or dark the voice sounds. It depends on the shape of the mouth and throat, "
                "independently of pitch.",
            )),
            (tr("Entonación", "Intonation"), tr(
                "Cuánto sube y baja la melodía al hablar: plana o expresiva.",
                "How much the melody rises and falls in speech, from flat to expressive.",
            )),
            (tr("Claridad", "Clarity"), tr(
                "La prominencia del patrón periódico (CPPS). También influyen el volumen y el ruido.",
                "How prominent the repeating pattern is (CPPS). Volume and noise also affect it.",
            )),
            (tr("Ritmo", "Rhythm"), tr(
                "A qué velocidad se habla y cuánto tiempo se va en pausas.",
                "How fast you speak and how much time you spend pausing.",
            )),
            (tr("Vocales", "Vowels"), tr(
                "Cuánto se diferencian entre sí la a, la e, la i, la o y la u.",
                "How distinct the vowel sounds are from one another.",
            )),
            (tr("Brillo", "Brightness"), tr(
                "Si el timbre suena brillante y metálico u opaco y apagado.",
                "Whether the tone sounds bright and metallic or dull and muted.",
            )),
            (tr("Soplo", "Breathiness"), tr(
                "Diferencia entre los dos primeros armónicos (H1–H2). También cambia con la vocal.",
                "The difference between the first two harmonics (H1–H2). It also varies with the vowel.",
            )),
            (tr("Identidad", "Identity"), tr(
                "Parecido entre huellas de voz. Es opcional y se descarga aparte.",
                "How similar the voiceprints are. This requires a separate, optional download.",
            )),
        ]
        for i, (name, text) in enumerate(items):
            cell = QVBoxLayout()
            cell.setSpacing(2)
            cell.addWidget(label(name, "strong"))
            cell.addWidget(label(text, "body", wrap=True))
            cell.addStretch(1)
            grid.addLayout(cell, i // 3, i % 3)
        for col in range(3):
            grid.setColumnStretch(col, 1)
        card.body.addLayout(grid)
        card.body.addWidget(
            label(tr(
                "Si las dos grabaciones dicen la misma frase, comparo además la melodía punto por punto.",
                "If both recordings use the same sentence, I’ll also compare the melody point by point.",
            ), "muted", wrap=True)
        )
        return card

    def _slot(self, kind: str) -> Slot:
        return self.target if kind == "target" else self.mine

    def _card(self, slot: Slot) -> VoiceCard:
        return self.target_card if slot.kind == "target" else self.mine_card

    def _set_status(self, text: str, busy: bool = False) -> None:
        if not text:
            both = self.target.profile is not None and self.mine.profile is not None
            if both and self._comparison is not None:
                self._status_row.hide()
                self._intro.hide()
                return
            if self.target.samples is None and self.mine.samples is None:
                text = tr(
                    "Pon una voz objetivo y graba la tuya. Te diré en qué se parecen, en qué no y qué "
                    "practicar para acercarte.",
                    "Choose a target voice and record your own. I’ll show you where they match, where "
                    "they differ and what to practice.",
                )
            elif self.target.samples is None:
                text = tr(
                    "Falta la voz objetivo: importa un audio de la voz a la que quieres llegar.",
                    "Import a recording of the voice you want to match.",
                )
            elif self.mine.samples is None:
                text = tr(
                    "Ahora graba tu voz para compararla con el objetivo.",
                    "Now record your voice to compare it with the target.",
                )
            else:
                text = ""
        self._status_row.setVisible(bool(text))
        self._status_text.setText(text)
        self._status_spinner.setVisible(busy)
        self._intro.setVisible(self._comparison is None)

    def set_device(self, index: Optional[int]) -> None:
        self._device_index = index

    def set_solfege(self, solfege: bool) -> None:
        self._solfege = solfege
        self.results.set_solfege(solfege)
        for slot in (self.target, self.mine):
            if slot.profile is not None:
                self._show_summary(slot)

    def _summary(self, p: VoiceProfile) -> str:
        background = background_level(p)
        note = note_name(p.f0_median_hz, self._solfege)
        text = tr(
            f"Mediana del tono {p.f0_median_hz:.0f} Hz ({note})",
            f"Median pitch {p.f0_median_hz:.0f} Hz ({note})",
        )
        if p.resonance_reliable and p.vtl_cm > 0 and background < 2:
            text += tr(
                f", tracto vocal aparente {p.vtl_cm:.1f} cm",
                f", apparent vocal tract length {p.vtl_cm:.1f} cm",
            )
        text += "."
        # El fondo se avisa aquí mismo, sin esperar a que haya comparación.
        if background >= 2:
            text += tr(
                " Hay música, ruido o eco de fondo: con este audio solo se pueden comparar el tono y el ritmo.",
                " Background music, noise or echo limits the comparison to pitch and rhythm.",
            )
        elif background == 1:
            text += tr(
                " Se oye algo de fondo: la claridad, el brillo y la entonación no se compararán.",
                " There’s sound in the background, so clarity, brightness and intonation won’t be compared.",
            )
        return text

    def _show_summary(self, slot: Slot) -> None:
        text = self._summary(slot.profile)
        if slot.note:
            text += " " + slot.note
        self._card(slot).set_summary(text, warn=background_level(slot.profile) >= 2 or bool(slot.note))

    def _target_key(self) -> str:
        a, b = self.target.source_selection()
        return f"{self.target.name}|{a:.1f}|{b:.1f}"

    # ------------------------------------------------------------------ voz objetivo guardada

    def _restore_target(self) -> None:
        saved = self.store.load_target()
        if not saved or self.target.samples is not None:
            return
        t = self.target
        t.samples, t.rate, t.name = saved["samples"], saved["sample_rate"], saved["name"]
        t.origin_s = saved["selection"][0]
        t.selection = (0.0, t.samples.size / t.rate)  # se guardó ya recortada al tramo analizado
        t.profile = saved["profile"]
        self.target_card.show_audio(t.samples, t.rate, t.display_name, t.selection)
        self._update_guide_option()
        if t.profile.analysis_version < ANALYSIS_VERSION:
            # La midió una versión anterior, que no miraba todo lo de ahora (el fondo, por ejemplo).
            self._analyze(t)
            return
        self._show_summary(t)
        self.target_card.train_btn.setEnabled(True)
        self._update_separation_option()
        self._set_status("")

    def _discard_target(self) -> None:
        self._stop_playback()
        self._cancel(self.target)
        self.target = Slot("target")
        self.target_changed.emit()
        cleared = self.store.clear_target()
        self._comparison = None
        self.results.clear()
        self.target_card.show_empty("" if cleared else tr(
            "No pude retirar toda la copia guardada. Revisa la carpeta de datos.",
            "I couldn’t remove the entire saved copy. Check the data folder.",
        ))
        self.target_card.train_btn.setEnabled(False)
        self._update_guide_option()
        self._update_separation_option()
        self._set_status("")

    def _discard_mine(self, error: str = "") -> None:
        """Quita tu grabación sin grabar otra: la siguiente, cuando estés listo."""
        if self._recording:
            return
        self._stop_playback()
        self._cancel(self.mine)
        self.mine = Slot("mine")
        self._comparison = None
        self.results.clear()
        self.mine_card.show_empty(error)
        self._update_guide_option()
        self._set_status("")

    # ------------------------------------------------------------------ oír el objetivo al grabar

    def _set_guide(self, on: bool) -> None:
        self._guide_on = bool(on)
        self._settings.setValue("oir_objetivo_al_grabar", self._guide_on)
        self._update_guide_option()

    def _update_guide_option(self) -> None:
        self.mine_card.set_guide(self.target.samples is not None, self._guide_on)

    def target_audio(self) -> Optional[tuple]:
        """(muestras, frecuencia, tiempos, tono) del tramo analizado de la voz objetivo, o ``None``.

        Los tiempos y el tono son la curva medida, que en el modo En vivo se dibuja mientras suena.
        """
        t = self.target
        if t.samples is None or t.profile is None:
            return None
        return t.segment(), t.rate, list(t.profile.times_s), list(t.profile.f0_hz)

    # ------------------------------------------------------------------ separar la voz de la música

    def _update_separation_option(self) -> None:
        """Ofrece separar la voz cuando hay algo de fondo; si ya se separó, ofrece volver al original."""
        t = self.target
        refused = t.profile is None and t.error in BACKGROUND_REFUSALS
        if t.samples is None:
            state = ""
        elif t.sep_job is not None:
            state = "working"
        elif t.original is not None:
            state = "done"
        elif is_separated(t.name) or t.profile_job is not None or t.load_job is not None:
            state = ""
        elif refused or (t.profile is not None and background_level(t.profile) >= 1):
            state = "offer"
        elif t.profile is not None:
            state = "maybe"  # hay músicas que se confunden con la voz y no se notan
        else:
            state = ""
        self.target_card.set_separation(state, refused=refused)

    def _confirm_separator(self) -> bool:
        """La primera vez: explica qué se va a descargar y pide permiso."""
        return separator_dialog(separator.download_size_mb(), self).exec() == QDialog.DialogCode.Accepted

    def separate_target(self) -> None:
        t = self.target
        if t.samples is None or t.sep_job is not None or t.profile_job is not None or t.load_job is not None:
            return
        if separator.is_ready():
            self._start_separation(separator.model_path())
            return
        if not self._confirm_separator():
            return
        # Se instala y se descarga lo que falte desde un proceso aparte; la ventana sigue respondiendo.
        t.sep_job = self.service.submit(worker.job_prepare_components, ["separador"], sys.executable)
        self.target_card.set_busy(0.0, tr("Preparando el separador de voz", "Preparing the voice separator"))
        self._update_separation_option()

    def _start_separation(self, model: str) -> None:
        t = self.target
        t.sep_job = self.service.submit(worker.job_separate, t.segment(), t.rate, model)
        self.target_card.set_busy(0.0, tr("Separando la voz de la música", "Separating voice from music"))
        self._update_separation_option()

    def cancel_separation(self) -> None:
        """Deja de esperar la separación y vuelve a enseñar lo que había."""
        t = self.target
        if t.sep_job is None:
            return
        self.service.cancel(t.sep_job)
        t.sep_job = None
        self._show_target_state()
        self._update_separation_option()

    def _show_target_state(self) -> None:
        """El resumen de la voz objetivo como estaba (medida, o por qué no se pudo medir)."""
        t = self.target
        if t.profile is not None:
            self._show_summary(t)
        elif t.error:
            self.target_card.set_summary(self._shown_error(t), warn=True)
        else:
            self.target_card.set_summary("")

    @staticmethod
    def _shown_error(slot: Slot) -> str:
        """Por qué no se pudo medir, dicho para esta tarjeta."""
        if slot.kind != "target" or slot.error not in BACKGROUND_REFUSALS:
            return slot.error
        return SEPARATED_STILL_MIXED if is_separated(slot.name) else TARGET_REFUSALS[slot.error]

    def _finish_separation(self, samples: np.ndarray, rate: int) -> None:
        t = self.target
        original = t.original or (t.samples, t.rate, t.name, t.selection, t.origin_s)
        self._stop_target_preview()
        t.origin_s = t.source_selection()[0]
        self._set_audio(t, samples, rate, separated_name(original[2]))
        t.original = original
        self._update_separation_option()

    def restore_original(self) -> None:
        """Vuelve al audio de antes de separar la voz (con su música) y lo mide otra vez."""
        t = self.target
        if t.original is None or t.sep_job is not None:
            return
        samples, rate, name, selection, t.origin_s = t.original
        self._stop_target_preview()
        self._cancel(t)
        t.original = None
        self._set_audio(t, samples, rate, name, selection=selection)

    def _stop_target_preview(self) -> None:
        """Calla la voz objetivo si se estaba escuchando (pero no si suena de guía mientras grabas)."""
        if self.engine.play_tag == "target":
            self._stop_playback()

    # ------------------------------------------------------------------ importar

    def import_file(self, slot: Slot, path: str) -> None:
        if self._recording:
            return
        self._stop_playback()
        self._cancel(slot)
        slot.loading_name = os.path.basename(path)  # el nombre cambia cuando el archivo se haya leído bien
        slot.load_job = self.service.submit(worker.job_load_audio, path)
        self._card(slot).show_loading(tr("Leyendo ", "Reading ") + elide(slot.loading_name, theme.font(13), 260))

    def _cancel(self, slot: Slot) -> None:
        for attr in ("load_job", "profile_job", "sep_job"):
            job = getattr(slot, attr)
            if job is not None:
                self.service.cancel(job)
                setattr(slot, attr, None)
        for job, kind in list(self._vp_jobs.items()):
            if kind == slot.kind:
                self.service.cancel(job)
                del self._vp_jobs[job]
                slot.voiceprint_tried = False
        if self._melody_job is not None:
            self.service.cancel(self._melody_job)
            self._melody_job = None

    def _set_audio(
        self, slot: Slot, samples: np.ndarray, rate: int, name: str, note: str = "", selection: Optional[tuple] = None
    ) -> None:
        slot.samples, slot.rate, slot.name, slot.profile, slot.note = samples, rate, name, None, note
        total = samples.size / rate
        if selection is None:
            selection = best_window(samples, rate, 30.0) if total > MAX_SELECTION_S else (0.0, total)
        slot.selection = selection
        self._card(slot).show_audio(samples, rate, slot.display_name, slot.selection)
        self._update_guide_option()
        self._analyze(slot)

    def _selection_changed(self, slot: Slot) -> None:
        slot.selection = self._card(slot).wave.selection()
        self._stop_playback()
        self._analyze(slot)

    def _analyze(self, slot: Slot) -> None:
        self._cancel(slot)
        self._comparison = None
        self.results.clear()
        slot.profile, slot.error, slot.voiceprint_tried = None, "", False
        slot.profile_job = self.service.submit(worker.job_profile, slot.segment(), slot.rate, self._voiceprint_model())
        self._card(slot).set_busy(0.0, tr("Midiendo la voz", "Analyzing voice"))
        if slot.kind == "target":
            self.target_changed.emit()
            self.target_card.train_btn.setEnabled(False)
            self._update_separation_option()
        self._set_status("")

    # ------------------------------------------------------------------ grabar

    def start_recording(self) -> None:
        """Abre el micrófono y empieza a grabar."""
        if self._recording:
            return
        self._stop_playback()
        try:
            self.engine.open_input(self._device_index, low_latency=False)
        except AudioError as exc:
            self.engine.close_input()
            self._show_record_error(str(exc))
            return
        self._begin_recording()

    def _show_record_error(self, message: str) -> None:
        if self.mine.samples is None:
            self.mine_card.show_empty(message)
        else:
            self._restore_mine_view()
            self.mine_card.set_summary(message, warn=True)

    def _restore_mine_view(self) -> None:
        """Vuelve a enseñar la grabación que había (si la nueva no pudo empezar)."""
        m = self.mine
        if m.samples is None:
            self.mine_card.show_empty()
            return
        self.mine_card.show_audio(m.samples, m.rate, m.name, m.selection)
        if m.profile is not None:
            self._show_summary(m)
        elif m.profile_job is not None:
            self.mine_card.set_busy(0.0, tr("Midiendo la voz", "Analyzing voice"))

    def _begin_recording(self) -> None:
        self._cancel(self.mine)
        try:
            self.engine.start_recording(MAX_RECORD_S)
        except AudioError as exc:
            self.engine.close_input()
            self._show_record_error(str(exc))
            return
        self._recording = True
        self.mine_card.show_recording()
        self._guide_audio = None
        if self._guide_on and self.target.samples is not None:
            segment = self.target.segment()
            try:
                self.engine.play(segment, self.target.rate, tag=GUIDE_TAG)
                self._guide_audio = (segment, self.target.rate)
                self.mine_card.set_recording_note(tr(
                    "Suena la voz objetivo para que la imites. Con auriculares no se cuela en tu grabación.",
                    "The target is playing so you can imitate it. Use headphones to keep it out of your recording.",
                ))
            except AudioError as exc:
                self.mine_card.set_recording_note(str(exc))

    def toggle_recording(self) -> None:
        if self._recording:
            self.finish_recording()
        else:
            self.start_recording()

    def finish_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        samples, rate = self.engine.stop_recording()
        self.engine.close_input()
        guide, self._guide_audio = self._guide_audio, None
        if self.engine.play_tag == GUIDE_TAG:
            self.engine.stop_playback()
        if samples.size < MIN_RECORD_S * max(1, rate):
            self._discard_mine(tr(
                "La grabación duró muy poco. Habla al menos unos segundos seguidos.",
                "The recording was too short. Speak for at least a few seconds without pausing.",
            ))
            return
        if float(np.max(np.abs(samples))) < 1e-4:
            self._discard_mine(
                tr(
                    "La grabación salió en silencio. Comprueba que el micrófono elegido sea el correcto y que "
                    "Praatica tenga permiso para usarlo.",
                    "The recording was silent. Check that you selected the right mic and that Praatica "
                    "has permission to use it.",
                )
            )
            return
        # Si sonó la voz objetivo, se comprueba que no se haya colado por el micrófono.
        note = BLEED_NOTE if guide is not None and bleeds(samples, rate, guide[0], guide[1]) else ""
        self._set_audio(self.mine, samples, rate, tr("Tu grabación", "Your recording"), note=note)

    # ------------------------------------------------------------------ escuchar

    def _toggle_play(self, slot: Slot, start: float) -> None:
        if slot.samples is None or self._recording:
            return
        if self.engine.playing and self.engine.play_tag == slot.kind and start < 0:
            self._stop_playback()
            return
        a, b = slot.selection
        begin = a if start < 0 else start
        end = b if begin < b - 0.05 else slot.samples.size / slot.rate
        self._play_offset = begin
        try:
            self.engine.play(slot.samples[int(begin * slot.rate) : int(end * slot.rate)], slot.rate, tag=slot.kind)
        except AudioError as exc:
            self._card(slot).set_summary(str(exc), warn=True)

    def _stop_playback(self) -> None:
        self.engine.stop_playback()
        self.target_card.set_playing(False)
        self.mine_card.set_playing(False)

    # ------------------------------------------------------------------ ciclo

    def _tick(self) -> None:
        if self._recording:
            self._pulse = (self._pulse + 0.03) % 1.0
            level_db, peak = self.engine.level()
            self.mine_card.update_recording(self.engine.recorded_seconds, level_db, peak >= 0.985, self._pulse)
            if not self.engine.recording:  # se alcanzó el máximo
                self.finish_recording()
        for slot in (self.target, self.mine):
            card = self._card(slot)
            if slot.load_job is not None:
                card.spin()
            playing = self.engine.playing and self.engine.play_tag == slot.kind
            offset = self._play_offset
            if slot.kind == "target" and self.engine.playing and self.engine.play_tag == GUIDE_TAG:
                playing, offset = True, slot.selection[0]  # la voz objetivo suena mientras grabas: se ve por dónde va
            card.set_playing(playing, offset + self.engine.playback_seconds if playing else None)
        if self._status_spinner.isVisible():
            self._status_spinner.advance()

    _play_offset = 0.0

    def handle_job(self, event: worker.JobEvent) -> bool:
        if self._handle_identity(event):
            return True
        if event.job_id == self.target.sep_job:
            self._handle_separation(event)
            return True
        for slot in (self.target, self.mine):
            card = self._card(slot)
            if event.job_id == slot.load_job:
                if event.kind == "progress":
                    return True
                slot.load_job = None
                if event.kind == "error":
                    if slot.samples is None:
                        card.show_empty(event.message)
                    else:  # se queda el audio que había
                        card.show_audio(slot.samples, slot.rate, slot.display_name, slot.selection)
                        card.set_summary(event.message, warn=True)
                        if slot.kind == "target":
                            self._update_separation_option()
                else:
                    samples, rate = event.result
                    slot.original = None  # otro audio: ya no hay a qué volver
                    slot.origin_s = 0.0
                    self._set_audio(slot, samples, rate, slot.loading_name)
                return True
            if event.job_id == slot.profile_job:
                if event.kind == "progress":
                    card.set_busy(event.fraction, event.message or tr("Midiendo la voz", "Analyzing voice"))
                    return True
                slot.profile_job = None
                if event.kind == "error":
                    slot.error = event.message
                    card.set_summary(self._shown_error(slot), warn=True)
                    # Lo que hubiera en pantalla era la comparación con otro audio: ya no vale.
                    self._comparison = None
                    self.results.clear()
                    self._set_status("")
                else:
                    slot.profile = event.result
                    self._show_summary(slot)
                    if slot.kind == "target":
                        self.store.save_target(slot.name, slot.segment(), slot.rate, slot.source_selection(), slot.profile)
                        self.target_card.train_btn.setEnabled(True)
                    self._maybe_compare()
                if slot.kind == "target":
                    self._update_separation_option()
                return True
        if event.job_id == self._melody_job:
            if event.kind == "progress":
                return True
            self._melody_job = None
            self._finish_comparison(event.result if event.kind == "done" else None)
            return True
        return False

    def _handle_separation(self, event: worker.JobEvent) -> None:
        t, card = self.target, self.target_card
        if event.kind == "progress":
            card.set_busy(event.fraction, event.message or tr(
                "Separando la voz de la música",
                "Separating voice from music",
            ))
            return
        t.sep_job = None
        if event.kind == "error":
            card.set_summary(event.message, warn=True)  # y se puede volver a intentar
            self._update_separation_option()
        elif isinstance(event.result, dict):  # el separador quedó listo: ahora, a separar
            self._start_separation(event.result["separador"])
        else:
            samples, rate = event.result
            self._finish_separation(samples, rate)

    # ------------------------------------------------------------------ identidad (huella de voz)

    def _voiceprint_model(self) -> Optional[str]:
        return voiceprint.model_path() if voiceprint.is_ready() else None

    def _confirm_identity(self) -> bool:
        return identity_dialog(voiceprint.download_size_mb(), self).exec() == QDialog.DialogCode.Accepted

    def enable_identity(self) -> None:
        """«Medir también la identidad»: prepara el medidor (con permiso, la primera vez) y compara otra vez."""
        if self._identity_job is not None:
            return
        if not voiceprint.is_ready():
            if not self._confirm_identity():
                return
            self._identity_job = self.service.submit(worker.job_prepare_components, ["huella"], sys.executable)
            self._set_status(tr("Preparando el medidor de identidad", "Preparing the identity tool"), busy=True)
            return
        for slot in (self.target, self.mine):
            slot.voiceprint_tried = False
        self._maybe_compare()

    def _missing_voiceprints(self) -> bool:
        """Pide la huella de los perfiles que no la tienen. ``True`` si hay que esperarlas."""
        model = self._voiceprint_model()
        if model is None:
            return False
        for slot in (self.target, self.mine):
            if slot.profile is None or slot.profile.voiceprint or slot.voiceprint_tried:
                continue
            if slot.kind in self._vp_jobs.values():
                continue
            slot.voiceprint_tried = True
            self._vp_jobs[self.service.submit(worker.job_voiceprint, slot.segment(), slot.rate, model)] = slot.kind
        if self._vp_jobs:
            self._set_status(tr("Midiendo la identidad de la voz", "Comparing voiceprints"), busy=True)
            return True
        return False

    def _handle_identity(self, event: worker.JobEvent) -> bool:
        if event.job_id == self._identity_job:
            if event.kind == "progress":
                self._set_status(event.message or tr(
                    "Preparando el medidor de identidad",
                    "Preparing the identity tool",
                ), busy=True)
                return True
            self._identity_job = None
            if event.kind == "error":
                self._status_row.show()
                self._status_text.setText(event.message)
                self._status_spinner.hide()
            else:
                self.enable_identity()
            return True
        if event.job_id in self._vp_jobs:
            if event.kind == "progress":
                return True
            slot = self._slot(self._vp_jobs.pop(event.job_id))
            if event.kind == "done" and slot.profile is not None and event.result:
                slot.profile.voiceprint = list(event.result)
                if slot.kind == "target":  # que se recuerde ya con su huella
                    self.store.save_target(slot.name, slot.segment(), slot.rate, slot.source_selection(), slot.profile)
            if not self._vp_jobs:
                self._maybe_compare()
            return True
        return False

    def _maybe_compare(self) -> None:
        if self.target.profile is None or self.mine.profile is None:
            self._set_status("")
            return
        if self._missing_voiceprints():
            return
        seg_t, seg_m = self.target.segment(), self.mine.segment()
        short = seg_t.size / self.target.rate <= MELODY_MAX_S and seg_m.size / self.mine.rate <= MELODY_MAX_S
        if short:
            self._melody_job = self.service.submit(
                worker.job_melody, seg_m, self.mine.rate, self.mine.profile, seg_t, self.target.rate, self.target.profile
            )
            self._set_status(tr("Comparando las dos voces", "Comparing the two voices"), busy=True)
        else:
            self._finish_comparison(None)

    def _finish_comparison(self, melody) -> None:
        if self.target.profile is None or self.mine.profile is None:
            return
        c = compare_voices(self.mine.profile, self.target.profile, melody, self.target.display_name)
        self._comparison = c
        scores = {d.key: round(d.score, 1) for d in c.dimensions if d.reliable}
        history = self.store.add_attempt(self._target_key(), c.overall, scores)
        self.results.show_comparison(c, self.mine.profile, self.target.profile, history)
        self._set_status("")
        QTimer.singleShot(60, lambda: self._scroll.ensureWidgetVisible(self.results, 0, 40))

    def _emit_train(self) -> None:
        if self.target.profile is not None:
            label = os.path.splitext(self.target.display_name)[0]
            self.train_requested.emit(LiveTargets.from_profile(self.target.profile, label))

    # ------------------------------------------------------------------ salida

    def stop_audio(self) -> None:
        """Suelta el micrófono y los altavoces (al cambiar de modo o de dispositivo)."""
        self._stop_playback()
        self._guide_audio = None
        if self._recording:
            self._recording = False
            self.engine.stop_recording()
            self.engine.close_input()
            if self.mine.samples is None:
                self.mine_card.show_empty()
            else:
                self.mine_card.show_audio(self.mine.samples, self.mine.rate, self.mine.name, self.mine.selection)
                if self.mine.profile is not None:
                    self._show_summary(self.mine)

    def shutdown(self) -> None:
        self._timer.stop()
        self.stop_audio()
