"""Modo En vivo: el micrófono abierto y la voz dibujándose mientras hablas."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStackedLayout, QVBoxLayout, QWidget

from ..audio.engine import AudioEngine, AudioError
from ..core import worker
from ..core.bleed import BLEED_SCORE, bleed_score
from ..core.compare import LiveTargets
from ..core.live import LiveAnalyzer, RunningMedian, SessionStats
from ..core.notes import note_name
from ..core.profile import SPEED_OF_SOUND, delta_f_to_vtl, vtl_to_delta_f
from ..i18n import tr
from .gauges import BarGauge, ResonanceGauge
from .pitch_canvas import PitchCanvas
from .theme import theme
from .vowel_chart import VowelChart
from .widgets import Card, Combo, RoundButton, StatusChip, label, rule

# Referencias típicas para practicar sin una voz objetivo. Los tonos son los
# rangos habituales del habla adulta; las longitudes de tracto, las que mide
# este mismo programa en voces de cada tipo (aproximadas).
PRESETS = [
    (
        tr("Voz grave típica", "Typical low voice"), 85.0, 155.0, 115.0, 17.2,
        tr("Tono y resonancia habituales en voces masculinas adultas.", "Pitch and resonance typical of adult male voices."),
    ),
    (
        tr("Voz intermedia", "Mid-range voice"), 135.0, 185.0, 158.0, 15.8,
        tr("Entre los rangos habituales de voces masculinas y femeninas.", "Between typical male and female voice ranges."),
    ),
    (
        tr("Voz aguda típica", "Typical high voice"), 165.0, 255.0, 205.0, 14.4,
        tr("Tono y resonancia habituales en voces femeninas adultas.", "Pitch and resonance typical of adult female voices."),
    ),
]

EXERCISES = [
    (
        "libre",
        tr("Hablar libremente", "Free speech"),
        tr("Habla o lee en voz alta: tu voz aparecerá aquí.", "Speak or read aloud to see your voice here."),
    ),
    (
        "sostenida",
        tr("Vocal sostenida", "Sustained vowel"),
        tr(
            "Sostén una «a» a volumen cómodo durante dos segundos o más.\n"
            "Compara solo intentos en las mismas condiciones.",
            "Hold an “ah” sound at a comfortable volume for at least two seconds.\n"
            "Only compare attempts made under the same conditions.",
        ),
    ),
    (
        "sirena",
        tr("Sirena", "Siren"),
        tr(
            "Con «uuu», desliza la voz desde tu nota más grave\nhasta la más aguda y vuelve a bajar.",
            "On an “oo” sound, glide from your lowest note\nto your highest and back down.",
        ),
    ),
]
MIN_SUSTAIN_S = 2.0
TARGET_TAG = "objetivo-en-vivo"  # la voz objetivo sonando en este modo
BLEED_WINDOW_S = 2.5  # cada tanto se mira si el micrófono la está oyendo por los altavoces
BLEED_EVERY_S = 1.0
HEADPHONES_HINT = tr(
    "Con auriculares puedes hablar a la vez que suena; con altavoces, escúchala y repite después.",
    "With headphones, you can speak along. With speakers, listen first and repeat afterward.",
)
BLEED_WARNING = tr(
    "El micrófono está oyendo la voz objetivo por los altavoces: usa auriculares o habla cuando termine.",
    "The mic is picking up the target voice from the speakers. Use headphones or wait until it ends.",
)
_PLAY_TARGET_TIP = tr("Escuchar la voz objetivo.\n", "Play the target voice.\n") + HEADPHONES_HINT


class _LiveThread(threading.Thread):
    """Lee el micrófono y saca cuadros analizados; la interfaz los recoge de ``frames``."""

    def __init__(self, engine: AudioEngine, analyzer: LiveAnalyzer) -> None:
        super().__init__(name="praatica-vivo", daemon=True)
        self.engine, self.analyzer = engine, analyzer
        self.frames: deque = deque()
        self.clock = 0.0
        self._halt = threading.Event()

    def run(self) -> None:
        last_end = -1.0
        need = self.analyzer.needed_samples
        while not self._halt.is_set():
            tail, t_end = self.engine.tail(need)
            if t_end > last_end and tail.size:
                last_end = t_end
                try:
                    out = self.analyzer.analyze(tail, t_end)
                except Exception:
                    out = []
                if out:
                    self.frames.extend(out)
                self.clock = t_end
            time.sleep(0.012)

    def stop(self) -> None:
        self._halt.set()


class StatTile(QWidget):
    """Un número de la sesión con su nombre encima."""

    def __init__(self, title: str, min_width: int = 118) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._title = label(title, "muted")
        self._value = QLabel("—")
        self._detail = label(" ", "muted")
        lay.addWidget(self._title)
        lay.addWidget(self._value)
        lay.addWidget(self._detail)
        self.setMinimumWidth(min_width)
        theme.changed.connect(self._restyle)
        self._restyle()

    def _restyle(self) -> None:
        # La hoja de estilo general fija el tamaño de letra de las etiquetas, así que aquí también va por hoja.
        font = theme.font(22, "semibold", tabular=True)
        self._value.setFont(font)
        self._value.setStyleSheet(f"{theme.css_font('semibold')} font-size: 22px; color: {theme.p.ink};")

    def set(self, value: str, detail: str = "") -> None:
        self._value.setText(value)
        self._detail.setText(detail or " ")


class LiveView(QWidget):
    """Pantalla del modo En vivo."""

    def __init__(self, engine: AudioEngine, service: worker.AnalysisService, parent=None) -> None:
        super().__init__(parent)
        self.engine, self.service = engine, service
        self._thread: Optional[_LiveThread] = None
        self._analyzer: Optional[LiveAnalyzer] = None
        self._stats = SessionStats()
        self._resonance = RunningMedian(45)
        self._recent_f0: deque = deque(maxlen=16)
        self._formant_recent: deque = deque(maxlen=5)
        self._last_vowel_wall = 0.0
        self._device_index: Optional[int] = None
        self._targets: Optional[LiveTargets] = None  # voz objetivo traída de Comparar
        self._target_audio: Optional[tuple] = None  # (muestras, frecuencia, tiempos, tono) de esa voz
        self._zone: Optional[tuple] = None
        self._target_vtl = 0.0
        self._target_centre = 0.0  # tono central del objetivo elegido (Hz)
        self._target_span = 0.0  # su recorrido (st), si se conoce
        self._target_playing = False
        self._next_bleed_check = 0.0
        self._bleed_seen = False
        self._calib_job: Optional[int] = None
        self._calib_voiced_mark = 0.0
        self._silence_warned = False
        self._solfege = True
        self._unvoiced_run = 0
        self._demo = False
        # El reloj del micrófono vuelve a cero cada vez que se abre. Para que
        # el trazo anterior no se mezcle con el nuevo, a cada sesión se le
        # suma lo ya transcurrido: el papel sigue corriendo sin volver atrás.
        self._clock_offset = 0.0
        self._last_clock = 0.0
        # Ejercicios
        self._exercise = "libre"
        self._sus_active = False
        self._sus_start = 0.0
        self._sus_last = 0.0
        self._sus_job: Optional[int] = None
        self._sus_duration = 0.0
        self._siren: list = []

        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._player_timer = QTimer(self)
        self._player_timer.setInterval(30)
        self._player_timer.timeout.connect(self._player_tick)
        self._apply_target_choice()
        self._refresh_stats()

    # ------------------------------------------------------------------ construcción

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 6, 20, 20)
        root.setSpacing(16)

        # --- izquierda: el papel del tono
        left = Card(padding=0)
        left.body.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(18, 14, 18, 8)
        top.setSpacing(10)
        self._zone_chip = StatusChip()
        self._hint = label("", "muted")
        top.addWidget(label(tr("Tono", "Pitch"), "heading"))
        top.addWidget(self._zone_chip)
        top.addStretch(1)
        top.addWidget(self._hint)
        self._play_btn = RoundButton("play", 26, "plain", tr("Escuchar la voz objetivo", "Play target voice"))
        self._play_btn.setToolTip(_PLAY_TARGET_TIP)
        self._play_btn.clicked.connect(self.toggle_target_audio)
        self._play_label = label(tr("Voz objetivo", "Target voice"), "body")
        self._loop_check = QCheckBox(tr("Repetir", "Loop"))
        self._loop_check.setCursor(Qt.CursorShape.PointingHandCursor)
        self._loop_check.setToolTip(tr("Al terminar, vuelve a empezar.", "Restart playback when it ends."))
        for widget in (self._play_btn, self._play_label, self._loop_check):
            top.addWidget(widget)
            widget.hide()
        left.body.addLayout(top)
        self.canvas = PitchCanvas()
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        left.body.addWidget(self.canvas, 1)
        left.body.addWidget(rule())

        self._stat_pages = QStackedLayout()
        self._stat_pages.addWidget(self._free_stats())
        self._stat_pages.addWidget(self._sustained_stats())
        self._stat_pages.addWidget(self._siren_stats())
        holder = QWidget()
        holder.setLayout(self._stat_pages)
        holder.setFixedHeight(92)
        left.body.addWidget(holder)

        left_col = QVBoxLayout()
        left_col.setSpacing(12)
        left_col.addWidget(left, 1)
        controls = QHBoxLayout()
        controls.setSpacing(10)
        self._start_btn = QPushButton(tr("Empezar", "Start"))
        self._start_btn.setProperty("kind", "primary")
        self._start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._start_btn.setMinimumWidth(128)
        self._start_btn.setToolTip(tr(
            "Abrir o pausar el micrófono (barra espaciadora)",
            "Start or pause the microphone (Space)",
        ))
        self._start_btn.clicked.connect(self.toggle)
        controls.addWidget(self._start_btn)
        controls.addSpacing(8)
        controls.addWidget(label(tr("Objetivo", "Target"), "muted"))
        self._target_combo = Combo()
        self._target_combo.setMinimumWidth(250)
        self._target_combo.setAccessibleName(tr("Objetivo de la práctica", "Practice target"))
        self._fill_target_combo()
        self._target_combo.currentIndexChanged.connect(self._apply_target_choice)
        controls.addWidget(self._target_combo)
        controls.addSpacing(8)
        controls.addWidget(label(tr("Ejercicio", "Exercise"), "muted"))
        self._exercise_combo = Combo()
        self._exercise_combo.setMinimumWidth(180)
        self._exercise_combo.setAccessibleName(tr("Ejercicio", "Exercise"))
        for key, name, _text in EXERCISES:
            self._exercise_combo.addItem(name, key)
        self._exercise_combo.currentIndexChanged.connect(self._exercise_changed)
        controls.addWidget(self._exercise_combo)
        controls.addStretch(1)
        self._demo_btn = QPushButton(tr("Ver una demostración", "Try a demo"))
        self._demo_btn.setToolTip(tr(
            "Hace funcionar la pantalla con una voz sintética, sin micrófono.",
            "Try this view with a synthetic voice, without a microphone.",
        ))
        self._demo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._demo_btn.clicked.connect(lambda: self.start(demo=True))
        self._demo_btn.hide()
        controls.addWidget(self._demo_btn)
        left_col.addLayout(controls)
        root.addLayout(left_col, 1)

        # --- derecha: vocales y medidores
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(16)
        vowels = Card(padding=16)
        head = QHBoxLayout()
        head.addWidget(label(tr("Vocales", "Vowels"), "heading"))
        head.addStretch(1)
        self._vowel_note = label("", "muted")
        head.addWidget(self._vowel_note)
        vowels.body.addLayout(head)
        self.vowel_chart = VowelChart()
        self.vowel_chart.setMinimumHeight(250)
        vowels.body.addWidget(self.vowel_chart, 1)
        right.addWidget(vowels, 1)

        meters = Card(padding=16)
        meters.body.setSpacing(14)
        self.resonance_gauge = ResonanceGauge()
        self.clarity_gauge = BarGauge(tr("Claridad en vivo", "Live clarity"), 0.0, 30.0)
        self.volume_gauge = BarGauge(tr("Volumen", "Volume"), -60.0, 0.0)
        self.clarity_gauge.setToolTip(tr(
            "Estima la periodicidad de la voz a partir de la fuerza de autocorrelación.\n"
            "El perfil de Comparar usa otra medida, el CPPS. Aunque ambas se expresan\n"
            "en dB, sus valores no son comparables directamente.",
            "Estimates how periodic your voice is from the strength of its autocorrelation.\n"
            "The profile in Compare uses a different measure, CPPS. Both use dB,\n"
            "but the readings aren't directly comparable.",
        ))
        self.volume_gauge.setToolTip(tr(
            "Nivel de entrada del micrófono. Si llega al final, la señal se satura y las medidas dejan de valer.",
            "Microphone input level. If the bar fills up, the audio clips and the readings become unreliable.",
        ))
        self.resonance_gauge.setToolTip(tr(
            "Longitud aparente del tracto vocal, estimada de los formantes.\n"
            "Más corta suena más clara; más larga, más oscura.\n"
            "La marca gris es tu media de la sesión.",
            "Apparent vocal tract length, estimated from the formants.\n"
            "A shorter tract sounds brighter and a longer one sounds darker.\n"
            "The gray mark shows your session average.",
        ))
        meters.body.addWidget(self.resonance_gauge)
        meters.body.addWidget(rule())
        meters.body.addWidget(self.clarity_gauge)
        meters.body.addWidget(self.volume_gauge)
        right.addWidget(meters, 0)
        right_box = QWidget()
        right_box.setLayout(right)
        right_box.setFixedWidth(348)
        root.addWidget(right_box, 0)
        self._set_idle_message()

    def _stat_row(self, tiles: list, *, flexible: bool = False) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(18, 12, 18, 12)
        row.setSpacing(8 if flexible else 26)
        for tile in tiles:
            row.addWidget(tile, 1 if flexible else 0)
        row.addStretch(1)
        reset = QPushButton(tr("Reiniciar sesión", "Reset session"))
        reset.setProperty("kind", "quiet")
        reset.setCursor(Qt.CursorShape.PointingHandCursor)
        reset.setToolTip(tr("Borra el trazo y las cifras de esta sesión.", "Clear this session’s pitch trace and readings."))
        reset.clicked.connect(self.reset_session)
        row.addWidget(reset, 0, Qt.AlignmentFlag.AlignVCenter)
        return page

    def _free_stats(self) -> QWidget:
        # Deja espacio para «más grave que el objetivo» incluso a 1120 px
        # y reparte el ancho sobrante entre las cifras cuando crece la ventana.
        self._tile_zone = StatTile(tr("En la zona objetivo", "In target range"), 106)
        self._tile_pitch = StatTile(tr("Mediana F0", "Median F0"), 86)
        self._tile_vs = StatTile(tr("Frente al objetivo", "Relative to target"), 146)
        self._tile_range = StatTile(tr("Recorrido", "Pitch range"), 94)
        self._tile_time = StatTile(tr("Tiempo con voz", "Voiced time"), 90)
        tiles = [self._tile_zone, self._tile_pitch, self._tile_vs, self._tile_range, self._tile_time]
        return self._stat_row(tiles, flexible=True)

    def _sustained_stats(self) -> QWidget:
        self._tile_sus_time = StatTile(tr("Duración", "Duration"), 96)
        self._tile_sus_tremor = StatTile(tr("Variación del tono", "Pitch variation"), 112)
        self._tile_sus_jitter = StatTile("Jitter", 84)
        self._tile_sus_shimmer = StatTile("Shimmer", 84)
        self._tile_sus_hnr = StatTile(tr("Armónicos / ruido", "Harmonics / noise"), 116)
        tips = (
            (self._tile_sus_time, tr(
                "Duración de la vocal y tono medio del tramo analizado.",
                "Vowel duration and mean pitch of the analyzed segment.",
            )),
            (self._tile_sus_tremor, tr(
                "Desviación estándar del tono en centésimas de semitono (100 ¢ = 1 semitono).",
                "Standard deviation of pitch in cents (100 ¢ = 1 semitone).",
            )),
            (self._tile_sus_jitter, tr(
                "El jitter local mide cuánto varía la duración de un ciclo de la voz al siguiente.",
                "Local jitter measures how much the duration varies from one vocal cycle to the next.",
            )),
            (self._tile_sus_shimmer, tr(
                "El shimmer local mide cuánto varía la amplitud de un ciclo de la voz al siguiente.",
                "Local shimmer measures how much the amplitude varies from one vocal cycle to the next.",
            )),
            (self._tile_sus_hnr, tr(
                "La relación entre armónicos y ruido (HNR) se mide en decibelios.",
                "The harmonics-to-noise ratio (HNR) is measured in decibels.",
            )),
        )
        conditions = tr(
            "\nCompara solo la misma vocal en las mismas condiciones de grabación.\n"
            "Mantén el volumen, el entorno y la distancia al mismo micrófono.",
            "\nOnly compare recordings of the same vowel under the same conditions.\n"
            "Keep the volume, room, microphone and microphone distance the same.",
        )
        for tile, description in tips:
            tile.setToolTip(description + conditions)
        return self._stat_row([tile for tile, _ in tips], flexible=True)

    def _siren_stats(self) -> QWidget:
        self._tile_siren_low = StatTile(tr("Nota más grave", "Lowest note"), 140)
        self._tile_siren_high = StatTile(tr("Nota más aguda", "Highest note"), 140)
        self._tile_siren_span = StatTile(tr("Extensión", "Vocal range"), 140)
        return self._stat_row([self._tile_siren_low, self._tile_siren_high, self._tile_siren_span])

    def _fill_target_combo(self) -> None:
        combo = self._target_combo
        combo.blockSignals(True)
        current = combo.currentData()
        combo.clear()
        combo.addItem(tr("Sin objetivo: solo ver mi voz", "No target, just my voice"), "none")
        if self._targets is not None:
            name = self._targets.label or tr("voz importada", "imported voice")
            combo.addItem(tr(f"Mi voz objetivo: {name}", f"My target voice: {name}"), "voice")
        for i, (name, low, high, _c, _v, tip) in enumerate(PRESETS):
            combo.addItem(tr(f"{name} ({low:.0f} a {high:.0f} Hz)", f"{name} ({low:.0f}–{high:.0f} Hz)"), f"preset{i}")
            combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.blockSignals(False)

    # ------------------------------------------------------------------ objetivo

    def set_targets(self, targets: LiveTargets, audio: Optional[tuple] = None) -> None:
        """Recibe la voz objetivo analizada en Comparar y la deja seleccionada.

        ``audio`` es (muestras, frecuencia, tiempos, tono): con él se puede
        escuchar la voz objetivo aquí mismo y ver su curva mientras suena.
        """
        self.stop_target_audio()
        self._targets = targets
        self._target_audio = audio
        self._fill_target_combo()
        self._target_combo.setCurrentIndex(self._target_combo.findData("voice"))
        self._apply_target_choice()

    def clear_imported_target(self) -> None:
        """Suelta el audio y la guía al retirar su original en Comparar o Imitar."""
        self.stop_target_audio()
        self._targets = self._target_audio = None
        self._fill_target_combo()
        self._apply_target_choice()

    def _apply_target_choice(self) -> None:
        choice = self._target_combo.currentData()
        self._zone, self._target_vtl, self._target_centre, self._target_span = None, 0.0, 0.0, 0.0
        tip = tr(
            "Para practicar hacia una voz concreta, impórtala en el modo Comparar.",
            "To practice matching a specific voice, import it in Compare.",
        )
        has_audio = False
        if choice == "voice" and self._targets is not None:
            t = self._targets
            self._zone = (t.f0_low_hz, t.f0_high_hz)
            self._target_vtl = t.vtl_cm
            self._target_centre, self._target_span = t.f0_center_hz, t.f0_span_st
            self.canvas.set_target(t.f0_low_hz, t.f0_high_hz, t.f0_center_hz, tr("Objetivo", "Target"))
            tip = tr(
                "La franja azul es la zona de tono donde vive la voz que importaste.",
                "The blue band shows the pitch range of the voice you imported.",
            )
            has_audio = self._target_audio is not None
        elif isinstance(choice, str) and choice.startswith("preset"):
            _name, low, high, centre, vtl, tip = PRESETS[int(choice[6:])]
            self._zone = (low, high)
            self._target_vtl = vtl
            self._target_centre = centre
            self.canvas.set_target(low, high, centre, tr("Objetivo", "Target"))
        else:
            self.canvas.clear_target()
        # La voz objetivo se puede escuchar aquí mismo, con su curva corriendo por el papel.
        if not has_audio:
            self.stop_target_audio()
        self.canvas.set_guide(*(self._target_audio[2:4] if has_audio else (None, None)))
        for widget in (self._play_btn, self._play_label, self._loop_check):
            widget.setVisible(has_audio)
        self._target_combo.setToolTip(tip)
        self.resonance_gauge.set_target(self._target_vtl)
        if self._target_vtl > 0:
            self.vowel_chart.set_scale(vtl_to_delta_f(self._target_vtl), tr("objetivo", "target"))
            self._vowel_note.setText(tr("zonas del objetivo", "target zones"))
        else:
            self._vowel_note.setText(tr("zonas según tu voz", "zones for your voice"))
        self.canvas.snap_range()
        self._tile_zone.setVisible(self._zone is not None)
        self._tile_vs.setVisible(self._target_centre > 0)
        self._refresh_stats()

    # ------------------------------------------------------------------ escuchar la voz objetivo

    @property
    def target_audio_playing(self) -> bool:
        return self._target_playing

    def toggle_target_audio(self) -> None:
        if self._target_playing:
            self.stop_target_audio()
        else:
            self.play_target_audio()

    def play_target_audio(self) -> None:
        if self._target_audio is None:
            return
        samples, rate = self._target_audio[0], self._target_audio[1]
        try:
            self.engine.play(samples, rate, tag=TARGET_TAG)
        except AudioError as exc:
            self._hint.setText(str(exc))
            return
        self._target_playing = True
        self._bleed_seen = False
        self._next_bleed_check = time.monotonic() + BLEED_WINDOW_S
        self._play_btn.set_icon("stop")
        self._play_btn.setToolTip(tr("Detener la voz objetivo", "Stop target voice"))
        self.canvas.set_note(HEADPHONES_HINT if self.running else "")
        self._player_timer.start()

    def stop_target_audio(self) -> None:
        if not self._target_playing:
            return
        self._target_playing = False
        if self.engine.play_tag == TARGET_TAG:
            self.engine.stop_playback()
        self._player_timer.stop()
        self.canvas.set_guide_position(None)
        self.canvas.set_note("")
        self._play_btn.set_icon("play")
        self._play_btn.setToolTip(_PLAY_TARGET_TIP)

    def _set_hint(self, text: str, warn: bool = False) -> None:
        self._hint.setText(text)
        self._hint.setProperty("role", "warn" if warn else "muted")
        self._hint.style().unpolish(self._hint)
        self._hint.style().polish(self._hint)

    def _player_tick(self) -> None:
        if not self._target_playing:
            return
        if self.engine.play_tag != TARGET_TAG:  # otra cosa tomó los altavoces
            self.stop_target_audio()
            return
        if not self.engine.playing:  # terminó
            if self._loop_check.isChecked():
                self.play_target_audio()
            else:
                self.stop_target_audio()
            return
        self.canvas.set_guide_position(self.engine.playback_seconds)
        if self.running and not self.engine.simulated and time.monotonic() >= self._next_bleed_check:
            self._next_bleed_check = time.monotonic() + BLEED_EVERY_S
            self._check_bleed()

    def _check_bleed(self) -> None:
        """¿Está oyendo el micrófono a la voz objetivo por los altavoces? Si es así, se avisa."""
        samples, rate = self._target_audio[0], self._target_audio[1]
        pos = self.engine.playback_seconds
        if pos < BLEED_WINDOW_S or not self.engine.sample_rate:
            return
        played = samples[int((pos - BLEED_WINDOW_S) * rate) : int(pos * rate)]
        heard, _t = self.engine.tail(int(BLEED_WINDOW_S * self.engine.sample_rate))
        if bleed_score(heard, self.engine.sample_rate, played, rate) >= BLEED_SCORE:
            self._bleed_seen = True
            self.canvas.set_note(BLEED_WARNING, warn=True)

    # ------------------------------------------------------------------ ejercicios

    def _exercise_changed(self) -> None:
        previous = self._exercise
        self._exercise = self._exercise_combo.currentData()
        index = [key for key, _n, _t in EXERCISES].index(self._exercise)
        self._stat_pages.setCurrentIndex(index)
        self._sus_active = False
        self._siren = []
        self._zone_chip.set_state("")
        if self._analyzer is not None:
            self._tune_analyzer()
        if "sostenida" in (previous, self._exercise):
            self._show_sustained(None)
        if self._exercise == "sirena":
            self._show_siren()
        self._set_idle_message()

    def _tune_analyzer(self) -> None:
        # Una sirena llega mucho más arriba y más abajo que el habla.
        wide = self._exercise == "sirena"
        self._analyzer.pitch_ceiling = 1100.0 if wide else 700.0
        if wide:
            self._analyzer.pitch_floor = 60.0

    def _set_idle_message(self) -> None:
        text = next(t for key, _n, t in EXERCISES if key == self._exercise)
        if not self.running:
            if self._exercise == "libre":
                text = tr(
                    "Pulsa «Empezar» y habla.\nTu voz aparecerá aquí como un trazo de tinta.",
                    "Press “Start” and speak.\nYour voice will appear here as a line of ink.",
                )
            else:
                text = tr("Pulsa «Empezar».\n", "Press “Start”.\n") + text
        self.canvas.set_message(text, "mic")

    def _track_sustained(self, f) -> None:
        if f.voiced:
            if not self._sus_active:
                self._sus_active, self._sus_start = True, f.t
            held = f.t - self._sus_start
            if held >= 0.4:
                if self._sus_last - self._sus_start < 0.4:
                    # Al mostrar un intento nuevo, retira las cifras de la vocal anterior.
                    self._show_sustained(None)
                self._zone_chip.set_state(tr(f"Sosteniendo {held:.1f} s", f"Holding {held:.1f} s"), "", "ink2")
                self._tile_sus_time.set(f"{held:.1f} s", tr("en curso", "in progress"))
            self._sus_last = f.t
        elif self._sus_active and f.t - self._sus_last > 0.3:
            self._sus_active = False
            held = self._sus_last - self._sus_start
            if held >= MIN_SUSTAIN_S:
                self._finish_sustained(self._sus_start, self._sus_last)
            else:
                self._show_sustained(None)
                self._zone_chip.set_state(tr(
                    "Sostén la vocal al menos dos segundos", "Hold the vowel for at least two seconds"
                ), "", "ink2")

    def _finish_sustained(self, start: float, end: float) -> None:
        """Manda a analizar el audio de la vocal que acaba de terminar."""
        rate = self.engine.sample_rate
        if not rate or self._thread is None:
            return
        raw_start, raw_end = start - self._clock_offset, end - self._clock_offset
        raw_start = max(raw_start, raw_end - 25.0)  # el búfer guarda 30 s
        tail, t_end = self.engine.tail(int((self._thread.clock - raw_start + 0.3) * rate))
        i0 = max(0, tail.size - int((t_end - raw_start) * rate))
        i1 = max(i0, tail.size - int((t_end - raw_end) * rate))
        segment = tail[i0:i1]
        if segment.size < MIN_SUSTAIN_S * rate * 0.8:
            self._show_sustained(None)
            self._zone_chip.set_state(tr(
                "No llegó suficiente audio. Repite la vocal.", "Not enough audio. Repeat the vowel."
            ), "", "ink2")
            return
        if self._sus_job is not None:
            self.service.cancel(self._sus_job)
        self._sus_duration = end - start
        self._sus_job = self.service.submit(worker.job_sustained, segment, rate)
        self._zone_chip.set_state(tr("Midiendo la vocal", "Measuring vowel"), "", "ink2")
        self._tile_sus_time.set(f"{self._sus_duration:.1f} s", "")

    def _show_sustained(self, report) -> None:
        if report is None:
            if self._sus_job is not None:
                self.service.cancel(self._sus_job)
                self._sus_job = None
            self._sus_duration = 0.0
            self._tile_sus_time.set("—")
            for tile in (self._tile_sus_tremor, self._tile_sus_jitter, self._tile_sus_shimmer, self._tile_sus_hnr):
                tile.set("—")
            self.resonance_gauge.set_value(float("nan"))
            return
        f0 = report.f0_mean_hz
        pitch = f"{note_name(f0, self._solfege)}, {f0:.0f} Hz" if f0 and np.isfinite(f0) and f0 > 0 else ""
        self._tile_sus_time.set(f"{self._sus_duration:.1f} s", pitch)
        for tile, value, fmt, detail in (
            (self._tile_sus_tremor, report.f0_sd_cents, "{:.0f} ¢", tr("desv. estándar", "std. deviation")),
            (self._tile_sus_jitter, report.jitter_pct, "{:.2f} %", tr("duración", "duration")),
            (self._tile_sus_shimmer, report.shimmer_pct, "{:.1f} %", tr("amplitud", "amplitude")),
            (self._tile_sus_hnr, report.hnr_db, "{:.0f} dB", "HNR"),
        ):
            if value is not None and np.isfinite(value):
                tile.set(fmt.format(value), detail)
            else:
                tile.set("—")
        vtl = report.vtl_cm
        self.resonance_gauge.set_value(vtl if vtl and np.isfinite(vtl) and vtl > 0 else float("nan"))

    def _show_siren(self) -> None:
        if len(self._siren) < 100:
            for tile in (self._tile_siren_low, self._tile_siren_high, self._tile_siren_span):
                tile.set("—", "")
            return
        # La cuarta nota más grave y la cuarta más aguda: los extremos reales
        # de la sirena, sin fiarse de un cuadro suelto.
        ordered = np.sort(np.asarray(self._siren))
        low, high = float(ordered[3]), float(ordered[-4])
        semitones = 12.0 * float(np.log2(high / low))
        self._tile_siren_low.set(note_name(low, self._solfege), f"{low:.0f} Hz")
        self._tile_siren_high.set(note_name(high, self._solfege), f"{high:.0f} Hz")
        self._tile_siren_span.set(
            f"{semitones:.0f} st", tr("{:.1f} octavas", "{:.1f} octaves").format(semitones / 12.0)
        )

    # ------------------------------------------------------------------ micrófono

    @property
    def running(self) -> bool:
        return self._thread is not None

    def set_device(self, index: Optional[int]) -> None:
        self._device_index = index
        if self.running and not self._demo:
            self.stop()
            self.start()

    def set_solfege(self, solfege: bool) -> None:
        self._solfege = solfege
        self.canvas.set_solfege(solfege)
        self._refresh_stats()
        self._show_siren()

    def toggle(self) -> None:
        self.stop() if self.running else self.start()

    def start(self, demo: bool = False) -> None:
        if self.running:
            return
        try:
            if demo:
                from ..core.synth import synth_speech

                voice = synth_speech(f0=150.0, tract_scale=1.08, n_syllables=60, pitch_range_st=7.0, seed=3)
                self.engine.open_simulated(voice.samples * 0.5, voice.sample_rate, loop=True)
            else:
                self.engine.open_input(self._device_index)
        except AudioError as exc:
            self.canvas.set_message(_wrap(str(exc)), "alert")
            self._demo_btn.show()
            return
        self._demo = demo
        self._start_btn.setFocus(Qt.FocusReason.OtherFocusReason)
        self._demo_btn.hide()
        self._analyzer = LiveAnalyzer(self.engine.sample_rate)
        self._tune_analyzer()
        self._clock_offset = self._last_clock + 0.6 if self._last_clock > 0 else 0.0
        self._thread = _LiveThread(self.engine, self._analyzer)
        self._thread.start()
        self._silence_warned = False
        self._sus_active = False
        self._calib_voiced_mark = self._stats.voiced_seconds
        self.canvas.set_running(True)
        self._set_idle_message()
        self._start_btn.setText(tr("Pausar", "Pause"))
        self._set_hint(tr("Demostración con voz sintética", "Synthetic voice demo") if demo else "")
        if self._target_playing and not self._bleed_seen:
            self.canvas.set_note(HEADPHONES_HINT)
        self._timer.start()

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.stop()
            thread.join(timeout=1.0)
        self._timer.stop()
        self.engine.close_input()
        self._demo = False
        self._sus_active = False
        self.canvas.set_running(False)
        self._set_idle_message()
        self._start_btn.setText(tr("Empezar", "Start"))
        self._set_hint("")
        if self._exercise == "libre":
            self._zone_chip.set_state("")
        self.volume_gauge.set_value(float("nan"))
        self.clarity_gauge.set_value(float("nan"))
        if self._exercise != "sostenida":
            self.resonance_gauge.set_value(float("nan"))
        self.vowel_chart.clear_live()
        self.canvas.update()

    def reset_session(self) -> None:
        self._stats.reset()
        self._resonance.clear()
        self._recent_f0.clear()
        self._formant_recent.clear()
        self._siren = []
        self._sus_active = False
        self.vowel_chart.clear_live()
        self.canvas.clear()
        self.resonance_gauge.set_average(0.0)
        self._calib_voiced_mark = 0.0
        self._zone_chip.set_state("")
        self._refresh_stats()
        self._show_siren()
        self._show_sustained(None)

    # ------------------------------------------------------------------ ciclo de pantalla

    def _tick(self) -> None:
        thread = self._thread
        if thread is None:
            return
        frames = []
        while thread.frames:
            try:
                frames.append(thread.frames.popleft())
            except IndexError:
                break
        if frames:
            for f in frames:
                f.t += self._clock_offset
            self.feed(frames, thread.clock + self._clock_offset, self._analyzer.gate_db)
        level_db, peak = self.engine.level()
        clipping = peak >= 0.985
        if level_db < -90.0:  # silencio digital: micrófono silenciado o sin permiso
            self.volume_gauge.set_value(float("nan"), note=tr("Sin señal", "No signal"))
        else:
            self.volume_gauge.set_value(
                level_db, alert=clipping,
                note=tr("Saturando: baja la entrada", "Clipping. Lower input") if clipping else "",
            )
        self._watch_silence()
        self._maybe_calibrate()
        self.canvas.update()
        self.resonance_gauge.update()
        self.clarity_gauge.update()

    def feed(self, frames, clock: float, gate_db: float) -> None:
        """Incorpora cuadros analizados a la pantalla y a las estadísticas."""
        self._last_clock = max(self._last_clock, clock)
        self.canvas.push(frames, clock, gate_db)
        for f in frames:
            self._consume(f)
        if self._exercise == "libre":
            self._refresh_stats()
        elif self._exercise == "sirena":
            self._show_siren()

    def _consume(self, f) -> None:
        self._stats.add(f, self._zone)
        if self._exercise == "sostenida":
            self._track_sustained(f)
        if not f.voiced:
            self._unvoiced_run += 1
            if self._unvoiced_run % 2 == 0:
                self.vowel_chart.fade_live()
            if self._unvoiced_run == 6:  # tras un silencio, la siguiente vocal empieza un rastro nuevo
                self._formant_recent.clear()
                self.vowel_chart.break_trail()
            if self._unvoiced_run == 25:  # un cuarto de segundo sin voz
                self.clarity_gauge.set_value(float("nan"))
                self._recent_f0.clear()
                if self._exercise == "libre":
                    self._zone_chip.set_state("")
            if self._exercise != "sostenida" and time.perf_counter() - self._last_vowel_wall > 1.5:
                self.resonance_gauge.set_value(float("nan"))
            return
        self._unvoiced_run = 0
        self._recent_f0.append(f.f0)
        if self._exercise == "sirena":
            self._siren.append(f.f0)
        self.clarity_gauge.set_value(max(0.0, f.clarity_db) if np.isfinite(f.clarity_db) else float("nan"))
        if f.vowel:
            # Solo los cuadros que suenan a vocal mueven el punto: en las
            # consonantes los formantes saltan y el rastro sería un garabato.
            self._formant_recent.append((f.f1, f.f2))
            if len(self._formant_recent) >= 3:
                arr = np.array(self._formant_recent)
                self.vowel_chart.set_live(float(np.median(arr[:, 0])), float(np.median(arr[:, 1])), f.vowel)
        if f.delta_f == f.delta_f:
            self._resonance.push(f.delta_f)
            self._last_vowel_wall = time.perf_counter()
            if len(self._resonance) >= 8:
                self.resonance_gauge.set_value(delta_f_to_vtl(self._resonance.value))
        if self._exercise == "libre" and self._zone and len(self._recent_f0) >= 6:
            mid = float(np.median(self._recent_f0))
            low, high = self._zone
            if mid < low:
                self._zone_chip.set_state(
                    tr("Por debajo de la zona: sube", "Below target. Raise your pitch"), "arrow-up", "ink2"
                )
            elif mid > high:
                self._zone_chip.set_state(
                    tr("Por encima de la zona: baja", "Above target. Lower your pitch"), "arrow-down", "ink2"
                )
            else:
                self._zone_chip.set_state(tr("En la zona", "In range"), "check", "good")

    def _refresh_stats(self) -> None:
        s = self._stats
        target_range = tr(
            f"objetivo: {self._target_span:.1f} st", f"target: {self._target_span:.1f} st"
        ) if self._target_span > 0 else ""
        if s.voiced_frames < 20:
            self._tile_zone.set("—", "")
            self._tile_pitch.set("—", "")
            centre = self._target_centre
            detail = tr("objetivo: ", "target: ") + f"{centre:.0f} Hz, {note_name(centre, self._solfege)}" if centre > 0 else ""
            self._tile_vs.set("—", detail)
            self._tile_range.set("—", target_range)
            self._tile_time.set("0:00", "")
            return
        self._tile_zone.set(f"{s.zone_fraction * 100:.0f} %", tr("del tiempo con voz", "of voiced time"))
        self._tile_pitch.set(f"{s.f0_median:.0f} Hz", note_name(s.f0_median, self._solfege))
        if self._target_centre > 0:
            diff = 12.0 * float(np.log2(s.f0_median / self._target_centre))
            if abs(diff) < 0.5:
                detail = tr("en el tono del objetivo", "at target pitch")
            else:
                detail = tr("más agudo que el objetivo", "higher than target") if diff > 0 else tr(
                    "más grave que el objetivo", "lower than target"
                )
            self._tile_vs.set(f"{diff:+.1f} st".replace("-", "−"), detail)
        low, high = s.f0_range
        if low > 0:
            self._tile_range.set(
                f"{12 * np.log2(high / low):.1f} st",
                target_range or tr(f"de {low:.0f} a {high:.0f} Hz", f"{low:.0f}–{high:.0f} Hz"),
            )
        secs = int(s.voiced_seconds)
        self._tile_time.set(f"{secs // 60}:{secs % 60:02d}", "")
        vtl = s.vtl_cm
        if vtl > 0:
            self.resonance_gauge.set_average(vtl)
            if self._target_vtl <= 0:
                self.vowel_chart.set_scale(SPEED_OF_SOUND / (2.0 * vtl))

    def _watch_silence(self) -> None:
        if self.engine.simulated or self._silence_warned:
            return
        if self.engine.seconds_since_audio() > 2.5:
            self._silence_warned = True
            self.canvas.set_message(
                tr(
                    "No llega audio del micrófono.\nComprueba que esté conectado y que Praatica tenga permiso para usarlo.",
                    "No audio from the microphone.\nCheck that it's connected and that Praatica has permission to use it.",
                ),
                "alert",
            )

    def _maybe_calibrate(self) -> None:
        """Cada tanto, ajusta el análisis de formantes y el piso de tono a la voz que se está oyendo."""
        if self._calib_job is not None or self._analyzer is None or self._exercise == "sirena":
            return
        voiced = self._stats.voiced_seconds
        if voiced - self._calib_voiced_mark < 4.0:
            return
        self._calib_voiced_mark = voiced
        tail, _t = self.engine.tail(int(12.0 * self.engine.sample_rate))
        if tail.size < self.engine.sample_rate * 3:
            return
        self._calib_job = self.service.submit(worker.job_formant_ceiling, tail, self.engine.sample_rate)

    def handle_job(self, event: worker.JobEvent) -> bool:
        """Recibe los resultados pedidos por esta vista. Devuelve ``True`` si el trabajo era suyo."""
        if event.job_id == self._sus_job:
            if event.kind == "progress":
                return True
            self._sus_job = None
            if event.kind == "done":
                self._show_sustained(event.result)
                self._zone_chip.set_state(tr("Vocal medida", "Vowel measured"), "check", "good")
            else:
                self._show_sustained(None)
                self._zone_chip.set_state(tr(
                    "No pude medir esa vocal: repítela más larga y seguida",
                    "Couldn't measure the vowel. Hold it longer without pausing.",
                ), "", "ink2")
            return True
        if event.job_id != self._calib_job:
            return False
        if event.kind == "progress":
            return True
        self._calib_job = None
        if event.kind == "done" and event.result and self._analyzer is not None and self._exercise != "sirena":
            self._analyzer.formant_ceiling = float(event.result["ceiling"])
            if len(self._stats.f0) > 50:
                low = float(np.percentile(self._stats.f0, 10))
                self._analyzer.pitch_floor = float(np.clip(0.55 * low, 60.0, 110.0))
        return True

    def shutdown(self) -> None:
        self.stop_target_audio()
        if self.running:
            self.stop()


def _wrap(text: str, width: int = 62) -> str:
    """Parte un mensaje largo en líneas para el centro del lienzo."""
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return "\n".join(lines)
