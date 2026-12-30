"""Ventana principal: cabecera con los modos y el micrófono, y debajo la pantalla activa."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QByteArray, QPointF, QProcess, QRectF, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QColor, QDesktopServices, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, __version__, diagnostics, i18n
from ..i18n import tr
from ..audio.engine import AudioEngine
from ..core import worker
from ..core.paths import log_path, settings_path
from .compare_view import CompareView
from .imitate_view import ImitateView
from .pronounce_view import PronounceView
from .live_view import LiveView
from .theme import theme
from .widgets import Combo, RoundButton, SegmentedControl, ThemedWidget, label, rule


def paint_mark(p: QPainter, rect: QRectF, color: QColor) -> None:
    """La marca de Praatica: un trazo de voz que sube y baja, más grueso donde suena más."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(rect.x(), rect.y())
    p.scale(rect.width() / 28.0, rect.height() / 28.0)
    pts = [(3.5, 18.5, 2.2), (7, 13, 3.4), (10.5, 9.5, 4.4), (13.5, 12.5, 4.8), (16.5, 18, 4.2), (20, 16, 3.2), (24.5, 8.5, 2.2)]
    pen = QPen(color, 1.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    # curva suave por los puntos, dibujada en tramos cortos de grosor variable
    steps = 10
    prev = None
    for i in range(len(pts) - 1):
        p0 = pts[max(0, i - 1)]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[min(len(pts) - 1, i + 2)]
        for k in range(steps + 1):
            t = k / steps
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t * t + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t**3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t * t + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t**3)
            w = p1[2] + (p2[2] - p1[2]) * t
            if prev is not None:
                pen.setWidthF((w + prev[2]) / 2)
                p.setPen(pen)
                p.drawLine(QPointF(prev[0], prev[1]), QPointF(x, y))
            prev = (x, y, w)
    p.restore()


def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
        p.fillPath(path, QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#E4E7EC"), max(1.0, size / 64)))
        p.drawPath(path)
        paint_mark(p, QRectF(size * 0.08, size * 0.08, size * 0.84, size * 0.84), QColor("#DE4A2B"))
        p.end()
        icon.addPixmap(pix)
    return icon


class Wordmark(ThemedWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(119, 40)
        self.setAccessibleName(APP_NAME)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        paint_mark(p, QRectF(0, 6, 28, 28), theme.color("voice"))
        p.setFont(theme.font(18, "bold"))
        p.setPen(theme.color("ink"))
        p.drawText(QRectF(36, 0, 100, 40), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, APP_NAME)
        p.end()


class AboutDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr(f"Acerca de {APP_NAME}", f"About {APP_NAME}"))
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 24, 26, 22)
        lay.setSpacing(12)
        lay.addWidget(label(f"{APP_NAME} {__version__}", "title"))
        lay.addWidget(label(tr(
            "Entrenador del habla: mide tu voz mientras hablas y la compara con la voz a la que quieres acercarte.",
            "Practice speaking with live feedback and compare your voice with a target recording.",
        ), "body", wrap=True))
        lay.addWidget(rule())
        try:
            import parselmouth

            via = tr("a través de", "via")
            praat = f"Praat {parselmouth.PRAAT_VERSION} ({via} Parselmouth {parselmouth.__version__})"
        except Exception:
            praat = tr("Praat (a través de Parselmouth)", "Praat (via Parselmouth)")
        sections = [
            (
                tr("Con qué mide", "How analysis works"),
                tr(
                    f"Praatica combina estimaciones propias con {praat}. Usa «To Pitch (ac)» para el tono, «To Formant (burg)» "
                    "para los formantes, «Get CPPS» para la claridad, «To Harmonicity (cc)» para HNR y «To Ltas (pitch-corrected)» para el timbre. "
                    "Praat es obra de Paul Boersma y David Weenink (Universidad de Ámsterdam). Praatica es un proyecto independiente.",
                    f"Praatica combines its own estimates with {praat}. It uses “To Pitch (ac)” for pitch, "
                    "“To Formant (burg)” for formants, “Get CPPS” for clarity, “To Harmonicity (cc)” for HNR "
                    "and “To Ltas (pitch-corrected)” for timbre. Paul Boersma and David Weenink at the University "
                    "of Amsterdam developed Praat. Praatica is an independent project.",
                ),
            ),
            (
                tr("Qué significa cada medida", "What the measurements mean"),
                tr(
                    "Tono: lo agudo o grave de la voz. Resonancia: longitud aparente del tracto vocal, que se oye como voz más clara "
                    "o más oscura aunque el tono no cambie. La claridad en vivo estima la periodicidad del sonido. "
                    "Al comparar se usa la prominencia cepstral (CPPS). La entonación describe cuánto varía el tono.",
                    "Pitch is how high or low a voice sounds. Resonance reflects the apparent length of the vocal tract. "
                    "A voice can sound brighter or darker at the same pitch. Live clarity estimates sound periodicity. "
                    "Compare uses smoothed cepstral peak prominence (CPPS). Intonation describes how pitch varies.",
                ),
            ),
            (
                tr("Lo que no es", "Limitations"),
                tr(
                    "No es una herramienta médica ni sustituye a un especialista de la voz. Las medidas dependen del micrófono y del "
                    "ruido de la habitación: sirven para comparar tus propias grabaciones entre sí, hechas en las mismas condiciones. "
                    "Si notas dolor, ronquera persistente o cansancio al hablar, consulta a un profesional.",
                    "Praatica is a practice tool and cannot replace medical advice. Your microphone and background noise "
                    "affect the results. Compare recordings made in similar conditions. If speaking causes pain or fatigue, "
                    "or if hoarseness persists, consult a professional.",
                ),
            ),
            (
                tr("Licencias", "Licenses"),
                tr(
                    "Praatica es software libre (GPL versión 3 o posterior), igual que Praat y Parselmouth. Interfaz: Qt for Python "
                    "(LGPL). Tipografías: Instrument Sans y Charis SIL (SIL Open Font License). Lectura de archivos: FFmpeg. "
                    "Se descargan aparte, solo si los usas: el separador de voz (modelo UVR-MDX-NET Voc FT del proyecto "
                    "Ultimate Vocal Remover, licencia MIT), el medidor de identidad (modelo ResNet34 de WeSpeaker, entrenado "
                    "con VoxCeleb), ambos con ONNX Runtime (licencia MIT), y los sonidos de animales (grabaciones de dominio "
                    "público, CC0: proyecto Animal-Sounds de DJWoodZ, Ben Burnes y el pack «80 CC0 creature SFX»), y el oído "
                    "de pronunciación (modelo wav2vec2 XLSR-53 de Meta afinado para fonemas, licencia Apache 2.0, con eSpeak NG, "
                    "licencia GPL 3).",
                    "Praatica is free software (GPL version 3 or later), as are Praat and Parselmouth. The interface uses "
                    "Qt for Python (LGPL), Instrument Sans and Charis SIL (SIL Open Font License). FFmpeg reads media files. "
                    "Optional downloads include the UVR-MDX-NET Voc FT voice separator from Ultimate Vocal Remover (MIT), "
                    "the WeSpeaker ResNet34 voiceprint model trained on VoxCeleb, and ONNX Runtime (MIT) for both. "
                    "Public domain animal recordings (CC0) come from DJWoodZ’s Animal-Sounds, Ben Burnes and “80 CC0 creature SFX”. "
                    "Pronunciation uses Meta’s wav2vec2 XLSR-53 model fine-tuned for phonemes (Apache 2.0) and eSpeak NG (GPL 3).",
                ),
            ),
        ]
        for title, text in sections:
            lay.addWidget(label(title, "heading"))
            lay.addWidget(label(text, "body", wrap=True))
        row = QHBoxLayout()
        row.addStretch(1)
        close = QPushButton(tr("Cerrar", "Close"))
        close.setProperty("kind", "primary")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addSpacing(6)
        lay.addLayout(row)


class ErrorDialog(QDialog):
    """Aviso de un fallo inesperado: qué pasó en una línea y dónde está el detalle."""

    def __init__(self, summary: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_NAME)
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 24, 26, 22)
        lay.setSpacing(12)
        lay.addWidget(label(tr("Algo falló por dentro", "Something went wrong"), "title"))
        lay.addWidget(
            label(
                tr("Puedes seguir usando Praatica. Si algo se ve raro o deja de responder, ciérrala y ábrela de nuevo.",
                   "You can keep using Praatica. If something looks wrong or stops responding, close it and reopen it."),
                "body",
                wrap=True,
            )
        )
        detail = label(summary, "muted", wrap=True)
        detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(detail)
        lay.addWidget(label(tr("El detalle completo quedó anotado en ", "The full report is in ") + log_path(), "muted", wrap=True))
        row = QHBoxLayout()
        row.addStretch(1)
        open_log = QPushButton(tr("Abrir el registro", "Open log"))
        open_log.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_path()))))
        row.addWidget(open_log)
        close = QPushButton(tr("Cerrar", "Close"))
        close.setProperty("kind", "primary")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addSpacing(6)
        lay.addLayout(row)


class _LanguageCombo(Combo):
    """Explorar los idiomas no debe iniciar el diálogo de reinicio."""

    def showPopup(self) -> None:
        # Tras Escape, Qt puede recordar la última fila explorada.
        self.view().setCurrentIndex(self.model().index(self.currentIndex(), 0))
        super().showPopup()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.showPopup()
                return
            if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                self.showPopup()
                step = 1 if key == Qt.Key.Key_Down else -1
                row = max(0, min(self.count() - 1, self.currentIndex() + step))
                self.view().setCurrentIndex(self.model().index(row, 0))
                return
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        # La rueda sobre la cabecera no cambia el idioma por accidente.
        event.ignore()


class MainWindow(QMainWindow):
    def __init__(self, engine: Optional[AudioEngine] = None, service: Optional[worker.AnalysisService] = None) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.setMinimumSize(1120, 700)
        self.settings = QSettings(settings_path(), QSettings.Format.IniFormat)
        self.engine = engine or AudioEngine()
        self.service = service or worker.AnalysisService()

        paper = QWidget()
        paper.setObjectName("paper")
        self.setCentralWidget(paper)
        root = QVBoxLayout(paper)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addLayout(self._build_header())

        self.live = LiveView(self.engine, self.service)
        self.compare = CompareView(self.engine, self.service)
        self.imitate = ImitateView(self.engine, self.service)
        self._practice_source = None
        for source in (self.compare, self.imitate):
            source.train_requested.connect(lambda t, view=source: self._train_with_target(t, view))
            source.target_changed.connect(lambda view=source: self._forget_target(view))
        self.stack = QStackedWidget()
        self.stack.addWidget(self.live)
        self.stack.addWidget(self.compare)
        self.stack.addWidget(self.imitate)
        self.pronounce = PronounceView(self.engine, self.service)
        self.stack.addWidget(self.pronounce)
        root.addWidget(self.stack, 1)

        self._poll = QTimer(self)
        self._poll.setInterval(40)
        self._poll.timeout.connect(self._poll_jobs)
        self._poll.start()

        # El primer fallo inesperado de la sesión se avisa una vez. Puede llegar
        # desde cualquier hilo o en mitad de un repintado: aquí solo se apunta,
        # y el aviso lo muestra el temporizador de arriba.
        self._pending_error = ""
        diagnostics.set_listener(self._note_error)

        self._restore()
        QTimer.singleShot(150, self.service.warm_up)
        QTimer.singleShot(0, self._fill_devices)

    # ------------------------------------------------------------------ cabecera

    def _build_header(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setContentsMargins(16, 12, 16, 10)
        bar.setSpacing(6)
        bar.addWidget(Wordmark())
        self.modes = SegmentedControl(tr(["En vivo", "Comparar", "Imitar", "Pronunciar"],
                                         ["Live", "Compare", "Imitate", "Pronounce"]))
        self.modes.changed.connect(self._set_mode)
        bar.addWidget(self.modes)
        bar.addStretch(1)

        self.notes = SegmentedControl(["Do Re Mi", "C D E"], height=30, font_size=12)
        self.notes.setToolTip(tr("Cómo nombrar las notas. La octava sigue la notación internacional: La4 = 440 Hz.",
                                 "Choose how to name notes. A4 is 440 Hz in international pitch notation."))
        self.notes.changed.connect(self._set_notes)
        bar.addWidget(self.notes)

        self.device_combo = Combo()
        self.device_combo.setMinimumWidth(194)
        self.device_combo.setMaximumWidth(300)
        self.device_combo.setAccessibleName(tr("Micrófono", "Microphone"))
        self.device_combo.setToolTip(tr("Micrófono que usa Praatica", "Microphone used by Praatica"))
        self.device_combo.currentIndexChanged.connect(self._device_changed)
        bar.addWidget(self.device_combo)
        self.refresh_btn = RoundButton("refresh", 30, tooltip=tr("Buscar micrófonos", "Find microphones"))
        self.refresh_btn.clicked.connect(self._refresh_devices)
        bar.addWidget(self.refresh_btn)
        self.language_combo = _LanguageCombo()
        self.language_combo.setObjectName("interfaceLanguage")
        self.language_combo.setFixedWidth(102)
        # La flecha de Combo ya tiene 26 px reservados. Evita descontarlos
        # dos veces para que quepan los nombres incluso con 1120 px.
        for combo in (self.device_combo, self.language_combo):
            combo.setStyleSheet("QComboBox { padding-right: 4px; }")
        self.language_combo.setAccessibleName(tr("Idioma de la interfaz", "Interface language"))
        for code, name in i18n.LANGUAGES.items():
            self.language_combo.addItem(name, code)
        self._sync_language()
        self.language_combo.currentIndexChanged.connect(self._change_language)
        bar.addWidget(self.language_combo)
        self.theme_btn = RoundButton("moon", 30, tooltip=tr("Cambiar entre papel claro y papel ahumado", "Switch between light and dark themes"))
        self.theme_btn.clicked.connect(self._toggle_theme)
        bar.addWidget(self.theme_btn)
        self.about_btn = RoundButton("info", 30, tooltip=tr(f"Acerca de {APP_NAME}", f"About {APP_NAME}"))
        self.about_btn.clicked.connect(lambda: AboutDialog(self).exec())
        bar.addWidget(self.about_btn)
        return bar

    def _sync_language(self) -> None:
        combo = self.language_combo
        pending = self.settings.value(i18n.SETTING, i18n.language())
        index = combo.findData(pending)
        combo.blockSignals(True)
        combo.setCurrentIndex(index if index >= 0 else combo.findData(i18n.language()))
        combo.blockSignals(False)
        text = tr("Idioma de la interfaz", "Interface language")
        if combo.currentData() != i18n.language():
            text += tr(" · Se aplicará al volver a abrir Praatica", " · Applies next time you open Praatica")
        combo.setToolTip(text)

    def _restart_busy(self) -> bool:
        return self.live.running or self.engine.recording or self.engine.playing or self.service.busy()

    def _change_language(self) -> None:
        code = self.language_combo.currentData()
        if code not in i18n.LANGUAGES:
            self._sync_language()
            return
        restart = False
        if code != i18n.language():
            dialog = QMessageBox(self)
            dialog.setWindowTitle(tr("Idioma de la interfaz", "Interface language"))
            dialog.setText(tr("¿Cambiar la interfaz a inglés al reiniciar Praatica?",
                              "Switch the interface to Spanish when Praatica restarts?"))
            busy = self._restart_busy()
            if busy:
                info = tr("Hay audio o un análisis en curso. Puedes guardar el cambio para la próxima vez.",
                          "Audio or analysis is in progress. You can save the change for the next launch.")
            else:
                info = tr("Al reiniciar se cerrará esta sesión. Si tienes trabajo sin guardar, elige «Al volver a abrir».",
                          "Restarting ends this session. If you have unsaved work, choose “Next launch”.")
            dialog.setInformativeText(info)
            now = dialog.addButton(tr("Reiniciar ahora", "Restart now"), QMessageBox.ButtonRole.AcceptRole)
            now.setEnabled(not busy)
            later = dialog.addButton(tr("Al volver a abrir", "Next launch"), QMessageBox.ButtonRole.ActionRole)
            cancel = dialog.addButton(tr("Cancelar", "Cancel"), QMessageBox.ButtonRole.RejectRole)
            dialog.setDefaultButton(later)
            dialog.setEscapeButton(cancel)
            dialog.exec()
            if dialog.clickedButton() not in (now, later):
                self._sync_language()
                return
            restart = dialog.clickedButton() is now and not self._restart_busy()

        self.settings.setValue(i18n.SETTING, code)
        self.settings.sync()
        self._sync_language()
        if self.settings.status() != QSettings.Status.NoError:
            QMessageBox.warning(self, APP_NAME, tr("No se pudo guardar el idioma.", "Could not save the language setting."))
        elif restart:
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.sync()
            if self._launch_again():
                self.close()
            else:
                QMessageBox.warning(self, APP_NAME, tr(
                    "No pude reiniciar Praatica. El idioma cambiará cuando vuelvas a abrirla.",
                    "Praatica could not restart. The language will change the next time you open it.",
                ))

    @staticmethod
    def _launch_again() -> bool:
        # Mismo intérprete local, sin pasar por el instalador de dependencias.
        args = [] if getattr(sys, "frozen", False) else ["-m", "praatica"]
        started, _pid = QProcess.startDetached(sys.executable, args, str(Path(__file__).resolve().parents[2]))
        return started

    # ------------------------------------------------------------------ micrófonos

    def _fill_devices(self) -> None:
        combo = self.device_combo
        combo.blockSignals(True)
        combo.clear()
        wanted = self.settings.value("device_name", "")
        if not self.engine.available:
            combo.addItem(tr("Sin sistema de audio", "Audio unavailable"), None)
            combo.setEnabled(False)
            combo.setToolTip(self.engine.unavailable_reason)
        else:
            devices = self.engine.input_devices()
            combo.setEnabled(bool(devices))
            if not devices:
                combo.addItem(tr("No hay micrófonos", "No microphones found"), None)
            else:
                combo.addItem(tr("Micrófono predeterminado", "Default microphone"), None)
                for d in devices:
                    combo.addItem(d.name, d.index)
                    if wanted and d.name == wanted:
                        combo.setCurrentIndex(combo.count() - 1)
        # Una selección explícita no autoriza usar otro micrófono si se desconecta.
        if isinstance(wanted, str) and wanted and combo.currentData() is None:
            combo.addItem(tr(f"{wanted} (no disponible)", f"{wanted} (unavailable)"), -1)
            combo.setCurrentIndex(combo.count() - 1)
        combo.blockSignals(False)
        self._device_changed()

    def _refresh_devices(self) -> None:
        was_running = self.live.running
        self.live.stop_target_audio()
        if was_running:
            self.live.stop()
        self.compare.stop_audio()
        self.imitate.stop_audio()
        self.pronounce.stop_audio()
        self.engine.refresh_devices()
        self._fill_devices()

    def _device_changed(self) -> None:
        index = self.device_combo.currentData()
        if index != -1:  # el dispositivo ausente conserva su nombre, sin el aviso
            name = self.device_combo.currentText() if index is not None else ""
            self.settings.setValue("device_name", name)
        self.live.set_device(index)
        self.compare.set_device(index)
        self.imitate.set_device(index)
        self.pronounce.set_device(index)

    # ------------------------------------------------------------------ modos y tema

    def _set_mode(self, index: int) -> None:
        if index == self.stack.currentIndex():
            return
        # Cada modo usa el micrófono y los altavoces a su manera: al salir de uno se sueltan.
        if index != 0:
            self.live.stop_target_audio()
            if self.live.running:
                self.live.stop()
        if index != 1:
            self.compare.stop_audio()
        if index != 2:
            self.imitate.stop_audio()
        if index != 3:
            self.pronounce.stop_audio()
        self.stack.setCurrentIndex(index)
        self.settings.setValue("mode", index)

    def _forget_target(self, source) -> None:
        if self._practice_source is source:
            self.live.clear_imported_target()
            self._practice_source = None

    def _train_with_target(self, targets, source) -> None:
        self._practice_source = source
        self.live.set_targets(targets, source.target_audio())
        self.modes.set_index(0)
        self._set_mode(0)
        if not self.live.running:
            self.live.start()

    def _set_notes(self, index: int) -> None:
        solfege = index == 0
        self.settings.setValue("solfege", solfege)
        self.live.set_solfege(solfege)
        self.compare.set_solfege(solfege)
        self.imitate.set_solfege(solfege)

    def _toggle_theme(self) -> None:
        dark = not theme.p.dark
        theme.set_dark(dark)
        self.settings.setValue("theme", "dark" if dark else "light")
        self._sync_theme_button()

    def _sync_theme_button(self) -> None:
        self.theme_btn.set_icon("sun" if theme.p.dark else "moon")

    # ------------------------------------------------------------------ trabajos en segundo plano

    def _poll_jobs(self) -> None:
        for event in self.service.poll():
            if self.live.handle_job(event) or self.imitate.handle_job(event) or self.pronounce.handle_job(event):
                continue
            self.compare.handle_job(event)
        if self._pending_error:
            summary, self._pending_error = self._pending_error, ""
            ErrorDialog(summary, self).exec()

    def _note_error(self, summary: str) -> None:
        self._pending_error = summary

    # ------------------------------------------------------------------ estado guardado

    def _restore(self) -> None:
        geometry = self.settings.value("geometry")
        if not isinstance(geometry, QByteArray) or not self.restoreGeometry(geometry):
            self.resize(1360, 840)
        solfege = self.settings.value("solfege", True, type=bool)
        self.notes.set_index(0 if solfege else 1, animate=False)
        self.live.set_solfege(solfege)
        self.compare.set_solfege(solfege)
        self.imitate.set_solfege(solfege)
        try:
            mode = min(self.stack.count() - 1, max(0, int(self.settings.value("mode", 0))))
        except (TypeError, ValueError, OverflowError):
            mode = 0
        self.modes.set_index(mode, animate=False)
        self.stack.setCurrentIndex(mode)
        self._sync_theme_button()

    def keyPressEvent(self, event) -> None:
        # Solo llega aquí lo que no usó el control enfocado: la barra
        # espaciadora sobre un botón sigue pulsando ese botón.
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            if self.stack.currentIndex() == 0:
                self.live.toggle()
            elif self.stack.currentIndex() == 1:
                self.compare.toggle_recording()
            elif self.stack.currentIndex() == 2:
                self.imitate.toggle_recording()
            else:
                self.pronounce.toggle_recording()
            return
        keys = {Qt.Key.Key_1: 0, Qt.Key.Key_2: 1, Qt.Key.Key_3: 2, Qt.Key.Key_4: 3}
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and event.key() in keys:
            index = keys[event.key()]
            self.modes.set_index(index)
            self._set_mode(index)
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        diagnostics.set_listener(None)
        self._poll.stop()
        self.live.shutdown()
        self.compare.shutdown()
        self.imitate.shutdown()
        self.pronounce.shutdown()
        self.engine.close()
        self.service.shutdown()
        super().closeEvent(event)
