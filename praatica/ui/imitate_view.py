"""Modo Imitar: un sonido (un animal de la biblioteca, o cualquier audio) y tu imitación."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ..i18n import tr
from ..audio.engine import AudioEngine, AudioError
from ..core import animals, worker
from ..core.audio_io import load_audio
from ..core.imitation import SoundProfile, compare_imitation
from ..core.notes import note_name
from .compare_view import VoiceCard
from .results import ResultsPanel
from .widgets import Card, Spinner, VScroll, label

MAX_RECORD_S = 30.0
MIN_RECORD_S = 0.3


class _Side:
    """Uno de los dos sonidos: el que imitar o tu imitación."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.samples: Optional[np.ndarray] = None
        self.rate = 0
        self.name = ""
        self.profile: Optional[SoundProfile] = None
        self.job: Optional[int] = None
        self.loading_name = ""


class ImitateView(QWidget):
    train_requested = Signal(object)  # LiveTargets
    target_changed = Signal()

    def __init__(self, engine: AudioEngine, service: worker.AnalysisService, parent=None) -> None:
        super().__init__(parent)
        self.engine, self.service = engine, service
        self.target, self.mine = _Side("target"), _Side("mine")
        self._library_job: Optional[int] = None
        self._recording = False
        self._pulse = 0.0
        self._device_index: Optional[int] = None
        self._comparison = None
        self._history: dict = {}  # intentos de esta sesión con cada sonido

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = VScroll()
        outer.addWidget(scroll)
        self._scroll = scroll
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(20, 6, 20, 24)
        lay.setSpacing(16)
        lay.addWidget(self._library_card())

        cards = QHBoxLayout()
        cards.setSpacing(16)
        self.target_card = VoiceCard(
            "target",
            1,
            tr("El sonido", "The sound"),
            texts={
                "empty": tr(
                    "Elige un animal de arriba, o arrastra aquí cualquier sonido que quieras imitar",
                    "Choose an animal above or drag any sound you want to imitate here",
                ),
                "hint": tr(
                    "Mejor sonidos cortos y claros, de uno a diez segundos.",
                    "Short, clear sounds lasting one to ten seconds work best.",
                ),
                "change": tr("Otro archivo", "Choose another file"),
            },
        )
        self.target_card.train_btn.setToolTip(tr(
            "Lleva este sonido al modo En vivo: suena y su curva de tono corre junto a la tuya.",
            "Use this sound in Live mode. As it plays, its pitch line moves alongside yours.",
        ))
        self.mine_card = VoiceCard(
            "mine",
            2,
            tr("Tu imitación", "Your imitation"),
            texts={"record": tr("Grabar mi imitación", "Record my imitation"), "hint": tr(
                "Escucha el sonido y, cuando estés listo, imítalo.",
                "Listen to the sound and imitate it when you’re ready.",
            )},
        )
        cards.addWidget(self.target_card, 1)
        cards.addWidget(self.mine_card, 1)
        lay.addLayout(cards)

        self.results = ResultsPanel()
        self.results.train_requested.connect(self._emit_train)
        lay.addWidget(self.results)
        lay.addStretch(1)
        scroll.set_content(content)

        self.target_card.file_chosen.connect(lambda path: self.import_file(self.target, path))
        self.mine_card.file_chosen.connect(lambda path: self.import_file(self.mine, path))
        self.target_card.play_clicked.connect(lambda start: self._toggle_play(self.target))
        self.mine_card.play_clicked.connect(lambda start: self._toggle_play(self.mine))
        self.target_card.discard_clicked.connect(lambda: self._discard(self.target))
        self.mine_card.discard_clicked.connect(lambda: self._discard(self.mine))
        self.target_card.train_clicked.connect(self._emit_train)
        self.mine_card.record_clicked.connect(self.start_recording)
        self.mine_card.stop_clicked.connect(self.finish_recording)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._refresh_library()

    # ------------------------------------------------------------------ biblioteca

    def _library_card(self) -> Card:
        card = Card(padding=18)
        card.body.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(label(tr("Sonidos de animales", "Animal sounds"), "heading"))
        head.addStretch(1)
        self._lib_spinner = Spinner(size=22)
        self._lib_spinner.hide()
        head.addWidget(self._lib_spinner)
        card.body.addLayout(head)
        self._lib_text = label("", "muted", wrap=True)
        card.body.addWidget(self._lib_text)
        self._lib_download = QPushButton(tr(
            f"Descargar los sonidos ({animals.TOTAL_MB:.1f} MB)",
            f"Download sounds ({animals.TOTAL_MB:.1f} MB)",
        ))
        self._lib_download.setCursor(Qt.CursorShape.PointingHandCursor)
        self._lib_download.clicked.connect(self.download_library)
        card.body.addWidget(self._lib_download, 0, Qt.AlignmentFlag.AlignLeft)
        self._chips = QGridLayout()
        self._chips.setHorizontalSpacing(8)
        self._chips.setVerticalSpacing(8)
        card.body.addLayout(self._chips)
        credits = "\n".join(f"{s.name}: {s.author}" + (f". {s.note}" if s.note else "") for s in animals.SOUNDS)
        self._credits = label(tr(
            "Grabaciones de dominio público (CC0). Pasa el ratón aquí para ver de quién es cada una.",
            "Public domain recordings (CC0). Hover here to see who recorded each one.",
        ), "muted", wrap=True)
        self._credits.setToolTip(credits)
        card.body.addWidget(self._credits)
        return card

    def _refresh_library(self) -> None:
        ready = animals.available()
        while self._chips.count():
            w = self._chips.takeAt(0).widget()
            if w:
                w.deleteLater()
        for i, sound in enumerate(ready):
            b = QPushButton(sound.name)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            if sound.note:
                b.setToolTip(sound.note)
            b.clicked.connect(lambda _=False, s=sound: self.choose_sound(s))
            self._chips.addWidget(b, i // 5, i % 5)
        self._chips.setColumnStretch(5, 1)  # los botones, a su tamaño y a la izquierda
        missing = len(animals.SOUNDS) - len(ready)
        working = self._library_job is not None
        self._lib_download.setVisible(missing > 0 and not working)
        if working:
            pass
        elif not ready:
            self._lib_text.setText(
                tr(
                    "Una biblioteca de sonidos para imitar: vaca, oveja, gallina, cerdo, gato, perro y lobo. "
                    "No viene con "
                    "Praatica: se descarga una vez y queda en su carpeta. También puedes imitar cualquier "
                    "otro sonido "
                    "arrastrándolo abajo.",
                    "Imitate a cow, sheep, hen, pig, cat, dog or wolf. This optional library is a "
                    "one-time download saved in Praatica’s folder. You can also drag any other sound below.",
                )
            )
        elif missing:
            self._lib_text.setText(tr(
                f"Faltan {missing} sonidos por descargar.",
                f"{missing} {'sound' if missing == 1 else 'sounds'} left to download.",
            ))
        else:
            self._lib_text.setText(tr(
                "Elige uno para escucharlo e imitarlo. También puedes arrastrar abajo cualquier otro sonido.",
                "Choose a sound to listen to and imitate, or drag any other sound below.",
            ))
        self._credits.setVisible(bool(ready))

    def download_library(self) -> None:
        if self._library_job is not None:
            return
        self._library_job = self.service.submit(worker.job_animals)
        self._lib_spinner.show()
        self._lib_text.setText(tr("Descargando los sonidos…", "Downloading sounds…"))
        self._refresh_library()

    def choose_sound(self, sound) -> None:
        if self._recording:
            return
        try:
            samples, rate = load_audio(animals.sound_path(sound))
        except Exception as exc:  # que falle el lector no significa que el archivo esté dañado
            self._refresh_library()
            self._lib_text.setText(tr(
                f"No pude abrir «{sound.name}» ({exc}).",
                f"I couldn’t open “{sound.name}” ({exc}).",
            ))
            return
        self._set_audio(self.target, samples, rate, sound.name)
        self._play(self.target)  # al elegirlo, suena

    # ------------------------------------------------------------------ audio

    def set_device(self, index: Optional[int]) -> None:
        self._device_index = index

    def set_solfege(self, solfege: bool) -> None:
        self.results.set_solfege(solfege)

    def import_file(self, side: _Side, path: str) -> None:
        if self._recording:
            return
        self._stop_playback()
        if side.job is not None:
            self.service.cancel(side.job)
        side.loading_name = os.path.basename(path)
        side.job = self.service.submit(worker.job_load_audio, path)
        self._card(side).show_loading(tr("Leyendo ", "Reading ") + side.loading_name)

    def _card(self, side: _Side) -> VoiceCard:
        return self.target_card if side.kind == "target" else self.mine_card

    def _set_audio(self, side: _Side, samples: np.ndarray, rate: int, name: str) -> None:
        if side.job is not None:
            self.service.cancel(side.job)
        side.samples, side.rate, side.name, side.profile = samples, rate, name, None
        self._comparison = None
        self.results.clear()
        self._card(side).show_full_audio(samples, rate, name)
        if side.kind == "target":
            self.target_changed.emit()
            self.target_card.train_btn.setEnabled(False)
        side.job = self.service.submit(worker.job_sound, samples, rate)
        self._card(side).set_busy(0.0, tr("Escuchando el sonido", "Listening to the sound"))

    def _discard(self, side: _Side, error: str = "") -> None:
        if self._recording:
            return
        self._stop_playback()
        if side.job is not None:
            self.service.cancel(side.job)
        fresh = _Side(side.kind)
        if side.kind == "target":
            self.target = fresh
            self.target_changed.emit()
            self.target_card.train_btn.setEnabled(False)
        else:
            self.mine = fresh
        self._comparison = None
        self.results.clear()
        self._card(fresh).show_empty(error)

    def _summary(self, p: SoundProfile) -> str:
        if p.pitched:
            note = note_name(p.f0_median_hz)
            text = tr(
                f"Dura {p.duration_s:.1f} s, tono {p.f0_median_hz:.0f} Hz ({note}).",
                f"Duration {p.duration_s:.1f} s, pitch {p.f0_median_hz:.0f} Hz ({note}).",
            )
            if p.f0_median_hz > 500:
                text += tr(
                    " Es muy agudo: imitarlo una o dos octavas más grave también vale.",
                    " This is very high. It’s fine to imitate it one or two octaves lower.",
                )
            return text
        return tr(
            f"Dura {p.duration_s:.1f} s y casi no tiene tono: cuentan la forma, la duración y el brillo.",
            f"This sound lasts {p.duration_s:.1f} s and has very little pitch. Shape, duration and brightness count.",
        )

    # ------------------------------------------------------------------ grabar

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
        self._recording = True
        self.mine_card.show_recording()

    def finish_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        samples, rate = self.engine.stop_recording()
        self.engine.close_input()
        if samples.size < MIN_RECORD_S * max(1, rate) or float(np.max(np.abs(samples))) < 1e-4:
            self._discard(self.mine, tr(
                "No se oyó nada. Comprueba el micrófono e inténtalo otra vez.",
                "No sound was detected. Check your mic and try again.",
            ))
            return
        self._set_audio(self.mine, samples, rate, tr("Tu imitación", "Your imitation"))

    def toggle_recording(self) -> None:
        if self._recording:
            self.finish_recording()
        else:
            self.start_recording()

    # ------------------------------------------------------------------ escuchar

    def _play(self, side: _Side) -> None:
        try:
            self.engine.play(side.samples, side.rate, tag="imitar-" + side.kind)
        except AudioError as exc:
            self._card(side).set_summary(str(exc), warn=True)

    def _toggle_play(self, side: _Side) -> None:
        if side.samples is None or self._recording:
            return
        if self.engine.playing and self.engine.play_tag == "imitar-" + side.kind:
            self._stop_playback()
        else:
            self._play(side)

    def _stop_playback(self) -> None:
        self.engine.stop_playback()
        self.target_card.set_playing(False)
        self.mine_card.set_playing(False)

    def _tick(self) -> None:
        if self._recording:
            self._pulse = (self._pulse + 0.03) % 1.0
            level_db, peak = self.engine.level()
            self.mine_card.update_recording(self.engine.recorded_seconds, level_db, peak >= 0.985, self._pulse)
            if not self.engine.recording:
                self.finish_recording()
        for side in (self.target, self.mine):
            playing = self.engine.playing and self.engine.play_tag == "imitar-" + side.kind
            self._card(side).set_playing(playing, self.engine.playback_seconds if playing else None)
        if self._lib_spinner.isVisible():
            self._lib_spinner.advance()

    # ------------------------------------------------------------------ trabajos

    def handle_job(self, event: worker.JobEvent) -> bool:
        if event.job_id == self._library_job:
            if event.kind == "progress":
                self._lib_text.setText(event.message)
                return True
            self._library_job = None
            self._lib_spinner.hide()
            self._refresh_library()
            if event.kind == "error":
                self._lib_text.setText(event.message)
            return True
        for side in (self.target, self.mine):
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
                if side.samples is None:
                    card.show_empty(event.message)
                else:
                    card.show_full_audio(side.samples, side.rate, side.name)
                    card.set_summary(event.message, warn=True)
            else:
                side.profile = event.result
                card.set_summary(self._summary(side.profile))
                if side.kind == "target":
                    self.target_card.train_btn.setEnabled(side.profile.pitched)
                self._maybe_compare()
            return True
        return False

    def _maybe_compare(self) -> None:
        if self.target.profile is None or self.mine.profile is None:
            return
        c = compare_imitation(self.mine.profile, self.target.profile, self.target.name)
        self._comparison = c
        history = self._history.setdefault(self.target.name, [])
        history.append(c.overall)
        self.results.show_imitation(c, self.mine.profile, self.target.profile, list(history))
        QTimer.singleShot(60, lambda: self._scroll.ensureWidgetVisible(self.results, 0, 40))

    def target_audio(self) -> Optional[tuple]:
        t = self.target
        if t.samples is None or t.profile is None:
            return None
        return t.samples, t.rate, list(t.profile.times_s), list(t.profile.f0_hz)

    def _emit_train(self) -> None:
        if self.target.profile is not None and self.target.profile.pitched:
            from ..core.imitation import live_targets

            self.train_requested.emit(live_targets(self.target.profile, self.target.name))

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
                if self.mine.profile is not None:
                    self.mine_card.set_summary(self._summary(self.mine.profile))

    def shutdown(self) -> None:
        self._timer.stop()
        self.stop_audio()

