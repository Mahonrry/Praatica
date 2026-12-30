"""Arranque de la aplicación."""

from __future__ import annotations

import multiprocessing
import os
import sys

from . import i18n


def _configure_language(app, settings) -> None:
    """Incluye los menús de edición y los diálogos estándar de Qt."""
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

    i18n.set_language(settings.value(i18n.SETTING, i18n.DEFAULT_LANGUAGE))
    QLocale.setDefault(QLocale(i18n.language()))
    if i18n.language() == "es":
        translator = QTranslator(app)
        directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if translator.load("qtbase_es", directory):
            app.installTranslator(translator)


def main() -> int:
    multiprocessing.freeze_support()  # necesario si se empaqueta como ejecutable en Windows

    from . import diagnostics

    diagnostics.install()
    try:
        return _run()
    except Exception as exc:  # no llegó a abrirse: que no desaparezca sin decir nada
        diagnostics.startup_failure(exc)
        return 1


def _run() -> int:
    from PySide6.QtCore import QSettings, Qt, QtMsgType, qInstallMessageHandler, qVersion
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from . import APP_NAME, __version__, diagnostics
    from .core.paths import settings_path

    qt_messages = 0

    def on_qt_message(kind, _context, message) -> None:
        # Los avisos de Qt van al registro (sin consola se perderían) y, si hay consola, también a ella.
        nonlocal qt_messages
        if kind in (QtMsgType.QtDebugMsg, QtMsgType.QtInfoMsg):
            return
        qt_messages += 1
        if qt_messages <= 60:
            diagnostics.write(f"Qt: {message}")
        if sys.__stderr__ is not None:
            try:
                print(message, file=sys.__stderr__)
            except Exception:
                pass

    qInstallMessageHandler(on_qt_message)

    if sys.platform == "win32":
        # Sin esto, la barra de tareas de Windows muestra el icono de Python en vez del de Praatica.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("praatica.entrenador.del.habla")
        except Exception:
            pass

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    settings = QSettings(settings_path(), QSettings.Format.IniFormat)
    _configure_language(app, settings)
    # Algunas listas y mensajes se construyen al importar sus módulos.
    from .ui.main_window import MainWindow, app_icon
    from .ui.theme import DARK, LIGHT, theme

    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Praatica")
    app.setStyle("Fusion")
    app.setWindowIcon(app_icon())

    theme.load_fonts()
    saved = settings.value("theme", "")
    if saved == "dark":
        theme.p = DARK
    elif saved == "light":
        theme.p = LIGHT
    else:  # sin preferencia guardada: lo que use el sistema
        theme.follow_system()
    theme.apply()

    window = MainWindow()
    window.show()

    screen = app.primaryScreen()
    size = screen.size() if screen is not None else None
    diagnostics.write(
        f"Qt {qVersion()} · ui_language={i18n.language()} · plataforma {app.platformName()} · "
        + (f"pantalla {size.width()}×{size.height()} ×{screen.devicePixelRatio():g} · " if size is not None else "")
        + f"fuentes {'propias' if theme.own_fonts else 'del sistema'} · {window.engine.describe()}"
    )

    if os.environ.get("PRAATICA_PRUEBA_ARRANQUE"):
        _smoke_test(app, window)
    return app.exec()


def _smoke_test(app, window) -> None:
    """Prueba de humo: abrir, analizar una voz sintética en un proceso auxiliar y cerrar sola.

    Sale con código 0 si todo fue bien y con 3 si el análisis falló o tardó
    demasiado; el resultado queda también en el registro.
    """
    import time

    from PySide6.QtCore import QTimer

    from . import diagnostics
    from .core import synth, worker

    service = worker.AnalysisService(workers=1)
    voice = synth.synth_speech(f0=150.0, n_syllables=8, seed=1)
    job = service.submit(worker.job_profile, voice.samples, voice.sample_rate)
    started = time.monotonic()
    timer = QTimer(window)

    def finish(ok: bool, text: str) -> None:
        timer.stop()
        diagnostics.write(f"Prueba de arranque: {text}")
        service.shutdown()
        window.close()
        if not ok:
            QTimer.singleShot(0, lambda: app.exit(3))

    def check() -> None:
        for event in service.poll():
            if event.job_id == job and event.kind == "done":
                return finish(True, f"análisis correcto (tono medio {event.result.f0_median_hz:.0f} Hz)")
            if event.job_id == job and event.kind == "error":
                return finish(False, f"el análisis falló: {event.message}")
        if time.monotonic() - started > 90:
            finish(False, "el análisis no terminó en 90 s")

    timer.timeout.connect(check)
    timer.start(50)
