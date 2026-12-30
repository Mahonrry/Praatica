"""Colores, tipografías y hoja de estilo de Praatica.

La idea visual: tu voz es un trazo de tinta sobre papel pautado, y la voz
objetivo es la línea guía azul que se dibuja antes de entintar. Hay dos
papeles: uno claro («Papel») y uno oscuro («Papel ahumado», por el papel
tiznado de los quimógrafos con los que se registraba la voz hace un siglo).

Los dos colores de datos —bermellón para tu voz, azul para el objetivo—
están comprobados para que se distingan también con daltonismo (ΔE ≥ 25 en
protanopía y deuteranopía simuladas) y contrasten ≥ 3:1 con el papel.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette

from ..i18n import tr

ASSETS = Path(__file__).resolve().parent.parent / "assets"


@dataclass(frozen=True)
class Palette:
    name: str
    dark: bool
    paper: str  # fondo de la ventana
    sheet: str  # tarjetas y gráficas
    sheet_alt: str  # zonas hundidas, hover
    rule: str  # líneas finas de la pauta
    rule_strong: str  # ejes y bordes de controles
    ink: str  # texto principal
    ink2: str  # texto secundario
    ink3: str  # texto discreto: ejes, notas
    voice: str  # tu voz
    target: str  # la voz objetivo
    good: str
    warn: str
    bad: str


LIGHT = Palette(
    name=tr("Papel", "Paper"),
    dark=False,
    paper="#F3F4F6",
    sheet="#FFFFFF",
    sheet_alt="#F6F7F9",
    rule="#E4E7EC",
    rule_strong="#CDD2DB",
    ink="#161A2E",
    ink2="#4A5068",
    ink3="#676D86",
    voice="#DE4A2B",
    target="#2F6FDE",
    good="#1B7F45",
    warn="#9A6200",
    bad="#B42318",
)

DARK = Palette(
    name=tr("Papel ahumado", "Smoked paper"),
    dark=True,
    paper="#1B1A18",
    sheet="#242321",
    sheet_alt="#2C2A28",
    rule="#34322F",
    rule_strong="#4A4743",
    ink="#F3EFE8",
    ink2="#C4BEB3",
    ink3="#968F84",
    voice="#E8623C",
    target="#4F93F2",
    good="#4CC38A",
    warn="#F0B955",
    bad="#F28B82",
)

# Un archivo por peso. Cada uno es una familia propia, con un nombre neutro
# («Praatica Alfa»…) y un único estilo: así ningún sistema operativo tiene que
# deducir pesos a partir de los nombres, que es donde Windows, macOS y Linux
# no siempre coinciden.
_FONT_FILES = {
    "regular": "InstrumentSans-Regular.ttf",
    "medium": "InstrumentSans-Medium.ttf",
    "semibold": "InstrumentSans-SemiBold.ttf",
    "bold": "InstrumentSans-Bold.ttf",
}
_PHONETIC_FILES = ("CharisSIL-Regular.ttf", "CharisSIL-Italic.ttf")
_QT_WEIGHT = {
    "regular": QFont.Weight.Normal,
    "medium": QFont.Weight.Medium,
    "semibold": QFont.Weight.DemiBold,
    "bold": QFont.Weight.Bold,
}
_SYSTEM_FALLBACK = ["Segoe UI", "Helvetica Neue", "Noto Sans", "DejaVu Sans", "Arial"]
_SERIF_FALLBACK = ["Georgia", "DejaVu Serif", "Times New Roman"]


class Theme(QObject):
    """Tema activo. Los componentes pintados a mano escuchan ``changed``."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.p: Palette = LIGHT
        self._families: dict[str, str] = {}  # peso → nombre de familia con el que Qt registró el archivo
        self._phonetic = ""

    # ------------------------------------------------------------------ fuentes

    def load_fonts(self) -> None:
        """Registra las fuentes incluidas. Si alguna falta, se usa la del sistema."""
        folder = ASSETS / "fonts"
        self._families = {}
        for weight, filename in _FONT_FILES.items():
            family = self._register(folder / filename)
            if family:
                self._families[weight] = family
        self._phonetic = ""
        for filename in _PHONETIC_FILES:
            self._phonetic = self._register(folder / filename) or self._phonetic

    @staticmethod
    def _register(path: Path) -> str:
        try:
            font_id = QFontDatabase.addApplicationFont(str(path))
            families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        except Exception:
            families = []
        return families[0] if families else ""

    @property
    def own_fonts(self) -> bool:
        """¿Se cargaron las fuentes incluidas con la aplicación?"""
        return bool(self._families.get("regular"))

    def family(self, weight: str = "regular") -> str:
        """Nombre de la familia para ese peso (o la del sistema si no se pudo cargar)."""
        return self._families.get(weight) or self._families.get("regular") or _SYSTEM_FALLBACK[0]

    def font(self, size: float, weight: str = "regular", tabular: bool = False) -> QFont:
        """Fuente de interfaz. ``tabular`` alinea las cifras (para números que cambian en vivo)."""
        font = QFont()
        own = self._families.get(weight)
        if own:
            font.setFamilies([own] + ([self._phonetic] if self._phonetic else []) + _SYSTEM_FALLBACK)
        else:  # sin el archivo de ese peso: la fuente del sistema, con su peso
            font.setFamilies(_SYSTEM_FALLBACK)
            font.setWeight(_QT_WEIGHT[weight])
        font.setPixelSize(int(round(size)))
        font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        if tabular and hasattr(QFont, "Tag"):
            try:
                font.setFeature(QFont.Tag("tnum"), 1)
            except Exception:
                pass
        return font

    def phonetic_font(self, size: float, italic: bool = False) -> QFont:
        """Charis SIL, la tipografía con la que la lingüística escribe los sonidos."""
        font = QFont()
        font.setFamilies(([self._phonetic] if self._phonetic else []) + _SERIF_FALLBACK)
        font.setPixelSize(int(round(size)))
        font.setItalic(italic)
        return font

    def css_font(self, weight: str = "regular") -> str:
        """Declaración CSS de la fuente de ese peso, para hojas de estilo y texto enriquecido."""
        own = self._families.get(weight)
        if own:
            return f"font-family: '{own}'; font-weight: 400;"
        return f"font-family: '{_SYSTEM_FALLBACK[0]}'; font-weight: {int(_QT_WEIGHT[weight].value)};"

    # ------------------------------------------------------------------ colores

    def color(self, name: str, alpha: float = 1.0) -> QColor:
        c = QColor(getattr(self.p, name))
        if alpha < 1.0:
            c.setAlphaF(alpha)
        return c

    def mix(self, a: str, b: str, t: float) -> QColor:
        """Color intermedio entre dos colores del tema (t = 0 → a, t = 1 → b)."""
        ca, cb = QColor(getattr(self.p, a)), QColor(getattr(self.p, b))
        return QColor(
            round(ca.red() + (cb.red() - ca.red()) * t),
            round(ca.green() + (cb.green() - ca.green()) * t),
            round(ca.blue() + (cb.blue() - ca.blue()) * t),
        )

    def set_dark(self, dark: bool) -> None:
        self.p = DARK if dark else LIGHT
        self.apply()
        self.changed.emit()

    def follow_system(self) -> None:
        hints = QGuiApplication.styleHints()
        dark = False
        try:
            dark = hints.colorScheme() == Qt.ColorScheme.Dark
        except Exception:
            pass
        self.p = DARK if dark else LIGHT

    def apply(self) -> None:
        """Aplica el tema a la aplicación: paleta de Qt, barra de título y hoja de estilo."""
        app = QGuiApplication.instance()
        if app is None:
            return
        try:  # Qt ≥ 6.8: la barra de título de Windows sigue al tema
            QGuiApplication.styleHints().setColorScheme(Qt.ColorScheme.Dark if self.p.dark else Qt.ColorScheme.Light)
        except Exception:
            pass
        pal = QPalette()
        roles = {
            QPalette.ColorRole.Window: self.p.paper,
            QPalette.ColorRole.Base: self.p.sheet,
            QPalette.ColorRole.AlternateBase: self.p.sheet_alt,
            QPalette.ColorRole.WindowText: self.p.ink,
            QPalette.ColorRole.Text: self.p.ink,
            QPalette.ColorRole.Button: self.p.sheet,
            QPalette.ColorRole.ButtonText: self.p.ink,
            QPalette.ColorRole.ToolTipBase: self.p.ink,
            QPalette.ColorRole.ToolTipText: self.p.paper,
            QPalette.ColorRole.Highlight: self.p.target,
            QPalette.ColorRole.HighlightedText: "#FFFFFF",
            QPalette.ColorRole.PlaceholderText: self.p.ink3,
            QPalette.ColorRole.Link: self.p.target,
        }
        for role, value in roles.items():
            pal.setColor(role, QColor(value))
        app.setPalette(pal)
        app.setFont(self.font(13))
        if hasattr(app, "setStyleSheet"):
            app.setStyleSheet(self.stylesheet())

    # ------------------------------------------------------------------ hoja de estilo

    def stylesheet(self) -> str:
        p = self.p
        sans, medium, semibold = self.css_font("regular"), self.css_font("medium"), self.css_font("semibold")
        return f"""
        QWidget {{ color: {p.ink}; {sans} font-size: 13px; }}
        QMainWindow, QDialog, #paper {{ background: {p.paper}; }}
        QLabel {{ background: transparent; }}
        QLabel[role="title"] {{ {semibold} font-size: 20px; color: {p.ink}; }}
        QLabel[role="heading"] {{ {semibold} font-size: 15px; color: {p.ink}; }}
        QLabel[role="body"] {{ font-size: 13px; color: {p.ink2}; }}
        QLabel[role="muted"] {{ font-size: 12px; color: {p.ink3}; }}
        QLabel[role="strong"] {{ {medium} font-size: 13px; color: {p.ink}; }}
        QLabel[role="warn"] {{ font-size: 12px; color: {p.warn}; }}

        QFrame#card {{ background: {p.sheet}; border: 1px solid {p.rule}; border-radius: 14px; }}
        QFrame#inset {{ background: {p.sheet_alt}; border: none; border-radius: 10px; }}
        QFrame#rule {{ background: {p.rule}; border: none; max-height: 1px; min-height: 1px; }}

        QPushButton {{
            {medium} font-size: 13px; color: {p.ink};
            background: {p.sheet}; border: 1px solid {p.rule_strong}; border-radius: 8px;
            padding: 7px 14px; min-height: 18px;
        }}
        QPushButton:hover {{ background: {p.sheet_alt}; border-color: {p.ink3}; }}
        QPushButton:pressed {{ background: {p.rule}; }}
        QPushButton:disabled {{ color: {p.ink3}; border-color: {p.rule}; background: {p.sheet_alt}; }}
        QPushButton:focus {{ border: 2px solid {p.target}; padding: 6px 13px; }}
        QPushButton[kind="primary"] {{ background: {p.ink}; color: {p.paper}; border: 1px solid {p.ink}; }}
        QPushButton[kind="primary"]:hover {{ background: {p.ink2}; border-color: {p.ink2}; }}
        QPushButton[kind="primary"]:pressed {{ background: {p.ink3}; }}
        QPushButton[kind="primary"]:disabled {{ background: {p.rule_strong}; border-color: {p.rule_strong}; color: {p.sheet}; }}
        QPushButton[kind="primary"]:focus {{ border: 2px solid {p.target}; }}
        QPushButton[kind="quiet"] {{ background: transparent; border: 1px solid transparent; color: {p.ink2}; padding: 6px 10px; }}
        QPushButton[kind="quiet"]:hover {{ background: {p.sheet_alt}; color: {p.ink}; }}
        QPushButton[kind="quiet"]:focus {{ border: 2px solid {p.target}; padding: 5px 9px; }}

        QComboBox {{
            font-size: 13px; background: {p.sheet}; border: 1px solid {p.rule_strong}; border-radius: 8px;
            padding: 6px 30px 6px 12px; min-height: 18px; color: {p.ink};
        }}
        QComboBox:hover {{ border-color: {p.ink3}; }}
        QComboBox:focus {{ border: 2px solid {p.target}; padding: 5px 29px 5px 11px; }}
        QComboBox::drop-down {{ border: none; width: 26px; }}
        QComboBox QAbstractItemView {{
            background: {p.sheet}; border: 1px solid {p.rule_strong}; border-radius: 8px; padding: 4px;
            selection-background-color: {p.sheet_alt}; selection-color: {p.ink}; outline: none;
        }}
        /* La lista de idiomas se abre bajo el control. En modo menú Qt
           alinea la fila activa encima del control y reserva espacio para desplazarla. */
        QComboBox#interfaceLanguage {{ combobox-popup: 0; }}
        QComboBox#interfaceLanguage QAbstractItemView {{ padding: 0; border-radius: 6px; }}
        QComboBox#interfaceLanguage QAbstractItemView::item {{
            height: 30px; margin: 2px 3px; padding-left: 7px; border-radius: 5px;
        }}
        QComboBox#interfaceLanguage QAbstractItemView::item:selected {{
            background: {p.target}; color: {p.sheet};
        }}

        QPlainTextEdit, QLineEdit {{
            background: {p.sheet}; border: 1px solid {p.rule_strong}; border-radius: 8px; padding: 6px 10px;
            color: {p.ink}; selection-background-color: {p.target}; selection-color: {p.sheet};
        }}
        QPlainTextEdit:hover, QLineEdit:hover {{ border-color: {p.ink3}; }}
        QPlainTextEdit:focus, QLineEdit:focus {{ border: 2px solid {p.target}; padding: 5px 9px; }}

        QCheckBox {{ spacing: 8px; color: {p.ink2}; font-size: 13px; }}
        QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {p.rule_strong}; background: {p.sheet}; }}
        QCheckBox::indicator:hover {{ border-color: {p.ink3}; }}
        QCheckBox::indicator:checked {{ background: {p.ink}; border-color: {p.ink}; }}
        QCheckBox:focus {{ color: {p.ink}; }}

        QScrollArea {{ background: transparent; border: none; }}
        QScrollArea > QWidget > QWidget {{ background: transparent; }}
        QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
        QScrollBar::handle:vertical {{ background: {p.rule_strong}; border-radius: 4px; min-height: 36px; }}
        QScrollBar::handle:vertical:hover {{ background: {p.ink3}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
        QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
        QScrollBar::handle:horizontal {{ background: {p.rule_strong}; border-radius: 4px; min-width: 36px; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

        QToolTip {{
            background: {p.ink}; color: {p.paper}; border: none; border-radius: 6px; padding: 6px 9px; font-size: 12px;
        }}
        QMenu {{ background: {p.sheet}; border: 1px solid {p.rule_strong}; border-radius: 8px; padding: 4px; }}
        QMenu::item {{ padding: 6px 18px; border-radius: 6px; color: {p.ink}; }}
        QMenu::item:selected {{ background: {p.sheet_alt}; }}
        QProgressBar {{ background: {p.rule}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
        QProgressBar::chunk {{ background: {p.ink}; border-radius: 3px; }}
        """


theme = Theme()
