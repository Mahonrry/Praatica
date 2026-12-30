"""Idioma de la interfaz. Se elige antes de importar las vistas y los análisis.

El proceso mantiene el mismo idioma durante toda su vida, incluidas las
constantes de módulo. El selector guarda la elección para el próximo inicio.
No se interpreta ni se traduce el contenido que aporta el usuario.
"""
from __future__ import annotations

from typing import TypeVar

DEFAULT_LANGUAGE = "en"
LANGUAGES = {"en": "English", "es": "Español"}
SETTING = "ui_language"
_language = DEFAULT_LANGUAGE
_T = TypeVar("_T")


def language() -> str:
    return _language


def set_language(code: str) -> None:
    """Solo para el arranque de la aplicación y sus procesos auxiliares."""
    global _language
    _language = code if isinstance(code, str) and code in LANGUAGES else DEFAULT_LANGUAGE


def tr(es: _T, en: _T) -> _T:
    """Elige una de dos versiones escritas en el código, sin servicios externos."""
    return es if _language == "es" else en
