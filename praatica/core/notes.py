"""Conversión entre hercios, semitonos y nombres de nota.

La octava sigue la notación científica internacional: La4 (A4) = 440 Hz.
"""

from __future__ import annotations

import math

A4_HZ = 440.0
A4_MIDI = 69

NOTE_NAMES_SOLFEGE = ("Do", "Do♯", "Re", "Re♯", "Mi", "Fa", "Fa♯", "Sol", "Sol♯", "La", "La♯", "Si")
NOTE_NAMES_LETTERS = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")


def hz_to_midi(hz: float) -> float:
    """Número MIDI fraccionario (69 = La4 = 440 Hz)."""
    return A4_MIDI + 12.0 * math.log2(hz / A4_HZ)


def midi_to_hz(midi: float) -> float:
    return A4_HZ * 2.0 ** ((midi - A4_MIDI) / 12.0)


def semitones_between(hz_from: float, hz_to: float) -> float:
    """Distancia en semitonos de ``hz_from`` a ``hz_to`` (positiva si sube)."""
    return 12.0 * math.log2(hz_to / hz_from)


def shift_semitones(hz: float, semitones: float) -> float:
    return hz * 2.0 ** (semitones / 12.0)


def note_name(hz: float, solfege: bool = True) -> str:
    """Nombre de la nota más cercana, por ejemplo ``"Fa♯3"``."""
    if not hz or hz <= 0 or math.isnan(hz):
        return "—"
    midi = int(round(hz_to_midi(hz)))
    names = NOTE_NAMES_SOLFEGE if solfege else NOTE_NAMES_LETTERS
    return f"{names[midi % 12]}{midi // 12 - 1}"


def note_and_cents(hz: float, solfege: bool = True) -> tuple[str, int]:
    """Nota más cercana y desviación en centésimas de semitono (−50…+50)."""
    if not hz or hz <= 0 or math.isnan(hz):
        return "—", 0
    midi = hz_to_midi(hz)
    nearest = int(round(midi))
    names = NOTE_NAMES_SOLFEGE if solfege else NOTE_NAMES_LETTERS
    return f"{names[nearest % 12]}{nearest // 12 - 1}", int(round((midi - nearest) * 100))


def is_natural(midi: int) -> bool:
    """Verdadero si la nota no lleva alteración (tecla blanca del piano)."""
    return (midi % 12) in (0, 2, 4, 5, 7, 9, 11)
