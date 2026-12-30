"""Pronunciación: ¿qué sonidos dijiste y cuáles se esperaban?

Dos piezas:

* **Lo esperado.** eSpeak NG convierte un texto en la secuencia de sonidos
  (fonemas, en notación IPA) con que se pronuncia en un idioma. Cubre más de
  cien idiomas. Viene en el paquete ``espeakng-loader``, que se instala si se
  usa (ver ``components``); aquí se llama a la biblioteca directamente.
* **Lo dicho.** El modelo wav2vec2 XLSR-53 de Meta afinado para reconocer
  fonemas (``facebook/wav2vec2-xlsr-53-espeak-cv-ft``, licencia Apache 2.0):
  escucha la grabación y, cada 20 ms, da la probabilidad de cada uno de 392
  sonidos, con la misma notación de eSpeak. Se entrenó con Common Voice en
  decenas de idiomas. Va en ONNX y se descarga aparte.

Con las dos, se alinea lo esperado con lo que oyó el modelo y se puntúa cada
sonido por separado (ver ``assess``). Para imitar una grabación, lo esperado
sale del propio modelo escuchando la voz objetivo.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ..i18n import tr

RATE = 16000
FRAME_SECONDS = 0.02  # el modelo da una columna cada 320 muestras
MAX_SECONDS = 30.0
BLANK = 0  # «<pad>»: el hueco de CTC entre sonidos

_HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# El inventario de sonidos del modelo
# ---------------------------------------------------------------------------

def _load_vocab() -> list[str]:
    with open(os.path.join(_HERE, "fonemas.json"), encoding="utf-8") as fh:
        table = json.load(fh)
    vocab = [""] * len(table)
    for token, index in table.items():
        vocab[index] = token
    return vocab


VOCAB: list[str] = _load_vocab()
INDEX: dict[str, int] = {t: i for i, t in enumerate(VOCAB)}
SPECIAL = {i for i, t in enumerate(VOCAB) if t.startswith("<") and t.endswith(">")}
_LONGEST = max(len(t) for t in VOCAB)


# Idiomas que usan las tablas aprendidas de otro (no hay voces de FLEURS para ellos).
_TABLE_OF = {"en-gb": "en-us", "es": "es-419", "pt": "pt-br"}


def _load_tables() -> tuple[dict, dict]:
    """Lo aprendido con voces nativas para que eSpeak y el modelo hablen el mismo idioma.

    * **Divisiones.** Hay sonidos combinados que el modelo casi nunca escribe
      juntos («ɔːɹ» en inglés, la «tː» doble del italiano): los oye por partes.
      Esos se esperan por partes.
    * **Equivalencias.** eSpeak y el modelo no siempre escriben igual el mismo
      sonido: en polaco eSpeak pone «ɛ» y el modelo oye «e» aunque el hablante
      sea nativo. Para cada sonido, qué otros del modelo valen igual.

    Se calcularon con ``herramientas/aprender_equivalencias.py`` (``equivalentes.json``).
    """
    try:
        with open(os.path.join(_HERE, "equivalentes.json"), encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return {}, {}
    equivalents: dict = {}
    for language, table in raw.get("idiomas", {}).items():
        equivalents[language] = {INDEX[k]: [INDEX[v] for v in vs if v in INDEX] for k, vs in table.items() if k in INDEX}
    splits: dict = {}
    for language, table in raw.get("divisiones", {}).items():
        splits[language] = {INDEX[k]: [INDEX[v] for v in vs if v in INDEX] for k, vs in table.items() if k in INDEX}
    return equivalents, splits


EQUIVALENTS, SPLITS = _load_tables()


def _table(tables: dict, language: str) -> dict:
    return tables.get(language) or tables.get(_TABLE_OF.get(language, ""), {})


def accepted(unit: int, language: str) -> list[int]:
    """El sonido y sus variantes aceptadas en ese idioma."""
    return [unit, *_table(EQUIVALENTS, language).get(unit, [])]


def split_unit(unit: int, language: str, depth: int = 0) -> list[int]:
    """El sonido, o sus partes si en ese idioma el modelo lo oye por partes."""
    parts = _table(SPLITS, language).get(unit)
    if not parts or depth > 3:
        return [unit]
    return [q for part in parts for q in split_unit(part, language, depth + 1)]


def parts_of(token: str) -> list[int]:
    """Las partes de un sonido combinado que sí están en el modelo, sin contar el propio sonido entero."""
    units: list[int] = []
    i = 0
    while i < len(token):
        for size in range(min(_LONGEST, len(token) - i), 0, -1):
            piece = token[i:i + size]
            if piece != token and piece in INDEX and INDEX[piece] not in SPECIAL:
                units.append(INDEX[piece])
                i += size
                break
        else:
            i += 1  # una marca suelta (la de longitud, «ː»): se omite
    return units


# ---------------------------------------------------------------------------
# Lo esperado: eSpeak NG
# ---------------------------------------------------------------------------

# Los idiomas que se ofrecen: (clave, nombre visible, voz de eSpeak). Solo los que se
# comprobaron con voces nativas de FLEURS, en frases que no se usaron para aprender las
# tablas. En español, alemán, francés, italiano, inglés y portugués, el oído da por buenos
# de 85 a 96 de cada 100 sonidos de un nativo y detecta de 89 a 94 de cada 100 errores. Los
# marcados «en pruebas» (catalán, neerlandés, polaco, ruso) dan por malos más sonidos de
# nativos (de 15 a 26 de cada 100). Sueco, turco, chino y japonés se quedaron fuera: eran
# peores aún. El inglés británico, el español de España y el portugués europeo usan las
# tablas de su variante americana (no hay voces de FLEURS para ellos).
LANGUAGES: list[tuple[str, str, str]] = [
    ("en-us", tr("Inglés (Estados Unidos)", "English (United States)"), "en-us"),
    ("en-gb", tr("Inglés (Reino Unido)", "English (United Kingdom)"), "en"),
    ("es-419", tr("Español (Latinoamérica)", "Spanish (Latin America)"), "es-419"),
    ("es", tr("Español (España)", "Spanish (Spain)"), "es"),
    ("fr", tr("Francés", "French"), "fr"),
    ("de", tr("Alemán", "German"), "de"),
    ("it", tr("Italiano", "Italian"), "it"),
    ("pt-br", tr("Portugués (Brasil)", "Portuguese (Brazil)"), "pt-br"),
    ("pt", tr("Portugués (Portugal)", "Portuguese (Portugal)"), "pt"),
    ("ca", tr("Catalán (en pruebas)", "Catalan (experimental)"), "ca"),
    ("nl", tr("Neerlandés (en pruebas)", "Dutch (experimental)"), "nl"),
    ("pl", tr("Polaco (en pruebas)", "Polish (experimental)"), "pl"),
    ("ru", tr("Ruso (en pruebas)", "Russian (experimental)"), "ru"),
]
LANGUAGE_NAMES = {key: name for key, name, _ in LANGUAGES}
_VOICES = {key: voice for key, _, voice in LANGUAGES}


class PhonemizerError(RuntimeError):
    pass


class _ESpeak:
    """Lo mínimo de la biblioteca de eSpeak NG para pasar texto a fonemas.

    eSpeak no admite dos hilos a la vez: todo pasa por un candado.
    """

    _IPA = 0x02
    _SEPARATOR = ord("_") << 8  # un «_» entre fonema y fonema
    _UTF8 = 1

    def __init__(self, library: str, data: str) -> None:
        self.lib = ctypes.cdll.LoadLibrary(library)
        self.lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.espeak_Initialize.restype = ctypes.c_int
        self.lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        self.lib.espeak_SetVoiceByName.restype = ctypes.c_int
        self.lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
        self.lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        # eSpeak busca «espeak-ng-data» dentro de la carpeta que se le da.
        parent = os.path.dirname(os.path.abspath(data))
        # 0x02: síncrono; el sonido no va a los altavoces sino a la función de abajo.
        self.rate = self.lib.espeak_Initialize(0x02, 0, parent.encode("utf-8"), 0)
        if self.rate <= 0:
            raise PhonemizerError(tr("No pude iniciar eSpeak NG.", "Couldn’t start eSpeak NG."))
        self.voice = ""
        self.lock = threading.Lock()
        self._chunks: list = []
        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
        self._callback = callback(self._collect)  # hay que guardarla: si se libera, eSpeak llamaría a la nada
        self.lib.espeak_SetSynthCallback.argtypes = [callback]
        self.lib.espeak_SetSynthCallback.restype = None
        self.lib.espeak_SetSynthCallback(self._callback)
        self.lib.espeak_Synth.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.espeak_Synth.restype = ctypes.c_int
        self.lib.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.espeak_SetParameter.restype = ctypes.c_int

    def _collect(self, wav, count, events) -> int:
        if wav and count > 0:
            self._chunks.append(np.ctypeslib.as_array(wav, shape=(count,)).copy())
        return 0  # 0: sigue

    def _set_voice(self, voice: str) -> None:
        if voice != self.voice:
            if self.lib.espeak_SetVoiceByName(voice.encode("utf-8")) != 0:
                raise PhonemizerError(tr(
                    f"eSpeak NG no tiene el idioma «{voice}».",
                    f"eSpeak NG doesn’t have a voice for “{voice}”.",
                ))
            self.voice = voice

    def speak(self, text: str, voice: str, words_per_minute: int = 140) -> tuple[np.ndarray, int]:
        """El texto leído por la voz de eSpeak (sintética), como muestras de −1 a 1."""
        with self.lock:
            self._set_voice(voice)
            self.lib.espeak_SetParameter(1, int(words_per_minute), 0)  # 1: velocidad (palabras por minuto)
            data = text.encode("utf-8") + b"\0"
            self._chunks = []
            self.lib.espeak_Synth(data, len(data), 0, 1, 0, 1, None, None)  # 1: posición por caracteres; 1: UTF-8
            chunks, self._chunks = self._chunks, []
        samples = np.concatenate(chunks).astype(np.float32) / 32768.0 if chunks else np.zeros(0, dtype=np.float32)
        return samples, int(self.rate)

    def phonemes(self, text: str, voice: str) -> list[list[str]]:
        """Los fonemas de ``text``, palabra a palabra (eSpeak separa las palabras con espacios)."""
        with self.lock:
            self._set_voice(voice)
            buffer = ctypes.create_string_buffer(text.encode("utf-8"))
            pointer = ctypes.c_void_p(ctypes.addressof(buffer))
            out: list[str] = []
            # Devuelve una oración (o cláusula) cada vez y avanza el puntero; NULL al acabar.
            for _ in range(10_000):
                if not pointer.value:
                    break
                chunk = self.lib.espeak_TextToPhonemes(ctypes.byref(pointer), self._UTF8, self._IPA | self._SEPARATOR)
                if chunk:
                    out.append(chunk.decode("utf-8", errors="replace"))
            words = []
            for word in " ".join(out).split():
                parts = [p for p in word.split("_") if p]
                if parts:
                    words.append(parts)
            return words


_ESPEAK: Optional[_ESpeak] = None
_ESPEAK_LOCK = threading.Lock()


def _espeak() -> _ESpeak:
    global _ESPEAK
    with _ESPEAK_LOCK:
        if _ESPEAK is None:
            try:
                import espeakng_loader
            except ImportError as exc:
                raise PhonemizerError(tr(
                    "Falta eSpeak NG (se instala con los componentes de pronunciación).",
                    "eSpeak NG is missing. It’s included with the pronunciation components.",
                )) from exc
            _ESPEAK = _ESpeak(espeakng_loader.get_library_path(), espeakng_loader.get_data_path())
        return _ESPEAK


def speak(text: str, language: str, slow: bool = False) -> tuple[np.ndarray, int]:
    """Cómo se dice ``text``, con la voz sintética de eSpeak (robótica, pero sirve de guía)."""
    return _espeak().speak(text, _VOICES.get(language, language), 110 if slow else 150)


# Marcas de IPA que el modelo no distingue: acento, sílaba, enlace, entonación.
_DROP = str.maketrans("", "", "ˈˌ.‿|‖↗↘-")
_TONES = re.compile(r"[˥˦˧˨˩0-9]+")


def to_units(phone: str, language: str = "") -> list[int]:
    """Un fonema de eSpeak en sonidos del modelo (a veces son varios: «aɪ» sí está; «ɐ̃ʊ̃» también; «ʊ̃», no)."""
    return [q for u in _to_units(phone) for q in split_unit(u, language)]


def _to_units(phone: str) -> list[int]:
    phone = unicodedata.normalize("NFC", phone).translate(_DROP)
    phone = phone.replace("g", "ɡ")  # la g de IPA es otro carácter
    if phone in INDEX:
        return [INDEX[phone]]
    phone = _TONES.sub("", phone)
    units: list[int] = []
    i = 0
    while i < len(phone):
        for size in range(min(_LONGEST, len(phone) - i), 0, -1):
            piece = phone[i:i + size]
            if piece in INDEX and INDEX[piece] not in SPECIAL:
                units.append(INDEX[piece])
                i += size
                break
        else:
            i += 1  # una marca suelta que el modelo no conoce: se omite
    return units


@dataclass
class Word:
    text: str  # como se escribió
    phones: list[str]  # fonemas de eSpeak (para mostrar)
    units: list[list[int]]  # cada fonema, en sonidos del modelo


_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)


class UnreadableText(PhonemizerError):
    """eSpeak no sabe leer alguna palabra en ese idioma: los kanji del japonés.

    (Los lee como «Chinese letter», en inglés. En japonés solo vale el texto en
    hiragana o katakana.)
    """

    def __init__(self, words: list[str]) -> None:
        super().__init__(", ".join(words))
        self.words = words


# eSpeak se pasa a otro idioma: «(en)». Suele ser una palabra prestada que conoce («game»
# en neerlandés se dice a la inglesa), así que se deja; solo se quitan las marcas.
_SWITCH = re.compile(r"^\(([a-z-]+)\)$")
_KANJI = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _split_switches(groups: list[list[str]]) -> tuple[list[list[str]], bool]:
    """Quita las marcas de cambio de idioma y dice si las había (así se reparten mal las palabras)."""
    switched = False
    out = []
    for group in groups:
        kept = [p for p in group if not _SWITCH.match(p)]
        switched = switched or len(kept) != len(group)
        out.append(kept)
    return out, switched


def _tokens(text: str, language: str) -> list[str]:
    if language in ("ja", "cmn"):  # sin espacios entre palabras: bloques entre signos de puntuación
        return [t for t in re.split(r"[\s、。，．！？!?,.;:「」]+", text) if t.strip()]
    return _WORD.findall(text)


_SHOWN = str.maketrans("", "", "ˈˌ-‿")


def _word(token: str, phones: list[str], language: str = "") -> Optional[Word]:
    units = [to_units(p, language) for p in phones]
    kept = [(unicodedata.normalize("NFC", p).translate(_SHOWN), u) for p, u in zip(phones, units) if u]
    return Word(token, [p for p, _ in kept], [u for _, u in kept]) if kept else None


def expected_words(text: str, language: str) -> list[Word]:
    """Lo que se espera oír al leer ``text`` en ``language``, palabra por palabra.

    La frase se lee entera (una palabra suelta de una letra, como «é», eSpeak
    la deletrea) y, si sale una palabra de eSpeak por cada palabra escrita, se
    reparten así. Si no cuadra (números, siglas…), se lee palabra por palabra.
    """
    voice = _VOICES.get(language, language)
    tokens = _tokens(text, language)
    if language == "ja":
        unreadable = [t for t in tokens if _KANJI.search(t)]
        if unreadable:
            raise UnreadableText(unreadable)
    if not tokens:
        return []
    engine = _espeak()
    whole, switched = _split_switches(engine.phonemes(" ".join(tokens), voice))
    if not switched and len(whole) == len(tokens):
        pairs = list(zip(tokens, whole))
    else:
        pairs = []
        for token in tokens:
            groups, _ = _split_switches(engine.phonemes(token, voice))
            pairs.append((token, [p for g in groups for p in g]))
    return [w for w in (_word(t, phones, language) for t, phones in pairs) if w]


# ---------------------------------------------------------------------------
# Lo dicho: el modelo
# ---------------------------------------------------------------------------

_SESSIONS: dict = {}
_SESSION_LOCK = threading.Lock()


def session(path: str):
    """La sesión de ONNX Runtime del modelo, abierta una vez por proceso (cargarlo tarda unos segundos)."""
    from . import components

    with _SESSION_LOCK:
        if path not in _SESSIONS:
            _SESSIONS.clear()  # solo uno a la vez: ocupa unos cientos de MB
            _SESSIONS[path] = components.open_session(path, components.PRONUNCIATION.title)
        return _SESSIONS[path]


def model_path() -> str:
    from . import components

    return components.model_path(components.PRONUNCIATION)


def is_ready() -> bool:
    from . import components

    return components.is_ready(components.PRONUNCIATION)


def download_size_mb() -> int:
    from . import components

    return components.download_size_mb([components.PRONUNCIATION])


def prepare(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono, 16 kHz, media 0 y varianza 1 (lo que espera wav2vec2)."""
    x = np.asarray(samples, dtype=np.float64).ravel()
    if sample_rate != RATE:
        from .profile import make_sound

        x = np.asarray(make_sound(x, sample_rate).resample(float(RATE), 50).values[0])
    x = x[: int(MAX_SECONDS * RATE)]
    x = x - x.mean() if x.size else x
    sd = float(x.std()) if x.size else 0.0
    return (x / sd if sd > 1e-7 else x).astype(np.float32)


def log_probs(session, samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Matriz (columnas × 392) con el logaritmo de la probabilidad de cada sonido cada 20 ms."""
    x = prepare(samples, sample_rate)
    if x.size < RATE // 4:
        return np.zeros((0, len(VOCAB)), dtype=np.float32)
    name = session.get_inputs()[0].name
    logits = np.asarray(session.run(None, {name: x[None]})[0][0], dtype=np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    return (logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))).astype(np.float32)


def greedy(lp: np.ndarray) -> list[tuple[int, int]]:
    """Lo que oyó el modelo, sin saber qué se esperaba: (sonido, columna donde aparece)."""
    best = lp.argmax(axis=1) if lp.size else np.zeros(0, dtype=int)
    out, prev = [], BLANK
    for t, k in enumerate(best):
        k = int(k)
        if k != prev and k != BLANK and k not in SPECIAL:
            out.append((k, t))
        prev = k
    return out


def edit_distance(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# Alinear lo esperado con lo oído
# ---------------------------------------------------------------------------

def class_emissions(lp: np.ndarray, classes: Sequence[Sequence[int]]) -> np.ndarray:
    """Columnas (T × n) con la probabilidad (en logaritmo) de cada sonido o de cualquiera de sus variantes."""
    out = np.empty((lp.shape[0], len(classes)), dtype=np.float64)
    for j, cls in enumerate(classes):
        cols = lp[:, list(cls)].astype(np.float64)
        top = cols.max(axis=1, keepdims=True)
        out[:, j] = (top + np.log(np.exp(cols - top).sum(axis=1, keepdims=True)))[:, 0]
    return out


def force_align(lp: np.ndarray, units: Sequence[int], classes: Optional[Sequence[Sequence[int]]] = None) -> Optional[list[tuple[int, int]]]:
    """Dónde cae cada sonido esperado: (primera, última columna) de cada uno.

    Es el alineamiento forzado de CTC (Viterbi): el mejor camino por la matriz
    que pasa por los sonidos esperados en orden, con huecos entre ellos. None si
    la grabación es demasiado corta para tantos sonidos.
    """
    T, S = lp.shape[0], len(units)
    if S == 0 or T == 0:
        return None
    # Estados: hueco, sonido 0, hueco, sonido 1, …, hueco (2S+1).
    labels = np.full(2 * S + 1, BLANK, dtype=np.int64)
    labels[1::2] = units
    n = labels.size
    # Se puede saltar el hueco entre dos sonidos distintos (no entre dos iguales).
    skip = np.zeros(n, dtype=bool)
    skip[3::2] = np.asarray(units[1:]) != np.asarray(units[:-1])
    if classes is None:
        emit = lp[:, labels].astype(np.float64)  # T × n
    else:
        sounds = class_emissions(lp, classes)
        emit = np.empty((T, n), dtype=np.float64)
        emit[:, 0::2] = lp[:, [BLANK]].astype(np.float64)
        emit[:, 1::2] = sounds
    NEG = -1e30
    score = np.full(n, NEG)
    score[0] = emit[0, 0]
    if n > 1:
        score[1] = emit[0, 1]
    back = np.zeros((T, n), dtype=np.int8)  # 0: se queda, 1: del anterior, 2: salta un hueco
    for t in range(1, T):
        stay = score
        step = np.concatenate(([NEG], score[:-1]))
        jump = np.where(skip, np.concatenate(([NEG, NEG], score[:-2])), NEG)
        stacked = np.vstack((stay, step, jump))
        choice = stacked.argmax(axis=0)
        score = stacked[choice, np.arange(n)] + emit[t]
        back[t] = choice
    end = n - 1 if score[n - 1] >= score[n - 2] else n - 2
    if score[end] <= NEG / 2:
        return None
    spans: list[list[int]] = [[-1, -1] for _ in range(S)]
    state = end
    for t in range(T - 1, -1, -1):
        if state % 2 == 1:
            i = state // 2
            spans[i][0] = t
            if spans[i][1] < 0:
                spans[i][1] = t
        state -= int(back[t, state]) if t > 0 else 0
    if any(a < 0 for a, _ in spans):
        return None
    return [(a, b) for a, b in spans]


def _nonblank(lp_row: np.ndarray) -> np.ndarray:
    """Probabilidades de cada sonido en una columna, sin contar el hueco ni los especiales."""
    p = np.exp(lp_row.astype(np.float64))
    p[list(SPECIAL)] = 0.0
    total = p.sum()
    return p / total if total > 0 else p


# ---------------------------------------------------------------------------
# Puntuar cada sonido
# ---------------------------------------------------------------------------

@dataclass
class PhoneResult:
    phone: str  # el fonema esperado, en IPA
    score: float  # 0–100: cuánto se parece lo que se oyó a lo esperado
    heard: str  # lo que oyó el modelo en su lugar ("" si fue lo esperado o no se oyó nada)
    start: float  # segundos
    end: float

    @property
    def ok(self) -> bool:
        return self.score >= GOOD


@dataclass
class WordResult:
    text: str
    phones: list[PhoneResult]

    @property
    def score(self) -> float:
        return float(np.mean([p.score for p in self.phones])) if self.phones else 0.0

    @property
    def ok(self) -> bool:
        return all(p.ok for p in self.phones)

    @property
    def worst(self) -> float:
        """La nota de su peor sonido: una palabra con un sonido mal no está bien, aunque la media sea alta."""
        return min((p.score for p in self.phones), default=0.0)


@dataclass
class Assessment:
    words: list[WordResult]
    heard: str = ""  # todo lo que oyó el modelo, en IPA, por si sirve
    language: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def phones(self) -> list[PhoneResult]:
        return [p for w in self.words for p in w.phones]

    @property
    def score(self) -> float:
        phones = self.phones
        return float(np.mean([p.score for p in phones])) if phones else 0.0

    @property
    def correct_share(self) -> float:
        phones = self.phones
        return sum(p.ok for p in phones) / len(phones) if phones else 0.0


# A partir de aquí un sonido se da por bien dicho. Calibrado con voces nativas de FLEURS (frases
# que no se usaron para aprender las tablas): con 40, en español, alemán, francés e italiano
# pasan de 90 a 96 de cada 100 sonidos de nativos, y se detectan casi todos los errores
# típicos de hispanohablantes (θ→s, v→b, i larga/corta, u francesa, nasales…).
GOOD = 40.0


def _unit_score(lp: np.ndarray, cls: Sequence[int], a: int, b: int) -> tuple[float, int, int]:
    """(probabilidad 0–1 del sonido esperado o una variante, lo que se oyó en su lugar, columna)."""
    cls = list(cls)
    lo, hi = max(0, a - 1), min(lp.shape[0], b + 2)
    best_p, best_t = 0.0, a
    loudest, loud_t = -1.0, a
    for t in range(lo, hi):
        p = _nonblank(lp[t])
        mine = float(p[cls].sum())
        if mine > best_p:
            best_p, best_t = mine, t
        voiced = 1.0 - float(np.exp(lp[t, BLANK]))
        if voiced > loudest:
            loudest, loud_t = voiced, t
    # Lo que se oyó en su lugar: donde más sonido hay (si el esperado apenas aparece, su mejor
    # columna puede ser silencio).
    t = best_t if best_p >= 0.2 else loud_t
    p = _nonblank(lp[t]).copy()
    p[cls] = 0.0
    rival = int(p.argmax())
    voiced = 1.0 - float(np.exp(lp[t, BLANK]))
    return min(1.0, best_p), (rival if voiced > 0.3 and p[rival] > 0 else -1), best_t


def _flatten(groups: list[list[list[int]]]) -> tuple[list[int], list[list[list[int]]]]:
    """Todos los sonidos esperados en fila, sin repetir uno igual seguido.

    Dos sonidos iguales seguidos (la «ll» doble del italiano «mille») el modelo
    los oye como uno: se alinea uno solo. Devuelve la fila y, para cada sonido
    de cada fonema, su posición en ella.
    """
    flat: list[int] = []
    where: list[list[list[int]]] = []
    for word in groups:
        wpos = []
        for phone in word:
            ppos = []
            for unit in phone:
                if flat and flat[-1] == unit:
                    ppos.append(len(flat) - 1)
                else:
                    flat.append(unit)
                    ppos.append(len(flat) - 1)
            wpos.append(ppos)
        where.append(wpos)
    return flat, where


def score_units(
    lp: np.ndarray, groups: list[list[list[int]]], labels: list[list[str]], texts: list[str], language: str = ""
) -> list[WordResult]:
    """Puntúa cada fonema de cada palabra contra la matriz ``lp``."""
    flat, where = _flatten(groups)
    classes = [accepted(u, language) for u in flat]
    spans = force_align(lp, flat, classes)
    if spans is None:
        return []
    scored = [_unit_score(lp, classes[k], a, b) for k, (a, b) in enumerate(spans)]
    out = []
    for wpos, names, text in zip(where, labels, texts):
        phones = []
        for ppos, name in zip(wpos, names):
            worst = min(ppos, key=lambda k: scored[k][0])
            p, rival, _ = scored[worst]
            heard = VOCAB[rival] if rival >= 0 and p < GOOD / 100.0 else ""
            start, end = spans[ppos[0]][0], spans[ppos[-1]][1]
            phones.append(PhoneResult(name, round(100.0 * p, 1), heard, start * FRAME_SECONDS, (end + 1) * FRAME_SECONDS))
        out.append(WordResult(text, phones))
    return out


def assess(lp: np.ndarray, words: list[Word], language: str = "") -> Assessment:
    """Cómo se pronunció cada sonido de ``words`` en la grabación cuya matriz es ``lp``."""
    heard = " ".join(VOCAB[k] for k, _ in greedy(lp))
    result = score_units(lp, [w.units for w in words], [w.phones for w in words], [w.text for w in words], language)
    a = Assessment(result, heard, language)
    if not result and words:
        a.notes.append(tr(
            "La grabación es demasiado corta para todo el texto.",
            "The recording is too short for the full text.",
        ))
    return a


def target_words(lp: np.ndarray, pause: float = 0.15, longest: int = 10) -> list[Word]:
    """Para imitar una grabación: lo que se oye en ella, en trozos cortos.

    Se corta en las pausas y, si un trozo sigue siendo largo (habla seguida),
    por donde más separados están dos sonidos, hasta que ninguno pase de
    ``longest`` sonidos.
    """
    found = greedy(lp)
    chunks: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for item in found:
        if current and (item[1] - current[-1][1]) * FRAME_SECONDS > pause:
            chunks.append(current)
            current = []
        current.append(item)
    if current:
        chunks.append(current)

    def cut(chunk: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        if len(chunk) <= longest:
            return [chunk]
        # El hueco más grande, sin dejar trozos de menos de 3 sonidos.
        gaps = [(chunk[i][1] - chunk[i - 1][1], i) for i in range(3, len(chunk) - 2)]
        _, at = max(gaps)
        return cut(chunk[:at]) + cut(chunk[at:])

    out = []
    for chunk in chunks:
        for piece in cut(chunk):
            units = [k for k, _ in piece]
            out.append(Word("".join(VOCAB[k] for k in units), [VOCAB[k] for k in units], [[k] for k in units]))
    return out
