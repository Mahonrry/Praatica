"""Frases de práctica de pronunciación, por idioma.

Cada una se centra en un sonido que suele costar a quien habla español (o, en
español, a quien lo aprende). Son frases originales, escritas para Praatica.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..i18n import tr


@dataclass(frozen=True)
class Phrase:
    text: str
    focus: str  # qué se practica, dicho para la persona


_ENGLISH = [
    Phrase(
        "I think three thin thieves thought about it.",
        tr(
            "La «th» sin voz: lengua entre los dientes, como la «z» de España.",
            "For the voiceless “th”, let air flow between your tongue and teeth.",
        ),
    ),
    Phrase(
        "This is the weather they told us about.",
        tr(
            "La «th» con voz: lengua entre los dientes y la garganta vibrando.",
            "For the voiced “th”, place your tongue between your teeth and add your voice.",
        ),
    ),
    Phrase(
        "The ship was cheap, but the sheep was not.",
        tr("«i» corta (ship) frente a «i» larga (sheep).", "Short “i” in “ship” and long “ee” in “sheep”."),
    ),
    Phrase(
        "Very good vegetables and a big berry.",
        tr(
            "La «v» con los dientes en el labio frente a la «b» con los dos labios.",
            "Use your upper teeth and lower lip for “v” and both lips for “b”.",
        ),
    ),
    Phrase(
        "She sells shells by the seashore.",
        tr("«sh» frente a «s».", "The difference between “sh” and “s”."),
    ),
    Phrase(
        "Zebras and bees buzz in the zoo.",
        tr("La «z» inglesa: una «s» con zumbido.", "English “z” sounds like an “s” with a buzz."),
    ),
    Phrase(
        "The cat sat on a black hat.",
        tr("La «a» abierta del inglés, entre «a» y «e».", "The open “a” sound in “cat”."),
    ),
    Phrase(
        "Would you look at that good book?",
        tr("La «u» corta y relajada (book, good).", "The short, relaxed “oo” in “book” and “good”."),
    ),
    Phrase(
        "Right after the rain, the road was red.",
        tr(
            "La «r» inglesa: la lengua no toca nada.",
            "Keep your tongue clear of the roof of your mouth for English “r”.",
        ),
    ),
    Phrase(
        "Yesterday I jumped, walked and played.",
        tr("Las terminaciones en «-ed»: t, d o «id».", "The three sounds of “-ed” endings are “t”, “d” and “id”."),
    ),
]

_FRENCH = [
    Phrase(
        "Tu as vu la lune au-dessus du mur ?",
        tr("La «u» francesa: di «i» con los labios de «u».", "For French “u”, say “ee” and round your lips."),
    ),
    Phrase(
        "Un bon vin blanc dans un grand verre.",
        tr("Las vocales nasales: an, on, in, un.", "The nasal vowels “an”, “on”, “in” and “un”."),
    ),
    Phrase(
        "Le rat rentre dans la rue rouge.",
        tr("La «r» francesa, en la garganta.", "Make the French “r” at the back of your mouth."),
    ),
    Phrase(
        "Je veux deux œufs et un peu de beurre.",
        tr("«eu»: una «e» con los labios redondos.", "For “eu”, say “e” with rounded lips."),
    ),
    Phrase(
        "Le petit enfant regarde le chemin.",
        tr("La «e» muda y la vocal neutra.", "Silent “e” and the neutral vowel (schwa)."),
    ),
    Phrase(
        "Il fait très frais près de la forêt.",
        tr("La «e» abierta (è, ê, ai).", "The open “e” sound in “è”, “ê” and “ai”."),
    ),
]

_GERMAN = [
    Phrase(
        "Ich möchte nicht mich, sondern dich.",
        tr("La «ch» suave después de «i» y «e».", "The soft “ch” after “i” and “e”."),
    ),
    Phrase(
        "Acht Nächte lang lacht der Koch.",
        tr("La «ch» fuerte después de «a», «o», «u».", "The stronger “ch” after “a”, “o” and “u”."),
    ),
    Phrase(
        "Über die Brücke fährt ein Müller.",
        tr("La «ü»: di «i» con los labios de «u».", "For “ü”, say “ee” and round your lips."),
    ),
    Phrase(
        "Schöne Möbel sind öfter teuer.",
        tr("La «ö»: una «e» con los labios redondos.", "For “ö”, say “e” with rounded lips."),
    ),
    Phrase(
        "Zehn Ziegen ziehen zum Zoo.",
        tr("La «z» alemana: «ts».", "German “z” sounds like “ts”."),
    ),
    Phrase(
        "Wir wohnen in einem warmen Wald.",
        tr("La «w» alemana, que suena como una «v» de labio y dientes.", "German “w” sounds like an English “v”."),
    ),
]

_ITALIAN = [
    Phrase(
        "La pala e la palla sono diverse.",
        tr("Consonantes simples frente a dobles.", "The difference between single and double consonants."),
    ),
    Phrase(
        "Ho fatto una torta con la nonna.",
        tr("Las consonantes dobles: mantenlas un instante.", "Hold double consonants a little longer."),
    ),
    Phrase(
        "Gli gnocchi sono buoni con l'aglio.",
        tr("«gli» y «gn»: como «ll» y «ñ».", "The “gli” and “gn” sounds, like the traditional Spanish “ll” and “ñ”."),
    ),
    Phrase(
        "Ciao, ci vediamo domani in centro.",
        tr("«ci» y «ce»: como la «ch».", "The “ch” sound in “ci” and “ce”."),
    ),
    Phrase(
        "Il ragazzo mangia la pizza in piazza.",
        tr("La «z» italiana: «ts» o «dz».", "Italian “z” can sound like “ts” or “dz”."),
    ),
]

_PORTUGUESE = [
    Phrase(
        "Não sei se são irmãos ou não.",
        tr("El diptongo nasal «ão».", "The nasal diphthong “ão”."),
    ),
    Phrase(
        "O pão e o feijão estão na mesa.",
        tr("Las vocales nasales.", "Nasal vowels."),
    ),
    Phrase(
        "A cidade de Tiago tem dias quentes.",
        tr(
            "«ti» y «di» que suenan «chi» y «yi» (en Brasil).",
            "In Brazilian Portuguese, “ti” and “di” can sound like “chee” and “jee”.",
        ),
    ),
    Phrase(
        "O carro correu pela rua de Roma.",
        tr("La «r» fuerte, que suena casi como una «j».", "The strong “r” can sound a little like the Spanish “j”."),
    ),
    Phrase(
        "José viajou de ônibus hoje.",
        tr("La «j» portuguesa, como la «ll» de Buenos Aires.", "Portuguese “j” sounds like the “s” in “measure”."),
    ),
]

_SPANISH = [
    Phrase(
        "El perro de Rosa corre por la carretera.",
        tr("La «rr» vibrante frente a la «r» suave.", "The rolled “rr” and the single tap of “r”."),
    ),
    Phrase(
        "El niño pequeño sueña con una araña.",
        tr("La «ñ».", "The Spanish “ñ” sound."),
    ),
    Phrase(
        "La abuela lleva uvas y habas al lobo.",
        tr("La «b» y la «v» suaves entre vocales.", "Soft “b” and “v” between vowels."),
    ),
    Phrase(
        "Todo lo que dijo José fue justo.",
        tr("La «j».", "The Spanish “j” sound."),
    ),
    Phrase(
        "Quiero queso y un poco de agua.",
        tr("Los diptongos: ie, ue, ua.", "The diphthongs “ie”, “ue” and “ua”."),
    ),
    Phrase(
        "Hoy hace calor en la ciudad.",
        tr("La «h» muda.", "Silent “h”."),
    ),
]

PHRASES: dict[str, list[Phrase]] = {
    "en-us": _ENGLISH,
    "en-gb": _ENGLISH,
    "fr": _FRENCH,
    "de": _GERMAN,
    "it": _ITALIAN,
    "pt-br": _PORTUGUESE,
    "pt": _PORTUGUESE,
    "es-419": _SPANISH,
    "es": _SPANISH,
}


def for_language(language: str) -> list[Phrase]:
    return PHRASES.get(language, [])
