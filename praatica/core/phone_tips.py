"""Cómo explicar cada sonido en español o en inglés.

Los símbolos del Alfabeto Fonético Internacional (IPA) no le dicen nada a casi
nadie. Para los sonidos más comunes de los idiomas que ofrece Praatica, aquí
hay una pista corta: a qué se parece o cómo se pone la boca.
"""

from __future__ import annotations

import unicodedata

from ..i18n import tr

# símbolo → (cómo suena, cómo se hace)
TIPS: dict[str, tuple[str, str]] = {
    # --- vocales ---
    "a": (
        tr("la «a» de «casa»", "“a” as in Spanish “casa”"),
        tr("Boca abierta, lengua baja y en el centro.", "Open your mouth and keep your tongue low and centered."),
    ),
    "ä": (
        tr("una «a» central", "a central “ah”"),
        tr("Como la «a» del español.", "Like the “a” in Spanish “casa”."),
    ),
    "aː": (
        tr("una «a» larga", "a long “ah”"),
        tr("La «a» de «casa», alargada.", "Hold the “a” in Spanish “casa” a little longer."),
    ),
    "ɑ": (
        tr("una «a» profunda", "a deep “ah”"),
        tr("Una «a» con la lengua hacia atrás, como al bostezar.", "Move your tongue back as if you were yawning."),
    ),
    "ɑː": (
        tr("una «a» larga y profunda", "a long, deep “ah”"),
        tr(
            "Como en el inglés «father»: abre mucho y lleva la lengua atrás.",
            "Open wide and move your tongue back, as in “father”.",
        ),
    ),
    "æ": (
        tr("entre «a» y «e»", "“a” as in “cat”"),
        tr(
            "Abre como para la «a» pero con la lengua adelantada, como en el inglés «cat».",
            "Open your mouth for “ah” and move your tongue forward.",
        ),
    ),
    "ɐ": (
        tr("una «a» relajada", "a relaxed “ah”"),
        tr("Una «a» breve, con la boca medio abierta.", "Keep your mouth half open and make a short “ah” sound."),
    ),
    "e": (
        tr("la «e» de «mesa»", "“e” as in Spanish “mesa”"),
        tr("Labios un poco estirados.", "Spread your lips slightly."),
    ),
    "e̞": (
        tr("la «e» de «mesa»", "“e” as in Spanish “mesa”"),
        tr("Como la «e» del español.", "Use the Spanish “e” sound."),
    ),
    "eː": (
        tr("una «e» larga y cerrada", "a long, close “e”"),
        tr("Una «e» tensa y alargada, como en el alemán «See».", "Hold a steady “e” sound, as in German “See”."),
    ),
    "ɛ": (
        tr("una «e» abierta", "“e” as in “bed”"),
        tr(
            "Una «e» con la boca más abierta, como en el francés «père».",
            "Open your mouth a little wider, as in French “père”.",
        ),
    ),
    "ɛː": (
        tr("una «e» abierta y larga", "a long, open “e”"),
        tr("Una «e» abierta, alargada.", "Hold the “e” in “bed” a little longer."),
    ),
    "ə": (
        tr("una vocal neutra (schwa)", "a neutral vowel (schwa)"),
        tr(
            "Relaja la boca y di una vocal corta y floja, ni «a» ni «e».",
            "Relax your mouth and make a short, weak sound like the first “a” in “about”.",
        ),
    ),
    "ɚ": (
        tr("una vocal con «r» inglesa", "an r-colored vowel"),
        tr(
            "Di una vocal neutra con la lengua curvada hacia atrás, como en el inglés «butter».",
            "Make a schwa with your tongue curled back slightly, as in American English “butter”.",
        ),
    ),
    "ɜ": (
        tr("una vocal neutra larga", "a longer neutral vowel"),
        tr("Como la schwa, pero un poco más larga y tensa.", "Like a schwa, but slightly longer and tenser."),
    ),
    "ɜː": (
        tr("una vocal neutra larga", "a long neutral vowel"),
        tr(
            "Como en el inglés británico «bird»: boca relajada, sin redondear.",
            "Relax your mouth and keep your lips unrounded, as in British English “bird”.",
        ),
    ),
    "i": (
        tr("la «i» de «sí»", "“ee” as in “see”"),
        tr("Labios estirados, lengua alta y adelante.", "Spread your lips and keep your tongue high and forward."),
    ),
    "iː": (
        tr("una «i» larga", "a long “ee”"),
        tr("La «i» de «sí», alargada y tensa, como en el inglés «see».", "Hold the “ee” sound in “see”."),
    ),
    "ɪ": (
        tr("una «i» relajada", "“i” as in “sit”"),
        tr(
            "Entre «i» y «e», corta y floja, como en el inglés «sit».",
            "Keep it short and relaxed, between “ee” and the “e” in “bed”.",
        ),
    ),
    "ᵻ": (
        tr("una «i» relajada", "a relaxed “ih”"),
        tr("Entre «i» y una vocal neutra, corta.", "A short sound between “ih” and a schwa."),
    ),
    "ɨ": (
        tr("una «i» sin estirar", "“ee” with relaxed lips"),
        tr(
            "Pon la lengua para «i» pero sin estirar los labios, como en el ruso «ы».",
            "Start with “ee”, move your tongue toward the center and relax your lips, as in Russian “ы”.",
        ),
    ),
    "o": (
        tr("la «o» de «todo»", "“o” as in Spanish “todo”"),
        tr("Labios redondeados.", "Round your lips."),
    ),
    "o̞": (
        tr("la «o» de «todo»", "“o” as in Spanish “todo”"),
        tr("Como la «o» del español.", "Use the Spanish “o” sound."),
    ),
    "oː": (
        tr("una «o» larga y cerrada", "a long, close “o”"),
        tr("Una «o» tensa y alargada, labios muy redondos.", "Hold a steady “o” sound with tightly rounded lips."),
    ),
    "ɔ": (
        tr("una «o» abierta", "an open “o”"),
        tr(
            "Una «o» con la boca más abierta, como en el inglés británico «hot».",
            "Keep your mouth more open than for “oh”, as in French “porte”.",
        ),
    ),
    "ɔː": (
        tr("una «o» abierta y larga", "a long, open “o”"),
        tr("Como en el inglés «law».", "As in British English “law”."),
    ),
    "ɒ": (
        tr("una «o» muy abierta", "a very open “o”"),
        tr(
            "Casi una «a» con los labios redondeados.",
            "Almost an “ah” with rounded lips, as in British English “hot”.",
        ),
    ),
    "u": (
        tr("la «u» de «luz»", "“oo” as in “food”"),
        tr("Labios muy redondeados y hacia delante.", "Round your lips and bring them forward."),
    ),
    "uː": (
        tr("una «u» larga", "a long “oo”"),
        tr("La «u» de «luz», alargada, como en el inglés «food».", "Hold the “oo” sound in “food”."),
    ),
    "ʊ": (
        tr("una «u» relajada", "“oo” as in “book”"),
        tr(
            "Entre «u» y «o», corta y floja, como en el inglés «book».",
            "Keep the sound short and relaxed, between “oo” and “oh”.",
        ),
    ),
    "ʌ": (
        tr("una «a» corta y oscura", "“u” as in “cup”"),
        tr(
            "Una vocal breve entre «a» y «o», sin redondear, como en el inglés «cup».",
            "Make a short sound between “ah” and “oh” without rounding your lips.",
        ),
    ),
    "y": (
        tr("una «i» con labios de «u»", "“ee” with rounded lips"),
        tr(
            "Di «i» y, sin mover la lengua, redondea los labios, como en el francés «tu».",
            "Say “ee” and round your lips without moving your tongue, as in French “tu”.",
        ),
    ),
    "yː": (
        tr("una «i» larga con labios de «u»", "a long “ee” with rounded lips"),
        tr(
            "Como la anterior, alargada, como en el alemán «über».",
            "Hold the rounded “ee” sound, as in German “über”.",
        ),
    ),
    "ʏ": (
        tr("una «i» relajada con labios de «u»", "“ih” with rounded lips"),
        tr("Corta y floja, como en el alemán «hübsch».", "Keep it short and relaxed, as in German “hübsch”."),
    ),
    "ø": (
        tr("una «e» con labios de «o»", "“e” with rounded lips"),
        tr(
            "Di «e» y redondea los labios, como en el francés «peu».",
            "Start with the “e” in Spanish “mesa” and round your lips, as in French “peu”.",
        ),
    ),
    "øː": (
        tr("una «e» larga con labios de «o»", "a long “e” with rounded lips"),
        tr(
            "Como la anterior, alargada, como en el alemán «schön».",
            "Hold the rounded “e” sound, as in German “schön”.",
        ),
    ),
    "œ": (
        tr("una «e» abierta con labios de «o»", "an open “e” with rounded lips"),
        tr(
            "Di una «e» abierta y redondea los labios, como en el francés «peur».",
            "Say the “e” in “bed” and round your lips, as in French “peur”.",
        ),
    ),
    "ɯ": (
        tr("una «u» sin redondear", "an unrounded “oo”"),
        tr(
            "Pon la lengua para «u» pero con los labios relajados, como en el japonés «su».",
            "Keep your tongue in the “oo” position and relax your lips, as in Japanese “su”.",
        ),
    ),
    "ɯᵝ": (
        tr("una «u» japonesa", "Japanese “u”"),
        tr(
            "Una «u» con los labios apenas juntos, sin redondear.",
            "Make an “oo” sound with your lips close together but unrounded.",
        ),
    ),
    "ɵ": (
        tr("una vocal central redondeada", "a rounded central vowel"),
        tr(
            "Entre «o» y «e», con los labios un poco redondos.",
            "Make a sound between “oh” and “eh” with slightly rounded lips.",
        ),
    ),
    # --- vocales nasales ---
    "ɑ̃": (
        tr("una «a» nasal", "a nasal “ah”"),
        tr(
            "Di «a» dejando salir aire por la nariz, como en el francés «enfant».",
            "Say “ah” and let some air flow through your nose, as in French “enfant”.",
        ),
    ),
    "ɛ̃": (
        tr("una «e» nasal", "a nasal “eh”"),
        tr(
            "Di una «e» abierta por la nariz, como en el francés «vin».",
            "Let air flow through your nose as you say “eh”, as in French “vin”.",
        ),
    ),
    "ɔ̃": (
        tr("una «o» nasal", "a nasal “o”"),
        tr(
            "Di «o» por la nariz, como en el francés «bon».",
            "Let air flow through your nose as you say “o”, as in French “bon”.",
        ),
    ),
    "œ̃": (
        tr("una «e» nasal con labios redondos", "a nasal “eh” with rounded lips"),
        tr("Como en el francés «un».", "As in French “un”."),
    ),
    "ɐ̃": (
        tr("una «a» nasal", "a nasal “ah”"),
        tr(
            "Una «a» relajada por la nariz, como en el portugués «irmã».",
            "Say a relaxed “ah” through your nose, as in Portuguese “irmã”.",
        ),
    ),
    "ɐ̃ʊ̃": (
        tr("el diptongo nasal «ão»", "the nasal diphthong “ão”"),
        tr(
            "Una «a» nasal que va hacia «u», como en el portugués «não».",
            "Glide from a nasal “ah” toward “oo”, as in Portuguese “não”.",
        ),
    ),
    "ũ": (
        tr("una «u» nasal", "a nasal “oo”"),
        tr("Di «u» dejando salir aire por la nariz.", "Say “oo” and let some air flow through your nose."),
    ),
    "ĩ": (
        tr("una «i» nasal", "a nasal “ee”"),
        tr("Di «i» dejando salir aire por la nariz.", "Say “ee” and let some air flow through your nose."),
    ),
    "õ": (
        tr("una «o» nasal", "a nasal “o”"),
        tr("Di «o» dejando salir aire por la nariz.", "Say “o” and let some air flow through your nose."),
    ),
    "ẽ": (
        tr("una «e» nasal", "a nasal “e”"),
        tr("Di «e» dejando salir aire por la nariz.", "Say “e” and let some air flow through your nose."),
    ),
    # --- diptongos ---
    "aɪ": (
        tr("«ai»", "“i” as in “ice”"),
        tr("Como en «baile».", "As in Spanish “baile”."),
    ),
    "aʊ": (
        tr("«au»", "“ow” as in “now”"),
        tr("Como en «causa».", "As in Spanish “causa”."),
    ),
    "eɪ": (
        tr("«ei»", "“ay” as in “day”"),
        tr("Como en «reina».", "As in Spanish “reina”."),
    ),
    "oʊ": (
        tr("«ou»", "“o” as in “go”"),
        tr(
            "Una «o» que se cierra hacia «u», como en el inglés «go».",
            "Glide from “oh” toward “oo”, as in American English “go”.",
        ),
    ),
    "əʊ": (
        tr("«ou» británico", "British English “o”"),
        tr(
            "Una vocal neutra que va hacia «u», como en el inglés británico «go».",
            "Glide from a schwa toward “oo”, as in British English “go”.",
        ),
    ),
    "ɔɪ": (
        tr("«oi»", "“oy”"),
        tr("Como en «hoy».", "As in “boy”."),
    ),
    "eʊ": (
        tr("«eu»", "“eu” as in Spanish “Europa”"),
        tr("Como en «Europa».", "Glide from the Spanish “e” toward “oo”."),
    ),
    "ɪə": (
        tr("«ia» relajado", "“ear” in British English"),
        tr("Como en el inglés británico «here».", "As in British English “here”."),
    ),
    "eə": (
        tr("«ea» relajado", "“air” in British English"),
        tr("Como en el inglés británico «hair».", "As in British English “hair”."),
    ),
    "ʊə": (
        tr("«ua» relajado", "“our” in British English “tour”"),
        tr("Como en el inglés británico «tour».", "Glide from the vowel in “book” toward a schwa."),
    ),
    "aɪə": (
        tr("«aia»", "“ire” in British English"),
        tr("Como en el inglés británico «fire».", "As in British English “fire”."),
    ),
    "oɪ": (
        tr("«oi»", "“oy” as in Spanish “hoy”"),
        tr("Como en «hoy».", "Glide from a rounded “o” toward “ih”."),
    ),
    "ɔø": (
        tr("«oi» alemán", "German “eu”"),
        tr(
            "Una «o» abierta que va hacia «ü», como en el alemán «heute».",
            "Glide from an open “o” toward a rounded “e”, as in German “heute”.",
        ),
    ),
    "ɔɪɹ": (
        tr("«oir» inglés", "“oy” followed by “r”"),
        tr("Como en el inglés «for» con «r» inglesa al final.", "Glide from “oy” into an English “r”."),
    ),
    "ɔːɹ": (
        tr("«or» inglés", "“ore” as in “more”"),
        tr(
            "Una «o» abierta y larga con la «r» inglesa, como en «more».",
            "Follow a long, open “o” with an English “r”.",
        ),
    ),
    "ɑːɹ": (
        tr("«ar» inglés", "“ar” as in “car”"),
        tr("Una «a» profunda con la «r» inglesa, como en «car».", "Follow a deep “ah” with an English “r”."),
    ),
    "ɛɹ": (
        tr("«er» inglés", "“air” as in “hair”"),
        tr("Una «e» abierta con la «r» inglesa, como en «hair».", "Follow an open “e” with an English “r”."),
    ),
    "ɪɹ": (
        tr("«ir» inglés", "“ear” as in “near”"),
        tr("Una «i» relajada con la «r» inglesa, como en «near».", "Follow a relaxed “ih” with an English “r”."),
    ),
    "ʊɹ": (
        tr("«ur» inglés", "“our” as in “tour”"),
        tr("Una «u» relajada con la «r» inglesa, como en «tour».", "Follow the “oo” in “book” with an English “r”."),
    ),
    "əl": (
        tr("una «l» sin vocal", "a syllabic “l”"),
        tr(
            "La «l» hace de sílaba sola, sin vocal delante, como al final del inglés «little».",
            "Let the “l” form a syllable of its own, as at the end of “little”.",
        ),
    ),
    # --- consonantes ---
    "p": (
        tr("la «p»", "“p”"),
        tr("Como en «papá».", "As in “pin”."),
    ),
    "b": (
        tr("la «b» fuerte", "“b”"),
        tr("Como la «b» de «hombre»: cierra bien los labios.", "Close both lips, as in “big”."),
    ),
    "t": (
        tr("la «t»", "“t”"),
        tr("Como en «tú».", "As in “top”."),
    ),
    "d": (
        tr("la «d» fuerte", "“d”"),
        tr(
            "Como en «donde»: la lengua toca detrás de los dientes.",
            "Touch your tongue just behind your teeth, as in “day”.",
        ),
    ),
    "k": (
        tr("la «k»", "“k”"),
        tr("Como en «casa».", "As in “key”."),
    ),
    "ɡ": (
        tr("la «g» fuerte", "a hard “g”"),
        tr("Como en «gato».", "As in “go”."),
    ),
    "m": (
        tr("la «m»", "“m”"),
        tr("Como en «mamá».", "As in “mom”."),
    ),
    "n": (
        tr("la «n»", "“n”"),
        tr("Como en «nada».", "As in “no”."),
    ),
    "ŋ": (
        tr("la «n» de «tengo»", "“ng” as in “sing”"),
        tr(
            "La «n» que se hace atrás, con la lengua contra el paladar blando.",
            "Press the back of your tongue against the soft palate.",
        ),
    ),
    "ɲ": (
        tr("la «ñ»", "Spanish “ñ”"),
        tr("Como en «niño».", "As in Spanish “niño”."),
    ),
    "f": (
        tr("la «f»", "“f”"),
        tr("Como en «foca».", "As in “fish”."),
    ),
    "v": (
        tr("la «v» de labio y dientes", "“v”"),
        tr(
            "Como una «f» con voz: los dientes de arriba tocan el labio de abajo.",
            "Make a voiced “f” with your upper teeth touching your lower lip.",
        ),
    ),
    "s": (
        tr("la «s»", "“s”"),
        tr("Como en «sol».", "As in “sun”."),
    ),
    "z": (
        tr("una «s» con voz", "“z”"),
        tr("Di «s» haciendo vibrar la garganta, como un zumbido de abeja.", "Add a buzz to “s”, like a bee."),
    ),
    "ʃ": (
        tr("«sh»", "“sh”"),
        tr("Como para pedir silencio: «shhh».", "As if asking for quiet, “shhh”."),
    ),
    "ʒ": (
        tr("«sh» con voz", "a voiced “sh”"),
        tr("Como la «ll» de Buenos Aires en «calle».", "As in the “s” in “measure”."),
    ),
    "θ": (
        tr("la «z» de España", "“th” as in “think”"),
        tr(
            "Saca un poco la lengua entre los dientes y sopla, como en «zapato» en España.",
            "Place the tip of your tongue slightly between your teeth and blow.",
        ),
    ),
    "ð": (
        tr("una «z» de España con voz", "“th” as in “this”"),
        tr(
            "Lengua entre los dientes y voz, como la «d» suave de «nada».",
            "Place your tongue between your teeth and add your voice.",
        ),
    ),
    "x": (
        tr("la «j»", "Spanish “j”"),
        tr("Como en «jamón».", "As in Spanish “jamón” or Scottish “loch”."),
    ),
    "χ": (
        tr("una «j» muy atrás", "a deep “ch”"),
        tr(
            "Una «j» raspando la garganta, como en el alemán «Bach».",
            "Make a raspy sound at the back of your mouth, as in German “Bach”.",
        ),
    ),
    "ç": (
        tr("una «j» suave y adelante", "a soft German “ch”"),
        tr(
            "Di «i» y sopla fuerte, como en el alemán «ich».",
            "Start with “ee” and let air flow over your tongue, as in German “ich”.",
        ),
    ),
    "h": (
        tr("una «j» muy suave", "“h”"),
        tr("Solo aire, como al empañar un espejo.", "Let the air out as if fogging up a mirror."),
    ),
    "ɣ": (
        tr("una «g» suave", "a soft Spanish “g”"),
        tr("Como la «g» entre vocales de «lago».", "As in the “g” between vowels in Spanish “lago”."),
    ),
    "β": (
        tr("una «b» suave", "a soft Spanish “b”"),
        tr(
            "Como la «b» entre vocales de «lobo»: los labios casi no se tocan.",
            "Let your lips almost touch, as in Spanish “lobo”.",
        ),
    ),
    "tʃ": (
        tr("la «ch»", "“ch”"),
        tr("Como en «chico».", "As in “chair”."),
    ),
    "dʒ": (
        tr("«ch» con voz", "“j”"),
        tr("Como la «y» fuerte de «yo» en algunas regiones, o el inglés «job».", "As in “job”."),
    ),
    "ts": (
        tr("«ts»", "“ts”"),
        tr(
            "Una «t» seguida de «s» de golpe, como en el alemán «Zeit».",
            "Follow “t” immediately with “s”, as in German “Zeit”.",
        ),
    ),
    "l": (
        tr("la «l»", "“l”"),
        tr("Como en «lado».", "As in “light”."),
    ),
    "ɫ": (
        tr("una «l» oscura", "a dark “l”"),
        tr(
            "Una «l» con la lengua hacia atrás, como al final del inglés «ball».",
            "Draw your tongue back a little, as at the end of “ball”.",
        ),
    ),
    "ʎ": (
        tr("la «ll» antigua", "a palatal “l”"),
        tr(
            "Una «l» con la lengua pegada al paladar, como en el italiano «figlio».",
            "Press the middle of your tongue against the roof of your mouth, as in Italian “figlio”.",
        ),
    ),
    "ɾ": (
        tr("la «r» suave", "a tapped “r”"),
        tr("Como en «pero»: un solo toque de la lengua.", "Tap your tongue once, as in Spanish “pero”."),
    ),
    "r": (
        tr("la «rr»", "a rolled “r”"),
        tr(
            "Como en «perro»: la lengua vibra varias veces.",
            "Let the tip of your tongue vibrate several times, as in Spanish “perro”.",
        ),
    ),
    "ɹ": (
        tr("la «r» inglesa", "English “r”"),
        tr(
            "La lengua no toca nada: se curva hacia atrás, como en el inglés «red».",
            "Curl your tongue back slightly without touching the roof of your mouth, as in “red”.",
        ),
    ),
    "ʁ": (
        tr("la «r» francesa", "French “r”"),
        tr(
            "Una «r» que se hace en la garganta, como hacer gárgaras.",
            "Make the sound at the back of your mouth, a little like gargling.",
        ),
    ),
    "j": (
        tr("la «y» de «yo»", "“y” as in “yes”"),
        tr("Como la «i» de «tierra».", "Like the “i” in Spanish “tierra”."),
    ),
    "ʝ": (
        tr("la «y» de «yo»", "Spanish “y”"),
        tr("Como la «y» de «mayo», con un poco de roce.", "Add a little friction, as in the “y” in Spanish “mayo”."),
    ),
    "w": (
        tr("la «u» de «huevo»", "“w” as in “wet”"),
        tr("Labios redondos que se abren rápido.", "Round your lips and open them quickly."),
    ),
    "ʔ": (
        tr("un corte de voz", "a glottal stop"),
        tr(
            "Un pequeño golpe de garganta, como en medio de «oh-oh».",
            "Briefly interrupt the sound, as in the middle of “uh-oh”.",
        ),
    ),
    "ʋ": (
        tr("entre «v» y «u»", "between “v” and “w”"),
        tr(
            "Los dientes casi tocan el labio, sin fricción.",
            "Bring your teeth close to your lower lip without creating friction.",
        ),
    ),
    "ɕ": (
        tr("una «sh» suave", "a soft “sh”"),
        tr(
            "Una «sh» con la lengua plana contra el paladar.",
            "Say “sh” with the blade of your tongue close to the roof of your mouth.",
        ),
    ),
    "tɕ": (
        tr("una «ch» suave", "a soft “ch”"),
        tr(
            "Una «ch» con la lengua plana contra el paladar.",
            "Say “ch” with the blade of your tongue close to the roof of your mouth.",
        ),
    ),
    "ʐ": (
        tr("una «r» china", "Mandarin “r”"),
        tr(
            "Lengua curvada hacia atrás, con voz, como en el chino «rén».",
            "Curl your tongue back and add your voice, as in Mandarin “rén”.",
        ),
    ),
    "ʂ": (
        tr("una «sh» con la lengua curvada", "“sh” with a curled tongue"),
        tr("Lengua curvada hacia atrás, como en el chino «shì».", "Curl your tongue back, as in Mandarin “shì”."),
    ),
}


def _clean(phone: str) -> str:
    return unicodedata.normalize("NFC", phone).replace("ˈ", "").replace("ˌ", "").replace("g", "ɡ")


def tip(phone: str) -> tuple[str, str]:
    """(a qué suena, cómo se hace) para un fonema; vacío si no hay pista."""
    p = _clean(phone)
    if p in TIPS:
        return TIPS[p]
    # Variantes con marcas: tono (chino), palatalización (ruso «ʲ»), longitud, etc.
    base = p.rstrip("0123456789ɜ").replace("ʲ", "").replace("ʰ", "").replace("ː", "")
    if base in TIPS:
        how, mouth = TIPS[base]
        if "ʲ" in p:
            mouth += tr(
                " Aquí, suave: con la lengua un poco hacia la «i».",
                " Soften it by moving your tongue slightly toward the “ee” position.",
            )
        if "ʰ" in p or p.endswith("h") and base != p:
            mouth += tr(" Con un soplo de aire detrás.", " Follow it with a puff of air.")
        if "ː" in p:
            how += tr(", larga", ", held longer")
        return how, mouth
    return "", ""


def describe(phone: str) -> str:
    """«/θ/ (la «z» de España)»: el símbolo y su pista, para leer de un vistazo."""
    how, _ = tip(phone)
    clean = _clean(phone)
    return f"/{clean}/ ({how})" if how else f"/{clean}/"
