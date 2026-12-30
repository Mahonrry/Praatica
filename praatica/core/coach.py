"""Ejercicios de escucha y práctica a partir de dos grabaciones.

La voz objetivo sirve de referencia. Las diferencias acústicas por sí solas
no explican cómo se produjo el sonido ni cuánto esfuerzo costó.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..i18n import tr


@dataclass
class Advice:
    key: str  # dimensión a la que pertenece
    title: str
    summary: str  # qué se midió, con números
    steps: list = field(default_factory=list)  # ejercicios, en orden
    live_tip: str = ""  # cómo practicarlo en el modo En vivo
    caution: str = ""
    priority: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _plural(value: float, singular: str, plural: str) -> str:
    return singular if abs(value - 1.0) < 0.05 else plural


def pitch_advice(semitones: float, mine_text: str, target_text: str) -> Advice:
    """``semitones`` > 0 si mi voz está por encima del objetivo."""
    gap = abs(semitones)
    unit = _plural(gap, tr("semitono", "semitone"), tr("semitonos", "semitones"))
    higher = semitones < 0
    direction = tr("arriba", "up") if higher else tr("abajo", "down")
    return Advice(
        key="tono",
        title=tr("Sube el tono", "Raise your pitch") if higher else tr("Baja el tono", "Lower your pitch"),
        summary=tr(
            f"La mediana de tu tono es {mine_text} y la del objetivo es {target_text}. "
            f"Hay {gap:.1f} {unit} de diferencia entre estas tomas.",
            f"Your median pitch is {mine_text} and the target’s is {target_text}. The difference is "
            f"{gap:.1f} {unit}.",
        ),
        steps=[
            tr(
                f"Busca un cambio pequeño. Di «mmm» en tu tono habitual y deslízalo un poco hacia {direction} "
                f"con suavidad.",
                f"Start small. Hum “mmm” at your usual pitch and gently slide {direction} a little.",
            ),
            tr(
                "Prueba una frase. Di «Hoy tengo tiempo» en tu tono habitual y luego en el nuevo, al mismo volumen.",
                "Try a sentence. Say “I have time today” at your usual pitch, then at the new pitch. Keep "
                "the volume steady.",
            ),
            tr(
                "Habla sin leer. Cuenta qué vas a hacer hoy. ¿Te resulta cómodo? Escucha si la melodía varía.",
                "Speak freely. Say what you plan to do today. Does it feel comfortable? Listen for changes in pitch.",
            ),
        ],
        live_tip=tr(
            "La franja azul muestra el tono habitual del objetivo. Puedes explorar una parte del recorrido.",
            "The blue band shows the target’s usual pitch range. You can try just part of it.",
        ),
        caution=tr(
            "Cada voz tiene su propio margen. Si notas esfuerzo o molestia, detente y descansa.",
            "Each voice has its own range. Stop and rest if you feel any strain or discomfort.",
        ),
    )


def resonance_advice(percent: float, mine_cm: float, target_cm: float) -> Advice:
    """``percent`` > 0 si mis formantes están más separados que los del objetivo."""
    lighten = percent < 0
    color = tr("claro", "lighter") if lighten else tr("oscuro", "darker")
    syllable = tr("mi", "mee") if lighten else tr("mu", "moo")
    return Advice(
        key="resonancia",
        title=(
            tr("Aclara la resonancia", "Lighten your resonance")
            if lighten
            else tr("Oscurece la resonancia", "Darken your resonance")
        ),
        summary=tr(
            f"Los formantes dan una longitud aparente del tracto vocal de {mine_cm:.1f} cm en tu toma "
            f"y {target_cm:.1f} cm en el objetivo. Es una estimación del sonido.",
            f"The formants suggest an apparent vocal tract length of {mine_cm:.1f} cm for you and "
            f"{target_cm:.1f} cm for the target. This is an estimate based on sound.",
        ),
        steps=[
            tr(
                "Separa tono y color. Alterna «mi» y «mu» en una misma nota cómoda. Escucha cómo cambia el color.",
                "Separate pitch from tone color. Alternate “mee” and “moo” on one comfortable note. "
                "Listen to the color change.",
            ),
            tr(
                f"Prueba un matiz más {color}. Di «{syllable}» y luego «Mira la luna». Repite solo la frase a "
                f"igual tono y volumen.",
                f"Try a {color} sound. Say “{syllable}”, then “See the moon”. Repeat just the sentence at "
                f"the same pitch and volume.",
            ),
            tr(
                "Comprueba las vocales. Escucha ambas versiones de la frase. ¿Se distinguen igual de bien la "
                "«i» y la «u»?",
                "Check the vowels. Listen to both takes. Can you hear “ee” and “oo” equally clearly in each?",
            ),
        ],
        live_tip=tr(
            "Compara la misma vocal en dos intentos. Mira si cambia la resonancia mientras el tono sigue parecido.",
            "Compare the same vowel in two takes. See if the resonance changes while the pitch stays similar.",
        ),
        caution=tr(
            "Si el cambio exige esfuerzo o dificulta entender la frase, vuelve a tu sonido habitual.",
            "If the change feels hard or makes the words less clear, go back to your usual sound.",
        ),
    )


def intonation_advice(mine_st: float, target_st: float) -> Advice:
    wider = mine_st < target_st
    change = tr("más amplio", "larger") if wider else tr("más pequeño", "smaller")
    return Advice(
        key="entonacion",
        title=(
            tr("Mueve más la melodía", "Vary your pitch more")
            if wider
            else tr("Calma la melodía", "Vary your pitch less")
        ),
        summary=tr(
            f"En la zona habitual de cada voz, tu tono recorre {mine_st:.1f} semitonos "
            f"y el del objetivo recorre {target_st:.1f}.",
            f"Within each voice’s usual range, your pitch spans {mine_st:.1f} semitones and the "
            f"target’s spans {target_st:.1f}.",
        ),
        steps=[
            tr(
                "Elige una palabra. Graba «Hoy llega Ana» destacando «hoy» a un volumen cómodo.",
                "Pick a word. Record “Anna arrives today” at a comfortable volume. Emphasize “today”.",
            ),
            tr(
                f"Varía la melodía. Repite la frase con un cambio de tono {change} en «hoy», al mismo volumen.",
                f"Vary the melody. Repeat the sentence with a {change} pitch change on “today” at the same volume.",
            ),
            tr(
                "Pruébalo sin guion. Cuenta una noticia breve y escucha qué palabra destaca.",
                "Try it without a script. Share a bit of news and listen for the word that stands out.",
            ),
        ],
        live_tip=tr(
            "Observa cuánto sube y baja el trazo al hablar. El recorrido puede variar de una frase a otra.",
            "Watch how far the line rises and falls as you speak. The range can vary from sentence to sentence.",
        ),
    )


def clarity_advice(cleaner: bool, mine_cpps: float, target_cpps: float) -> Advice:
    """``cleaner`` indica que la CPPS medida en mi toma es mayor."""
    style = tr("suave", "gentle") if cleaner else tr("nítido", "clear")
    return Advice(
        key="claridad",
        title=(
            tr("Prueba un inicio suave", "Try a gentle onset")
            if cleaner
            else tr("Prueba un inicio nítido", "Try a clear onset")
        ),
        summary=tr(
            f"La prominencia cepstral (CPPS) es de {mine_cpps:.1f} dB en tu toma y {target_cpps:.1f} dB en el objetivo. "
            "El ruido y la forma de grabar también influyen.",
            f"Smoothed cepstral peak prominence (CPPS) is {mine_cpps:.1f} dB in your recording and "
            f"{target_cpps:.1f} dB in the target. Noise and recording conditions also affect it.",
        ),
        steps=[
            tr(
                "Graba una referencia. Di «Ahora vamos» como de costumbre en un lugar tranquilo.",
                "Record a baseline. In a quiet place, say “Off we go” as you normally would.",
            ),
            tr(
                f"Repite la frase. Prueba un inicio {style} y cómodo en «ahora». Mantén el volumen y la "
                f"distancia al micrófono.",
                f"Repeat the sentence. Give “off” a {style}, comfortable start. Keep your volume and "
                f"distance from the mic steady.",
            ),
            tr(
                "Escucha las dos tomas. ¿En cuál entiendes mejor las palabras? ¿Cuál te resulta más cómoda?",
                "Listen to both takes. Which sounds clearer? Which feels more comfortable?",
            ),
        ],
        live_tip=tr(
            "El medidor de claridad en vivo usa otra medida. Para comparar la CPPS, vuelve a grabar la misma frase.",
            "The live clarity meter uses a different measure. To compare CPPS, record the same sentence again.",
        ),
        caution=tr(
            "La CPPS por sí sola no indica por qué cambia el sonido. Evita perseguir una cifra concreta.",
            "CPPS alone can’t tell you why the sound changes. Avoid aiming for a specific number.",
        ),
    )


def brightness_advice(brighter: bool, db: float) -> Advice:
    level = tr("más", "more") if brighter else tr("menos", "less")
    style = tr("redondo", "rounder") if brighter else tr("brillante", "brighter")
    return Advice(
        key="brillo",
        title=(
            tr("Redondea el timbre", "Try a rounder tone")
            if brighter
            else tr("Dale brillo al timbre", "Try a brighter tone")
        ),
        summary=tr(
            f"En tu toma hay {level} energía en los agudos respecto a los graves. "
            f"La diferencia con el objetivo es de {abs(db):.1f} dB.",
            f"Your recording has {level} energy at high frequencies relative to low ones. The "
            f"difference from the target is {abs(db):.1f} dB.",
        ),
        steps=[
            tr(
                "Fija la referencia. Di «Buenos días» en tu tono y volumen habituales.",
                "Set a baseline. Say “Good morning” at your usual pitch and volume.",
            ),
            tr(
                f"Cambia el matiz. Repite el saludo con un sonido algo más {style}, conservando el tono y el "
                f"volumen.",
                f"Change the tone. Repeat the greeting with a slightly {style} sound, keeping pitch and "
                f"volume steady.",
            ),
            tr(
                "Escucha el saludo. Compara las dos versiones y elige la que te resulte más natural.",
                "Listen to the greeting. Compare the two takes and choose the one that feels more natural.",
            ),
        ],
        live_tip=tr(
            "El micrófono y la distancia influyen en el brillo. Mantenlos iguales al comparar.",
            "Your mic and how close you are to it affect brightness. Keep both the same when comparing takes.",
        ),
    )


def breathiness_advice(more_breath: bool, mine_db: float, target_db: float) -> Advice:
    """``more_breath`` indica que el valor de H1–H2 de mi toma es mayor."""
    style = tr("firme", "firmer") if more_breath else tr("suave", "softer")
    return Advice(
        key="soplo",
        title=tr(f"Explora un sonido más {style}", f"Try a {style} sound"),
        summary=tr(
            f"La diferencia entre el primer armónico y el segundo (H1–H2) es de {mine_db:.1f} dB "
            f"en tu toma y {target_db:.1f} dB en el objetivo. También varía con la vocal y el tono.",
            f"The difference between the first two harmonics (H1–H2) is {mine_db:.1f} dB in your "
            f"recording and {target_db:.1f} dB in the target. It also varies with vowel and pitch.",
        ),
        steps=[
            tr(
                "Escucha una vocal. Di «Ana llega mañana» con voz cómoda y escucha la primera «a».",
                "Listen to a vowel. Say “Anna arrives tomorrow” comfortably and listen to the first “a”.",
            ),
            tr(
                f"Prueba otra versión. Di lo mismo con un sonido algo más {style}, a un tono y volumen parecidos.",
                f"Try another take. Say it again with a slightly {style} sound at a similar pitch and volume.",
            ),
            tr(
                "Compara de oído. ¿Notas más o menos aire en esa vocal? Elige el matiz que te resulte cómodo.",
                "Compare by ear. Do you hear more or less air in that vowel? Choose what feels comfortable.",
            ),
        ],
        live_tip=tr(
            "Usa el mismo micrófono a igual distancia. Compara la misma frase en ambas tomas.",
            "Use the same mic at the same distance. Compare the same sentence in both takes.",
        ),
        caution=tr(
            "H1–H2 por sí solo no permite saber cómo se cierran las cuerdas vocales.",
            "H1–H2 alone can’t tell you how your vocal folds close.",
        ),
    )


def rhythm_advice(mine_rate: float, target_rate: float, mine_pause: float, target_pause: float) -> Advice:
    summary = tr(
        f"Al articular, haces unas {mine_rate:.1f} sílabas por segundo y la voz objetivo hace {target_rate:.1f}.",
        f"Excluding pauses, you speak at about {mine_rate:.1f} syllables per second and the target at "
        f"{target_rate:.1f}.",
    )
    if abs(mine_pause - target_pause) > 0.08:
        summary += tr(
            f" Las pausas ocupan el {mine_pause * 100:.0f} % del tiempo frente al {target_pause * 100:.0f} %.",
            f" Pauses take up {mine_pause * 100:.0f}% of your recording and {target_pause * 100:.0f}% of the target.",
        )
    if round(mine_rate, 1) == round(target_rate, 1):
        title = tr("Compara las pausas", "Compare pauses")
        exercise = tr(
            "Escucha los silencios. Prueba a hacer las mismas pausas que la voz objetivo, si te resultan cómodas.",
            "Listen for silence. Try pausing where the target does if it feels comfortable.",
        )
    elif mine_rate > target_rate:
        title = tr("Habla más despacio", "Slow down")
        exercise = tr(
            "Da tiempo a las palabras. Repite la frase alargando un poco las vocales acentuadas.",
            "Give words time. Repeat the sentence, holding the stressed vowels a little longer.",
        )
    else:
        title = tr("Habla con más fluidez", "Speak more fluidly")
        exercise = tr(
            "Enlaza las palabras. Repite la frase a un ritmo algo más ágil, sin perder claridad.",
            "Link the words. Repeat the sentence a little faster while keeping it clear.",
        )
    return Advice(
        key="ritmo",
        title=title,
        summary=summary,
        steps=[
            tr(
                "Busca una referencia. Escucha una frase breve del objetivo y grábala a tu ritmo habitual.",
                "Find a reference. Listen to a short sentence from the target and record it at your usual pace.",
            ),
            exercise,
            tr(
                "Cuéntalo a tu manera. Expresa la misma idea sin leer. Escucha si el ritmo te resulta natural.",
                "Use your own words. Express the same idea without reading. Listen for a natural rhythm.",
            ),
        ],
        live_tip=tr(
            "La velocidad de articulación solo cuenta el tiempo de habla. La duración total incluye también "
            "los silencios.",
            "Articulation rate counts only the time spent speaking. Total duration includes pauses too.",
        ),
    )


def vowel_advice(ratio: float) -> Advice:
    """``ratio`` es mi espacio vocálico dividido entre el del objetivo."""
    expand = ratio < 1.0
    return Advice(
        key="vocales",
        title=tr(
            "Distingue mejor las vocales",
            "Make vowels more distinct",
        ) if expand else tr("Relaja la articulación", "Relax your articulation"),
        summary=tr(
            f"El área estimada de tu espacio vocálico equivale al {ratio * 100:.0f} % del área de referencia. "
            "Las palabras elegidas influyen en esta medida.",
            f"Your estimated vowel space covers {ratio * 100:.0f}% of the target area. Word choice "
            f"affects this measurement.",
        ),
        steps=[
            tr(
                "Graba una frase. Di «Mi abuela come uvas» con tu voz habitual.",
                "Record a sentence. Say “We met at noon today” in your usual voice.",
            ),
            (
                tr(
                    "Marca las vocales. Repite la frase distinguiendo un poco más cada vocal, sin forzar el gesto.",
                    "Bring out the vowels. Repeat the sentence, making each vowel a little more distinct "
                    "without straining.",
                )
                if expand
                else tr(
                    "Prueba un gesto más pequeño. Repite la frase de forma relajada, conservando cada vocal.",
                    "Try smaller movements. Repeat the sentence in a relaxed way, keeping each vowel clear.",
                )
            ),
            tr(
                "Escucha las dos versiones. Comprueba si se distinguen las cinco vocales al hablar seguido.",
                "Listen to both takes. Check that the vowels in “we”, “met”, “at”, “noon” and “day” sound distinct.",
            ),
        ],
        live_tip=tr(
            "En la carta de vocales, observa dónde cae cada vocal al repetirla. Las zonas son orientativas.",
            "Watch where each vowel lands on the vowel chart as you repeat it. The regions are a guide.",
        ),
    )


def melody_advice(correlation: float) -> Advice:
    return Advice(
        key="melodia",
        title=tr("Prueba la melodía de la frase", "Try the sentence melody"),
        summary=tr(
            f"El parecido estimado entre las curvas de tono es del {max(0.0, correlation) * 100:.0f} %. "
            "Comprueba que ambas tomas dicen la misma frase.",
            f"The estimated similarity between the pitch contours is "
            f"{max(0.0, correlation) * 100:.0f}%. Check that both recordings use the same sentence.",
        ),
        steps=[
            tr(
                "Tararea primero. Escucha un trozo corto del objetivo y repite la melodía con «mmm» en un "
                "tono cómodo.",
                "Hum first. Listen to a short part of the target and hum the melody on “mmm” at a comfortable pitch.",
            ),
            tr(
                "Añade las palabras. Repite la frase y escucha en qué sílabas sube o baja tu voz.",
                "Add the words. Repeat the sentence and listen for the syllables where your voice rises or falls.",
            ),
            tr(
                "Improvisa. Di una frase distinta con la misma intención y escucha cómo cambia la melodía.",
                "Improvise. Say something else with the same intent and listen to how the melody changes.",
            ),
        ],
        live_tip=tr(
            "Usa la gráfica para elegir un tramo y vuelve a escucharlo. La alineación es aproximada.",
            "Select a section on the graph and listen again. The alignment is approximate.",
        ),
    )
