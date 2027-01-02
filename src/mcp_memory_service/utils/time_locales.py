"""Time expressions in the dashboard languages, rewritten to the English ones.

``to_english("vor 3 Tagen")`` is ``"3 days ago"``; ``time_parser`` does the rest.
Only a text that is a time expression as a whole is rewritten. The language is not
known, and single words mean different things ("hier" is French for yesterday and
German for here), so words inside a sentence are left alone.

To add a language, add its entry to ``LOCALES``. Values are regular expressions
matched against lower-case NFKC text with single spaces. Placeholders: ``{n}`` a
number or a word from ``numbers``, ``{u}`` a unit, ``{s}`` a season, ``{w}`` a
weekday, ``{m}`` a month name, ``{mm}`` a month number, ``{d}`` a day, ``{y}`` a year
(``{y2}`` also with two digits), ``{q}`` a quarter number,
``{day}`` and ``{p}`` a day and a part of it, ``{x}``, ``{a}`` and ``{b}`` any other
time expression.
"""

import re
import unicodedata
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

_NUMBERS = tuple(str(i) for i in range(1, 11))
_UNITS = ("days", "weeks", "months", "years")
_WEEKDAYS = (
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
)
_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_SEASONS = ("spring", "summer", "autumn", "winter")
_PARTS = ("morning", "afternoon", "evening", "night")
_ORDINALS = ("1st", "2nd", "3rd", "4th")
_HAN_NUMBERS = ("一", "[二两]", "三", "四", "五", "六", "七", "八", "九", "十")
_HAN_MONTHS = tuple(
    f"0?{i}月|{name}月"
    for i, name in enumerate("一 二 三 四 五 六 七 八 九 十 十一 十二".split(), start=1)
)
# Day first, as written in German and Russian. Without a year the last dot is
# required, because "3.12" is a version number.
_DOTTED_DATE = r"{d}\. ?{mm}\.(?: ?{y2})?"

LOCALES: Dict[str, Dict[str, Any]] = {
    "en": {
        "words": {
            "recently": "(?:in )?(?:the )?(?:past|last) (?:few|couple of) days"
            "|a (?:few|couple of) days ago",
        },
        "numbers": (
            "an?|one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten",
        ),
        "units": ("days?", "weeks?", "months?", "years?"),
        "ago": r"{n} {u} ago",
        "last": r"(?:in )?(?:the )?(?:last|past) {n} {u}",
        "weekdays": _WEEKDAYS,
        "weekday": r"(?:last |on )?{w}",
        "quarter": r"q{q}(?:[ /-]?{y})?",
        "open": {
            "since": r"since {x}", "after": r"after {x}",
            "before": r"before {x}", "until": r"(?:until|till) {x}",
        },
    },
    "de": {
        "words": {
            "today": "heute",
            "yesterday": "gestern",
            "day before yesterday": "vorgestern",
            "this morning": "heute früh",
            "last night": "(?:letzte|heute|vergangene) nacht",
            "this week": "(?:in )?diese[r]? woche",
            "last week": "(?:in der )?(?:letzte|vorige|vergangene)[rn]? woche",
            "this weekend": "(?:an )?diese[sm] wochenende",
            "last weekend": "(?:am )?(?:letzte|vorige|vergangene)[sn] wochenende",
            "this month": "(?:in )?diese[rnm] monat",
            "last month": "(?:im )?(?:letzte|vorige|vergangene)[rnm] monat",
            "this year": "(?:in )?diese[sm] jahr",
            "last year": "(?:im )?(?:letzte|vorige|vergangene)[snm] jahr",
            "recently": "kürzlich|neulich|in letzter zeit|(?:in den )?letzten? tagen?"
            "|vor (?:ein paar|einigen|wenigen) tagen",
            "spring": "(?:im )?(?:frühling|frühjahr)",
            "summer": "(?:im )?sommer",
            "autumn": "(?:im )?herbst",
            "winter": "(?:im )?winter",
            "christmas": "(?:an |zu |letzte )?weihnachten",
            "new year": "neujahr",
        },
        "numbers": (
            "eine[mrsn]?|ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben",
            "acht", "neun", "zehn",
        ),
        "units": ("tag(?:en?)?", "wochen?", "monat(?:en?)?", "jahr(?:en?)?"),
        "ago": r"vor {n} {u}",
        "since_ago": r"seit {n} {u}",
        "last": r"(?:in den |die |der )?(?:letzten?|vergangenen?) {n} {u}",
        "last_season": r"(?:im )?letzte[nrsm] {s}",
        "weekdays": (
            "montag", "dienstag", "mittwoch", "donnerstag", "freitag",
            "samstag|sonnabend", "sonntag",
        ),
        "weekday": r"(?:am )?(?:(?:letzte|vorige|vergangene)[nr] )?{w}",
        "months": (
            "januar|jänner", "februar", "märz", "april", "mai", "juni", "juli",
            "august", "september", "oktober", "november", "dezember",
        ),
        "dates": [
            r"(?:am |dem )?{d}\.? {m}(?: {y})?",
            r"(?:im |letzten )?{m}(?: {y})?",
            r"(?:am |dem )?" + _DOTTED_DATE,
        ],
        "quarter": r"(?:im )?{q}\. quartal(?: {y})?",
        "parts": ("morgen|früh|vormittag", "nachmittag", "abend", "nacht"),
        "part": r"{day}(?: am| in der)? {p}",
        "open": {
            "since": r"(?:seit|ab)(?: dem| der)? {x}",
            "after": r"nach(?: dem| der)? {x}",
            "before": r"vor(?: dem| der)? {x}",
            "until": r"bis(?: zum| zu)? {x}",
        },
        "ranges": [
            r"zwischen(?: dem)? {a} und(?: dem)? {b}",
            r"(?:von|vom) {a} bis(?: zum)? {b}",
        ],
    },
    "es": {
        "words": {
            "today": "hoy",
            "yesterday": "ayer",
            "day before yesterday": "anteayer|antes de ayer|antier",
            "this morning": "esta mañana",
            "last night": "anoche",
            "this week": "(?:en )?esta semana",
            "last week": "(?:en )?(?:la )?(?:semana pasada|última semana)",
            "this weekend": "este fin de semana",
            "last weekend": "(?:el )?(?:fin de semana pasado|último fin de semana)",
            "this month": "(?:en )?este mes",
            "last month": "(?:en )?(?:el )?(?:mes pasado|último mes)",
            "this year": "(?:en )?este año",
            "last year": "(?:en )?(?:el )?(?:año pasado|último año)",
            "recently": "recientemente|últimamente|(?:en )?(?:los )?últimos días"
            "|hace (?:unos|algunos|pocos) días",
            "spring": "(?:en )?(?:la )?primavera",
            "summer": "(?:en )?(?:el )?verano",
            "autumn": "(?:en )?(?:el )?otoño",
            "winter": "(?:en )?(?:el )?invierno",
            "christmas": "(?:en )?(?:la )?navidad(?:es)?",
            "new year": "año nuevo",
        },
        "numbers": (
            "una?", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
            "diez",
        ),
        "units": ("días?", "semanas?", "mes(?:es)?", "años?"),
        "ago": r"hace {n} {u}",
        "last": r"(?:en )?(?:los |las )?últim[oa]s {n} {u}",
        "last_season": r"{s} pasad[oa]",
        "weekdays": (
            "lunes", "martes", "mi[ée]rcoles", "jueves", "viernes", "s[áa]bado",
            "domingo",
        ),
        "weekday": r"(?:el )?(?:pasado |último )?{w}(?: pasado)?",
        "months": (
            "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
            "sep?tiembre", "octubre", "noviembre", "diciembre",
        ),
        "dates": [
            r"(?:el )?{d} de {m}(?: del? {y})?",
            r"(?:en )?{m}(?: (?:del? )?{y}| pasado)?",
        ],
        "parts": ("mañana", "tarde", None, "noche"),
        "part": r"{day} (?:por|en|a) la {p}",
        "open": {
            "since": r"desde(?: el| la)? {x}",
            "after": r"después (?:del|de la|de) {x}",
            "before": r"antes (?:del|de la|de) {x}",
            "until": r"hasta(?: el| la)? {x}",
        },
        "ranges": [
            r"entre(?: el| la)? {a} y(?: el| la)? {b}",
            r"(?:desde|del|de)(?: el| la)? {a} (?:hasta|al|a)(?: el| la)? {b}",
        ],
    },
    "fr": {
        "words": {
            "today": "aujourd'hui",
            "yesterday": "hier",
            "day before yesterday": "avant[- ]hier",
            "this morning": "ce matin",
            "last night": "(?:cette nuit|la nuit dernière)",
            "this week": "cette semaine",
            "last week": "(?:la )?semaine (?:dernière|passée)",
            "this weekend": "ce week-?end",
            "last weekend": "(?:le )?week-?end (?:dernier|passé)",
            "this month": "ce mois(?:-ci)?",
            "last month": "(?:le )?mois (?:dernier|passé)",
            "this year": "cette année",
            "last year": "(?:l')?(?:an(?:née)? (?:derni(?:er|ère)|passée?))",
            "recently": "récemment|dernièrement|ces derniers (?:temps|jours)"
            "|il y a quelques jours",
            "today afternoon": "cet(?:te)? après-midi",
            "today evening": "ce soir",
            "spring": "(?:au |le )?printemps",
            "summer": "(?:en |l')?été",
            "autumn": "(?:en |à l'|l')?automne",
            "winter": "(?:en |l')?hiver",
            "christmas": "(?:à )?no[ëe]l",
            "new year": "(?:le )?nouvel an",
        },
        "numbers": (
            "une?", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
            "dix",
        ),
        "units": ("jours?", "semaines?", "mois", "an(?:née)?s?"),
        "ago": r"il y a {n} {u}",
        "since_ago": r"depuis {n} {u}",
        "last": r"(?:ces |les |au cours des )?{n} derni(?:ers|ères) {u}",
        "last_season": r"{s} dernier",
        "weekdays": (
            "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
        ),
        "weekday": r"(?:le )?{w}(?: dernier| passé)?",
        "months": (
            "janvier", "f[ée]vrier", "mars", "avril", "mai", "juin", "juillet",
            "ao[ûu]t", "septembre", "octobre", "novembre", "d[ée]cembre",
        ),
        "dates": [
            r"(?:le )?{d}(?:er)? {m}(?: {y})?",
            r"(?:en )?{m}(?: {y}| dernier)?",
        ],
        "parts": ("matin", "après-midi", "soir", "(?:dans la )?nuit"),
        "part": r"{day} {p}",
        "open": {
            "since": r"(?:depuis|dès|à partir (?:de|du))(?: le| la)? {x}",
            "after": r"après(?: le| la)? {x}",
            "before": r"avant(?: le| la)? {x}",
            "until": r"jusqu'(?:à|au|en)(?: la)? {x}",
        },
        "ranges": [
            r"entre(?: le| la)? {a} et(?: le| la)? {b}",
            r"(?:de|du) {a} (?:à|au|jusqu'à|jusqu'au) {b}",
        ],
    },
    "pt": {
        "words": {
            "today": "hoje",
            "yesterday": "ontem",
            "day before yesterday": "anteontem|antes de ontem",
            "this morning": "(?:esta|nesta) manhã",
            "last night": "(?:na )?noite passada",
            "this week": "(?:n?esta|n?essa) semana",
            "last week": "(?:n?a )?(?:semana passada|última semana)",
            "this weekend": "(?:n?este|n?esse) fim de semana",
            "last weekend": "(?:n?o )?(?:fim de semana passado|último fim de semana)",
            "this month": "(?:n?este|n?esse) mês",
            "last month": "(?:n?o )?(?:mês passado|último mês)",
            "this year": "(?:n?este|n?esse) ano",
            "last year": "(?:n?o )?(?:ano passado|último ano)",
            "recently": "recentemente|ultimamente|(?:nos )?últimos dias"
            "|(?:há|faz) alguns dias|alguns dias atrás",
            "spring": "(?:n?a )?primavera",
            "summer": "(?:n?o )?verão",
            "autumn": "(?:n?o )?outono",
            "winter": "(?:n?o )?inverno",
            "christmas": "(?:n?o )?natal",
            "new year": "(?:n?o )?ano novo",
        },
        "numbers": (
            "uma?", "dois|duas", "três", "quatro", "cinco", "seis", "sete", "oito",
            "nove", "dez",
        ),
        "units": ("dias?", "semanas?", "m[êe]s(?:es)?", "anos?"),
        "ago": [r"(?:há|faz) {n} {u}(?: atrás)?", r"{n} {u} atrás"],
        "last": r"(?:n?[oa]s )?últim[oa]s {n} {u}",
        "last_season": r"{s} passad[oa]",
        "weekdays": (
            "segunda(?:[- ]feira)?", "terça(?:[- ]feira)?", "quarta(?:[- ]feira)?",
            "quinta(?:[- ]feira)?", "sexta(?:[- ]feira)?", "s[áa]bado", "domingo",
        ),
        "weekday": r"(?:n?[oa] )?(?:últim[oa] )?{w}(?: passad[oa])?",
        "months": (
            "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho",
            "agosto", "setembro", "outubro", "novembro", "dezembro",
        ),
        "dates": [
            # NFKC turns "1º" into "1o".
            r"(?:em |no dia |dia )?{d}o? de {m}(?: de {y})?",
            r"(?:em )?{m}(?: (?:de )?{y}| passado)?",
        ],
        "parts": ("manhã", "tarde", None, "noite"),
        "part": r"{day} (?:de|à|pela) {p}",
        "open": {
            "since": r"(?:desde|a partir de)(?: o| a)? {x}",
            "after": r"(?:depois d[eoa]|após(?: o| a)?) {x}",
            "before": r"antes d[eoa] {x}",
            "until": r"até(?: o| a)? {x}",
        },
        "ranges": [
            r"entre(?: o| a)? {a} e(?: o| a)? {b}",
            r"(?:desde|d[eoa])(?: o| a)? {a} (?:até|ao|a)(?: o| a)? {b}",
        ],
    },
    "ru": {
        "words": {
            "today": "сегодня|сегодняшнего дня",
            "yesterday": "вчера|вчерашнего дня",
            "day before yesterday": "позавчера",
            "last night": "(?:прошлой|этой) ночью",
            "this week": "(?:на |за )?(?:эт(?:а|ой|у)) недел[яеюи]",
            "last week": (
                "(?:на |за )?(?:прошл|последн)(?:ая|яя|ой|ей|ую|юю) недел[яеюи]"
            ),
            "this weekend": "(?:в |на )?эт(?:и|их) выходн(?:ые|ых)",
            "last weekend": "(?:в |на )?прошл(?:ые|ых) выходн(?:ые|ых)",
            "this month": "(?:в |за )?эт(?:от|ом|ого) месяц[еа]?",
            "last month": (
                "(?:в |за )?(?:прошл|последн)(?:ый|ий|ом|ем|ого|его) месяц[еа]?"
            ),
            "this year": "(?:в |за )?эт(?:от|ом|ого) год[уа]?",
            "last year": (
                "(?:в |за )?(?:прошл|последн)(?:ый|ий|ом|ем|ого|его) год[уа]?"
            ),
            "recently": "недавно|в последнее время|(?:за |в )?последние дни"
            "|(?:несколько|пару) дней назад",
            "spring": "весн(?:а|ой)",
            "summer": "лето|летом",
            "autumn": "осень|осенью",
            "winter": "зим(?:а|ой)",
            "christmas": "(?:на )?рождеств[оа]",
            "new year": "(?:на )?нов(?:ый|ого) год[а]?",
        },
        "numbers": (
            "одн[ау]|один", "дв[ае]|двух", "три|тр[её]х", "четыре", "пять", "шесть",
            "семь", "восемь", "девять", "десять",
        ),
        "units": ("день|дн(?:я|ей)", "недел[юиь]", "месяц(?:а|ев)?", "год(?:а)?|лет"),
        "ago": r"(?:{n} )?{u} назад",
        "last": r"(?:за |в )?последн(?:ие|их) {n} {u}",
        "last_season": r"прошл(?:ым|ой) {s}",
        "weekdays": (
            "понедельника?", "вторника?", "сред[аыу]", "четверга?", "пятниц[аыу]",
            "суббот[аыу]", "воскресень[ея]",
        ),
        "weekday": r"(?:в |во )?(?:прошл(?:ый|ую|ое|ого|ой) )?{w}",
        "months": (
            # with the forms after "с" (января), "в" (январе), "между" (январём)
            "январ(?:[ьяе]|[её]м)", "феврал(?:[ьяе]|[её]м)", "март(?:[ае]|ом)?",
            "апрел(?:[ьяе]|ем)", "ма(?:[йяе]|ем)", "июн(?:[ьяе]|ем)",
            "июл(?:[ьяе]|ем)", "август(?:[ае]|ом)?", "сентябр(?:[ьяе]|[её]м)",
            "октябр(?:[ьяе]|[её]м)", "ноябр(?:[ьяе]|[её]м)", "декабр(?:[ьяе]|[её]м)",
        ),
        "dates": [
            r"{d} {m}(?: {y}(?: года| г\.?)?)?",
            r"(?:в )?{m}(?: {y}(?: года| году| год| г\.?)?)?",
            _DOTTED_DATE,
        ],
        "parts": ("утром", "дн[её]м", "вечером", "ночью"),
        "part": r"{day} {p}",
        "open": {
            "since": r"(?:с|со|начиная с) {x}", "after": r"после {x}",
            "before": r"до {x}", "until": r"по {x}",
        },
        "ranges": [r"между {a} и {b}", r"(?:с|со) {a} (?:по|до) {b}"],
    },
    "zh": {
        "words": {
            "today": "今天|今日",
            "yesterday": "昨天|昨日",
            "day before yesterday": "前天",
            "this morning": "今早|今晨",
            "last night": "昨夜|昨晚",
            "this week": "本周|这周|这个?星期|这个?礼拜|本周新增",
            "last week": "上周|上个?星期|上个?礼拜",
            "this weekend": "这个?周末|本周末",
            "last weekend": "上个?周末",
            "this month": "本月|这个?月",
            "last month": "上个?月",
            "this year": "今年",
            "last year": "去年",
            "recently": "最近|近期|近来|几天前|前几天",
            "spring": "春[天季]",
            "summer": "夏[天季]",
            "autumn": "秋[天季]",
            "winter": "冬[天季]",
            "christmas": "圣诞节?",
            "new year": "元旦|新年",
        },
        "numbers": _HAN_NUMBERS,
        "units": ("天|日", "周|个?星期|个?礼拜", "个月", "年"),
        "ago": r"{n} ?{u}(?:之?前|以前)",
        "last": r"(?:最近|过去|近) ?{n} ?{u}",
        "last_season": r"去年{s}",
        "weekdays": ("一", "二", "三", "四", "五", "六", "[日天]"),
        "weekday": r"(?:周|星期|礼拜){w}",
        "weekday_last_week": r"(?:上周|上个?星期|上个?礼拜){w}",
        "months": _HAN_MONTHS,
        "dates": [r"(?:{y} ?年 ?)?{m}(?:份| ?{d} ?[日号])?"],
        "parts": ("早上|上午|早晨", "下午", "晚上|傍晚", "夜里|深夜"),
        "part": r"{day}{p}",
        "open": {
            "since": [r"(?:自从?|从){x}(?:以来|起|开始)", r"(?:自从?|从){x}", r"{x}(?:以来|起)"],
            "after": r"{x}(?:之后|以后)",
            "before": r"{x}(?:之前|以前)",
            "until": r"(?:直到|截至|截止到){x}",
        },
        "ranges": [r"从?{a}[到至]{b}(?:之间)?"],
    },
    "ja": {
        "words": {
            "today": "今日|本日",
            "yesterday": "昨日|きのう",
            "day before yesterday": "一昨日|おととい",
            "this morning": "今朝",
            "last night": "昨夜|昨晩",
            "this week": "今週",
            "last week": "先週",
            "this weekend": "今週末",
            "last weekend": "先週末",
            "this month": "今月",
            "last month": "先月",
            "this year": "今年",
            "last year": "去年|昨年",
            "recently": "最近|このところ|ここ数日|数日前",
            "spring": "春",
            "summer": "夏",
            "autumn": "秋",
            "winter": "冬",
            "christmas": "クリスマス",
            "new year": "元日|元旦|新年|正月",
        },
        "numbers": _HAN_NUMBERS,
        "units": ("日間?", "週間?", "[かカヶケヵ箇]月間?", "年間?"),
        "ago": r"{n} ?{u}前",
        "last": r"(?:過去|直近の?|ここ) ?{n} ?{u}",
        "last_season": r"(?:去年|昨年)の{s}",
        "weekdays": tuple(f"{day}曜日?" for day in "月火水木金土日"),
        "weekday": r"(?:前の|この前の)?{w}",
        "weekday_last_week": r"先週の?{w}",
        "months": _HAN_MONTHS,
        "dates": [r"(?:{y} ?年 ?)?{m}(?: ?{d} ?日)?"],
        "parts": ("朝|午前", "午後", "夕方|晩", "夜"),
        "part": r"{day}の?{p}",
        "open": {
            "since": r"{x}(?:以来|から|以降)",
            "after": r"{x}(?:より|の)?後",
            "before": r"{x}(?:より前|の前|以前)",
            "until": r"{x}まで",
        },
        "ranges": [r"{a}から{b}(?:まで|の間|までの間)", r"{a}と{b}の間"],
    },
    "ko": {
        "words": {
            "today": "오늘",
            "yesterday": "어제",
            "day before yesterday": "그저께|그제|엊그제",
            "last night": "어젯밤|간밤",
            "this week": "이번 ?주",
            "last week": "지난 ?주|저번 ?주",
            "this weekend": "이번 ?주말",
            "last weekend": "지난 ?주말|저번 ?주말",
            "this month": "이번 ?달",
            "last month": "지난 ?달|저번 ?달",
            "this year": "올해|금년",
            "last year": "작년|지난 ?해",
            "recently": "최근에?|요즘|요 며칠|며칠 ?전에?",
            "10 days ago": "열흘 ?전에?",
            "spring": "봄에?",
            "summer": "여름에?",
            "autumn": "가을에?",
            "winter": "겨울에?",
            "christmas": "크리스마스|성탄절",
            "new year": "새해|신정",
        },
        "numbers": (
            "일|한", "이|두", "삼|세|석", "사|네|넉", "오|다섯", "육|여섯", "칠|일곱",
            "팔|여덟", "구|아홉", "십|열",
        ),
        "units": ("일|날", "주일?", "개월|달", "년|해"),
        "ago": r"{n} ?{u} ?전",
        "last": r"(?:지난|최근) ?{n} ?{u}(?: ?동안|간)?",
        "last_season": r"(?:지난|작년) ?{s}",
        "weekdays": tuple(f"{day}요일" for day in "월화수목금토일"),
        "weekday": r"(?:(?:지난|저번) ?)?{w}에?",
        "weekday_last_week": r"(?:지난|저번) ?주 ?{w}에?",
        "months": tuple(f"0?{i}월" for i in range(1, 13)),
        "dates": [r"(?:{y} ?년 ?)?{m}(?: ?{d} ?일)?(?:에)?"],
        "parts": ("아침|오전", "오후", "저녁", "밤"),
        "part": r"{day} ?{p}",
        "open": {
            "since": r"{x} ?(?:부터|이후|이래)",
            "after": r"{x} ?(?:후|다음)에?",
            "before": r"{x} ?(?:이전|전)에?",
            "until": r"{x} ?까지",
        },
        "ranges": [r"{a} ?(?:부터|에서) {b} ?까지", r"{a} ?[와과] {b} ?사이"],
    },
    "hi": {
        "words": {
            "today": "आज",
            # कल is also tomorrow; memories are always in the past.
            "yesterday": "(?:बीते )?कल",
            "day before yesterday": "परसों",
            "last night": "(?:कल|पिछली) रात",
            "this week": "इस (?:सप्ताह|हफ़?्ते)",
            "last week": "पिछल[ाे] (?:सप्ताह|हफ़?्त[ाे])",
            "this weekend": "इस (?:सप्ताहांत|वीकेंड)",
            "last weekend": "पिछल[ाे] (?:सप्ताहांत|वीकेंड)",
            "this month": "इस (?:महीने|माह)",
            "last month": "पिछल[ाे] (?:महीन[ाे]|माह)",
            "this year": "इस (?:साल|वर्ष)",
            "last year": "पिछल[ाे] (?:साल|वर्ष)",
            "recently": "हाल ही में|हाल में|पिछले कुछ दिनों(?: में)?|कुछ दिन पहले",
            "spring": "वसंत(?: में)?",
            "summer": "गर्मी|गर्मियों(?: में)?",
            "autumn": "शरद(?: ऋतु)?(?: में)?",
            "winter": "सर्दी|सर्दियों(?: में)?",
            "christmas": "क्रिसमस(?: पर)?",
            "new year": "नया साल|नए साल(?: पर)?",
        },
        "numbers": (
            "एक", "दो", "तीन", "चार", "पाँच|पांच", "छह|छः", "सात", "आठ", "नौ", "दस",
        ),
        "units": (
            "दिन(?:ों)?", "सप्ताह(?:ों)?|हफ़?्त(?:ा|े|ों)", "महीन(?:ा|े|ों)|माह",
            "साल(?:ों)?|वर्ष(?:ों)?",
        ),
        "ago": r"{n} {u} पहले",
        "last": r"पिछले {n} {u}(?: में)?",
        "last_season": r"पिछल[ीे] {s}",
        "weekdays": (
            "सोमवार", "मंगलवार", "बुधवार", "गुरुवार|बृहस्पतिवार", "शुक्रवार", "शनिवार",
            "रविवार|इतवार",
        ),
        "weekday": r"(?:पिछले )?{w}(?: को)?",
        "months": (
            "जनवरी", "फ़?रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त",
            "सितंबर|सितम्बर", "अक्टूबर|अक्तूबर", "नवंबर|नवम्बर", "दिसंबर|दिसम्बर",
        ),
        "dates": [r"{d} {m}(?:,? {y})?(?: को)?", r"{m}(?: {y})?(?: में)?"],
        "parts": ("सुबह", "दोपहर", "शाम", "रात"),
        "part": r"{day} {p}(?: को)?",
        "open": {
            "since": r"{x} से", "after": r"{x} के बाद",
            "before": r"{x} (?:से|के) पहले", "until": r"{x} तक",
        },
        "ranges": [r"{a} से {b} तक", r"{a} और {b} के बीच"],
    },
    "id": {
        "words": {
            "today": "hari ini",
            "yesterday": "kemarin",
            "day before yesterday": "kemarin (?:lusa|dulu)",
            "this morning": "pagi ini|tadi pagi",
            "last night": "tadi malam|semalam",
            "this week": "minggu ini|pekan ini",
            "last week": "(?:minggu|pekan) (?:(?:yang )?lalu|kemarin)",
            "this weekend": "akhir (?:pekan|minggu) ini",
            "last weekend": "akhir (?:pekan|minggu) (?:yang )?lalu",
            "this month": "bulan ini",
            "last month": "bulan (?:(?:yang )?lalu|kemarin)",
            "this year": "tahun ini",
            "last year": "tahun (?:(?:yang )?lalu|kemarin)",
            "recently": "baru-baru ini|akhir-akhir ini|belakangan ini"
            "|beberapa hari (?:yang )?lalu",
            "today afternoon": "tadi siang",
            "spring": "musim semi",
            "summer": "musim panas",
            "autumn": "musim gugur",
            "winter": "musim dingin",
            "christmas": "(?:hari )?natal",
            "new year": "tahun baru",
        },
        "numbers": (
            "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan",
            "sembilan", "sepuluh",
        ),
        "units": ("hari", "minggu|pekan", "bulan", "tahun"),
        # "seminggu" is "se" (one) and "minggu" (week) in one word.
        "ago": r"(?:{n} |se){u} (?:yang )?lalu",
        "last": r"(?:dalam )?{n} {u} terakhir",
        # "minggu" alone is a week, so Sunday needs "hari" in front.
        "last_season": r"{s} (?:yang )?lalu",
        "weekdays": (
            "(?:hari )?senin", "(?:hari )?selasa", "(?:hari )?rabu", "(?:hari )?kamis",
            "(?:hari )?jum'?at", "(?:hari )?sabtu", "hari minggu|(?:hari )?ahad",
        ),
        "weekday": r"{w}(?: (?:yang )?lalu| kemarin)?",
        "months": (
            "januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus",
            "september", "oktober", "november", "desember",
        ),
        "dates": [
            r"(?:pada )?(?:tanggal )?{d} {m}(?: {y})?",
            r"(?:pada )?(?:bulan )?{m}(?: {y}| (?:yang )?lalu)?",
        ],
        "parts": ("pagi", "siang", "sore", "malam"),
        "part": r"{day} {p}",
        "open": {
            "since": r"(?:sejak|mulai|dari) {x}", "after": r"(?:setelah|sesudah) {x}",
            "before": r"sebelum {x}", "until": r"(?:sampai|hingga) {x}",
        },
        "ranges": [r"antara {a} dan {b}", r"dari {a} (?:sampai|hingga|ke) {b}"],
    },
}

_Translate = Callable[[str], Optional[str]]
_Rule = Tuple["re.Pattern[str]", Callable[["re.Match[str]", _Translate], Optional[str]]]
_SENTENCE_END = " ,;:!?。、।"
_NUMERIC_DATE = re.compile(r"\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,4})?")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    return " ".join(text.lower().split())


def _choice(prefix: str, options: Iterable[Optional[str]]) -> str:
    """One named group per option, so that the match tells which one it was."""
    return "(?:%s)" % "|".join(
        f"(?P<{prefix}{i}>{option})" for i, option in enumerate(options) if option
    )


def _chosen(match: "re.Match[str]", prefix: str, names: Tuple[str, ...]) -> str:
    groups = match.groupdict()
    return next(name for i, name in enumerate(names) if groups.get(f"{prefix}{i}"))


def _period(match: "re.Match[str]") -> str:
    """ "3 days" from "3 tagen", "drei tagen" or, for one week, "неделю"."""
    number = match["n"] or "1"
    if not number.isdecimal():
        number = _chosen(match, "n", _NUMBERS)
    return f"{number} {_chosen(match, 'u', _UNITS)}"


def _english_date(match: "re.Match[str]", _: _Translate) -> str:
    groups = match.groupdict()
    day, year = groups.get("d"), groups.get("y")
    if groups.get("mm"):
        month = groups["mm"]
        return f"{('20' + year)[-4:]}-{month}-{day}" if year else f"{month}/{day}"
    name = _chosen(match, "m", _MONTHS)
    if day and not year:  # "3 december" is read as all of December
        return f"{_MONTHS.index(name) + 1}/{day}"
    return " ".join(filter(None, (day, name, year)))


def _english_quarter(match: "re.Match[str]", _: _Translate) -> str:
    quarter = f"{_ORDINALS[int(match['q']) - 1]} quarter"
    return f"{quarter} of {match['y']}" if match["y"] else quarter


def _nested(template: str) -> Callable[["re.Match[str]", _Translate], Optional[str]]:
    """Translate the time expressions inside; without one this is not a period."""

    def build(match: "re.Match[str]", translate: _Translate) -> Optional[str]:
        parts = {}
        for name, text in match.groupdict().items():
            if text is None:
                continue
            english = translate(text)
            if english is None and not _NUMERIC_DATE.fullmatch(text):
                return None
            parts[name[0]] = english or text
        return template.format(**parts)

    return build


def _as_list(templates: Union[str, List[str]]) -> List[str]:
    """A placeholder may occur once per pattern, so some phrases need several."""
    return [templates] if isinstance(templates, str) else templates


@lru_cache(maxsize=None)
def _rules(code: str) -> Tuple[List[_Rule], List[_Rule]]:
    """Compile one language: single expressions, and those built from others.

    Fixed phrases come first, because they are the most specific.
    """
    locale = LOCALES[code]
    words = locale["words"]
    groups = {
        "{n}": r"(?P<n>\d{1,4}|%s)" % _choice("n", locale["numbers"]),
        "{u}": _choice("u", locale["units"]),
        "{s}": _choice("s", map(words.get, _SEASONS)),
        "{w}": _choice("w", locale["weekdays"]),
        "{mm}": r"(?P<mm>0?[1-9]|1[0-2])",
        "{m}": _choice("m", locale.get("months", ())),
        "{day}": _choice("day", (words.get("yesterday"), words.get("today"))),
        "{p}": _choice("p", locale.get("parts", ())),
        "{d}": r"(?P<d>\d{1,2})",
        "{y2}": r"(?P<y>\d{4}|\d{2})",
        "{y}": r"(?P<y>\d{4})",
        "{q}": r"(?P<q>[1-4])",
        "{x}": "(?P<x>.+?)",
        "{a}": "(?P<a>.+?)",
        "{b}": "(?P<b>.+?)",
    }

    def compiled(template: str) -> "re.Pattern[str]":
        for placeholder, group in groups.items():
            template = template.replace(placeholder, group)
        return re.compile(unicodedata.normalize("NFKC", template))

    rules: List[_Rule] = [
        (compiled(pattern), lambda m, _, english=english: english)
        for english, pattern in words.items()
    ]
    for key, build in (
        ("ago", lambda m, _: f"{_period(m)} ago"),
        ("since_ago", lambda m, _: f"since {_period(m)} ago"),
        ("last", lambda m, _: f"last {_period(m)}"),
        ("last_season", lambda m, _: f"last {_chosen(m, 's', _SEASONS)}"),
        ("weekday", lambda m, _: f"last {_chosen(m, 'w', _WEEKDAYS)}"),
        (
            "weekday_last_week",
            lambda m, _: f"{_chosen(m, 'w', _WEEKDAYS)} of last week",
        ),
        ("dates", _english_date),
        ("quarter", _english_quarter),
        (
            "part",
            lambda m, _: (
                f"{_chosen(m, 'day', ('yesterday', 'today'))} {_chosen(m, 'p', _PARTS)}"
            ),
        ),
    ):
        rules += [(compiled(t), build) for t in _as_list(locale.get(key, []))]
    between = _nested("between {a} and {b}")
    combined = [(compiled(t), between) for t in locale.get("ranges", [])]
    for word, templates in locale["open"].items():
        build = _nested(word + " {x}")
        combined += [(compiled(t), build) for t in _as_list(templates)]
    return rules, combined


def _translate(
    text: str, rules: Iterable[_Rule], inner: _Translate
) -> Optional[str]:
    """None when no rule fits. The result can equal the text: "april" is also German."""
    for pattern, build in rules:
        match = pattern.fullmatch(text)
        english = match and build(match, inner)
        if english:
            return english
    return None


def _translate_phrase(text: str, codes: Iterable[str]) -> Optional[str]:
    """Single expressions first, then those built from them, in all languages."""
    compiled = [_rules(code) for code in codes]
    single = [rule for rules, _ in compiled for rule in rules]
    combined = [rule for _, rules in compiled for rule in rules]

    # One level only: "since" inside "since" is not a period, and trying every
    # language again for each nested word would multiply the work.
    def translate_single(part: str) -> Optional[str]:
        return _translate(part, single, lambda unused: None)

    return translate_single(text) or _translate(text, combined, translate_single)


def to_english(text: str, codes: Optional[Iterable[str]] = None) -> str:
    """Rewrite a time expression in any supported language to the English one.

    Args:
        text: The whole time expression, for example ``"seit dem 3. Dezember"``.
        codes: Languages to try, all of them by default.

    Returns:
        The English expression, or the normalized text without punctuation at the
        end when it is not a time expression in one of the languages.
    """
    codes = tuple(LOCALES if codes is None else codes)
    text = _normalize(text)
    text = text.rstrip(_SENTENCE_END)
    bare = text.rstrip(_SENTENCE_END + ".")
    # With the dot first: the last one in "3.12." belongs to the date.
    for candidate in dict.fromkeys((text, bare)):
        english = _translate_phrase(candidate, codes)
        if english:
            return english
    return bare
