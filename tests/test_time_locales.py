"""Time expressions in the dashboard languages, and open ranges ("since monday")."""

import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from mcp_memory_service.utils import time_parser
from mcp_memory_service.utils.time_parser import (
    extract_time_expression,
    parse_time_expression,
)

I18N_DIR = (
    Path(__file__).parent.parent / "src/mcp_memory_service/web/static/i18n"
)

# English expression -> the same expression per language. A list holds variants.
PHRASES = {
    "today": {
        "de": "heute", "es": "hoy", "fr": ["aujourd'hui", "aujourd’hui"],
        "pt": "hoje", "ru": "сегодня", "zh": "今天", "ja": "今日", "ko": "오늘",
        "hi": "आज", "id": "hari ini",
    },
    "yesterday": {
        "de": "gestern", "es": "ayer", "fr": "hier", "pt": "ontem", "ru": "вчера",
        "zh": "昨天", "ja": "昨日", "ko": "어제", "hi": "कल", "id": "kemarin",
    },
    "day before yesterday": {
        "de": "vorgestern", "es": ["anteayer", "antes de ayer"],
        "fr": ["avant-hier", "avant hier"],
        "pt": ["anteontem", "antes de ontem"], "ru": "позавчера", "zh": "前天",
        "ja": "一昨日",
        "ko": "그저께", "hi": "परसों", "id": "kemarin lusa",
    },
    "yesterday evening": {
        "de": ["gestern Abend", "gestern am Abend"], "fr": "hier soir",
        "ru": "вчера вечером", "zh": "昨天晚上", "ja": "昨日の夕方",
        "ko": "어제 저녁", "hi": "कल शाम", "id": "kemarin sore",
    },
    "today morning": {
        "de": "heute Morgen", "es": "esta mañana", "fr": "ce matin",
        "pt": "hoje de manhã", "ru": "сегодня утром", "zh": ["今天早上", "今早"],
        "ja": "今朝",
        "ko": "오늘 아침", "hi": "आज सुबह", "id": "pagi ini",
    },
    "this week": {
        "de": ["diese Woche", "in dieser Woche"], "es": "esta semana",
        "fr": "cette semaine", "pt": "esta semana",
        "ru": ["на этой неделе", "эта неделя"], "zh": ["本周", "这周"],
        "ja": "今週", "ko": "이번 주", "hi": "इस सप्ताह", "id": "minggu ini",
    },
    "last week": {
        "de": ["letzte Woche", "vorige Woche", "in der letzten Woche"],
        "es": "la semana pasada", "fr": "la semaine dernière",
        "pt": ["semana passada", "na última semana"],
        "ru": ["прошлая неделя", "на прошлой неделе"], "zh": ["上周", "上个星期"],
        "ja": "先週", "ko": ["지난주", "지난 주"],
        "hi": ["पिछला सप्ताह", "पिछले हफ़्ते", "पिछले हफ्ते"],
        "id": ["minggu lalu", "minggu yang lalu", "minggu kemarin"],
    },
    "last weekend": {
        "de": "letztes Wochenende", "es": "el fin de semana pasado",
        "fr": "le week-end dernier", "pt": "no fim de semana passado",
        "ru": "в прошлые выходные", "zh": "上周末", "ja": "先週末",
        "ko": "지난 주말", "hi": "पिछले सप्ताहांत", "id": "akhir pekan lalu",
    },
    "this month": {
        "de": "diesen Monat", "es": "este mes", "fr": "ce mois-ci", "pt": "este mês",
        "ru": "в этом месяце", "zh": "这个月", "ja": "今月", "ko": "이번 달",
        "hi": "इस महीने", "id": "bulan ini",
    },
    "last month": {
        "de": ["letzten Monat", "im letzten Monat"], "es": "el mes pasado",
        "fr": "le mois dernier", "pt": "mês passado",
        "ru": "в прошлом месяце", "zh": ["上个月", "上月"], "ja": "先月",
        "ko": "지난달", "hi": "पिछले महीने", "id": "bulan lalu",
    },
    "this year": {
        "de": "dieses Jahr", "es": "este año", "fr": "cette année", "pt": "este ano",
        "ru": "в этом году", "zh": "今年", "ja": "今年", "ko": "올해",
        "hi": "इस साल", "id": "tahun ini",
    },
    "last year": {
        "de": "letztes Jahr", "es": "el año pasado",
        "fr": ["l'année dernière", "l'an dernier"],
        "pt": "ano passado", "ru": "в прошлом году", "zh": "去年", "ja": "去年",
        "ko": "작년", "hi": "पिछले साल", "id": "tahun lalu",
    },
    "recently": {
        "en": "a few days ago",
        "de": [
            "kürzlich", "in letzter Zeit", "in den letzten Tagen",
            "vor ein paar Tagen",
        ],
        "es": ["recientemente", "hace unos días"],
        "fr": ["récemment", "il y a quelques jours"],
        "pt": ["recentemente", "há alguns dias"],
        "ru": ["недавно", "несколько дней назад"], "zh": ["最近", "几天前"],
        "ja": ["最近", "数日前"], "ko": ["최근", "며칠 전"],
        "hi": ["हाल ही में", "कुछ दिन पहले"],
        "id": ["baru-baru ini", "beberapa hari lalu"],
    },
    "last monday": {
        "de": ["letzten Montag", "am Montag", "Montag"], "es": "el lunes pasado",
        "fr": "lundi dernier", "pt": ["na última segunda-feira", "segunda passada"],
        "ru": "в прошлый понедельник", "zh": ["周一", "星期一"],
        "ja": ["月曜日", "この前の月曜日"], "ko": "지난 월요일", "hi": "पिछले सोमवार",
        "id": "senin lalu",
    },
    "last sunday": {
        "de": "letzten Sonntag", "es": "domingo", "fr": "dimanche", "pt": "domingo",
        "ru": "в прошлое воскресенье", "zh": "星期日", "ja": "日曜日",
        "ko": "일요일", "hi": "रविवार", "id": "hari minggu",
    },
    "3 days ago": {
        "de": "vor 3 Tagen", "es": "hace 3 días", "fr": "il y a 3 jours",
        "pt": ["há 3 dias", "3 dias atrás"], "ru": "3 дня назад",
        "zh": ["3天前", "3天之前"], "ja": "3日前", "ko": "3일 전",
        "hi": "3 दिन पहले", "id": "3 hari yang lalu",
    },
    "2 weeks ago": {
        "en": "two weeks ago", "de": "vor zwei Wochen", "es": "hace dos semanas",
        "fr": "il y a deux semaines", "pt": "há duas semanas",
        "ru": "две недели назад", "zh": "两周前", "ja": "二週間前", "ko": "두 주 전",
        "hi": "दो हफ्ते पहले", "id": "dua minggu lalu",
    },
    "10 days ago": {
        "en": "ten days ago", "de": "vor zehn Tagen", "es": "hace diez días",
        "fr": "il y a dix jours", "pt": "há dez dias", "ru": "десять дней назад",
        "zh": "十天前", "ja": "十日前", "ko": "열흘 전", "hi": "दस दिन पहले",
        "id": "sepuluh hari yang lalu",
    },
    "last 3 months": {
        "en": "last three months", "de": "die letzten drei Monate",
        "es": "los últimos tres meses", "fr": "les trois derniers mois",
        "pt": "nos últimos três meses", "ru": "последние три месяца",
        "zh": "近三个月", "ja": "過去三か月間", "ko": "지난 세 달 동안",
        "hi": "पिछले तीन महीनों में", "id": "tiga bulan terakhir",
    },
    "since 3 days ago": {
        "de": "seit 3 Tagen", "es": "desde hace 3 días", "fr": "depuis 3 jours",
    },
    "since march": {
        "de": "seit März", "es": "desde marzo", "fr": "depuis mars",
        "pt": "desde março", "ru": "с марта", "zh": "3月以来", "ja": "3月以降",
        "ko": "3월 이후", "hi": "मार्च से", "id": "sejak Maret",
    },
    "march": {
        "de": "letzten März", "es": "marzo pasado", "fr": "en mars dernier",
        "pt": "março passado", "zh": "3月份", "id": "bulan Maret lalu",
    },
    "between march and may": {
        "de": "zwischen März und Mai", "ru": "между мартом и маем",
        "ja": "3月から5月まで", "ko": "3월부터 5월까지",
    },
    "friday of last week": {
        "zh": ["上周五", "上个星期五", "上个礼拜五"],
        "ja": ["先週の金曜日", "先週金曜日"],
        "ko": ["지난주 금요일", "지난 주 금요일", "저번 주 금요일에"],
    },
    "since friday of last week": {
        "zh": "上周五以来", "ja": "先週の金曜日から", "ko": "지난주 금요일부터",
    },
    "between monday of last week and friday of last week": {
        "zh": "上周一到上周五", "ja": "先週の月曜日から先週の金曜日まで",
        "ko": "지난주 월요일부터 지난주 금요일까지",
    },
    # These month names are spelled as in English.
    "since april": {"de": "seit April", "id": "sejak April"},
    "until september 2026": {
        "de": "bis September 2026", "id": "sampai September 2026",
    },
    "between april and november": {
        "de": ["zwischen April und November", "von April bis November"],
        "id": "antara April dan November",
    },
    "1 weeks ago": {
        "en": "a week ago",

        "de": "vor einer Woche", "es": "hace una semana", "fr": "il y a une semaine",
        "pt": "há uma semana", "ru": "неделю назад", "zh": "一周前", "ja": "1週間前",
        "ko": "일주일 전", "hi": "एक हफ़्ते पहले", "id": "seminggu lalu",
    },
    "2 months ago": {
        "de": "vor 2 Monaten", "es": "hace 2 meses", "fr": "il y a 2 mois",
        "pt": "há 2 meses", "ru": "2 месяца назад", "zh": "2个月前",
        "ja": ["2か月前", "2ヶ月前"], "ko": "2개월 전", "hi": "2 महीने पहले",
        "id": "2 bulan lalu",
    },
    "5 years ago": {
        "de": "vor 5 Jahren", "es": "hace 5 años", "fr": "il y a 5 ans",
        "pt": "5 anos atrás", "ru": "5 лет назад", "zh": "5年前", "ja": "5年前",
        "ko": "5년 전", "hi": "5 साल पहले", "id": "5 tahun lalu",
    },
    "last 7 days": {
        "de": ["letzte 7 Tage", "in den letzten 7 Tagen"], "es": "los últimos 7 días",
        "fr": "les 7 derniers jours", "pt": "nos últimos 7 dias",
        "ru": ["последние 7 дней", "за последние 7 дней"],
        "zh": ["最近7天", "过去7天"], "ja": "過去7日間", "ko": "지난 7일 동안",
        "hi": "पिछले 7 दिनों में", "id": "7 hari terakhir",
    },
    "2026-12-03": {
        "de": ["3. Dezember 2026", "am 3. Dezember 2026", "03.12.2026", "3.12.26"],
        "es": "3 de diciembre de 2026", "fr": "le 3 décembre 2026",
        "pt": "3 de dezembro de 2026", "ru": ["3 декабря 2026", "03.12.2026"],
        "zh": "2026年12月3日", "ja": ["2026年12月3日", "２０２６年１２月３日"],
        "ko": "2026년 12월 3일", "hi": "3 दिसंबर 2026", "id": "3 Desember 2026",
    },
    "12/3": {
        "de": ["3. Dezember", "3.12."], "es": "el 3 de diciembre",
        "fr": "3 décembre", "pt": "3 de dezembro", "ru": "3 декабря",
        "zh": "12月3日", "ja": "12月3日", "ko": "12월 3일", "hi": "3 दिसंबर",
        "id": "3 Desember",
    },
    "march 2026": {
        "de": ["März 2026", "im März 2026"], "es": "marzo de 2026", "fr": "mars 2026",
        "pt": "março de 2026", "ru": ["март 2026", "в марте 2026 года"],
        "zh": "2026年3月", "ja": "2026年3月", "ko": "2026년 3월", "hi": "मार्च 2026",
        "id": "Maret 2026",
    },
    "october": {
        "de": "Oktober", "es": "octubre", "fr": "en octobre", "pt": "outubro",
        "ru": "в октябре", "zh": ["10月", "十月"], "ja": "10月", "ko": "10월",
        "hi": "अक्टूबर", "id": "bulan Oktober",
    },
    "summer": {
        "de": "im Sommer", "es": "el verano", "fr": "en été", "pt": "verão",
        "ru": "летом", "zh": "夏天", "ja": "夏", "ko": "여름", "hi": "गर्मियों में",
        "id": "musim panas",
    },
    "last winter": {
        "de": ["letzten Winter", "im letzten Winter"], "es": "el invierno pasado",
        "fr": "l'hiver dernier", "pt": "no inverno passado", "ru": "прошлой зимой",
        "zh": "去年冬天", "ja": "去年の冬", "ko": ["지난 겨울", "작년 겨울에"],
        "hi": "पिछली सर्दी", "id": ["musim dingin lalu", "musim dingin yang lalu"],
    },
    "last spring": {
        "de": "letztes Frühjahr", "es": "la primavera pasada",
        "fr": "le printemps dernier", "pt": "na primavera passada",
        "ru": "прошлой весной", "zh": "去年春天", "ja": "昨年の春", "ko": "지난 봄",
        "hi": "पिछले वसंत", "id": "musim semi lalu",
    },
    "between march and may": {
        "de": "zwischen März und Mai", "es": "entre marzo y mayo",
        "fr": "de mars à mai", "pt": "entre março e maio", "ru": "между мартом и маем",
        "zh": ["3月到5月", "3月到5月之间"], "ja": ["3月から5月まで", "3月から5月の間"],
        "ko": ["3월과 5월사이", "3월과 5월 사이", "3월부터 5월 까지"],
        "hi": "मार्च और मई के बीच", "id": "antara Maret dan Mei",
    },
    "christmas": {
        "de": ["Weihnachten", "an Weihnachten"], "es": "Navidad", "fr": "Noël",
        "pt": "no Natal", "ru": "рождество", "zh": "圣诞节", "ja": "クリスマス",
        "ko": "크리스마스", "hi": "क्रिसमस", "id": "Natal",
    },
    "since 2026-12-03": {
        "de": ["seit dem 3. Dezember 2026", "ab 03.12.2026", "seit 2026-12-03"],
        "es": "desde el 3 de diciembre de 2026", "fr": "depuis le 3 décembre 2026",
        "pt": "desde 3 de dezembro de 2026", "ru": "с 3 декабря 2026",
        "zh": "自2026年12月3日以来", "ja": "2026年12月3日から",
        "ko": "2026년 12월 3일부터", "hi": "3 दिसंबर 2026 से",
        "id": "sejak 3 Desember 2026",
    },
    "since last winter": {"de": "seit letztem Winter"},
    "since last monday": {
        "de": "seit Montag", "es": "desde el lunes", "fr": "depuis lundi",
        "pt": "desde segunda-feira", "ru": "с понедельника", "zh": "星期一以来",
        "ja": "月曜日から", "ko": "월요일부터", "hi": "सोमवार से", "id": "sejak senin",
    },
    "before last month": {
        "de": "vor dem letzten Monat", "es": "antes del mes pasado",
        "fr": "avant le mois dernier", "pt": "antes do mês passado",
        "ru": "до прошлого месяца", "zh": "上个月之前", "ja": "先月より前",
        "ko": "지난달 이전", "hi": "पिछले महीने से पहले", "id": "sebelum bulan lalu",
    },
    "after christmas": {
        "de": "nach Weihnachten", "es": "después de Navidad", "fr": "après Noël",
        "pt": "depois do Natal", "ru": "после рождества", "zh": "圣诞节之后",
        "ja": "クリスマスの後", "ko": "크리스마스 후", "hi": "क्रिसमस के बाद",
        "id": "setelah Natal",
    },
    "until yesterday": {
        "de": "bis gestern", "es": "hasta ayer", "fr": "jusqu'à hier",
        "pt": "até ontem", "ru": "по вчера", "zh": "直到昨天", "ja": "昨日まで",
        "ko": "어제까지", "hi": "कल तक", "id": "sampai kemarin",
    },
    "between 2026-12-01 and 2026-12-10": {
        "de": [
            "zwischen dem 1. Dezember 2026 und dem 10. Dezember 2026",
            "vom 01.12.2026 bis zum 10.12.2026",
            "von 2026-12-01 bis 2026-12-10",
        ],
        "es": "del 1 de diciembre de 2026 al 10 de diciembre de 2026",
        "fr": "entre le 1er décembre 2026 et le 10 décembre 2026",
        "pt": "entre 1 de dezembro de 2026 e 10 de dezembro de 2026",
        "ru": "с 1 декабря 2026 по 10 декабря 2026",
        "zh": "2026年12月1日到2026年12月10日",
        "ja": "2026年12月1日から2026年12月10日まで",
        "ko": "2026년 12월 1일부터 2026년 12월 10일까지",
        "hi": "1 दिसंबर 2026 से 10 दिसंबर 2026 तक",
        "id": "dari 1 Desember 2026 sampai 10 Desember 2026",
    },
}

CASES = [
    pytest.param(language, phrase, english, id=f"{language}-{english}-{i}")
    for english, by_language in PHRASES.items()
    for language, phrases in by_language.items()
    for i, phrase in enumerate([phrases] if isinstance(phrases, str) else phrases)
]


def day_start(day: date) -> float:
    return datetime.combine(day, datetime.min.time()).timestamp()


def same_range(got, expected):
    """Ranges that end "now" differ by the time between the two calls."""
    return all(
        g is e or (g is not None and e is not None and abs(g - e) < 5)
        for g, e in zip(got, expected)
    )


@pytest.mark.parametrize("language, phrase, english", CASES)
def test_phrase_means_the_same_as_in_english(language, phrase, english):
    expected = parse_time_expression(english)
    assert expected != (None, None), f"{english!r} is not a time expression"
    assert same_range(parse_time_expression(phrase), expected)


@pytest.mark.parametrize("language, phrase, english", CASES)
def test_phrase_has_one_meaning_across_languages(language, phrase, english):
    """The language is not known: two must not read a phrase differently."""
    from mcp_memory_service.utils.time_locales import LOCALES, to_english

    unchanged = to_english(phrase, [])
    meanings = {to_english(phrase, [code]) for code in LOCALES} - {unchanged}
    assert len(meanings) == 1


def test_every_dashboard_language_has_time_expressions():
    from mcp_memory_service.utils.time_locales import LOCALES

    assert {path.stem for path in I18N_DIR.glob("*.json")} == set(LOCALES)


@pytest.mark.parametrize("path", sorted(I18N_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_dashboard_time_labels_are_understood(path):
    """What the dashboard shows as a period can also be typed as one."""
    labels = json.loads(path.read_text(encoding="utf-8"))
    for key, english in {
        "search.filters.date.today": "today",
        "search.filters.date.yesterday": "yesterday",
        "search.filters.date.week": "this week",
        "search.filters.date.month": "this month",
        "analytics.period.week": "last week",
        "analytics.period.month": "last month",
    }.items():
        expected = parse_time_expression(english)
        assert parse_time_expression(labels[key]) == expected, key


@pytest.mark.parametrize(
    "query",
    [
        "gestern umgezogen",
        "was habe ich gestern gemacht",
        "seit dem Umzug",
        "vor dem Umbau",
        "hier wohnen wir",
        "几天",
        "depuis la migration",
        "3.12",
        "3.12!",
        "1.2.3",
        "31.02.2026",
        "after the meeting",
        "before we migrated",
        "since",
    ],
)
def test_other_text_is_not_a_period(query):
    assert parse_time_expression(query) == (None, None)


def test_a_day_the_month_does_not_have_leaves_the_month():
    """The same as "february 30, 2025" in English."""
    assert parse_time_expression("30. Februar 2025") == (
        parse_time_expression("february 2025")
    )


@pytest.mark.parametrize(
    "today, friday",
    [
        (date(2027, 1, 2), date(2026, 12, 25)),  # Saturday: yesterday was a Friday too
        (date(2027, 1, 1), date(2026, 12, 25)),  # Friday
        (date(2027, 1, 4), date(2027, 1, 1)),  # Monday
    ],
)
@pytest.mark.parametrize(
    "phrase", ["friday of last week", "上周五", "先週の金曜日", "지난주 금요일"]
)
def test_a_weekday_of_last_week_is_that_day(monkeypatch, phrase, today, friday):
    class Today(date):
        @classmethod
        def today(cls):
            return today

    monkeypatch.setattr(time_parser, "date", Today)
    start, end = parse_time_expression(phrase)
    assert start == day_start(friday)
    assert 0 < day_start(friday + timedelta(days=1)) - end < 0.01


def test_a_weekday_range_with_one_last_week_stays_the_whole_week():
    """"monday" alone is the latest one, so the two days are in different weeks."""
    assert parse_time_expression("between monday and friday of last week") == (
        parse_time_expression("last week")
    )


@pytest.mark.parametrize(
    "phrase, plain",
    [
        ("since 2026-12-03.", "since 2026-12-03"),
        ("after yesterday!", "after yesterday"),
        ("before 2026-12-03.", "before 2026-12-03"),
        ("until yesterday?", "until yesterday"),
        ("since march, ", "since march"),
        ("seit gestern.", "since yesterday"),
        ("昨日から。", "since yesterday"),
        ("vorgestern?!", "day before yesterday"),
        # The dot is part of the date here, "3.12" is none.
        ("seit dem 3.12.", "since 12/3"),
        ("seit dem 3.12.!", "since 12/3"),
        ("कल तक।", "until yesterday"),
    ],
)
def test_punctuation_at_the_end_changes_nothing(phrase, plain):
    expected = parse_time_expression(plain)
    assert expected != (None, None)
    assert parse_time_expression(phrase) == expected


def test_repeated_words_do_not_multiply_the_work():
    """"desde" is Spanish and Portuguese: trying both per word would take 2^n steps."""
    started = time.perf_counter()
    assert parse_time_expression("desde " * 80) == (None, None)
    assert time.perf_counter() - started < 2


class TestOpenRanges:
    """since/after/before/until used to return the named period itself."""

    DAY = date(2026, 12, 3)

    def test_since_starts_with_the_day_and_stays_open(self):
        assert parse_time_expression("since 2026-12-03") == (day_start(self.DAY), None)

    def test_after_starts_when_the_day_is_over(self):
        start, end = parse_time_expression("after 2026-12-03")
        assert end is None
        assert abs(start - day_start(self.DAY + timedelta(days=1))) < 0.01
        assert start > parse_time_expression("2026-12-03")[1]

    def test_before_ends_when_the_day_begins(self):
        start, end = parse_time_expression("before 2026-12-03")
        assert start is None
        assert 0 < day_start(self.DAY) - end < 0.01

    @pytest.mark.parametrize("word", ["until", "till"])
    def test_until_includes_the_day(self, word):
        assert parse_time_expression(f"{word} 2026-12-03") == (
            None,
            parse_time_expression("2026-12-03")[1],
        )

    def test_since_a_weekday(self):
        assert parse_time_expression("since monday") == (
            parse_time_expression("last monday")[0],
            None,
        )

    @pytest.mark.parametrize("day", ["december 30", "30 december", "the 30th of dec"])
    def test_a_day_without_a_year_is_that_day(self, day):
        """Alone, "december 30" is all of December, which would start a month early."""
        start, end = parse_time_expression("12/30")
        assert parse_time_expression(f"since {day}") == (start, None)
        assert parse_time_expression(f"until {day}") == (None, end)

    def test_a_sentence_keeps_its_period(self):
        """Milvus passes whole queries: "after" there does not belong to the time."""
        assert parse_time_expression("after the meeting yesterday") == (
            parse_time_expression("yesterday")
        )

    def test_search_text_in_recall_is_unchanged(self):
        """recall_memory reads sentences; they stay English and keep their period."""
        assert extract_time_expression("notes since march") == (
            "notes",
            parse_time_expression("march"),
        )
        assert extract_time_expression("gestern umgezogen")[1] == (None, None)


@pytest.mark.parametrize(
    "phrase, english",
    [
        ("Q4 2026", "4th quarter of 2026"),
        ("q1", "1st quarter"),
        ("4. Quartal 2026", "4th quarter of 2026"),
        ("past few days", "recently"),
        ("last few days", "recently"),
    ],
)
def test_common_short_forms(phrase, english):
    expected = parse_time_expression(english)
    assert expected != (None, None)
    assert same_range(parse_time_expression(phrase), expected)
