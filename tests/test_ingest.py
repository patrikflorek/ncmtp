"""Offline unit tests for public-domain source manifest, HTML/OCR ingestion, and ATU tagging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ncmtp.data import (
    PRESET_S_SOURCES,
    SourceSpec,
    assign_tale_family_id,
    get_source_spec,
    ingest_sources,
    list_source_names,
    load_atu_crosswalk,
    parse_archive_text,
    parse_gutenberg_html,
    split_by_tale_family,
    verify_zero_family_leakage,
)


def test_preset_s_manifest_invariants_and_licensing():
    names = list_source_names()
    assert len(names) == len(PRESET_S_SOURCES)
    assert len(names) >= 25

    for spec in PRESET_S_SOURCES:
        assert spec.source_license == "public_domain"
        assert "zlatyfond" not in spec.url.lower()
        assert spec.kind in {"gutenberg_html", "archive_txt"}
        assert spec.url.startswith("https://")

    grimm = get_source_spec("grimm_household_tales")
    assert grimm.source_ref == "gutenberg:5314"
    assert grimm.source_language == "en"

    dobsinsky = get_source_spec("dobsinsky_povesti_1_4")
    assert dobsinsky.source_ref == "archive:prostonrodniesl01dobgoog"
    assert dobsinsky.source_language == "sk"
    assert dobsinsky.kind == "archive_txt"

    with pytest.raises(KeyError, match="Unknown source_name"):
        get_source_spec("nonexistent_book")


def test_atu_crosswalk_and_cross_language_family_isolation(tmp_path):
    # Cross-collection & cross-language variants map to identical ATU family IDs
    assert assign_tale_family_id("Ashputtel") == "atu_510a"
    assert assign_tale_family_id("Cinderella") == "atu_510a"
    assert assign_tale_family_id("Popoluška") == "atu_510a"
    assert assign_tale_family_id("The Wolf and the Seven Little Kids") == "atu_123"
    assert assign_tale_family_id("Kozliatka") == "atu_123"
    assert assign_tale_family_id("Tom Thumb") == "atu_700"
    assert assign_tale_family_id("12. Janko Hraško") == "atu_700"
    assert assign_tale_family_id("Traja zhavranení bratia") == "atu_451"
    assert assign_tale_family_id("The Seven Ravens") == "atu_451"

    # Unlisted tales normalize articles and punctuation deterministically
    assert (
        assign_tale_family_id("The Story of the Golden Bird")
        == assign_tale_family_id("Golden Bird")
        == "title_golden_bird"
    )

    # External CSV crosswalk (wheelofheaven/grimm-khm-index format)
    csv_path = tmp_path / "grimm_khm.csv"
    csv_path.write_text(
        "khm_no,title_en,atu_type\n"
        "KHM 57,The Golden Bird,550\n"
        "KHM 83,Hans in Luck,1415\n",
        encoding="utf-8",
    )
    csv_xwalk = load_atu_crosswalk(csv_path)
    assert assign_tale_family_id("The Golden Bird", crosswalk=csv_xwalk) == "atu_550"
    assert assign_tale_family_id("Hans in Luck", crosswalk=csv_xwalk) == "atu_1415"

    # External JSON dict crosswalk
    json_path = tmp_path / "custom_xwalk.json"
    json_path.write_text(
        json.dumps({"The Magic Ring": "atu_560"}),
        encoding="utf-8",
    )
    json_xwalk = load_atu_crosswalk(json_path)
    assert assign_tale_family_id("The Magic Ring", crosswalk=json_xwalk) == "atu_560"


def test_parse_gutenberg_html_extracts_clean_stories_and_skips_front_back_matter():
    sample_html = """<!DOCTYPE html>
    <html>
    <head><title>Sample Fairy Book</title><style>body { color: black; }</style></head>
    <body>
      <section id="pg-header"><h2>Project Gutenberg Header</h2><p>License text.</p></section>
      <h2>Contents</h2>
      <p>Ashputtel ... 1. The Golden Bird ... 2.</p>
      <h2>Preface</h2>
      <p>This book was compiled by editors in the nineteenth century with many notes and remarks
      about oral traditions across European villages and rural households.</p>

      <h2>I. Ashputtel</h2>
      <p>Once upon a time, the wife of a rich man fell very ill<sup><a href="#fn1">[1]</a></sup>
      and felt that her end was drawing near. She called her only daughter to her bedside and
      spoke gently about kindness and courage in the dark days ahead.</p>
      <p>“Dear child,” she said, “always be <i>good</i> and honest—and I will look down upon you
      from above.” [Illustration: The hazel tree] Soon after, the mother closed her eyes and
      passed peacefully away in the quiet winter morning.</p>

      <h2>Tiny Divider</h2>
      <p>Too short.</p>

      <h2>The Golden Bird</h2>
      <p>Long ago there lived a great king who had a wonderful garden behind his tall stone castle.
      In the middle of that garden stood an old tree that bore shining golden apples every autumn,
      and the king counted every single apple carefully before night fell over the hills.</p>

      <h2>Notes</h2>
      <p>Comparative folklore commentary explaining historical variants across Germany and France
      with bibliographic citations to nineteenth century manuscripts and archival catalogues.</p>
      <section id="pg-footer"><h2>End of Project Gutenberg</h2><p>Footer.</p></section>
    </body>
    </html>
    """
    spec = get_source_spec("grimm_household_tales")
    records = parse_gutenberg_html(
        sample_html, spec, min_words=20, target_words=60, max_words=90
    )

    assert len(records) == 2
    first, second = records

    assert first.title == "I. Ashputtel"
    assert first.tale_family_id == "atu_510a"
    assert first.source_ref == "gutenberg:5314"
    assert first.source_language == "en"
    assert first.story_id.startswith("grimm_household_tales_001_")
    joined_first = first.text("source")
    assert "[1]" not in joined_first
    assert "[Illustration" not in joined_first
    assert '"Dear child," she said' in joined_first
    assert "good and honest - and" in joined_first

    assert second.title == "The Golden Bird"
    assert second.tale_family_id == "title_golden_bird"


def test_parse_archive_text_extracts_slovak_dobsinsky_tales():
    sample_ocr = (
        "Google\n"
        "This is a digital copy of a book preserved for generations.\n"
        "Usage guidelines\n"
        "+ Make non-commercial use of the file.\n\n"
        "ÚVOD\n\n"
        "Tento úvod obsahuje poznámky o zbere ľudových povestí na Slovensku v devätnástom "
        "storočí a porovnáva rôzne nárečia z celého kraja.\n\n"
        "I. JANKO HRAŠKO\n\n"
        "Kde bolo, tam bolo, za siedmimi horami a siedmimi dolami žil raz jeden chudob-\n"
        "ný človek so svojou ženou. Nemali nijaké deti, nuž sa veľmi trápili a prosili, "
        "aby mali aspoň chlapčeka takého malého ako hrášok.\n\n"
        "Jedného dňa sa im naozaj narodil malý synček a dali mu meno Janko Hraško. "
        "Hoci bol drobný, mal bystrú hlavu, silné ruky a odvážne srdce, takže vedel "
        "pomôcť otcovi aj na poli.\n\n"
        "II. KOZLIATKA\n\n"
        "Bola raz jedna stará koza a tá mala sedem malých kozliatok, ktoré mala veľmi "
        "rada. Keď odchádzala do hory na pašu, vždy im prísne kázala, aby neotvárali "
        "dvere zlému vlkovi, ktorý má hrubý hlas a čierne laby. Kozliatka matke sľúbili, "
        "že budú opatrné a dobre zatvoria drevenú závoru.\n"
    )
    spec = get_source_spec("dobsinsky_povesti_1_4")
    records = parse_archive_text(
        sample_ocr,
        spec,
        min_words=20,
        target_words=60,
        max_words=90,
    )

    assert len(records) == 2
    janko, kozliatka = records
    assert janko.source_language == "sk"
    assert janko.source_ref == "archive:prostonrodniesl01dobgoog"
    assert janko.tale_family_id == "atu_700"
    assert "chudobný človek" in janko.text("source")

    assert kozliatka.tale_family_id == "atu_123"
    assert "sedem malých kozliatok" in kozliatka.text("source")


def test_parse_gutenberg_html_handles_void_tags_in_head_and_pg_header():
    """Regression test from live PG HTML5 fetch (Ozaki #4018 / Grimm #5314)."""
    html5 = """<!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="generator" content="Ebookmaker">
      <link rel="icon" href="cover.jpg">
      <style>body { color: black; }</style>
    </head>
    <body>
      <header class="pg-boilerplate pgheader" id="pg-header">
        <h2 id="pg-header-heading">The Project Gutenberg eBook of Japanese Fairy Tales</h2>
        <div id="pg-machine-header">
          <p><strong>Author</strong>: Yei Theodora Ozaki</p>
          <br>
          <p>Release date<br>May 1, 2003</p>
        </div>
      </header>
      <h3>TO<br>ELEANOR MARION-CRAWFORD.</h3>
      <p>I dedicate this book to you with warm gratitude and fond memories of those long summer days
      spent by the sea listening to traditional stories from old Japan and sharing tales together.</p>
      <h2>MOMOTARO, OR THE STORY OF THE SON OF A PEACH</h2>
      <p>Long, long ago there lived an old man and an old woman in a quiet mountain village in Japan.
      One morning the old woman went down to the river to wash clothes and saw a giant peach floating
      swiftly down the clear stream toward her feet.</p>
      <footer id="pg-footer" class="pg-boilerplate"><h2>THE FULL PROJECT GUTENBERG LICENSE</h2></footer>
    </body>
    </html>
    """
    spec = get_source_spec("ozaki_japanese_fairy")
    records = parse_gutenberg_html(
        html5, spec, min_words=20, target_words=60, max_words=90
    )
    assert len(records) == 1
    assert records[0].title == "MOMOTARO, OR THE STORY OF THE SON OF A PEACH"
    assert records[0].tale_family_id == "atu_302"
    assert "giant peach" in records[0].text("source")


def test_parse_archive_text_ignores_ocr_fleurons_and_detects_attribution_titles():
    """Regression test from live Dobšinský Internet Archive OCR scan."""
    sample_ocr = (
        "Google\n\n"
        "This is adigital copy of a book preserved for generations.\n\n"
        "About Google Book Scarch\n"
        "You can search through the full text on books.google.com\n\n"
        "SLOVENSKÉ POVESTI.\n\n"
        "Toto je úvodná strana knihy bez príbehu.\n\n"
        "-S<S$$B>Í\n\n"
        "Traja zhavranelí bratia.\n\n"
        "Podal Pavol Dobšinský z Gemerskej.\n\n"
        "(S obrázkom.)\n\n"
        "Mala raz jedna chudobná matka troch synov a jednu malú dcérku, ktorá vyrastala "
        "v tichom domčeku na kraji veľkej hory. Jedného dňa sa bratia premenili na čierne "
        "havrany a odleteli ďaleko za vysoké vrchy.\n\n"
        "12\n\n"
        "KEŠ&E>3\n\n"
        "Keď sestra vyrástla, vydala sa na dlhú cestu po šírom svete, aby našla svojich "
        "zakliatych bratov a vyslobodila ich zo zlého kúzla, ktoré ich držalo v zajatí.\n"
    )
    spec = get_source_spec("dobsinsky_povesti_1_4")
    records = parse_archive_text(
        sample_ocr, spec, min_words=20, target_words=60, max_words=90
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.title == "Traja zhavranelí bratia"
    assert rec.tale_family_id == "atu_451"
    body = rec.text("source")
    assert "Podal Pavol" not in body
    assert "(S obrázkom.)" not in body
    assert "KEŠ&E>3" not in body
    assert "Mala raz jedna chudobná matka" in body
    assert "vyslobodila ich zo zlého kúzla" in body


def test_ingest_sources_deduplicates_and_preserves_family_isolation(tmp_path):
    shared_story_body = (
        "Once upon a time a poor woodcutter lived near a tall dark forest with his two clever "
        "children. Every morning they walked along the clear river collecting sweet berries "
        "and dry branches to keep their small wooden cottage warm through the cold winter."
    )
    grimm_html = (
        f"<html><body><h2>Hansel and Gretel</h2><p>{shared_story_body}</p>"
        "<h2>Ashputtel</h2><p>Long ago a kind maiden tended a little hazel tree beside the stone "
        "wall of her quiet garden, and little white birds sang sweet songs to her each morning "
        "while her proud stepsisters danced in the royal palace.</p></body></html>"
    )
    lang_html = (
        f"<html><body><h2>Hansel and Grethel</h2><p>{shared_story_body}</p>"
        "<h2>Cinderella</h2><p>In a faraway kingdom a gentle girl sat by the warm hearth among "
        "the grey ashes until her fairy godmother arrived with a shining pumpkin carriage and "
        "two delicate glass slippers for the grand royal ball.</p></body></html>"
    )

    grimm_spec = SourceSpec(
        source_name="fixture_grimm",
        source_ref="gutenberg:5314",
        kind="gutenberg_html",
        url="https://example.invalid/grimm.html",
        region="europe",
        era="19th_century",
        min_story_words=25,
    )
    lang_spec = SourceSpec(
        source_name="fixture_lang",
        source_ref="gutenberg:503",
        kind="gutenberg_html",
        url="https://example.invalid/lang.html",
        region="global",
        era="traditional",
        min_story_words=25,
    )

    fixtures = {
        "fixture_grimm": grimm_html,
        "fixture_lang": lang_html,
    }

    def offline_fetcher(spec: SourceSpec, cache_dir: str | Path, force: bool) -> Path:
        out = Path(cache_dir) / spec.cache_filename()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(fixtures[spec.source_name], encoding="utf-8")
        return out

    records, stats = ingest_sources(
        [grimm_spec, lang_spec],
        cache_dir=tmp_path,
        deduplicate=True,
        fetcher=offline_fetcher,
    )

    # Identical Hansel & Gretel text was deduplicated; distinct Ashputtel & Cinderella variants both kept
    assert stats.sources_processed == 2
    assert stats.raw_stories == 4
    assert stats.dedup_dropped == 1
    assert stats.kept_stories == 3

    # Both Cinderella variants share atu_510a and stay isolated together when splitting
    cinderella_recs = [r for r in records if r.tale_family_id == "atu_510a"]
    assert len(cinderella_recs) == 2

    split = split_by_tale_family(records, val_ratio=0.0, test_ratio=0.3, seed=42)
    verify_zero_family_leakage(split.train, split.val, split.test)
