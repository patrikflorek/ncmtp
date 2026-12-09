"""Public-domain fairy-tale manifest, HTML/OCR story extraction, and ATU family tagging.

Implements Phase 2 (Section 4.1) ingestion for Session 4D:
- Verified Project Gutenberg HTML and Internet Archive public-domain SourceSpecs.
- Polite cached local downloads into gitignored data/raw/ (stdlib urllib only).
- Stdlib HTMLParser story extractor for Project Gutenberg anthologies.
- Plain-text / OCR story extractor for 19th-century scans (e.g., Dobšinský Slovak tales).
- Three-tier canonical tale_family_id assignment with optional CSV/JSON ATU crosswalk.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ncmtp.data.clean import (
    chunk_paragraphs,
    normalize_typography,
    strip_editorial_artifacts,
    strip_gutenberg_boilerplate,
    unwrap_paragraphs,
)
from ncmtp.data.dataset import StoryRecord, deduplicate_stories

_USER_AGENT = "ncmtp-corpus-builder/0.1 (public-domain research)"


@dataclass(frozen=True)
class SourceSpec:
    source_name: str
    source_ref: str
    kind: str  # "gutenberg_html" or "archive_txt"
    url: str
    region: str
    era: str
    source_license: str = "public_domain"
    source_language: str = "en"
    fallback_urls: tuple[str, ...] = ()
    heading_tags: tuple[str, ...] = ("h2", "h3")
    min_story_words: int = 45

    def cache_filename(self) -> str:
        ext = "html" if self.kind == "gutenberg_html" else "txt"
        return f"{self.source_name}.{ext}"


def _pg_source(
    source_name: str,
    ebook_id: int,
    *,
    region: str,
    era: str,
    heading_tags: tuple[str, ...] = ("h2", "h3"),
    min_story_words: int = 45,
) -> SourceSpec:
    return SourceSpec(
        source_name=source_name,
        source_ref=f"gutenberg:{ebook_id}",
        kind="gutenberg_html",
        url=f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}-images.html",
        fallback_urls=(
            f"https://www.gutenberg.org/files/{ebook_id}/{ebook_id}-h/{ebook_id}-h.htm",
            f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}.html",
        ),
        region=region,
        era=era,
        source_license="public_domain",
        source_language="en",
        heading_tags=heading_tags,
        min_story_words=min_story_words,
    )


# Curated Preset S public-domain manifest verified in PLAN.md Section 4.1.
PRESET_S_SOURCES: tuple[SourceSpec, ...] = (
    _pg_source("grimm_household_tales", 5314, region="europe", era="19th_century"),
    _pg_source("andersen_fairy_tales", 27200, region="europe", era="19th_century"),
    _pg_source("lang_blue_fairy", 503, region="global", era="traditional"),
    _pg_source("lang_red_fairy", 540, region="global", era="traditional"),
    _pg_source("lang_green_fairy", 7277, region="global", era="traditional"),
    _pg_source("lang_yellow_fairy", 640, region="global", era="traditional"),
    _pg_source("lang_pink_fairy", 5615, region="global", era="traditional"),
    _pg_source("lang_grey_fairy", 6746, region="global", era="traditional"),
    _pg_source("lang_violet_fairy", 641, region="global", era="traditional"),
    _pg_source("lang_crimson_fairy", 2435, region="global", era="traditional"),
    _pg_source("lang_brown_fairy", 3282, region="global", era="traditional"),
    _pg_source("lang_orange_fairy", 3027, region="global", era="traditional"),
    _pg_source("lang_olive_fairy", 27826, region="global", era="traditional"),
    _pg_source("lang_lilac_fairy", 28096, region="global", era="traditional"),
    _pg_source(
        "aesop_fables",
        21,
        region="mediterranean",
        era="ancient",
        min_story_words=25,
    ),
    _pg_source("jacobs_english_fairy", 7439, region="europe", era="traditional"),
    _pg_source("jacobs_more_english_fairy", 14241, region="europe", era="traditional"),
    _pg_source("jacobs_celtic_fairy", 7885, region="europe", era="traditional"),
    _pg_source("jacobs_more_celtic_fairy", 34453, region="europe", era="traditional"),
    _pg_source("jacobs_indian_fairy", 7128, region="south_asia", era="traditional"),
    _pg_source(
        "ozaki_japanese_fairy",
        4018,
        region="east_asia",
        era="traditional",
        heading_tags=("h2",),
    ),
    _pg_source("wilhelm_chinese_fairy", 29939, region="east_asia", era="traditional"),
    _pg_source(
        "asbjornsen_norwegian", 8653, region="northern_europe", era="traditional"
    ),
    _pg_source(
        "ransome_russian_tales", 16981, region="eastern_europe", era="traditional"
    ),
    _pg_source("lang_arabian_nights", 128, region="middle_east", era="medieval"),
    _pg_source("perrault_mother_goose", 17208, region="europe", era="17th_century"),
    _pg_source("nassau_west_african", 58900, region="west_africa", era="traditional"),
    _pg_source("mclaughlin_sioux", 341, region="north_america", era="traditional"),
    SourceSpec(
        source_name="dobsinsky_povesti_1_4",
        source_ref="archive:prostonrodniesl01dobgoog",
        kind="archive_txt",
        url="https://archive.org/download/prostonrodniesl01dobgoog/prostonrodniesl01dobgoog_djvu.txt",
        region="central_europe",
        era="19th_century",
        source_license="public_domain",
        source_language="sk",
        min_story_words=45,
    ),
)

_SOURCES_BY_NAME: dict[str, SourceSpec] = {s.source_name: s for s in PRESET_S_SOURCES}


def list_source_names() -> list[str]:
    """Return sorted source_name keys available in PRESET_S_SOURCES."""
    return sorted(_SOURCES_BY_NAME.keys())


def get_source_spec(source_name: str) -> SourceSpec:
    """Look up a verified Preset S SourceSpec by source_name."""
    if source_name not in _SOURCES_BY_NAME:
        raise KeyError(
            f"Unknown source_name {source_name!r}. Available: {list_source_names()}"
        )
    return _SOURCES_BY_NAME[source_name]


# High-overlap pan-European / global folktales normalized to canonical ATU / Perry IDs.
BUILTIN_ATU_CROSSWALK: dict[str, str] = {
    "cinderella": "atu_510a",
    "ashputtel": "atu_510a",
    "cinderella or the little glass slipper": "atu_510a",
    "popoluska": "atu_510a",
    "snow white": "atu_709",
    "snowdrop": "atu_709",
    "little snow white": "atu_709",
    "snow white and the seven dwarfs": "atu_709",
    "little red cap": "atu_333",
    "little red riding hood": "atu_333",
    "cervena ciapocka": "atu_333",
    "briar rose": "atu_410",
    "sleeping beauty": "atu_410",
    "sleeping beauty in the wood": "atu_410",
    "sipkova ruzenka": "atu_410",
    "wolf and the seven little kids": "atu_123",
    "wolf and the seven young kids": "atu_123",
    "kozliatka": "atu_123",
    "tom thumb": "atu_700",
    "thumbling": "atu_700",
    "janko hrasko": "atu_700",
    "seven ravens": "atu_451",
    "twelve brothers": "atu_451",
    "six swans": "atu_451",
    "traja zhavraneni bratia": "atu_451",
    "traja zhavraneli bratia": "atu_451",
    "frog king": "atu_440",
    "frog prince": "atu_440",
    "frog king or iron heinrich": "atu_440",
    "frog king or iron henry": "atu_440",
    "hansel and gretel": "atu_327a",
    "hansel and grethel": "atu_327a",
    "rapunzel": "atu_310",
    "rumpelstiltskin": "atu_500",
    "beauty and the beast": "atu_425c",
    "east o the sun and west o the moon": "atu_425a",
    "east of the sun and west of the moon": "atu_425a",
    "puss in boots": "atu_545b",
    "master cat": "atu_545b",
    "master cat or puss in boots": "atu_545b",
    "blue beard": "atu_312",
    "bluebeard": "atu_312",
    "emperor s new clothes": "atu_1620",
    "emperors new clothes": "atu_1620",
    "swineherd": "atu_900",
    "tinderbox": "atu_562",
    "tinder box": "atu_562",
    "fox and the crow": "perry_124",
    "momotaro": "atu_302",
    "momotaro or the son of a peach": "atu_302",
    "momotaro or the story of the son of a peach": "atu_302",
    "princess on the pea": "atu_704",
    "real princess": "atu_704",
    "how to tell a true princess": "atu_704",
    "fisherman and his wife": "atu_555",
    "bremen town musicians": "atu_130",
    "travelling musicians": "atu_130",
    "golden goose": "atu_571",
    "brave little tailor": "atu_1640",
    "valiant little tailor": "atu_1640",
    "goose girl": "atu_533",
    "three little pigs": "atu_124",
    "jack and the beanstalk": "atu_328a",
    "goldilocks and the three bears": "atu_171",
    "three bears": "atu_171",
}

_NON_STORY_TITLES: frozenset[str] = frozenset(
    {
        "contents",
        "table of contents",
        "preface",
        "introduction",
        "foreword",
        "illustrations",
        "list of illustrations",
        "notes",
        "author s notes",
        "authors notes",
        "editor s notes",
        "editors notes",
        "appendix",
        "glossary",
        "index",
        "bibliography",
        "end",
        "finis",
        "transcriber s note",
        "transcribers note",
        "footnotes",
        "dedication",
        "title page",
        "about this ebook",
        "obsah",
        "uvod",
        "predslov",
        "poznamky",
        "doslov",
        "slovenske povesti",
    }
)

_LEADING_NUM_RE = re.compile(
    r"^(?:(?:chapter|story|tale|fable|part|book|no\.?|khm)\s+)?(?:[ivxlcdm]+|\d+)[.):\-–—\s]+",
    re.IGNORECASE,
)
_LEADING_ARTICLE_RE = re.compile(
    r"^(?:the\s+story\s+of|story\s+of|the\s+tale\s+of|tale\s+of|rozpravka\s+o|the|a|an|o)\s+",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(r"^(?:[IVXLCDM]+|\d{1,3})\.\s+\S+")
_OCR_NOISE_CHARS_RE = re.compile(r"[$<>=&^\\{}~*+%]")
_ARCHIVE_ATTRIBUTION_RE = re.compile(
    r"^[.\s]*(?:Podal[ai]?|Rozpr[aá]val[ai]?|Zap[ií]sal[ai]?|\([S8]\s+obr[aá]zkom)"
)
_STANDALONE_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")


def _fold_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_title_key(title: str) -> str:
    """Normalize a tale title for ATU crosswalk lookup and non-story filtering."""
    cleaned = _fold_ascii(normalize_typography(title)).lower()
    cleaned = _LEADING_NUM_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned).strip()
    while True:
        updated = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def slugify(text: str, max_len: int = 48) -> str:
    """Create a deterministic ASCII lowercase slug."""
    folded = _fold_ascii(text).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", folded).strip("_")
    if not slug:
        return "untitled"
    return slug[:max_len].rstrip("_") or "untitled"


def _normalize_family_id(raw_id: str) -> str:
    val = _fold_ascii(raw_id).strip().lower()
    if not val:
        return ""
    if re.fullmatch(r"\d+[a-z*]*", val):
        return f"atu_{val}"
    val = re.sub(r"[^a-z0-9]+", "_", val).strip("_")
    return val


def load_atu_crosswalk(path: str | Path) -> dict[str, str]:
    """Load an external title -> tale_family_id crosswalk from CSV or JSON.

    Supports Hugging Face wheelofheaven/grimm-khm-index CSV/JSON columns
    (title_en + atu_type) as well as plain {title: tale_family_id} JSON objects.
    """
    in_path = Path(path)
    crosswalk: dict[str, str] = {}

    if in_path.suffix.lower() == ".json":
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for title, fam in payload.items():
                key = normalize_title_key(str(title))
                fam_id = _normalize_family_id(str(fam))
                if key and fam_id:
                    crosswalk[key] = fam_id
        elif isinstance(payload, list):
            for row in payload:
                if not isinstance(row, dict):
                    continue
                title = row.get("title_en") or row.get("title") or ""
                fam = row.get("tale_family_id") or row.get("atu_type") or ""
                key = normalize_title_key(str(title))
                fam_id = _normalize_family_id(str(fam))
                if key and fam_id:
                    crosswalk[key] = fam_id
        return crosswalk

    with in_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = row.get("title_en") or row.get("title") or ""
            fam = row.get("tale_family_id") or row.get("atu_type") or ""
            key = normalize_title_key(title)
            fam_id = _normalize_family_id(fam)
            if key and fam_id:
                crosswalk[key] = fam_id
    return crosswalk


def assign_tale_family_id(
    title: str,
    *,
    crosswalk: Mapping[str, str] | None = None,
) -> str:
    """Assign a canonical tale_family_id using external crosswalk, built-in ATU map, or slug."""
    key = normalize_title_key(title)
    if not key:
        return "title_untitled"
    if crosswalk and key in crosswalk:
        return _normalize_family_id(crosswalk[key]) or f"title_{slugify(key)}"
    if key in BUILTIN_ATU_CROSSWALK:
        return BUILTIN_ATU_CROSSWALK[key]
    return f"title_{slugify(key)}"


def _is_non_story_title(title: str) -> bool:
    key = normalize_title_key(title)
    return not key or key in _NON_STORY_TITLES


def fetch_source(
    spec: SourceSpec,
    cache_dir: str | Path = "data/raw",
    *,
    force: bool = False,
    timeout: float = 30.0,
) -> Path:
    """Download a public-domain SourceSpec once into cache_dir with fallback URLs."""
    dest_dir = Path(cache_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / spec.cache_filename()

    if dest_path.is_file() and not force:
        return dest_path

    urls = (spec.url, *spec.fallback_urls)
    last_err: Exception | None = None
    for url in urls:
        if not url.startswith(("https://", "http://")):
            raise ValueError(
                f"Refusing non-HTTP(S) URL for {spec.source_name!r}: {url!r}"
            )
        req = Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = resp.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last_err = exc
            continue

        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp_path.write_bytes(data)
        tmp_path.replace(dest_path)
        return dest_path

    raise RuntimeError(
        f"Failed to download {spec.source_name!r} from {urls}: {last_err}"
    ) from last_err


class _GutenbergHTMLParser(HTMLParser):
    """Minimal stdlib HTMLParser extracting (heading, paragraphs) sections from PG HTML."""

    _SKIP_TAGS: frozenset[str] = frozenset({"head", "script", "style", "sup", "nav"})
    _VOID_TAGS: frozenset[str] = frozenset(
        {
            "area",
            "base",
            "br",
            "col",
            "embed",
            "hr",
            "img",
            "input",
            "link",
            "meta",
            "param",
            "source",
            "track",
            "wbr",
        }
    )

    def __init__(self, heading_tags: tuple[str, ...]):
        super().__init__(convert_charrefs=True)
        self.heading_tags = {t.lower() for t in heading_tags}
        self.sections: list[tuple[str, list[str]]] = []

        self._skip_stack: list[str] = []
        self._in_heading = False
        self._in_para = False
        self._heading_buf: list[str] = []
        self._para_buf: list[str] = []
        self._current_title: str | None = None
        self._current_paras: list[str] = []

    def _flush_section(self) -> None:
        if self._current_title is not None:
            self.sections.append((self._current_title, self._current_paras))
        self._current_title = None
        self._current_paras = []

    def _should_skip_element(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> bool:
        if tag in self._SKIP_TAGS:
            return True
        attr_map = {k.lower(): (v or "").lower() for k, v in attrs}
        elem_id = attr_map.get("id", "")
        classes = set(attr_map.get("class", "").split())
        if elem_id in {"pg-header", "pg-footer", "pg-machine-header"}:
            return True
        return bool(
            classes
            & {
                "pg-boilerplate",
                "pgheader",
                "pgfooter",
                "toc",
                "pagenum",
                "fig",
            }
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if self._skip_stack:
            if low not in self._VOID_TAGS:
                self._skip_stack.append(low)
            return
        if self._should_skip_element(low, attrs):
            if low not in self._VOID_TAGS:
                self._skip_stack.append(low)
            return

        if low in self.heading_tags:
            self._flush_section()
            self._in_heading = True
            self._heading_buf = []
        elif low == "p":
            self._in_para = True
            self._para_buf = []
        elif low == "br" and self._in_para:
            self._para_buf.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if self._skip_stack:
            return
        if low == "br" and self._in_para:
            self._para_buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if self._skip_stack:
            if low in self._VOID_TAGS:
                return
            if low in self._skip_stack:
                while self._skip_stack:
                    if self._skip_stack.pop() == low:
                        break
            return

        if self._in_heading and low in self.heading_tags:
            self._in_heading = False
            title = " ".join("".join(self._heading_buf).split()).strip()
            self._current_title = title or None
            self._current_paras = []
        elif self._in_para and low == "p":
            self._in_para = False
            para = " ".join("".join(self._para_buf).split()).strip()
            if para and self._current_title is not None:
                self._current_paras.append(para)

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._in_heading:
            self._heading_buf.append(data)
        elif self._in_para:
            self._para_buf.append(data)

    def close(self) -> None:
        super().close()
        self._flush_section()


def _clean_story_paragraphs(
    raw_paragraphs: Sequence[str],
    *,
    min_story_words: int,
    min_words: int,
    target_words: int,
    max_words: int,
    hard_max_words: int,
) -> list[str]:
    cleaned_paras: list[str] = []
    for para in raw_paragraphs:
        text = normalize_typography(strip_editorial_artifacts(para))
        text = " ".join(text.split())
        if text:
            cleaned_paras.append(text)
    total_words = sum(len(p.split()) for p in cleaned_paras)
    if total_words < min_story_words:
        return []
    return chunk_paragraphs(
        cleaned_paras,
        min_words=min_words,
        target_words=target_words,
        max_words=max_words,
        hard_max_words=hard_max_words,
    )


def parse_gutenberg_html(
    html_text: str,
    spec: SourceSpec,
    *,
    crosswalk: Mapping[str, str] | None = None,
    min_words: int = 40,
    target_words: int = 75,
    max_words: int = 100,
    hard_max_words: int = 140,
) -> list[StoryRecord]:
    """Parse a Project Gutenberg HTML anthology into cleaned, chunked StoryRecords."""
    parser = _GutenbergHTMLParser(spec.heading_tags)
    parser.feed(html_text)
    parser.close()

    records: list[StoryRecord] = []
    story_idx = 0

    for raw_title, raw_paras in parser.sections:
        title = normalize_typography(strip_editorial_artifacts(raw_title))
        title = " ".join(title.split())
        if not title or _is_non_story_title(title):
            continue

        chunks = _clean_story_paragraphs(
            raw_paras,
            min_story_words=spec.min_story_words,
            min_words=min_words,
            target_words=target_words,
            max_words=max_words,
            hard_max_words=hard_max_words,
        )
        if not chunks:
            continue

        story_idx += 1
        rec = StoryRecord(
            story_id=f"{spec.source_name}_{story_idx:03d}_{slugify(title, max_len=36)}",
            tale_family_id=assign_tale_family_id(title, crosswalk=crosswalk),
            title=title,
            region=spec.region,
            era=spec.era,
            source_license=spec.source_license,
            source_name=spec.source_name,
            source_ref=spec.source_ref,
            source_language=spec.source_language,
            source_paragraphs=chunks,
        )
        rec.validate_metadata()
        records.append(rec)

    return records


def _is_ocr_noise_block(para: str) -> bool:
    """Detect short OCR printer fleurons, stray symbols, or standalone page numbers."""
    stripped = para.strip()
    if not stripped:
        return True
    if _STANDALONE_PAGE_NUM_RE.fullmatch(stripped):
        return True
    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) < 3:
        return True
    if _OCR_NOISE_CHARS_RE.search(stripped) and len(stripped) <= 40:
        return True
    valid_chars = sum(
        1 for ch in stripped if ch.isalpha() or ch.isspace() or ch in ".,!?:;'\"()-"
    )
    return (valid_chars / len(stripped)) < 0.70


def _is_archive_attribution_line(para: str) -> bool:
    """Return True for folklore source/narrator attribution or illustration markers."""
    stripped = para.strip()
    if not stripped or len(stripped) > 260:
        return False
    return bool(_ARCHIVE_ATTRIBUTION_RE.match(stripped))


def _is_archive_title_candidate(para: str) -> bool:
    """Return True if para looks like a short, non-noise title line before an attribution."""
    stripped = para.strip()
    words = stripped.split()
    if not (1 <= len(words) <= 12) or len(stripped) > 100:
        return False
    if _is_ocr_noise_block(stripped) or _is_archive_attribution_line(stripped):
        return False
    # Exclude dialogue quotes and mid-sentence fragments
    if stripped[0] in '",;' or stripped.endswith((",", ";")):
        return False
    return True


def _is_archive_heading(para: str, heading_pattern: re.Pattern[str] | None) -> bool:
    if heading_pattern is not None:
        return bool(heading_pattern.match(para))

    if _is_ocr_noise_block(para) or _OCR_NOISE_CHARS_RE.search(para):
        return False

    words = para.split()
    if not (1 <= len(words) <= 12):
        return False
    if len(para) > 100:
        return False

    if _NUMBERED_HEADING_RE.match(para) and not para.endswith(("?", "!", ",")):
        return True

    letters = [ch for ch in para if ch.isalpha()]
    if len(letters) < 3:
        return False
    upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    return upper_ratio >= 0.85 and not para.endswith((",", ";"))


def parse_archive_text(
    raw_text: str,
    spec: SourceSpec,
    *,
    crosswalk: Mapping[str, str] | None = None,
    heading_pattern: str | re.Pattern[str] | None = None,
    min_words: int = 40,
    target_words: int = 75,
    max_words: int = 100,
    hard_max_words: int = 140,
) -> list[StoryRecord]:
    """Parse a plain-text / Internet Archive OCR anthology into cleaned StoryRecords."""
    compiled_pat = (
        re.compile(heading_pattern)
        if isinstance(heading_pattern, str)
        else heading_pattern
    )

    cleaned = strip_gutenberg_boilerplate(raw_text)
    cleaned = strip_editorial_artifacts(cleaned)
    cleaned = normalize_typography(cleaned)
    paragraphs = unwrap_paragraphs(cleaned, dehyphenate_linebreaks=True)

    sections: list[tuple[str, list[str]]] = []
    current_title: str | None = None
    current_paras: list[str] = []

    idx = 0
    n_paras = len(paragraphs)
    while idx < n_paras:
        para = paragraphs[idx]
        next_para = paragraphs[idx + 1] if (idx + 1) < n_paras else ""

        # Attribution-anchored title detection (e.g. 19th-c. Dobšinský "Title." + "Podal ...")
        if (
            compiled_pat is None
            and _is_archive_title_candidate(para)
            and _is_archive_attribution_line(next_para)
        ):
            if current_title is not None:
                sections.append((current_title, current_paras))
            current_title = para.strip(" .:-(\"*'")
            current_paras = []
            idx += 1
            # Skip consecutive attribution / "(S obrázkom)" metadata lines
            while idx < n_paras and _is_archive_attribution_line(paragraphs[idx]):
                idx += 1
            continue

        if _is_archive_heading(para, compiled_pat):
            if current_title is not None:
                sections.append((current_title, current_paras))
            current_title = para.strip(" .:-")
            current_paras = []
        elif current_title is not None and not _is_ocr_noise_block(para):
            current_paras.append(para)
        idx += 1

    if current_title is not None:
        sections.append((current_title, current_paras))

    records: list[StoryRecord] = []
    story_idx = 0

    for title, raw_paras in sections:
        if not title or _is_non_story_title(title):
            continue
        chunks = _clean_story_paragraphs(
            raw_paras,
            min_story_words=spec.min_story_words,
            min_words=min_words,
            target_words=target_words,
            max_words=max_words,
            hard_max_words=hard_max_words,
        )
        if not chunks:
            continue

        story_idx += 1
        rec = StoryRecord(
            story_id=f"{spec.source_name}_{story_idx:03d}_{slugify(title, max_len=36)}",
            tale_family_id=assign_tale_family_id(title, crosswalk=crosswalk),
            title=title,
            region=spec.region,
            era=spec.era,
            source_license=spec.source_license,
            source_name=spec.source_name,
            source_ref=spec.source_ref,
            source_language=spec.source_language,
            source_paragraphs=chunks,
        )
        rec.validate_metadata()
        records.append(rec)

    return records


def parse_source_file(
    path: str | Path,
    spec: SourceSpec,
    *,
    crosswalk: Mapping[str, str] | None = None,
    min_words: int = 40,
    target_words: int = 75,
    max_words: int = 100,
    hard_max_words: int = 140,
) -> list[StoryRecord]:
    """Read a cached raw source file and dispatch to the matching HTML or text parser."""
    raw_text = Path(path).read_text(encoding="utf-8", errors="replace")
    if spec.kind == "gutenberg_html":
        return parse_gutenberg_html(
            raw_text,
            spec,
            crosswalk=crosswalk,
            min_words=min_words,
            target_words=target_words,
            max_words=max_words,
            hard_max_words=hard_max_words,
        )
    if spec.kind == "archive_txt":
        return parse_archive_text(
            raw_text,
            spec,
            crosswalk=crosswalk,
            min_words=min_words,
            target_words=target_words,
            max_words=max_words,
            hard_max_words=hard_max_words,
        )
    raise ValueError(
        f"Unsupported SourceSpec.kind {spec.kind!r}; expected 'gutenberg_html' or 'archive_txt'"
    )


@dataclass
class IngestStats:
    sources_processed: int = 0
    raw_stories: int = 0
    dedup_dropped: int = 0
    kept_stories: int = 0
    per_source_counts: dict[str, int] = field(default_factory=dict)


def ingest_sources(
    specs: Sequence[SourceSpec],
    cache_dir: str | Path = "data/raw",
    *,
    crosswalk: Mapping[str, str] | None = None,
    force_fetch: bool = False,
    deduplicate: bool = True,
    jaccard_threshold: float = 0.85,
    fetcher: Callable[[SourceSpec, str | Path, bool], Path] | None = None,
) -> tuple[list[StoryRecord], IngestStats]:
    """Fetch, parse, validate, and optionally deduplicate a sequence of SourceSpecs."""
    stats = IngestStats()
    all_records: list[StoryRecord] = []

    for spec in specs:
        if fetcher is not None:
            raw_path = fetcher(spec, cache_dir, force_fetch)
        else:
            raw_path = fetch_source(spec, cache_dir=cache_dir, force=force_fetch)

        recs = parse_source_file(raw_path, spec, crosswalk=crosswalk)
        stats.sources_processed += 1
        stats.per_source_counts[spec.source_name] = len(recs)
        all_records.extend(recs)

    stats.raw_stories = len(all_records)
    if deduplicate and all_records:
        kept, dropped_ids = deduplicate_stories(
            all_records,
            text_field="source",
            jaccard_threshold=jaccard_threshold,
        )
        stats.dedup_dropped = len(dropped_ids)
        stats.kept_stories = len(kept)
        return kept, stats

    stats.kept_stories = len(all_records)
    return all_records, stats
