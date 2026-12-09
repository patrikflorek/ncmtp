---
agent: devin-local
session: notch-eggplant
created: 2026-12-05T13:59:21Z
---
# Toki Pona NCM: Concept-Communicating Evolutionary Agents Master Plan

A modular, hardware-agnostic, pair-programming roadmap for building a strict Toki Pona Next-Concept Model (NCM) and progressively evolving it into multi-channel, concept-communicating agents with a live Toki Pona wiretap, base preference optimization, resting-phase LoRA consolidation with frozen-base dreaming, and genetic LoRA mating.

## 0. Pair-Programming Workflow & Session Cadence

This project will be built **strictly pair-programming style**, one small, transparent step at a time so every concept, tensor shape, and design decision is completely clear before moving forward:

1. **Concept & Design First:** Before writing each module, briefly explain *what* it does, *why* it is structured this way, and any subtle math/engineering traps.
2. **One Focused Unit at a Time:** Implement one small, self-contained unit (typically a single file + its focused unit test) rather than batching large multi-file drops.
3. **Interactive Walkthrough & Verification:** Run the unit test / smoke check together, inspect outputs (e.g., token IDs, tensor shapes, decoded Toki Pona), and explain any non-obvious lines.
4. **Explicit Checkpoint Before Continuing:** Pause after each step for questions, experiments, or pivots before advancing to the next step.

### Pair-Programming Session Map & Current Status

- **[x] Session 1 (Repo & Upstream Bootstrap):** Scaffolded the `ncmtp` package (`pyproject.toml`, `src/ncmtp/`) and Colab setup notebook (`notebooks/00_colab_setup.ipynb`) pinning upstream `HazyResearch/ncm@af2cf6f` *(local `third_party/ncm/` is gitignored; PR #27 / PR #33 patches and the `utils/registry.py` hook are queued before Stage 1)*.
- **[x] Session 2 (Lexicon & Strict Pre-Tokenizer):** Built `configs/lexicon/v1.json` (`pu + ku suli + ku lili`), `src/ncmtp/tokenizer/tokipona_tokenizer.py` (word + 92 initial + 82 continuation syllables + symmetric quote spacing), Colab tokenizer playground, and 100% lossless round-trip tests (`tests/test_tokenizer.py`).
- **[x] Session 3 (Deterministic Validator — Baseline):** Built `src/ncmtp/tokenizer/validator.py` (phonotactics, degeneracy, and baseline grammar checks) with `tests/test_validator.py`.
- **[x] Session 3B (CFG Grammar Upgrade with `lark`):** Authored `configs/grammar/tokipona.lark` (plus Mermaid/PNG diagram in `docs/diagrams/`), integrated `lark` (`prose` mode) into `validator.py`, and calibrated split-dialogue/punctuation rules against the Session 4 pilot bake-off.
- **[x] Session 4 (Presets & Fairy-Tale Data Pipeline):** Built `configs/presets/{small,medium,large}.yaml` + `src/ncmtp/config.py`, `src/ncmtp/data/dataset.py`, `src/ncmtp/data/translate.py`, and `scripts/pilot_translate.py`; ran the 4-model pilot bake-off (5 tales / 15 paragraphs) and adopted the hybrid `gpt-6.1-terra` + `gpt-6-luna` strategy (`tests/test_{presets,dataset,translate}.py`).
- **[x] Session 4D (Full Public-Domain Corpus Ingestion, Modernization & Batch Translation Library):** Built `clean.py`, `ingest.py` (29 curated `PRESET_S_SOURCES` including Pavol Dobšinský's 1880–1883 Slovak tales; live HTML5/OCR parsing verified on Ozaki, Grimm, and Dobšinský), updated `StoryRecord` (`source_language`, `modern_english_paragraphs`), built `batch.py` (modernization + multi-round CFG-validated OpenAI Batch API driver), and built `shards.py` (`uint16` packer, `manifest.json`, `TokenShard` memmap reader) with full unit tests (`tests/test_{clean,ingest,batch,shards}.py`).
- **[ ] Session 4E — *Current / Next* (End-to-End Corpus Build CLI & Live Preset S Build):** Add on-disk JSON state persistence for `ParagraphBatchState` and active Batch job IDs in `batch.py`; build resumable `scripts/build_corpus.py` (`ingest`, `spot-check`, `modernize`, `translate`, `pack`, `verify`); run live `ingest` ($0) across all 29 Preset S sources, run the 3–5 tale modernization spot-check (including Slovak Dobšinský), submit OpenAI Batch modernization + multi-round translation jobs, and pack verified `data/shards/{train,val,test}.bin`.
- **[ ] Session 5 — *Planned* (AR Reference Baseline; overlap with Session 4E Batch wait):** Build and run a tiny smoke-test of the matched Toki Pona causal AR LM (`src/ncmtp/train/train_ar_baseline.py`) while OpenAI Batch jobs execute asynchronously, then train and evaluate on the packed Preset S shards to close the Phase 2 Gate.
- **[ ] Session 6+ — *Planned*:** Proceed phase-by-phase through Stage-1 VQ-VAE → Stage-2A Base NCM → Abstract Environment & Stage-2B Holistic Core → Concept Channel & Wiretap → Base Preference Optimization → Resting LoRA, Frozen-Base Dreaming & Genetic Mating.

---

## 1. System Vision & Pivot-Ready Architecture

This project builds a complete, modular stack for **Toki Pona Next-Concept Modeling (NCM)** culminating in **multi-channel, actuator-capable, concept-communicating agents** that self-improve via **resting-phase PEFT (LoRA)**, **frozen-base dreaming**, **preference optimization**, and **genetic LoRA mating**—while remaining **100% wiretappable into readable Toki Pona** at every layer.

### Core Architectural Invariants (Why Everything Stays Compatible)
1. **One permanently frozen Stage-1 Toki Pona VQ-VAE (`tokenizer.pt`):** Shared across all channels, all agents, and all evolutionary generations. Anchors every latent concept to Toki Pona and guarantees a permanent experimenter wiretap.
2. **Typed event-packet prefix interface from Day 1:** Every input chunk entering Stage 2 carries `(channel_id, source_id, time_id, concept_latents)` and runs with `query_level0: true`. Fairy tales, instruct dialogues, and multi-channel embodied environments all use the **exact same tensor contract**—zero weight-shape surgery when pivoting between phases.
3. **Upstream `HazyResearch/ncm` vendored cleanly as a dependency:** Upstream ships model/inference/eval code (`models/`, `tokenization/`, `utils/`) but **no training code** (issues `#2`, `#10`, `#30`). Keeping it isolated lets you build swappable project modules around it and pivot any layer (environment, PEFT strategy, sensor encoders, alignment loss) independently.

### Repository Layout (Implemented vs. Planned)

```text
ncmtp/
├── third_party/ncm/            # [gitignored / Colab bootstrap] Pinned HazyResearch/ncm@af2cf6f (apply PR #27 & #33 fixes)
├── configs/
│   ├── presets/                # [done] small.yaml (8-15GB), medium.yaml (16-24GB), large.yaml (40-80GB)
│   ├── lexicon/                # [done] v1.json (pu + ku suli + curated ku lili)
│   ├── grammar/                # [done] tokipona.lark (prose calibrated; canonical_action planned in Phase 5)
│   └── stages/                 # [planned] stage1_vqvae.yaml, stage2a_stories.yaml, stage2b_core.yaml, dpo.yaml, evolution.yaml
├── notebooks/
│   └── 00_colab_setup.ipynb    # [done] Hardware/precision detection, GitHub sync, pinned NCM clone, test runner
├── scripts/
│   ├── pilot_translate.py      # [done] 4-model pilot bake-off & tokipona.lark calibration runner
│   └── build_corpus.py         # [next: Session 4E] Resumable end-to-end Preset S/M/L corpus build CLI
├── docs/diagrams/              # [done] tokipona_grammar.mmd + rendered PNG
├── src/ncmtp/
│   ├── config.py               # [done] Hardware-agnostic preset loader & invariant checks
│   ├── tokenizer/              # [done] TokiPonaTokenizer + Lark CFG TokiPonaValidator
│   ├── data/                   # [done] dataset.py, clean.py, ingest.py, translate.py, batch.py, shards.py
│   ├── codec/                  # [planned] Stage-1 VQ-VAE training loop (k-means init, warmup-capped dead-code restarts)
│   ├── model/                  # [planned] Typed-packet NextConceptTransformer wrapper, actuator router, LoRALinear
│   ├── train/                  # [planned] AR reference LM trainer (Session 5), Stage-2A/2B trainer, DPO/KTO/GRPO trainer
│   ├── env/                    # [planned] Abstract EnvironmentAdapter, ChannelPacket, ActuatorCommand, round-trip verifier
│   ├── agents/                 # [planned] Multi-agent concept loop, resting-phase PEFT + frozen-base dreaming, GA LoRA mating
│   └── wiretap/                # [planned] Live concept-to-Toki-Pona decoder, trajectory visualizer, KL/grammar drift monitor
└── tests/                      # [done for Phases 1–2 data] 9 test suites covering tokenizer, validator, presets, data & shards
```

### Upstream Patches to Apply Before Stage 1 (After Cloning `HazyResearch/ncm`)
- `notebooks/00_colab_setup.ipynb` currently pins `HazyResearch/ncm` to commit `af2cf6f` (which already includes PR #20 EMA count init and `kmeans_init_level`). Before Stage-1 training, apply:
  - **PR #27 / Issue #16:** Fix `_restart_dead_codes` EMA scaling in `models/quant.py` (otherwise restarted codes stay oversized and die again) and cap restarts to early warmup steps.
  - **PR #33:** Guard all-pad prefix masks against SDPA NaNs in `models/common.py`.
  - **Registry hook:** Register `"tokipona": "ncmtp.tokenizer.tokipona_tokenizer.TokiPonaTokenizer"` in `utils/registry.py`.

---

## 2. Hardware-Agnostic Scale Presets

Design every script to read a single preset YAML so the exact same pipeline runs on a consumer GPU or scales seamlessly to cloud hardware.

| Parameter | Preset S (MVP / 8–12 GB VRAM) | Preset M (Recommended / 16–24 GB VRAM) | Preset L (High-Scale / 40–80 GB VRAM) |
|---|---|---|---|
| **Fairy-tale Train / Val / Test tokens** | 2.5M / 150k / 150k | 12M / 500k / 500k | 38M / 1M / 1M |
| **Fairy tales (avg ~2.5k TP tokens)** | ~1,000 / 60 / 60 | ~4,800 / 200 / 200 | ~15,200 / 400 / 400 |
| **Packet `context_length` ($L$)** | 64 *(or 128)* | 64 *(or 128)* | 128 *(or 256)* |
| **Hierarchy `manual_levels`** | `[1,4,8,12,16,24,32,44,56,64]` (10 lvl) | `[1,4,8,12,16,24,32,44,56,64]` or 12 lvl | `[1,8,16,24,32,40,52,64,76,92,108,128]` (12 lvl) |
| **Stage-1 VQ-VAE (`n_layers` / `embed_dim`)** | 4 / 256 | 6 / 384 | 6 / 384 |
| **Codebook `vqvae_vocab_size` per level** | 256 | 512 | 512–1,024 |
| **Stage-2 Generator (`n_layer` / `n_head` / `n_embd`)** | 6 / 6 / 384 (~15M) | 8–10 / 8 / 512 (~35–50M) | 12 / 12 / 768 (~85M) |
| **Multi-channel `prefix_len` ($P$)** | 256 | 512 | 512–1,024 |
| **Agent LoRA rank (`r`)** | 8 (~0.5–1 MB) | 16 (~1.5–3 MB) | 16–32 (~3–6 MB) |
| **Precision / Attention** | BF16 + SDPA / FlexAttention | BF16 + FlexAttention | BF16 + FlexAttention |

*Tip:* Choosing **`context_length = 64`** for Presets S & M lets one unified VQ-VAE handle both fairy-tale paragraphs (64 Toki Pona tokens ≈ 4–5 sentences) and environment sensory/action packets (2–4 sentences) with minimal padding waste.

---

## 3. Phase 1 — Strict Toki Pona Lexicon, Pre-Tokenizer & Validator

### 3.1 Versioned Lexicon Manifest (`configs/lexicon/v1.json`)
- Include **`pu` (120) + `ku suli` (~17) + curated `ku lili` / `nimi sin` (~20–35)** = **~155–175 allowed words**.
- Freeze the manifest version before Stage-1 training (any lexicon change requires retraining `tokenizer.pt`).

### 3.2 Lossless Word + Syllable Pre-Tokenizer (~340–370 tokens)
Subclass `tokenization.tokenizer.Tokenizer` (following `tokenization/sudoku_tokenizer.py`) implementing `encode`, `decode`, and `from_config`:
1. **Whole-word tokens (~155–175 IDs):** Every word in `v1.json`, decoded with a leading space (except at sequence start or after `\n` / opening quote).
2. **Proper-noun initial syllables (92 IDs):** Capitalized legal Toki Pona first syllables `(C)V(n)` excluding illegal `Ji`, `Ti`, `Wo`, `Wu` ($46 \times 2 = 92$). Decoded with a leading space.
3. **Proper-noun continuation syllables (82 IDs):** Lowercase `##CV` and `##CVn` ($41 \times 2 = 82$; no vowel-initial continuation because Toki Pona forbids hiatus). Decoded attached to the previous token with **no space**, preventing collisions with word tokens like `ma`, `li`, `la`, `pi`, `kon`, `lon`.
4. **Punctuation & formatting (~12 IDs):** `.`, `,`, `:`, `?`, `!`, `"`, `(`, `)`, `-`, `\n`. **No digit tokens**—normalize all numbers to Toki Pona words (`wan`, `tu`, `luka`, `mute`, `ale`).
5. **Special tokens (2 IDs):** `PAD` and `EOS`.

### 3.3 Deterministic Toki Pona Validator (`src/tokenizer/validator.py` + `lark` CFG)
Build this alongside the tokenizer—it is reused in **four places** (fairy-tale translation gate, environment action gate, frozen-base dream filter, and evolutionary wiretap fitness gate) as a **three-layer pipeline**:
1. **Phonotactic & lossless round-trip layer:** Every lowercase word is in `v1.json`; every capitalized word syllabifies cleanly into `[InitSyl] + [ContSyl]*` with no `ji/ti/wo/wu`, no `nn/nm`, and no vowel clusters; `decode(encode(text)) == normalize(text)` with zero `<unk>`.
2. **Sentence-level `lark` CFG syntax layer (`configs/grammar/tokipona.lark`):**
   - Models Toki Pona's **particle skeleton** (`la`, `en`, `li`, `o`, `e`, `pi`, `anu`, `taso`, `mi`/`sina`, punctuation/quotes) over flat modifier phrases (`head mod*`) so content words stay POS-flexible and parsing remains fast and unambiguous.
   - Enforces full clause structure: sole `mi`/`sina` vs. modified/compound subjects (including after `la`), required `li` on 3rd-person subjects, `en` restricted to subjects, `e` restricted to predicates, `pi` requiring a preceding head and ≥2 modifier words, valid `la o` and vocative/imperative `o`, `anu` / `anu seme`, and balanced `"..."` / `te ... to` / parentheses.
   - Supports **two grammar modes**:
     - **`prose` mode** (Phases 2, 4, 6, 7, 8): Full Toki Pona clauses, `la` chains, quoted dialogue, and explicit rules for legitimate literary/dialogue fragments (short exclamations, greetings, standalone vocatives).
     - **`canonical_action` mode** (Phase 5): Strict unambiguous sub-grammar for physical `ACTUATOR` commands that returns a structured parse tree directly.
   - Surfaces pinpointed `lark` error positions and expected tokens for automated repair loops.
3. **Degeneracy layer:** Rejects untranslated digits/foreign tokens, empty clauses, and degenerate consecutive n-gram repetition loops.

---

## 4. Phase 2 — World Fairy-Tale Dataset & Reference AR Evaluator

### 4.1 Source Collection & Preprocessing (Ancient to Modern — Session 4D)
- **Strict Public-Domain & Licensing Policy:** Only ingest verified public-domain or permissively open-licensed (e.g., CC0 / CC-BY) source texts with clean provenance. Do **not** scrape sites with NoDerivatives (ND) terms or restrictive database-extraction clauses (specifically, do **not** scrape `zlatyfond.sme.sk`, whose digitized editions carry CC BY-NC-ND 2.5 and Petit Press EU database-extraction restrictions).
- **Curated Preset S Public-Domain Source Manifest (~1,200–1,400 tales, ~2.8M–3.5M TP tokens after dedup):**

| Collection | Verified Source / PG eBook ID(s) | Approx. Tales | Region / Era | Notes |
|---|---|---|---|---|
| **Brothers Grimm — *Household Tales*** (Margaret Hunt, complete) | PG `#5314` *(avoid abridged `#2591`)* | ~210 | Europe / 19th c. | Pair with CC0 `wheelofheaven/grimm-khm-index` (HF) for canonical ATU `tale_family_id` numbers. |
| **Hans Christian Andersen — *Fairy Tales*** (complete compilation) | PG `#27200` *(avoid 18-tale `#1597`)* | ~124 | Europe / 19th c. | Rich interior monologue & emotion (strong foundation for later `HEART_FEEL` / `HEAD_THINK` registers). |
| **Andrew Lang's 12 "Coloured" Fairy Books** | PG `#503`, `#540`, `#7277`, `#640`, `#5615`, `#6746`, `#641`, `#2435`, `#3282`, `#3027`, `#27826`, `#28096` *(index: `#30580`)* | ~400+ | Global / Traditional | Core multicultural backbone; tag overlapping Grimm/Andersen/Perrault reprints with shared `tale_family_id`s and deduplicate. |
| **Aesop — *Three Hundred Aesop's Fables*** (Townsend) | PG `#21` | ~300 | Mediterranean / Ancient | Short (1–3 packets), crisp cause-and-effect + morals. |
| **Joseph Jacobs — English, Celtic & Indian Fairy Tales** | PG `#7439`, `#14241`, `#7885`, `#34453`, `#7128` | ~150 | British/Celtic & South Asia / Traditional | Punchy oral style; `#7128` brings in *Jataka* / *Panchatantra* fables cleanly. |
| **Ozaki — *Japanese Fairy Tales*** & **Wilhelm — *Chinese Fairy Book*** | PG `#4018`, `#29939` | ~95 | East Asia / Traditional | 6th-grade reading ease, concrete imagery. |
| **Asbjørnsen & Moe — *East o' the Sun and West o' the Moon*** | PG `#8653` *(or `#30973`)* | ~20–35 | Northern Europe / Traditional | Iconic Norwegian animal & quest folklore. |
| **Arthur Ransome — *Old Peter's Russian Tales*** | PG `#16981` | 21 | Eastern Europe / Traditional | Clean storytelling prose (prefer over Ralston `#22373`, which mixes academic essays into stories). |
| **Pavol Dobšinský — *Prostonárodné slovenské povesti*** (1880–1883 original PD editions) | Internet Archive `prostonrodniesl01dobgoog` (Vols. 1–4 & 5–8; `source_language="sk"`) | ~30–90 | Central Europe (Slovakia) / 19th c. | Original PD scans (author died 1885; **not** `zlatyfond.sme.sk`). Central Slavic diversity + native-Slovak semantic QA in Val/Gold Test; tag shared European variants (e.g., *Kozliatka* `ATU 123`, *Traja zhavranení bratia* `ATU 451`, *Janko Hraško* `ATU 700`). |
| **Andrew Lang — *The Arabian Nights Entertainments*** | PG `#128` | ~30+ | Middle East / Medieval | Clean narrative adaptation without dense Victorian footnotes. |
| **Perrault — *The Tales of Mother Goose*** | PG `#17208` | ~8 | Europe / 17th c. | Canonical French tales; share ATU `tale_family_id`s with Grimm/Lang. |
| **Nassau — *Where Animals Talk*** & **McLaughlin — *Myths and Legends of the Sioux*** | PG `#58900`, `#341` | ~70+ | West Africa & North America / Traditional | Broadens non-European animal/trickster motifs. |

- *Optional eval companion & Preset M/L scaling:* `FairytaleQA` (`uci-edu/FairytaleQAData`, 278 pre-cleaned PG tales + 10.5k comprehension QA pairs) can be kept as an auxiliary Stage-2B evaluation/QA reference (watch for lowercased HF mirrors); for Preset M/L, append additional PG regional folklore volumes and CC-BY modern children's stories (e.g., StoryWeaver).
- **Ingestion & metadata rules:**
  - Prefer **Project Gutenberg HTML** (`pg<id>-images.html` / `.htm`) over raw `.txt` so `<h2>`/`<h3>` headings yield reliable story boundaries. Avoid unsegmented HF text dumps (e.g., `KyiThinNu/FairyTales`, `vicclab/fairy_tales`), heavy phonetic dialect/verse-only books, and footnote-heavy scholarly folklore editions.
  - Tag every story with `(story_id, tale_family_id, region, era, source_license, source_language)` (extending `StoryRecord` in `src/ncmtp/data/dataset.py` with `source_language: str = "en"` and `modern_english_paragraphs: list[str]`) so variants of the same folktale across collections/languages share one `tale_family_id`.
- **Deterministic cleaning & chunking (pure Python, $0 API cost):**
  - Strip Gutenberg/Archive boilerplate headers/footers, tables of contents, footnotes, `[Illustration]` tags, and unwrap hard line breaks into true paragraphs; normalize curly quotes, em-dashes, and ellipses to ASCII.
  - Normalize paragraph length (~40–100 English words / 2–5 sentences) on sentence boundaries so translated paragraphs align with Stage-1 VQ-VAE `context_length = 64` packets and avoid expensive long-paragraph repair retries.
  - Optional deterministic per-story proper-noun pre-tokiponization map (e.g., `Momotaro -> Momotalo`, Slovak diacritics/clusters adapted to legal Toki Pona syllables) to guarantee consistent, phonotactically legal character names across long stories.
- **English modernization / unification pass (`modern_english_paragraphs`) for a future `TP ↔ EN` bridge:**
  - Preserve raw public-domain `source_paragraphs` for provenance, and add a paragraph-aligned `modern_english_paragraphs` field rewritten into clear, natural contemporary English before Toki Pona translation (via cheap `gpt-6-luna` / `gpt-5.4-nano` Batch pass, **~$1–$2** for all ~1,000+ Preset S tales; verified with a tiny 3–5 tale faithfulness spot-check rather than a full bake-off).
  - **Triple benefit:** (1) Resolves archaic 18th/19th-century English idioms (*"quoth he"*, *"prithee"*, *"betook himself"*) before Toki Pona translation, improving `gpt-6-luna` accuracy; (2) cleanly bridges non-English public-domain sources like 19th-century Slovak Dobšinský tales (also smoothing historical Internet Archive OCR typos) into the exact same static-cached English→Toki Pona translation prompt with zero cache fragmentation; and (3) ensures a future **Toki Pona ↔ English** translator/wiretap module trained on our bilingual corpus speaks natural modern English rather than Victorian prose.
  - *Future `TP ↔ EN` training mix note:* Because fairy tales lean toward narrative register, combine `modern_english_paragraphs ↔ toki_pona_paragraphs` with **ConlangBench's 73,679 everyday TP↔EN pairs** (`jjhsnail0822/ConlangBench`) and our **Phase 5 environment/instruct templates** when training a general-purpose `TP ↔ EN` bridge.

### 4.2 Guided Translation & Verification Pipeline (`src/ncmtp/data/translate.py`)
1. **Prompt design:** Provide the translator LLM with a **100% static** system prompt (`build_system_prompt()`, ~1.3k tokens to activate automatic prompt caching) containing the exact `v1.json` word list, a canonical fairy-tale concept glossary (*king* → `jan lawa suli`, *dragon* → `akesi suli seli`, *forest* → `ma kasi suli`, etc.), explicit Toki Pona grammar rules, tokiponization rules for character/place names, and 5 validator-checked human Toki Pona exemplars.
2. **Validator gate + auto-repair loop:** Run every translated paragraph through `validator.py` (`prose` CFG mode). On failure, feed the exact invalid words and `lark` CFG syntax diagnostics (location + expected tokens) back to the translator for up to 2–3 repair retries; discard paragraphs that still fail. Calibrate `configs/grammar/tokipona.lark` on the initial pilot batch so real structural errors are caught without over-rejecting natural fairy-tale dialogue or idioms.
3. **Semantic spot-check:** Back-translate a random 2–5% sample into English (`back_translate()`) and score semantic similarity (catches valid-syntax Toki Pona gibberish).
4. **Deduplication, Pre-Translation Family Split & Gold Review:** Deduplicate near-identical source tales after ingestion/modernization and split strictly by `tale_family_id` into Train / Val / Test **before** Toki Pona translation so Val / Test / Gold can be routed to `gpt-6.1-terra` and Train to `gpt-6-luna` (Section 4.2.1). Run a second post-translation dedup check within splits, pack verified `uint16` shards via `shards.py`, and manually review/edit ~20–50 Test tales to form a **gold human-checked evaluation set**.

#### 4.2.1 Translator Model Selection & Pilot Bake-Off Decision (Dec 2026)
- **Research & constraints that framed the bake-off:**
  - *ConlangBench (arXiv:2608.03505)* evaluated 12 LLMs across 21 conlangs (74,679 Toki Pona pairs), showing proprietary frontier models (`gpt-5.5`, `gemini-3-flash-preview`) score higher on Toki Pona generation (`52.1` chrF++) than understanding (`34.5` chrF++) and benefit significantly from explicit in-context vocabulary; community evals on `sona.pona.la` likewise warn that unguarded chatbots frequently hallucinate vocabulary and misuse particles (`li`, `pi`, `la`).
  - Prototyping uses an OpenAI API credit with a soft **$10–$20** budget. Because `gpt-4.1-mini` and `gpt-5-mini` are deprecated, we benchmarked active OpenAI cached-input tiers (`gpt-6-luna`, `gpt-5.4-mini`, `gpt-6.1-terra`) against ConlangBench's `gpt-5.5` ceiling reference using `scripts/pilot_translate.py` on **5 public-domain tales (15 paragraphs)** spanning Aesop, Grimm, Andersen, Panchatantra, and Japanese folktales (`reasoning_effort="low"`, `max_retries=2`, neutral `gpt-5.4-mini` back-translation spot-checks; total bake-off spend ~$0.46).

| Model | 1st-Pass CFG | Post-Repair | Dropped | TP Tokens | Completion Tok | Cache Hit | Pilot Spend | Est. Preset S (2.5M tok, Batch 50%) | Wall Time |
|---|---|---|---|---|---|---|---|---|---|
| **`gpt-6.1-terra`** | **86.7%** (13/15) | **100.0%** (15/15) | **0** | **971** | **1,595** | 86.4% | `$0.0138` | **`$17.77`** | **74.0s** |
| **`gpt-6-luna`** | 53.3% (8/15) | 93.3% (14/15) | 1 | 767 | 8,453 | **87.8%** | **`$0.0052`** | **`$8.47`** | 167.6s |
| **`gpt-5.5`** *(ConlangBench ref)* | 80.0% (12/15) | **100.0%** (15/15) | **0** | 873 | 6,973 | 0.0% | `$0.3711` | `$531.36` | 161.7s |
| **`gpt-5.4-mini`** | 46.7% (7/15) | 86.7% (13/15) | 2 | 658 | 6,728 | 38.4% | `$0.0540` | `$102.60` | 70.5s |

- **Empirical findings:**
  1. **`gpt-6.1-terra`** beat `gpt-5.5` on first-pass validity (86.7% vs. 80.0%) with 100% post-repair, 27× lower cost, 2.2× faster latency (minimal reasoning overhead + 86.4% prompt cache hit), and the richest idiomatic Toki Pona prose.
  2. **`gpt-6-luna`** hit 87.8% prompt caching and 93.3% post-repair at `$8.47` Batch projected for all 2.5M Preset S tokens — with slightly simpler phrasing and a single drop caused only by a comma before `tawa ni:`.
  3. **`gpt-5.4-mini`** (lowest accuracy + lexical hallucinations such as `kijetesantakalu` for "monkey" and `mulapisu` for "millet cakes") and **`gpt-5.5`** (`$531` Batch projected, 0% cache hit) were ruled out for bulk generation.
  4. **Grammar calibration finding (completed):** Across all four models, the #1 rejection cause was natural fairy-tale **split-dialogue punctuation** (`"..." <attribution>, "..."`) and pause commas before `li` / `tan ni:` / `tawa ni:`, whereas genuine errors (`sina li`, single-word `pi`, illegal `r`/`wo` syllables in `Momotaro`/`Momotawo`) were cleanly caught and auto-repaired. Calibrated `configs/grammar/tokipona.lark` and tightened comma/tokiponization rules in `build_system_prompt()` — offline replay of the pilot failures raised `gpt-6-luna` post-repair rate from **93.3% → 100.0%** (0 drops; 1st-pass 53.3% → 66.7%) and `gpt-5.5` 1st-pass to **100.0%** while keeping every real grammar/phonotactic error rejected.
- **Adopted Strategy (Option A — Hybrid OpenAI, with clean upgrade & scaling paths):**
  - **Preset S Prototyping (~$8–$10 Batch; soft cap $20):** Translate **Val / Test / Gold** splits (plus core benchmark tales) with **`gpt-6.1-terra`** (100% post-repair, highest literary quality) and bulk **Train** tales with **`gpt-6-luna`** via OpenAI Batch API (50% off + ~87% static prompt cache hit). Because the $20 soft budget also covers pure **`gpt-6.1-terra`** Batch (~$15–$18 after `tokipona.lark` calibration), we retain the option to upgrade Train to `gpt-6.1-terra` if downstream AR/VQ-VAE metrics benefit.
  - **Preset M / L Scaling Path (Zero API Cost):** Keep `TranslatorClient` provider-agnostic so open-weight ConlangBench adapters (e.g., `jjhsnail0822/ConlangBench-Qwen3.5-9B` LoRA run on Colab GPU) can be swapped in behind the same `TokiPonaValidator` auto-repair gate for 12M–38M token corpora.

#### 4.2.2 Resumable Corpus Build CLI & Batch State Persistence (`scripts/build_corpus.py` — Session 4E)
- **Resumable stage subcommands:** Orchestrate the full `src/ncmtp/data/` stack as independent, restartable CLI stages under a working directory (e.g., `data/build/`):
  1. `ingest`: Download and parse all 29 `PRESET_S_SOURCES` ($0 API cost), build per-story proper-noun maps, deduplicate source tales, and print real per-collection story/word/family counts.
  2. `spot-check`: Run synchronous `modernize_story()` on 3–5 representative tales (including 1–2 Slovak Dobšinský tales) to confirm modernization faithfulness before bulk spend.
  3. `modernize`: Submit/poll/apply OpenAI Batch API modernization (`gpt-6-luna`), then perform the pre-translation `split_by_tale_family()` into Train / Val / Test.
  4. `translate`: Submit/poll/validate multi-round Batch API Toki Pona translation + CFG auto-repair (routing Val/Test to `gpt-6.1-terra` and Train to `gpt-6-luna`), persisting `ParagraphBatchState` and active OpenAI batch job IDs to JSON on disk so multi-hour rounds survive disconnects, plus optional 2–5% `back_translate()` spot-checks.
  5. `pack` & `verify`: Run post-translation within-split dedup, `pack_splits()` into `data/shards/{train,val,test}.bin` + `manifest.json`, and `verify_shards(check_sha256=True, check_roundtrip=True)`.
- **Async overlap with Session 5:** Once `modernize` / `translate` Batch jobs are submitted, build and smoke-test Session 5's AR LM in parallel while OpenAI processes the batches, then run the full Val/Test AR training as soon as `pack` completes.

### 4.3 Train the Matched Reference AR LM (`src/ncmtp/train/train_ar_baseline.py`)
- Upstream `evaluate.py` uses `gpt2-large` for Gen. PPL, which **cannot score Toki Pona**.
- Train a small standard causal Transformer LM (same parameter budget as Preset S/M Generator, same strict ~350-token tokenizer, exact same Train/Val/Test split).
- This reference AR model serves as both:
  1. Your **Gen. PPL judge** for all Stage-2 NCM samples, and
  2. Your **quality & wall-clock latency baseline** (AR vs. NCM).

---

## 5. Phase 3 — Stage-1 Frozen Multiscale Concept Codec (`tokenizer.pt`)

### 5.1 Pre-Freeze Domain Coverage Rule
Because changing `tokenizer.pt` invalidates every downstream Stage-2 checkpoint:
- Before freezing your final `tokenizer.pt`, draft your canonical Toki Pona sensory, interoceptive/affective, thought, and action templates (Section 7.1 — covering embodied organ registers such as `EYE_SEE`, `HAND_TOUCH`, `HEART_FEEL`, `HEAD_THINK`, `HAND_ACT`, `LEG_KICK`) and **mix ~10–20% environment-style Toki Pona passages alongside your fairy tales** in Stage-1 training (or confirm >97% reconstruction on held-out environment text before freezing).

### 5.2 Stage-1 Training Recipe (`src/codec/train_vqvae.py`)
Grounded in `HazyResearch/ncm` (`models/vqvae.py`, `models/quant.py`) and `janlu89/ncm-12gb` findings:
- **Architecture:** `MultiscaleResidualVectorQuantizer`, `use_qk_norm: true`, `pre_quant_groupnorm: 8`, `quant_resi: {enabled: true, ratio: 0.5}`, `dropout: 0.25–0.3`, `aux.fine_drop: {prob: 0.5–0.65, min_keep: 1}` (strong nested dropout forces mid-levels `0..4` to hold clear propositional meaning for inter-agent communication).
- **K-means codebook initialization:** Encode an initial buffer of real training windows through the untrained encoder and initialize every level's codebook via k-means before gradient steps (dramatically improves downstream Gen. PPL vs. random init).
- **Dead-code restarts:** Use the PR #27 EMA fix and restrict dead-code restarts to the **first ~10–20% warmup steps only** (late restarts destabilize codebooks).
- **Random-offset windowing & multi-epoch exposure:** Train for 20–50 epochs with random starting offsets in stories so EMA codebooks stabilize without collapsing.

### 5.3 Stage-1 Go/No-Go Gate (Before Freezing `tokenizer.pt`)
- Held-out token reconstruction accuracy **≥ 97%** on both Val fairy tales and Val environment templates.
- Healthy codebook utilization across all levels (no collapsed levels; check per-level perplexity).
- Manual inspection via `VQVAE.reconstruct_multiscales()`: mid-level decodings (levels `0..3` / `0..4`) must preserve core semantic actors and actions in readable Toki Pona.
- Once passed, **freeze `tokenizer.pt` permanently**.

---

## 6. Phase 4 — Stage-2A Base Toki Pona NCM (Pivot-Ready Packet Core)

### 6.1 Typed-Packet Wrapper Around `NextConceptTransformer` (`src/model/agent_ncm.py`)
Design the Stage-2 generator once so Stages 2A, 2B, DPO, and LoRA evolution share one exact weight layout:
- **Conditional mode from Day 1:** `query_level0: true`, `attn_pattern: block_diagonal`, `use_rope: true`, `use_qk_norm: true`, `use_level_encoding: true`, `tie_heads_to_codebook: true`, fixed target `prefix_len`.
- **Concept-prefix input (NOT `raw_token_prefix`):** Every prefix packet is a VQ-VAE concept representation (`z_hat` or coarse-level `z_hat_k` in `embed_dim`), projected via `self.transformer.wte` and summed with factorized metadata embeddings:
  $$h = \text{wte}(z_{\text{packet}}) + E_{\text{channel}}(\text{channel\_id}) + E_{\text{source}}(\text{epistemic\_role}, \text{entity\_slot}) + E_{\text{time}}(\Delta t)$$
  - **Keep channel identity strictly in Stage 2 (NOT inside `TokiPonaTokenizer`):** Pre-allocate a generous `E_channel` embedding table (e.g., 64 slots) so new senses/organs/actuators can be added later with zero weight-shape surgery and zero Stage-1 retraining. Optionally prepend a 1-vector learned Stage-2 packet header (`H_channel(channel_id) + E_source + E_time`) before each packet as a concept-level channel delimiter.
  - Keeping channel/source metadata out-of-band prevents cross-channel prompt injection/spoofing and keeps the VQ-VAE pure Toki Pona.
- **Actuator routing & target-channel conditioning (`actuator_head` + `E_target`):** Small linear/MLP head over the pooled prefix representation predicting the active output channel/actuator bitmask (`STORY_CONT`, `HEAD_THINK`, `HEART_FEEL`, `HEAD_CMD`, `AGENT_CONCEPT_OUT`, `HAND_ACT`, `LEG_KICK`, `NOOP`). Each active output channel $c$ conditions generation by adding $E_{\text{target}}(c)$ to the level-0 query (allowing sequential intra-tick generation such as `HEART_FEEL` → `HEAD_THINK` → motor actuators). Inactive during Stage 2A (trivially predicts `STORY_CONT`), activated in Stage 2B.

### 6.2 Stage-2A Training Recipe (`src/train/train_generator.py`)
- **Fairy-tale conditioning:** Encode previous story paragraph(s) with frozen `tokenizer.pt` (randomly sampling full or coarse prefix depth `k` so the model becomes fluent reading compressed concept prefixes!) tagged `(channel=STORY, source=NARRATOR, dt)`, and predict the next paragraph's full concept hierarchy.
- **Conditioning-code corruption:** Corrupt ~50% of teacher-forced conditioning codes during training (`c = 0.5`, validated in `janlu89/ncm-12gb`), cosine LR schedule (peak `~1e-3` for Preset S/M, `3e-4–6e-4` for Preset L), weight decay `0.1`, and maintain **EMA weights**.
- **Train for 5–15 epochs** monitoring held-out per-level cross-entropy, AR-LM Gen. PPL, Toki Pona validator pass rate, and n-gram overlap vs. Train (memorization guard).

---

## 7. Phase 5 — Abstract Environment Interface & Teacher-Distilled Holistic Core (Stage 2B)

### 7.1 Abstract Environment & Channel Contract (`src/env/protocol.py`)
Define clean interfaces so you can later plug in a symbolic gridworld, Crafter/Minecraft, 2D/3D physics sim, or real hardware without touching the core agent:
- **`ChannelType` enum (extensible 64-slot Stage-2 IDs):** Dialogue/story (`STORY`, `SYSTEM`, `USER`, `ASSISTANT`), internal cognition & affect (`HEAD_THINK`, `HEART_FEEL`, `HEAD_CMD`), sensory (`EYE_SEE`, `EAR_HEAR`, `HAND_TOUCH`, `PROPRIOCEPTION`, `ENV_FEEDBACK`), motor/past actions (`HAND_ACT`, `LEG_KICK`, `OWN_PAST_ACTION`), and multi-agent (`AGENT_CONCEPT_IN`, `AGENT_CONCEPT_OUT`).
- **`SourceSpec`:** `(epistemic_role ∈ {SELF, OTHER_AGENT, HUMAN, ENV_OBJECT, UNKNOWN}, dynamic_entity_slot ∈ 0..31)`.
- **`ChannelPacket`:** `(channel, source, timestamp, toki_pona_text | concept_codes, level_depth)`.
- **`ActuatorCommand`:** `(actuator_id, target_recipient_or_entity, toki_pona_payload)`.
- **`EnvironmentAdapter` ABC:** `reset() -> list[ChannelPacket]`, `step(agent_actions) -> (next_packets, rewards, done, info)`.
- **Subscription-based intra-agent packet routing:** Supports both a single Holistic Core and modular organ sub-agents (e.g., `hand` directly subscribing to `[EYE_SEE, HEAD_CMD, HAND_TOUCH]` in concept space so `head` can pass a coarse goal like *"take the red apple"* while `eye` feeds fine visual detail straight to `hand` without an information bottleneck).
- **Event-driven & memory-compressed prefix manager:**
  - Emit sensory packets only on state change (delta updates) to save context budget.
  - Keep the most recent 2–4 ticks at full/mid concept depth and **drop fine levels (keeping coarse levels `0..2`) on older ticks** for native NCM episodic memory compression.

### 7.2 Canonical Toki Pona Action Schema & Round-Trip Verifier
- **Free-form Toki Pona** for `INTERNAL_THOUGHT` and `AGENT_CONCEPT_OUT`.
- **Canonical, unambiguous Toki Pona** for physical `ACTUATOR` commands, validated and parsed into structured fields via `validator.py` in `canonical_action` `lark` CFG mode.
- **Hard unit-test gate on every teacher episode:**
  `teacher_action -> Toki Pona -> strict_tokenizer -> env_action_parser == teacher_action` (require ~100% round-trip accuracy before saving to the training shard).

### 7.3 Teacher Distillation, World-Model Loss & Interactive DAgger
1. **Teacher rollouts (Stage 2B SFT):** Run an advanced teacher model in your chosen `EnvironmentAdapter` (start with ~2,000–5,000 episodes / ~50k–150k ticks for MVP; scale to ~10k–25k episodes; hold out unseen layouts/tasks for Val & Test). Translate sensory streams, teacher reasoning, and actions into validated Toki Pona → encode via frozen `tokenizer.pt`.
2. **Multi-objective training on the Holistic Core (full fine-tuning recommended for S/M):**
   - **Policy + Thought loss:** Predict `actuator_head` bitmask + concept hierarchies for `INTERNAL_THOUGHT`, `AGENT_CONCEPT_OUT`, and active `ACTUATOR` streams.
   - **Auxiliary World-Model loss:** Predict next-tick sensory concept packets `(obs_t, action_t -> obs_{t+1})` in concept space so the core internalizes physical causality and object manipulation.
3. **Interactive DAgger (Stage 2C):** Roll out the student NCM core in the environment; whenever it stalls or errs, query the teacher for recovery actions *from the student's actual state*, translate & verify, and mix back into training to eliminate covariate shift.

---

## 8. Phase 6 — Multi-Agent Concept Communication & Live Wiretap

### 8.1 Direct Concept-to-Concept Agent Channel (`src/agents/runtime.py`)
- **Human ↔ Agent:** Toki Pona text ↔ frozen `tokenizer.pt` encode/decode.
- **Agent A → Agent B (and intra-agent Organ → Organ):** Sender generates levels `0..k` (configurable bandwidth, e.g., `k = 3` or `4` → coarse-to-mid semantic sketch) and emits `(codes_0..k, z_hat_k)` straight into the receiver's typed packet stream (`AGENT_CONCEPT_IN` across agents, or e.g. `EYE_SEE` + `HEAD_CMD` → `hand` within a modular body). **No text decoding or re-encoding occurs on the concept loop.**
- **Modular organ instantiation option:** Specialist organs (`head`, `hand`, `heart`, `leg`) can run either through one Holistic Core or as lightweight per-organ LoRA adapters (~0.5–1 MB each) sharing the same frozen Stage-1 `tokenizer.pt` and base Stage-2 NCM.
- Support both hard discrete codes (`codes_0..k`) and soft-decision concept vectors (`soft_decisions=True`) as a config flag.

### 8.2 Passive Experimenter Wiretap (`src/wiretap/monitor.py`)
- Taps every agent's `INTERNAL_THOUGHT`, `AGENT_CONCEPT_OUT`, and `ACTUATOR` latents (`z_hat_k`) out-of-band:
  - **Real-time decode:** `pre_tokenizer.decode(vqvae.decoder(z_hat_k).argmax(-1))`.
  - **Optional offline polish:** Run the remaining refinement levels `k+1..K` on a sidecar copy whenever full prose is wanted.
  - **Automated integrity telemetry:** Tracks Toki Pona validator / `lark` CFG parse rate (as a soft telemetry metric on lossy coarse sketches `levels 0..k`, and a hard gate on full decodes `levels 0..K-1`) plus per-level KL divergence vs. the base Toki Pona prior to detect semantic/steganographic drift immediately.

---

## 9. Phase 7 — Base Model Preference Optimization (DPO / KTO / GRPO)

Because NCM provides **exact single-pass factorized log-probabilities** across all levels, align the Holistic Core Base Model to your behavioral preferences before spawning agent populations (and optionally between evolutionary epochs):

1. **Per-level normalized log-probability objective (`src/train/train_preference.py`):**
   $$\log \tilde{p}_\theta(c, a \mid x) = \lambda_a \log p_\theta(a \mid x) + \sum_{k=0}^{K-1} w_k \cdot \frac{1}{L_k} \sum_{j=1}^{L_k} \log p_\theta\!\left(c^{(k)}_j \,\middle|\, c^{(<k)}, x\right)$$
   - Normalizing by `1/L_k` prevents fine surface-wording levels from drowning out coarse behavioral/intent levels.
   - Weight `0..4` + `actuator_head` higher to steer decisions/ethics/cooperation; weight `5..K-1` to steer Toki Pona style.
   - Disable conditioning-code corruption during log-prob scoring so $p_\theta$ and $p_{\text{ref}}$ see identical clean teacher-forced inputs.
   - Keep `tokenizer.pt` permanently frozen.
2. **Supported feedback modes:**
   - **DPO / SimPO:** Paired `(chosen, rejected)` rollouts ranked by experimenter (via wiretap) or automated rubric.
   - **KTO:** Unpaired thumbs-up / thumbs-down flags during live observation.
   - **GRPO:** Group of $G$ parallel NCM rollouts scored by environment reward + Toki Pona wiretap score.
3. **Clean integration with LoRA populations:** Merge alignment updates into `generator_base.pt` *between* evolutionary epochs so all subsequent agents inherit the updated base disposition cleanly.

---

## 10. Phase 8 — Resting-Phase PEFT, Frozen-Base Dreaming & Genetic LoRA Mating

### 10.1 Minimal Native PyTorch `LoRALinear` (`src/model/lora.py`)
- Wrap `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`/`w_gate`/`w_up`, `mlp.c_proj` (optionally `transformer.wte`) inside `NextConceptTransformer`.
- Keep `tokenizer.pt` and `lm_heads` (`_TiedCodebookHead`) **frozen** to anchor every evolved agent to the Toki Pona codebook.
- Support switching between **two mating-compatible parameterizations** via config:
  - **Standard LoRA (`(B, A)` trainable):** Best expressivity; mated in $\Delta W$ space via SVD.
  - **Shared-`A` LoRA-FA (`A` frozen and shared across the population, only `B` trainable):** Halves adapter size and makes $\Delta W$ strictly linear in `B` for zero-SVD crossover.

### 10.2 Awake / Resting (Sleep) Loop (`src/agents/sleep_cycle.py`)
- **Awake phase:** Agents act and exchange concepts in multi-agent environment episodes, recording `(prefix_packets, thought, actions, outcome_reward)` in a per-agent episodic buffer.
- **Resting phase (Per-Agent LoRA Consolidation):**
  1. **Learning signal:** Outcome-filtered / advantage-weighted SFT or per-agent **DPO** (pairing that agent's high-reward vs. low-reward awake trajectories).
  2. **Anti-forgetting & wiretap anchor (no stored base dataset needed!):**
     - **Context-seeded frozen-base dreaming:** Run the agent's awake sensory prefixes with **LoRA OFF (`scale=0`)** through the frozen base core to generate canonical Toki Pona thoughts/actions (optionally filtered by `validator.py`) and mix 10–20% into resting batches.
     - **Direct logit KL anchoring:** Add $\beta \, D_{\text{KL}}(p_{\text{LoRA}} \,\|\, p_{\text{base}})$ using the LoRA-OFF forward pass on the awake batch.
  3. **Norm regularization:** Weight decay + Frobenius norm clamp on $\|\Delta W\|_F$ so one unusual session cannot corrupt an adapter before mating.

### 10.3 Genetic LoRA Mating & Selection (`src/agents/evolution.py`)
- **Never average or splice `A` and `B` independently** (rotational non-uniqueness creates destructive $B_1 A_2 + B_2 A_1$ cross-terms).
- **Supported crossover operators:**
  - **Mode A ($\Delta W$-space + SVD):** Materialize $\Delta W_1 = B_1 A_1$, $\Delta W_2 = B_2 A_2$ → apply **TIES / DARE-TIES**, weighted SLERP, or **module/block-wise crossover** (e.g., Attention from Parent 1 + MLP from Parent 2) + optional small low-rank mutation → truncated SVD back to rank $r$ ($B = U_r \sqrt{\Sigma_r}, A = \sqrt{\Sigma_r} V_r^T$).
  - **Mode B (LoRA-FA shared frozen `A`):** Direct linear crossover / TIES / mutation on `B` matrices.
- **Fitness & Wiretap Integrity Gate:**
  - `fitness = task_score - penalty_if_wiretap_fails` (automatically checks decoded Toki Pona lexicon/grammar validity + KL bound against the base model; rejects steganographic mutants).
  - Evaluate offspring **both zero-shot and after 1 short maturation sleep** to account for merge shock and confirm genuine skill recombination.

---

## 11. Verification Plan & Go/No-Go Milestones

Every phase must pass its automated verification gate before proceeding:

1. **[PASSED] Phase 1 Gate (Tokenizer & `lark` CFG Validator):**
   - `pytest tests/test_tokenizer.py tests/test_validator.py`: 100% exact round-trip across all lexicon words, legal proper nouns, punctuation, and edge cases; 100% rejection of illegal syllables (`ji/ti/wo/wu`, `nn/nm`, hiatus); `lark` CFG accepts valid clauses, `la o`, quoted dialogue, and short exclamations while rejecting structural errors (`mi li`/`sina li` including after `la`, missing `li` on 3rd-person subjects, `en` inside `e` objects, leading/bare `pi`, unbalanced quotes).
2. **[IN PROGRESS] Phase 2 Gate (Fairy-Tale Corpus & AR Baseline):**
   - *Done:* Core data library (`clean.py`, `ingest.py`, `dataset.py`, `translate.py`, `batch.py`, `shards.py`), unit tests, and 4-model pilot bake-off + CFG calibration.
   - *Remaining (Sessions 4E & 5):* Live Preset S corpus build via `scripts/build_corpus.py`, zero `tale_family_id` overlap across packed Train/Val/Test shards, 100% validator pass rate, back-translation spot-check, and Reference AR LM convergence on Val/Test.
3. **[PLANNED] Phase 3 Gate (Stage-1 Frozen Codec):**
   - Val token reconstruction accuracy ≥ 97% on fairy tales *and* environment templates; zero collapsed codebook levels; `reconstruct_multiscales` mid-level (`0..4`) decodings preserve core semantics.
4. **[PLANNED] Phase 4 Gate (Stage-2A Base NCM):**
   - Coarse-to-fine trajectories (`generate.py --trajectory`) produce coherent Toki Pona stories; AR-LM Gen. PPL competitive with matched AR baseline at 5–20× lower wall-clock latency; n-gram memorization rate stays low on Val prompts.
5. **[PLANNED] Phase 5 Gate (Embodied Core & Action Round-Trip):**
   - 100% round-trip accuracy on canonical Toki Pona action schema via `canonical_action` `lark` CFG parsing; DAgger rollouts show steady task success improvement on held-out unseen layouts; world-model auxiliary head predicts next-tick sensory changes above persistence baseline.
6. **[PLANNED] Phase 6 Gate (Concept Channel & Wiretap):**
   - Multi-agent tasks succeed using direct coarse concept exchange (`levels 0..k`) without text decoding; experimenter wiretap accurately mirrors agent actions and intentions.
7. **[PLANNED] Phase 7 Gate (Preference Optimization):**
   - Held-out preference win-rate increases on targeted behaviors without degrading Toki Pona validator pass rate or base task competence.
8. **[PLANNED] Phase 8 Gate (Sleep PEFT & Genetic Mating):**
   - Unit test verifies $\Delta W$-SVD / LoRA-FA merging has zero cross-term error; resting phase improves awake task score while frozen-base dreaming + KL keeps Toki Pona fluency stable; mated offspring (after maturation sleep) retain or combine parent skills across ≥ 5 generations without wiretap drift.

---

## 12. Built-In Pivot Points (Adapting to Emergent Discoveries)

Because each layer communicates through a clean contract, you can pivot mid-project without discarding prior work:
- **Pivot to real raw sensors (vision/audio/motor):** Keep frozen `tokenizer.pt` and the Holistic Core; swap `ChannelPacket` producers from Toki-Pona text narrators to modality encoders projected into `n_embd` (or vision-to-Toki-Pona-concept adapters).
- **Pivot environments (gridworld → physics sim → real robotics):** Implement a new `EnvironmentAdapter` + canonical action parser; reuse Stages 1, 2A, wiretap, DPO, and evolution code unchanged.
- **Pivot compute tier:** Switch `configs/presets/{small,medium,large}.yaml`; same data shards and code run identically.
- **Pivot alignment / evolution strategy:** Swap DPO ↔ KTO ↔ GRPO or $\Delta W$-SVD ↔ LoRA-FA via config flags without changing the base NCM or codec.
