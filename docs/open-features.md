# Open features

Items not yet built or decided. deepcq's goal is to put only highly relevant
memory into an agent's context, so each item states what it does for
precision. Two constraints hold throughout: no model call inside deepcq, and
the same memory and question always give the same result.

Status as of 2026-11-28 (after 0.5.0). Shipped items are removed; see
"Shipped" at the end for where they went.

## 1. Measurement (prerequisite for the rest)

### 1.1 Public labelled benchmark

As the maintainer, I want a public labelled benchmark of memory, questions
and the relevant sections, so that accuracy changes can be measured and
reproduced, not argued.

- Intended benefit: every precision claim in this file becomes testable.
- Questions should come from real usage or a third party, not from whoever
  wrote the fix, so the benchmark doesn't flatter the change it measures.
- It should measure answer quality with filtered against full context, not
  only section precision and recall.
- Starting point: `benchmarks/context_modes.py` (0.5.0) has the harness and
  17 maintainer-labelled questions, with an oracle reloader.

### 1.2 Graded relevance labels, written blind

As the maintainer, I want benchmark labels with more than one grade, written
before anyone sees deepcq's output, so that precision and recall show what
deepcq really does and the labels can't be bent to fit a result.

- Problem: today a section is either "needed" or counted as noise. In the
  0.5.0 benchmark, "how concentrated is the portfolio?" returns
  `decisions`, which records a trim made for concentration. It isn't
  needed to answer (that's `positions` and `risk`), but it isn't noise
  either, so the score blurs a recall miss into a precision loss.
- Grades:

  | Grade | Meaning | Counts for recall | Counts against precision |
  |---|---|---|---|
  | required | needed to answer | yes, must be loaded | no |
  | acceptable | supports the answer; a careful analyst would cite it | no | no |
  | (unlabelled) | not relevant | no | yes |

- Blind labelling: labels are written from the questions and the memory
  text alone, without deepcq's output, ideally by someone who didn't build
  the feature being measured (the domain expert, not the implementer).
  Relabelling a question after seeing what deepcq returned is tuning the
  test to the system: the bias 1.1 warns about.
- Acceptance: `benchmarks/context_modes.py` takes
  `{"required": {...}, "acceptable": {...}}` per question and computes
  precision and recall as in the table; the current single-level labels
  carry over as "required". A labelling sheet lists each question with
  the memory sections, without results. The labelled set seeds 1.1.
- Not in 0.5.0.

### 1.3 Model-managed mode in the benchmark

As the maintainer, I want to run a real model behind
`ContextTools.handle()`, so that I know how often it loads too much or too
little, and whether stricter filtering plus the load tool gives better
answers with less context.

- The 0.5.0 numbers use an oracle that loads exactly what is needed: an
  upper bound, not a measurement.
- Harness built: `benchmarks/real_model.py` (five modes, 21 questions in
  English, German and Chinese). Not run yet: needs an API key. Measured
  without a model on its memory: the first selection reaches recall 0.79
  and precision 0.64, and a stricter threshold (0.5) is worse on both
  (0.71, 0.62). Its misses (concentration, the client note, the German
  "Kündigungen" question, the Chinese question) are what the agent's
  search has to recover.
- Decides whether the tools justify a stricter default threshold.

### 1.4 Finance vocabulary pack (investigation)

Why did the finance vocabulary pack cost precision without gaining recall
on an integrator's labelled set?

- Done when the synonym pairs that admit irrelevant sections are
  identified, and the pack is fixed or its scope documented.

### 1.5 Phrase matching (investigation)

Why did phrase matching (bigrams and trigrams) change no decision on that
set: a bug, or tuning?

- Done when a unit test shows the phrase bonus reaches a section near the
  threshold, and the outcome is explained as a bug (fixed) or as tuning
  (documented).

## 2. Decisions pending

### 2.1 Pinned sections: cap or drop

Pins (0.4.0) always add a section whatever its relevance. They obey the
context budget, but have no cap of their own.

- Option A: add `pinned_max_chars`. Content over it is cut at a section
  boundary, logged, counted and reported, and pinned content still counts
  against `max_chars`. Basis: Anthropic's "The components of agent memory"
  keeps a small always-loaded layer, because an incorrect note there is
  carried into every session.
- Option B: deprecate pins; integrators append fixed context themselves.

## 3. Not built

### 3.1 Unknown-section report for all tiers

`QueryResult.unknown_sections` scans only the state tier. A renamed header
in the notes or reference tier still drops data without a report.

- Acceptance: the notes and reference tiers are scanned too, with the
  same once-per-name warning.

### 3.2 Domain exact-match packs

As a finance integrator, I want a built-in pack of exact-match patterns
(filing forms, fiscal periods), with numbers easy to turn off, so that I
don't maintain my own regexes.

- Intended benefit: "10-K" or "Q3 FY2024" pull in exactly the sections
  about them. Turning off number anchors stops number-heavy memory from
  flooding the context.
- Acceptance: an optional pack, never on by default, shipped next to the
  vocabulary packs. A single switch, or a ready-made default list without
  number patterns, disables number anchors.

### 3.3 Calibration for `locate()`

As an integrator, I want to calibrate `locate()` thresholds from labelled
examples, so that thresholds for chunk filtering aren't hand-picked.

- Acceptance: examples give a query, a text or chunk list, and the
  relevant chunk indices. `calibrate()` reports precision and recall per
  threshold, as it does for `query()`. Also covers `plan_compaction()`,
  which uses `locate()`.

### 3.4 Cached `locate()` over unchanged text

`query()` reuses per-tier work while memory is unchanged; `locate()`
rebuilds everything on every call. `ContextTools.search_archive()` and
`plan_compaction()` call it repeatedly over mostly unchanged lists.

- Acceptance: a second call on identical text or chunks skips section
  extraction and tokenisation, and results are identical to an uncached
  call.

### 3.5 Value-equal number matching

A number in a question matches the same value written differently ("15"
and "15.0", "1000" and "1,000"), without loosening to different figures:
"15" still must not match "115" or "-15".

- Acceptance: optional, off by default (it changes scores). Same boundary
  rules as today; the sign stays part of the value.
- Widens what is returned, so it needs 1.1 to show it doesn't cost
  precision.

### 3.6 Related sections

As an integrator, I want to declare which sections relate to each other, so
that a question spanning several sections can find the rest.

- Basis: in "The components of agent memory", wikis helped most on
  multi-document questions (87% against 73% for search).
- Acceptance: `MemorySchema(related={"risk": ["positions"]})`. When a
  section is included, related sections not included are listed in the
  result and in the `ContextTools` note as "related, not loaded". No score
  bonus by default, because it would widen what is returned.

### 3.7 Freshness in results

As an agent developer, I want each returned section to carry its age, so
that the model can weigh old memory accordingly.

- `health_report(max_age=...)` (0.4.0) flags stale sections for upkeep,
  but nothing tells the model at query time.
- Acceptance: with a `Recency`, `ScoreExplanation` carries the section's
  age; an optional `max_age` flags older sections in the result, and the
  section map and `ContextTools` note can show "updated 3 days ago".

### 3.8 Reload log to calibration examples

`ContextTools.reload_log()` (0.5.0) records which sections the model loaded
after they were omitted. A `LabeledExample` also needs the memory as it was,
and a reload doesn't prove the answer needed the section.

- Acceptance: a reviewed path from reload records to labelled examples,
  for example a memory snapshot option on the record. Never automatic.

### 3.9 Gap note vs notes entries

A question about "client" reports "Not in memory: client" while
`notes:client` holds it, because the notes tier is scored by section
headers, not keys. The `ContextTools` note lists the entry, so the model
can still load it.

- Acceptance: the gap note doesn't call a section missing when a notes or
  reference entry with that key exists. This changes gap detection, not
  scoring, but it needs its own release note.

### 3.10 Intent beyond shared words

The agent should find what a question needs the way Claude Code finds code
to edit: the model judges relevance to the question's intent and chooses
what to search for; deepcq supplies deterministic search and read tools.

- Shipped in 0.5.0: `search_memory` (grep over all tiers with deepcq's
  dynamic regex, or the agent's own pattern), partial reads, and tool
  descriptions and `instructions()` that tell the model how to search.
  "how concentrated is the portfolio?" misses `positions` and `risk` in
  the first selection, but a search for "weight limit book" finds both.
  This also meets the "no English-only limit" requirement for the agent
  path: the search needs no language rules.
- Open: measure it with a real model (1.3). How many searches does a
  model need, how often does it give up too early, and does stricter
  first selection plus search beat a looser first selection?
- Not pursued: concept vocabularies and language packs inside deepcq.
  Meaning, synonyms and languages stay with the model.

### 3.11 First selection in any language

`query()`'s first selection still has English-only parts. The agent can
search past them, but an agent without tools gets only this selection.
Accepted as is (2026-11-28): the agent path covers every language, and an
agent without tools is limited to the first selection by design. Revisit
only if an integration without tools needs other languages.

- Stopwords are an English list: German "die" or "ist" count as words,
  dilute scores, and can match unrelated text ("die" matched "Fed hält die
  Zinsen").
- Text without spaces (Chinese, Japanese, Thai) becomes one token, so
  `query()` never matches it.
- Word families (opt-in since 0.5.1) use English endings ("Kündigung" and
  "Kündigungen" don't join in scoring; in search_memory they do).
- Directions, all without language packs: split text in those scripts into
  character pairs by Unicode script (Lucene's CJK approach); weight words
  by how many sections contain them, so function words in any language
  count less. Measure each change with the precision snapshot.

## 4. Smaller follow-ups

- `get_section()` matches section headers by prefix, but notes and
  reference keys only exactly. Decide whether keys should allow prefixes.

## Shipped

The changelog has the details.

- **0.5.2**: editing memory under a read rule
  (`ContextTools(writable=True)`: `replace_section`, `edit_memory`,
  `apply_sections()`, `changes()`, `ReadLedger`), `include_preamble`,
  header lines in fenced code blocks no longer split sections.
- **0.4.0**: context budget, section descriptions, section map, memory gap
  signal, duplicate-section warning, usage statistics and health report,
  pinned sections, unknown-section report (state tier), section parser and
  `get_section()`, omitted-section note and reload tool, pre-chunked
  `locate()`, lexical misses in `calibrate()`.
- **0.4.1**: no default budget; bug fixes.
- **0.5.1**: word families off by default (they cost precision on an
  integrator's labelled set), `word_families=` on `locate()`,
  `plan_compaction()` and `ContextTools` archive search, reload check
  reported as skipped when no `ContextTools` context was built.
- **0.5.0**: no-match questions return nothing (`fallback_include_all`
  defaults to `False`), word families ("concentrated" matches
  "concentration"; opt-in since 0.5.1), `search_memory()` (grep over memory with the dynamic
  regex) and partial reads, `QueryResult.for_prompt()`, `ContextTools` (load tool in the core, provider tool formats,
  misses counted), net-saving guard, reload counters,
  `plan_compaction()`, context fingerprints, notes and reference entries by
  key, `benchmarks/context_modes.py`.
- **Release operations**: 0.3.1 through 0.4.1 are on PyPI.
