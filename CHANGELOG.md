# Changelog

## 0.5.3 — 2026-12-09

### Fixed

- **A notes entry whose text holds header lines is searched and loaded
  whole.** `get_section("notes:<key>")` matched the entry's own
  `[notes:<key>]` wrapper line as a header and ended it at the first
  header inside the entry's text, such as `[Thesis]`. `memory_units()`
  takes its text from `get_section()`, so `search_memory` and
  `load_section` saw only the wrapper line and none of the entry's lines,
  with no fallback counted. A name with a tier prefix (`notes:` or
  `reference:`) that names an entry exactly now returns the whole entry
  first; a bare name like `"Risks"` still finds that header inside the
  entry. Affected 0.5.0 to 0.5.2.

## 0.5.2 — 2026-12-09

### Added

- **Editing memory, under a read rule.** `ContextTools(writable=True)` adds
  two tools for the model, `replace_section` and `edit_memory`, plus
  `apply_sections()` for a model's whole sectioned output and `changes()`
  for the integrator to save. A model may only overwrite what it has read:
  each instance keeps a `ReadLedger` of the lines it showed the model, and
  a change that would remove an unread line is refused, logged and counted
  (`write_refused_unread`). Works with one state entry per section, or one
  entry holding a whole document (`write_key`), in any header format. Only
  state text is written, and deepcq never saves. With `writable=False`
  (the default), the tools, specs and instructions are byte-identical to
  0.5.1.
- **The model never names a state entry by default.** Without `write_key`,
  a new section would become a new state entry whose key is the section
  name the model chose; that is refused unless
  `ContextTools(allow_new_entries=True)`, and counted as
  `write_refused_new_section`. `ChangeSummary.new_entries` lists the keys
  an instance created, for integrators that save entries under their keys.
- **Agents sharing one memory don't lose each other's edits.** Every
  `ContextTools` on a `DeepCQ` takes that instance's lock for each call, so
  writes from agents in different threads are serialized.
- `ReadLedger` and `lost_lines()` are exported, for integrators with their
  own write paths; `ApplyResult`, `ChangeSummary` and `RefusedWrite` too.
- `context(include_preamble=True)` puts the text before the first header
  first in the content, counted against the budget.
- Fallback kinds `write_refused_unread`, `write_refused_new_section`,
  `edit_miss`, `edit_ambiguous`,
  `edit_prefix_stripped` and `unclosed_fence`. `SectionUsage.written` and
  `write_refused`; `HealthReport.write_refused`.
- `SearchHit.shortened_lines`, `Section.start` and `Section.end`,
  `MemorySchema.section_blocks()`.

### Fixed

- **A header line inside a fenced code block no longer splits its
  section.** A `## Risks` line in a markdown example, or a `[server]` line
  in a TOML snippet, used to start a new section: `query()` counted a
  spurious `duplicate_section` and cut the section at the fence, and
  `get_section()`, `search_memory` and `load_section` did the same. Fenced
  blocks (```` ``` ```` or `~~~`) are now skipped in the state, notes and
  reference tiers, per state entry and per note. A fence that never closes
  is ignored, so the headers after it still count, and is reported as the
  `unclosed_fence` fallback. Memory without fences is read exactly as in
  0.5.1. Finding fences takes time linear in the text (up to a log
  factor), so text crafted with many unclosed fences can't stall a query.

## 0.5.1 — 2026-11-28

### Changed

- **Word families are off by default.** `MemorySchema.word_families`
  now defaults to `False`. Calibrated on an integrator's labelled set,
  they raised the best threshold from 0.20 to 0.24 and lowered precision
  from 0.579 to 0.550, with recall at 1.000 either way: a cost to
  precision with no gain. Set `word_families=True` to use them, and
  calibrate with and without first. With them off, every score in the
  regression set is again the 0.4.1 score; the only selection change from
  0.4.1 left is the no-match default. The agent's `search_memory` matches
  other word forms in any language regardless of this setting.

### Added

- **`word_families=` on `locate()`, `plan_compaction()` and
  `ContextTools(search_word_families=...)`** (for `search_archive`), all
  off by default. In 0.5.0, `locate()` always used them and couldn't be
  calibrated without them.

### Fixed

- **The reload check can't look clean when it never ran.** Without a
  `ContextTools` context on the instance, no reload can be observed, so
  `health_report()` now lists the reload check in `skipped` instead of
  reporting empty `reloaded_after_omit` / `reloaded_while_included`.

## 0.5.0 — 2026-11-28

Some agents let the model manage its own context: it inspects what exists,
loads what it needs and archives the rest (as in NVIDIA's "Letting Models
Manage Their Own Context"). deepcq stays the read layer between memory and
agent. This release gives such a model read-only tools and reports how it
used them. Nothing here writes, edits, compacts or archives memory, and no
model is called.

**Precision is checked case by case.** A new regression test
(`tests/test_precision_golden.py`) pins selection, scores and content across
126 `query()` cases in 7 schema configurations and 36 `locate()` cases,
against a snapshot taken from 0.4.1 before this release was built. Two
changes below move it on purpose, and every moved case was reviewed:

- No-match default: 13 cases now return nothing instead of all of memory.
  No score changed.
- Word families: 21 `query()` and 2 `locate()` cases changed, each by a
  word matching another form of itself. No unrelated section or chunk
  entered any result.

### Changed (breaking)

- **A question that matches nothing returns nothing.**
  `MemorySchema.fallback_include_all` now defaults to `False`. Before, a
  question no section matched returned all of memory unfiltered, the
  opposite of retrieving only what matters. Now `query()` returns no
  section content (pinned sections still apply). The result reports a
  `no_match` gap, `gap_note()` says "Nothing in memory matched this
  question.", the gap is logged at `INFO` and counted in `gap_counts()`, and
  `section_map()` / `omitted_note()` list what memory holds, so an agent
  can ask for a section by name. Set `fallback_include_all=True` to restore
  the old behaviour. `locate()` and `PromptLibrary` already worked this way.
- **Word families: a word matches other forms of itself.** "concentrated"
  now matches "concentration", "position" matches "positions", and
  "limits" matches "limit". Before, the stemmer kept them apart ("concentrat"
  vs "concentra", "posi" vs "posit"). A query word with no direct match is
  compared by `tokens.family_keys()` (`same_family(a, b)`), a fixed rule
  set: plural and -ies/-ied, -ed/-ing, then -ion, -ence/-ance and -ate,
  with minimum root lengths that keep short words apart ("state"/"station",
  "section"/"sect") and a short exception list ("question" is not "quest",
  "bearing" is not "bear").
  - **Different words never merge.** A base word is never shortened by a
    final -e, so "plan" and "plane", "cast" and "caste", "rat" and "rate",
    "car" and "care" never match. Only an -ed/-ing form gets its dropped -e
    back: "traded" matches "trade", "caring" matches "care" but not "car",
    "planned" matches "plan" but not "plane". Measured on a 73,000-word
    English dictionary: no pair of base words differing by a final -e
    merges (a first draft merged 313, including plan/plane), and 97.6% of
    -e verbs join all their forms (rate/rated/rating, trade/traded,
    price/pricing, hedge/hedged). The remaining stray is a rare -ed form
    of a 4-letter -e word matching the shorter word ("planed" ~ "plan").
  - A family match counts like a direct one, and each is listed in
  `ScoreExplanation.matched_families` as "token~memory word", so every
  inclusion stays explained. Deterministic: no model, no embeddings.
  `MemorySchema(word_families=False)` restores 0.4.1 matching. Scores
  change only where a query word had no direct match before.
  - In the regression set, "how concentrated is the portfolio?" now
    reaches `decisions` ("trimmed AAPL … (concentration)"). With the
    strict threshold, "what is our AAPL position?" now includes
    `positions`, which it missed before.
  - `calibrate()` counts a family match as a word match for
    `lexical_misses`.
  - No measurable speed cost: about 0.3 ms per query on the regression
    memory either way.

### Added

- **Grep over memory: `search_memory()`.** The agent finds what a question
  needs the way Claude Code finds code to edit: it searches, reads the
  hits, searches again with other words, and loads what is relevant. The
  model judges relevance and chooses the words; deepcq finds the lines,
  deterministically.
  - `terms=` uses deepcq's dynamic regex, built from the words given
    (`build_search_pattern()`) and shown in the reply so the agent can
    refine it. Each word matches other endings of itself ("concentrated"
    finds "concentration", "Kündigungen" finds "Kündigung") within 7 extra
    letters, so "limit" doesn't find "limitlessness". Figures and
    identifiers match exactly, with the same rules as `query()` anchors,
    quoted phrases match as a phrase, and terms in Chinese, Japanese or
    Thai match as substrings. No language rules: it works in any language
    memory is written in.
  - `pattern=` takes the agent's own regex, case-insensitive. Empty,
    over-long or nested-quantifier patterns are refused.
  - Searches every tier: state sections (also undeclared headers, and a
    second copy of a header as `name#2`), notes and reference entries,
    cache entries (`cache:<key>`) and history turns (`history:<n>`). Hits
    give the unit and a 1-based line, with optional context lines, capped
    by `max_hits`; `total_hits` counts all of them.
  - Never changes what `query()` selects or scores.
- **`ContextTools(cq)`**: read-only tools for a model that manages its context.
  - `context(query)` returns `query()`'s content unchanged, followed by a
    note: the gap note, the sections and entries left out (with size and
    description), and how to load one. Returned as `ToolContext` (`text`,
    `content`, `note`, `result`, `net`). When nothing matches, the context
    is the note alone: no memory, and the full list of what can be loaded.
  - Tools: `list_sections()`, `search_memory(terms | pattern, whole_words,
    context, section)`, `load_section(name, offset, limit)` (any unit a
    search shows, whole or in part, with matching line numbers), and
    `search_archive(query)` (`locate()` over a caller-supplied `archive`;
    deepcq doesn't store it). The tool descriptions tell the model how to
    search: words not sentences, other forms, synonyms, related terms,
    memory's language, search again on a miss. `instructions()` gives a
    matching system-prompt paragraph. A search reply names the regex that
    ran, which hits are already in the context, and how many were cut. `specs(format="generic" | "anthropic" |
    "openai")` gives the tool definitions. They hold no memory content and
    stay the same while the schema does, so they cache well. `handle(name,
    arguments)` dispatches a tool call.
  - Fallback kinds, all logged and counted: an unknown section name
    (`tool_miss`, and the reply lists what is stored), an unknown tool or
    missing argument (`tool_bad_call`), and a note that cancels the
    filtering saving (`no_net_saving`). A bad search pattern or a line
    range outside a section is a `tool_bad_call`; a search with no hits is
    logged. Per-instance activity is in `stats()`.
  - `record_queries=True` keeps a `reload_log()` of `ReloadRecord`s (query,
    included sections, sections reloaded after omission) for a review. It
    holds query text, so it's off by default.
- **Reload feedback.** `SectionUsage.reloaded_after_omit` and
  `reloaded_while_included` count loads through `ContextTools`, once per
  section per context. `HealthReport` lists both, most-reloaded first and
  subject to `min_count`. Many reloads after omission point to a threshold
  that is too strict or a missing description or keyword. Scoring never
  adapts by itself.
- **`plan_compaction(turns, query, keep_recent=4, max_relevant=4)`**
  returns a `CompactionPlan`: the chat turns to keep verbatim (the recent
  ones plus the most relevant older ones, found with `locate()`) and the
  ones to drop. Relevant turns cut by `max_relevant` or `max_chars` are
  listed in `relevant_dropped` and logged. Takes strings or `History`
  turns. The agent summarises or archives the dropped turns; there is no
  summariser callback.
- **Context fingerprints.** `QueryResult.fingerprints` holds a short hash
  per returned piece (included sections, then `cache`/`history`).
  `result.changed_since(previous)` returns a `ContextChange` (added,
  removed, changed, unchanged, common prefix length), so a harness can tell
  whether a cached prompt prefix still holds. Content stays in schema
  order and byte-identical for the same input; this is now tested.
- **`QueryResult.net_saving(overhead_chars)`** returns a `NetSaving`
  (saved, overhead, net, `regressed`). It is pure; `ContextTools.context()`
  applies it to its own note and logs and counts regressions.
- **`QueryResult.for_prompt()`**: `content` when memory was returned;
  otherwise the gap note and the list of what memory holds, so the model
  can tell "nothing matched" from "no memory". `ToolContextProvider`,
  `LangChainMemoryAdapter` and the examples use it.
- **Notes and reference entries by key.** `DeepCQ.get_section()` now also
  finds `"client"` / `"notes:client"` and `"benchmark"` /
  `"reference:benchmark"`, using exact keys (case-insensitive) after every
  header lookup has failed, so names that matched before still match the
  same text. `DeepCQ.entry_names()` lists them; `ReferenceData.keys()` is new.
- **`benchmarks/real_model.py`** measures the agent path with a real
  model (Claude via the `anthropic` SDK, not a deepcq dependency): five
  modes (full memory, first selection, first selection + tools, stricter
  first selection + tools, tools only) over 21 questions in English,
  German and Chinese, on a memory with unrelated sections that share
  words with the questions. Records correctness against gold facts, items
  seen, tokens, tool calls, turns, give-ups and errors. `--estimate` costs
  nothing; a billed run needs `--yes`. Tested with a scripted fake client.
- **`benchmarks/context_modes.py`** compares the characters sent and the
  item precision and recall for full memory, `query()`, and `query()` with
  the tools, using an oracle reloader. On its 17 maintainer-labelled
  questions: full 677 chars / 0.12 / 1.00; `query()` 122 / 0.74 / 0.85;
  with tools 462 / 0.83 / 1.00, using 4 loads (the note's pointer to
  `search_memory` adds about 74 characters per call). (With the old include-all
  default, `query()` scored 195 / 0.70 / 0.91: the extra recall came from
  returning all of memory for a question no section matched. Word
  families add `decisions` to "how concentrated…", which these labels
  don't count as needed.) The note costs about 35
  characters per stored item plus that pointer, which outweighs the saving on this
  677-character memory. It's an illustration of the mechanism, not the
  public benchmark, and it doesn't measure a real model.

### Changed

- The ternary `ToolContextProvider.get_section()` now logs and counts an
  unknown name as `tool_miss` (the reply is unchanged).

## 0.4.1 — 2026-11-13

### Changed

- **No default context budget.** `MemorySchema.max_chars` and `locate()`'s
  `max_chars` now default to `None`, restoring the 0.3.1 behaviour: nothing
  is cut unless you set a budget. The 25,000-character default in 0.4.0 had
  no relation to the caller's model, changed upgraders' output without
  being asked for, and could drop the highest-scoring section whenever it
  alone was larger than the budget. Set `max_chars=n` to turn the budget
  on; cuts are still listed, logged and counted as `budget_cut`.
- `health_report()` skips the oversized check (and lists it in `skipped`)
  unless `max_chars` or `max_section_chars` is set.

### Fixed

Three of these made the gap note tell the model that memory lacked data
it held. Fixes 2, 3 and 6 change scores for the queries they affect;
other scores are unchanged.

1. **Apostrophes no longer form a quoted phrase.** In "what's the user's
   plan", `'s the user'` was taken as a quoted anchor and reported as
   "No stored memory mentions". A single quote now counts only when no
   letter or digit touches it on the outside.
2. **Figures and identifiers match regardless of case.** "10-k" in a
   question now matches "10-K" in memory, and a quoted "form 10-k" matches
   "Form 10-K". Before, both were reported as missing.
3. **Numbers with comma groups or a decimal comma stay whole.** "1,250,000"
   was split into the anchors "250" and "000", which matched nothing, so
   the section holding it wasn't found and the gap note named the pieces.
   "3,5%" became "5%". Both are now one anchor. A comma list such as
   "10,20,30" is still one anchor per item.
4. **A corrupt `LongTermStore` or `ReferenceData` file raises
   `ValueError`.** Before, a file that wasn't valid JSON (or wasn't a JSON
   object) loaded as empty memory without a warning, and the next write
   overwrote it, losing every stored entry. The file is now left as it is.
   Saves are also atomic now: the JSON goes to a temporary file next to the
   store, is flushed to disk, and replaces the store with `os.replace()`. A
   crash, kill or full disk mid-save leaves the previous file intact instead
   of a half-written one. The file keeps its permissions, a symlinked
   store is written through to its target, and a notes file whose entries
   aren't lists of strings is rejected on load.
5. **Pinned sections aren't reported as never included.** A pinned section
   below threshold was counted as excluded, so `health_report()` listed it
   in `never_included` although it reached every prompt. It now has its own
   counter, `SectionUsage.pinned`; a pinned section cut by the budget counts
   as `over_budget`.
6. **Words with non-ASCII letters stay whole.** The tokenizer split on
   anything outside A–Z, so "Kündigungen" became "ndigungen" and "Größe"
   became "gr". Words in any script are now one token.
7. **`LangChainMemoryAdapter.load_memory_variables()` with no input is
   logged.** It returns the full history unfiltered, as before, and now
   logs a warning and counts it as the fallback kind `no_query`.

## 0.4.0 — 2026-11-13

deepcq decides which parts of an agent's working memory go into the
context. This release makes that selection bounded, explained and honest
about what is missing, derived from Anthropic's
[The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory).
Everything is on by default and deterministic: no model call, and the same
memory and question always give the same result.

### Added

- **Context budget.** `MemorySchema.max_chars` (default 25,000 characters)
  caps what `query()` returns, separators included. Sections that pass the
  threshold are kept highest score first; one that doesn't fit is skipped
  whole, never truncated. Cut sections are listed in
  `QueryResult.sections_over_budget` (cache/history in `tiers_over_budget`),
  logged and counted as `budget_cut`. `query(..., max_chars=n)` overrides
  it; `None` turns it off. `locate()` takes the same `max_chars`.
- **Section descriptions.** `MemorySchema(descriptions={...})`, one line per
  section. Shown in the section map and gap note, and added to the
  section's scoring vocabulary (`score_descriptions=False` turns that off).
- **Section map.** `QueryResult.sections` (`SectionInfo`: status, score,
  size, description) and `QueryResult.section_map(only_omitted=False)`, a
  compact index of present sections so a model can ask for one it needs.
- **Memory gap signal.** `QueryResult.gaps` (`MemoryGap`) and `gap_note()`:
  sections the question asked for that memory doesn't hold, figures or
  identifiers found nowhere in memory, and no match at all. Logged at
  `INFO`, counted in `deepcq.gap_counts()` / `reset_gap_counts()`.
- **Duplicate-section warning.** A section stored twice in one tier is
  reported in `QueryResult.duplicate_sections`, warned once per section and
  tier, and counted as `duplicate_section`. The first copy is still used.
- **Usage statistics and health report.** Per-instance counters
  (`DeepCQ.usage()`, `reset_usage()`) and `DeepCQ.health_report()`:
  sections never or always included, oversized, stale, duplicated, never
  present, or requested but missing, with skipped checks listed. Counters
  hold only counts keyed by declared names — never query text or memory
  content — and never leave the instance. `health_report(min_count=k)`
  withholds small counts for shared instances.
- **Pinned sections.** `MemorySchema(pinned=[...])` keeps sections whenever
  present, even below threshold (`QueryResult.sections_pinned`). They go
  first within the context budget but still obey it, and don't suppress
  the fallback. Pinning an undeclared section raises `ValueError`.
- **Unknown-section report.** `QueryResult.unknown_sections` lists headers
  in the state tier that the schema doesn't declare, so a renamed header
  can't silently drop data. Warned once per schema and name; the warning
  gives a count, and names only with `log_query_text=True`.
- **Section parser and lookup.** `split_sections(text, schema)` returns a
  preamble plus `Section(name, text, known)` blocks; `DeepCQ.get_section()`
  fetches one by name, then prefix, case-insensitively.
- **Omitted-section note and reload tool.** `QueryResult.omitted_note()`
  (the section map's omitted list plus an optional hint), and
  `ToolContextProvider.get_context_with_note()`, `section_tool_spec()` and
  `get_section()` in the ternary integration.
- **Pre-chunked `locate()`.** Pass a list of strings: indices are list
  positions, texts come back exactly as given, and blank entries are
  skipped without shifting indices.
- **Lexical misses.** `calibrate()` reports expected sections that shared
  no word, phrase or figure with the question (`lexical_misses`), which no
  threshold can reach.
- **Digit-led identifiers as anchors.** "10-K", "8-K", "10-Q" are now
  extracted whole from questions and matched exactly.

### Changed

- `query()` returns at most 25,000 characters by default; the
  include-everything fallback is capped by the same budget. Set
  `max_chars=None` for 0.3.1 behaviour.
- `locate()` returns candidates totalling at most 25,000 characters by
  default.
- Log records no longer contain query text: the fallback and `absent_only`
  warnings drop their 80-character excerpt. `DeepCQ(..., log_query_text=True)`
  restores it.
- Each `DeepCQ` instance tracks usage counts (`track_usage=False` to turn
  off).
- Scores change only where the new features add vocabulary: for schemas
  that declare descriptions, and for questions naming a digit-led
  identifier such as "10-K" (previously only "10" was extracted, which
  never matched). Other thresholds need no recalibration.

### Fixed

- `from deepcq import locate` returned the `deepcq.locate` module instead
  of the function once anything had imported the submodule.

## 0.3.1 — 2026-11-01

Bug fixes. Several change scores or returned content by default, so
thresholds tuned against 0.3.0 may need a recalibration pass (see
`calibrate()`).

### Fixed

- **Literal anchors match the exact figure or whole word only.** In 0.3.0 an
  anchor was a plain substring test, and an anchor hit forces a score to
  1.0, so "is 10 a good entry?" force-included every section containing
  "100", "2010" or "2.10".
  - "10" no longer matches "100", "2010", "2.10", "10.5", "10th", "10-K" or
    "10-year". It still matches "top 10", "$10" and the range "10-15%".
  - "15%" no longer matches "115%", "15.5%", "-15%" or "−15%".
  - A leading minus sign is kept on extracted numbers, so "-15%" and "15%"
    are different anchors, and "-15%" doesn't match the range "10-15%".
  - Matching is textual: "1000" doesn't match "1,000", and "15" doesn't
    match "15.0".
- **Section headers end at a word boundary.** `"## SEC"` no longer matches a
  `"## Sector"` header.
- **Sections that no tier contains score 0.0.** Matches on a section's
  name or keywords alone gave it a passing score, and it was listed in
  `sections_included` with no content. Such sections now have
  `ScoreExplanation.present = False` and are listed in the new
  `QueryResult.sections_absent`, never in `sections_included` or
  `sections_excluded`.
- **A query that matches only absent sections returns no section content.**
  It asks about data memory doesn't hold, so it no longer triggers the
  include-all fallback (which would return all of memory).
  `ScoreExplanation.absent_score` keeps the score the section's
  name/keywords gave the query.
- **Headers must start a line in the sectioned tiers** (state, notes,
  reference). A mid-line mention such as "see [status] for uptime" started
  the `status` section there, so the wrong text was scored and returned
  and the real section was lost. The free-text tiers (cache, history)
  still score a section from a mention anywhere in a line
  ("USER: [deploy] failed"), via the new `MemorySchema.mention_pattern()`.
- **Data lines no longer end a section.** With the default `"[{name}]"`
  format any line starting with `[` ended the section, cutting off content
  after lines such as `[AAPL, MSFT]`, `["a", "b"]` or a Markdown link. A
  section now ends at the next header line: a declared section's header,
  or a header-format name that starts with a letter and has no commas,
  quotes or brackets, followed by a space or the end of the line. Formats
  with nothing after `{name}` (`"## {name}"`) are unchanged.
- **`reduction_pct` is never negative.** Returned pieces are joined with a
  single newline, like the original text (previously a blank line), so the
  filtered content can't be longer than the input.

### Added

- **Loud fallback.** When `fallback_include_all` returns everything
  unfiltered, the result has `fallback_used = True` and a
  `fallback_reason`, and a warning is logged on the `"deepcq"` logger (the
  query is cut to 80 characters). `deepcq.fallback_counts()` returns
  process-wide totals by kind (`no_section_scored`, `no_section_present`,
  `absent_only`); `deepcq.reset_fallback_counts()` zeroes them.

## 0.3.0 — 2026-10-15

Synonym vocabularies, phrase matching, per-tier weighting, threshold
calibration (`calibrate()`) and per-tier vocabulary caching.

## 0.2.1 — 2026-10-15

Recency decay and per-section score explanations.

## 0.2.0 — 2026-10-15

Literal-anchor matching and the `locate()` chunk-retrieval API.

## 0.1.0 — 2026-10-15

Initial release.
