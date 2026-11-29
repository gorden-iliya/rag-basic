# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Scope: the `chunkers/` package — text-chunking strategies used to build the handbook RAG index (`../rag_data_populate.py`).

## Commands

Run everything from the **repo root** (`lesson-06-homework/`), not from `chunkers/`. `pyproject.toml` sets `pythonpath = ["."]` and `testpaths = ["tests"]`, and all imports are absolute (`from chunkers.chunker import Chunker`), so running from inside `chunkers/` breaks imports.

```bash
# venv lives at repo root (Windows layout)
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt

.venv/Scripts/python -m pytest tests/chunkers                                   # all chunker tests
.venv/Scripts/python -m pytest tests/chunkers/test_basic_chunker.py::test_chunk_multiple_chunks   # single test
```

Python 3.11+ is required (`enum.StrEnum`, `match`). There is no `__init__.py` — `chunkers` is an implicit namespace package.

## Architecture
- `chunker.py` — abstract `Chunker` base with a single `chunk(text)` method and the shared `OVERLAP_WORDS = 50` constant.
- `basic_chunker.py`, `doc_chunker.py`, `sentence_chunker.py`, `semantic_chunker.py` — one strategy per file. Each module docstring states the intended use case and splitting rule (e.g. sentence: 3–8 sentences per chunk; doc: see DocChunker spec below; semantic: split on topic change). Only `BasicChunker` is implemented (250-word sliding window with 50-word overlap); the other three are stubs returning `None`.
- `chunker_factory.py` — `ChunkType` (`StrEnum` with `auto()`, so values are lowercase names) and `ChunkerFactory`, which picks the concrete chunker via `match` in `__init__` and delegates through `make_chunks(text)`.

## Chunker specs

All chunker implementations inherit from the abstract `Chunker` base class and return `list[str]`.

### DocChunker

Splits Markdown by structure. `CHUNK_WORDS = 250` (target size).

**1. Headings (first pass)**
- Split on `#`, `##` and `###` heading lines. A section runs from its heading (inclusive) to the next heading of any level (exclusive), or to the end of the document.
- Text between a heading and its first child heading becomes its own section.
- A heading with no text of its own (immediately followed by a child heading, e.g. `# Benefits and Perks` → `## Eligibility`) creates no chunk.
- Drop the YAML front matter (`---` … `---`) at the top of the file.
- If the document has no headings, treat the whole document as a single section.

**2. Heading path**
- Every chunk starts with its full heading path, e.g. `Titles for QA > Levels > QA1, Associate QA Analyst`.

**3. Oversized sections (second pass, only if the section is longer than 250 words)**
- Split the section at `\n\n` boundaries into pieces (paragraphs and bullet blocks).
- A bullet block is a run of consecutive lines starting with `- `, `* ` or `+ ` (a single bullet counts).
- Paragraphs: pack consecutive paragraphs into one chunk until adding the next one would exceed 250 words, then start a new chunk.
- Bullet blocks:
  - under 250 words → append to the previous chunk, even if that pushes it over 250 (soft limit). This keeps the intro line (e.g. `Typical QA1 expectations:`) with its bullets.
  - 250 words or more → its own chunk; move the intro line (the paragraph right before the block) into the bullet chunk.
  - if the section starts with a bullet block (no previous chunk) → start a new chunk.

**4. Overlap**
- Use `OVERLAP_WORDS = 50` (inherited from `Chunker`): when a section is split into several chunks, each chunk after the first starts (after the heading path) with the last 50 words of the previous chunk.
- No overlap across different sections — each heading section starts clean.

### SentenceChunker

Splits markdown by sentences. `CHUNK_WORDS = 250` (target size)

**1. Basic functionality**
- Split to chunks of 3-8 sentences. this rule can override the 250 word limit (250 is a soft limit)
- End of a sentence counts as: `.`, `?`, `!`, followed by a whitespace (space or newline) or end of text, at the end of a words section.
- Rule of thumb should have a min of 3 words that consist of a sentence.
- use mark down as a context pointer. for example, if a sentence is in a `## <sub-header text>` then insert `# <header text> -> ## <sub-header text>` at the top of the chunk. do not count this addition in the 250 word count as this is a metadata.
- start a new chunk at every new heading.
- remove the heading or sub-heading lines from the chunks. they only should appear in the metadata as context pointers.
- do not chunk the YAML headers of the .md files.
- for the 50 overlapping words always complete the sentence (250 a is soft limit). the overlap words count toward the 3-8 sentences and and the 250 words.
- no overlap across headings 
- A chunk closes once it reaches 250 words. The sentence that crosses 250 is still included if it is ≤ 50 words; otherwise it starts the next chunk.
- if there are less 3 sentence in a section - allow chunks under 3 sentences.
- each chunk should contain at least 1 new sentence (non-overlap)
**2. Overlap**
Use `OVERLAP_WORDS = 50` (inherited from `CHUNKER`)

### SemanticChunker

Splits markdown by semantic using embedding similarity

**1. Basic process**
  - Preprocess. resuse the SentenceChunker steps:
  1. drop the YAML header
  2. find headings and their paths. Remove heading lines; they only appear in the heading path. use mark down as a context pointer. for example, if a sentence is in a `## <sub-heading text>` then insert `# <heading text> -> ## <sub-heading text>` at the top of the chunk.
  3. split into sentences
  4. Every heading starts a new chunk; sentence windows, distances and merges never cross headings.
  - Embed with a window. Embed each sentence together with its neighbours (sentence i-1, i, i+1) because single sentences, espcially short bullets, create noisy vectors, and a window of ±1 smooths that out.
  - Measure the distance between neighbours. embed() already returns normalized vectors, so cosine similarity is just the dot product: d[i] = 1 - dot(v[i], v[i+1]).
  - Compute the threshold once over all distances in the whole document, excluding distances that cross a heading.
  - Choose breakpoints. Mark a topic change wherever d[i] is unusually high for this document.
  - Use precentile: break where d[i] is above the 95 precentile.
  - Group the sentences between breakpoints into chunks.
  - Enforce size limits. Pure semantic splitting can produce 1-sentence chunks or 600-word chunks. Merge chunks below a minimum into a neighbour, and split chunks above a maximum with SentenceChunker rules.
  - minimum means 3 sentences and maximum 250 words / 8 sentences, the same as SentenceChunker. the small chunk merges into the previous neighbour. If it's the 1st chunk in the section, merge it into the next one. If the section does not have next chunk, keep it as is.
  - the chunk text is made of the original sentences, not the windows.
  - Overlap is the same as the SentenceChunker.
  - Edge cases: if there is a section with only 1 sentence - make it a chunk instead of calling embed. A document with less than 5 sentences falls back to SentenceChunker. Overwise the percentile is computed over 1-3 distances and means nothing.
  - Embedding function: use bedrock_client.embed()
  - testing: Patch `chunkers.semantic_chunker.embed` with fake vectors (`patch.object`); never call Bedrock in unit tests.

Callers:
- `rag_data_populate.py` iterates over **every** `ChunkType`, calls `ChunkerFactory(chunk_type).make_chunks(file_text)` per handbook file, then embeds the chunks via Bedrock. So a stub chunker returning `None` will crash the populate script — every chunker must return a `list[str]`. Note the script currently writes each chunk type to the same `data/handbook.faiss` / `handbook.json`, so the last type wins.
- `rag_data_populate.py` still contains its own `chunk_words()` duplicate of `BasicChunker`'s logic.

## Conventions / gotchas

- `chunk()` is annotated `text: List[str]` but actually receives a single `str` (file contents) and returns `list[str]`. Similarly `OVERLAP_WORDS` is annotated `Final[str]` but is an `int`. Trust the runtime behavior, not the hints.
- Adding a new chunker requires: a new module subclassing `Chunker`, a new `ChunkType` member, a new `case` in `ChunkerFactory.__init__`, and updating `tests/chunkers/test_chunker_factory.py` — `test_chunk_type_values_are_lowercase_names` asserts the exact enum values **in order**, and the parametrized factory test lists every type.
- Tests live in `tests/chunkers/test_<module>.py`, use plain pytest functions with `# arrange / # act / # assert` comments, and mock collaborators with `unittest.mock.patch.object`.
