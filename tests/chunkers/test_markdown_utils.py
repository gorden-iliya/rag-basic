from chunkers.markdown_utils import (
    doc_path,
    is_bullet_block,
    marked_path,
    overlap_sentences,
    split_sections,
    split_sentences,
)

DOCUMENT = """---
last_updated: 2025-03-07
corpus: handbook
---

# Benefits and Perks

## Eligibility

Full-time employees are eligible from day one.

## Time Off

### Vacation

Employees get twenty days of vacation.
"""


def test_split_sections_drops_front_matter_and_title_only_headings():
    # act
    sections = split_sections(DOCUMENT)

    # assert
    assert [s.heading_line for s in sections] == ["## Eligibility", "### Vacation"]
    assert all("last_updated" not in s.body for s in sections)


def test_split_sections_builds_heading_path():
    # act
    sections = split_sections(DOCUMENT)

    # assert
    assert sections[1].path == [(1, "Benefits and Perks"), (2, "Time Off"), (3, "Vacation")]
    assert doc_path(sections[1].path) == "Benefits and Perks > Time Off > Vacation"
    assert marked_path(sections[0].path) == "# Benefits and Perks -> ## Eligibility"


def test_split_sections_without_headings_returns_single_section():
    # act
    sections = split_sections("Just some text.\n\nAnd another paragraph.")

    # assert
    assert len(sections) == 1
    assert sections[0].path == []


def test_split_sections_ignores_headings_inside_code_fences():
    # arrange
    text = "## Real\n\nIntro text here.\n\n```\n## not a heading\n```\n\nMore text here."

    # act
    sections = split_sections(text)

    # assert
    assert len(sections) == 1
    assert "## not a heading" in sections[0].body


def test_split_sentences_merges_short_fragments_into_next_sentence():
    # act
    sentences = split_sentences("Hi there. This is the first real sentence! Is this the second one?")

    # assert
    assert sentences == ["Hi there. This is the first real sentence!", "Is this the second one?"]


def test_is_bullet_block():
    assert is_bullet_block("- one item\n* two item\n+ three item")
    assert not is_bullet_block("Intro line:\n- one item")


def test_overlap_sentences_completes_the_sentence_holding_the_cut():
    # arrange
    sentences = ["a " * 30, "b " * 30, "c " * 30]

    # act
    tail = overlap_sentences(sentences, overlap_words=50, max_sentences=7)

    # assert
    assert tail == sentences[1:]  # 30 words is not enough, so the whole previous sentence is added
