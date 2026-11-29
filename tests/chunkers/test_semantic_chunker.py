from unittest.mock import Mock, patch

import numpy as np

from chunkers import semantic_chunker
from chunkers.semantic_chunker import SemanticChunker
from chunkers.sentence_chunker import SentenceChunker

LEAVE = [f"Parental leave rule number {n}." for n in range(4)]
LAPTOP = [f"Company laptop rule number {n}." for n in range(4)]


def topic_embed(text):
    """Fake embedding: one axis per topic, so a topic change gives a large distance."""
    vector = np.array([text.count("leave"), text.count("laptop")], dtype="float32") + 1e-6
    return vector / np.linalg.norm(vector)


def test_breaks_where_topic_changes():
    # arrange
    text = " ".join(LEAVE + LAPTOP)

    # act
    with patch.object(semantic_chunker, "embed", side_effect=topic_embed):
        chunks = SemanticChunker().chunk(text)

    # assert
    assert len(chunks) == 2
    assert "laptop" not in chunks[0]
    assert all(s in chunks[1] for s in LAPTOP)


def test_windows_never_cross_headings():
    # arrange
    text = "## Leave\n\n" + " ".join(LEAVE[:3]) + "\n\n## Laptops\n\n" + " ".join(LAPTOP[:3])

    # act
    with patch.object(semantic_chunker, "embed", side_effect=topic_embed) as fake_embed:
        chunks = SemanticChunker().chunk(text)

    # assert
    windows = [call.args[0] for call in fake_embed.call_args_list]
    assert not any("leave" in w and "laptop" in w for w in windows)
    assert chunks[0].startswith("## Leave\n\n") and chunks[1].startswith("## Laptops\n\n")


def test_single_sentence_section_is_not_embedded():
    # arrange
    lonely = "Only one sentence lives here."
    text = f"## One\n\n{lonely}\n\n## Many\n\n" + " ".join(LEAVE + LAPTOP)

    # act
    with patch.object(semantic_chunker, "embed", side_effect=topic_embed) as fake_embed:
        chunks = SemanticChunker().chunk(text)

    # assert
    assert chunks[0] == f"## One\n\n{lonely}"
    assert not any(lonely in call.args[0] for call in fake_embed.call_args_list)


def test_short_document_falls_back_to_sentence_chunker():
    # arrange
    text = " ".join(LEAVE[:4])

    # act
    with patch.object(semantic_chunker, "embed", Mock()) as fake_embed:
        chunks = SemanticChunker().chunk(text)

    # assert
    fake_embed.assert_not_called()
    assert chunks == SentenceChunker().chunk(text)


def test_small_groups_merge_into_previous_and_first_into_next():
    # act
    merged = SemanticChunker()._merge_small([["a"], ["b", "c", "d"], ["e"]])
    alone = SemanticChunker()._merge_small([["a", "b"]])

    # assert
    assert merged == [["a", "b", "c", "d", "e"]]
    assert alone == [["a", "b"]]
