from chunkers.doc_chunker import DocChunker


def paragraph(tag, words):
    return " ".join(f"{tag}{i}" for i in range(words)) + "."


def bullets(tag, count, words_each=10):
    return "\n".join(f"- {paragraph(f'{tag}{n}_', words_each)}" for n in range(count))


def test_chunk_per_section_with_heading_path_and_no_title_only_chunk():
    # arrange
    text = "---\nlast_updated: 2025-01-01\n---\n\n# Title\n\n## A\n\nText of section a.\n\n## B\n\nText of section b."

    # act
    chunks = DocChunker().chunk(text)

    # assert
    assert chunks == [
        "Title > A\n\n## A\n\nText of section a.",
        "Title > B\n\n## B\n\nText of section b.",
    ]


def test_document_without_headings_is_one_chunk():
    # act
    chunks = DocChunker().chunk("Plain text without any heading.")

    # assert
    assert chunks == ["Plain text without any heading."]


def test_oversized_section_packs_paragraphs_up_to_limit_with_overlap():
    # arrange
    p1, p2, p3 = paragraph("x", 100), paragraph("y", 100), paragraph("z", 100)
    text = f"## Big\n\n{p1}\n\n{p2}\n\n{p3}"

    # act
    chunks = DocChunker().chunk(text)

    # assert
    assert len(chunks) == 2
    assert p1 in chunks[0] and p2 in chunks[0] and p3 not in chunks[0]
    last_50_words_of_p2 = " ".join(p2.split()[-50:])
    assert chunks[1] == f"Big\n\n{last_50_words_of_p2}\n\n{p3}"


def test_small_bullet_block_joins_previous_chunk_even_over_limit():
    # arrange
    text = f"## Level\n\n{paragraph('p', 200)}\n\nTypical expectations:\n\n{bullets('b', 5)}"

    # act
    chunks = DocChunker().chunk(text)

    # assert
    assert len(chunks) == 1
    assert "Typical expectations:\n\n- b0_0" in chunks[0]


def test_large_bullet_block_is_own_chunk_with_its_intro_line():
    # arrange
    text = f"## Level\n\n{paragraph('p', 100)}\n\nTypical expectations:\n\n{bullets('b', 30)}"

    # act
    chunks = DocChunker().chunk(text)

    # assert
    assert len(chunks) == 2
    assert "Typical expectations:" not in chunks[0]
    assert "Typical expectations:\n\n- b0_0" in chunks[1]


def test_no_overlap_across_sections():
    # arrange
    text = f"## A\n\n{paragraph('a', 100)}\n\n## B\n\n{paragraph('b', 100)}"

    # act
    chunks = DocChunker().chunk(text)

    # assert
    assert len(chunks) == 2
    assert "a99" not in chunks[1]
