from chunkers.sentence_chunker import SentenceChunker


def sentence(tag, words=10):
    return " ".join(f"{tag}w{i}" for i in range(words)) + "."


def test_eight_sentences_is_hard_maximum_and_overlap_completes_sentences():
    # arrange
    sentences = [sentence(f"s{n}") for n in range(10)]  # 10 words each

    # act
    chunks = SentenceChunker().chunk(" ".join(sentences))

    # assert
    assert chunks[0] == " ".join(sentences[:8])
    # overlap: last 5 sentences (= 50 words), then the 2 new ones
    assert chunks[1] == " ".join(sentences[3:])


def test_minimum_three_sentences_overrides_word_limit():
    # arrange
    sentences = [sentence(f"s{n}", 120) for n in range(4)]

    # act
    chunks = SentenceChunker().chunk(" ".join(sentences))

    # assert
    assert chunks[0] == " ".join(sentences[:3])  # 360 words


def test_short_sentence_crossing_limit_is_included():
    # arrange
    sentences = [sentence(f"s{n}", 60) for n in range(4)] + [sentence("s4", 30), sentence("s5", 30)]

    # act
    chunks = SentenceChunker().chunk(" ".join(sentences))

    # assert
    assert chunks[0] == " ".join(sentences[:5])  # 240 + 30 crosses 250 but the sentence is <= 50 words


def test_long_sentence_crossing_limit_starts_next_chunk():
    # arrange
    sentences = [sentence(f"s{n}", 60) for n in range(5)]

    # act
    chunks = SentenceChunker().chunk(" ".join(sentences))

    # assert
    assert chunks[0] == " ".join(sentences[:4])
    assert chunks[1].endswith(sentences[4])


def test_heading_path_prefix_and_heading_lines_removed():
    # arrange
    text = "---\nlast_updated: 2025-01-01\n---\n\n# Benefits\n\n## Eligibility\n\nEmployees are eligible from day one."

    # act
    chunks = SentenceChunker().chunk(text)

    # assert
    assert chunks == ["# Benefits -> ## Eligibility\n\nEmployees are eligible from day one."]


def test_new_chunk_per_heading_without_overlap_across_headings():
    # arrange
    text = f"## A\n\n{sentence('a')} {sentence('b')}\n\n## B\n\n{sentence('c')}"

    # act
    chunks = SentenceChunker().chunk(text)

    # assert
    assert chunks == [f"## A\n\n{sentence('a')} {sentence('b')}", f"## B\n\n{sentence('c')}"]
