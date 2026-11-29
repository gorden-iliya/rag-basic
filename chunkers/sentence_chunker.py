"""Sentence chunker - used for explanatory text. 3-8 sentences per chunk"""

from typing import List

from chunkers.chunker import Chunker
from chunkers.markdown_utils import marked_path, overlap_sentences, split_sections, split_sentences, with_prefix, word_count


class SentenceChunker(Chunker):
    CHUNK_WORDS = 250
    MIN_SENTENCES = 3
    MAX_SENTENCES = 8
    MAX_CROSSING_SENTENCE_WORDS = 50

    def chunk(self, text: str) -> List[str]:
        chunks = []
        for section in split_sections(text):
            prefix = marked_path(section.path)
            for group in self.group_sentences(split_sentences(section.body)):
                chunks.append(with_prefix(prefix, " ".join(group)))
        return chunks

    def group_sentences(self, sentences: List[str], with_overlap: bool = True) -> List[List[str]]:
        """Group one section's sentences into chunks.

        Precedence: section end > 3-sentence minimum > 250-word rule; 8 sentences is a hard maximum.
        Overlap sentences count toward the limits, and every chunk gets at least one new sentence.
        """
        groups: List[List[str]] = []
        overlap: List[str] = []
        i = 0
        while i < len(sentences):
            group = list(overlap)
            words = sum(word_count(s) for s in group)
            new = 0
            while i < len(sentences):
                sentence_words = word_count(sentences[i])
                if new and len(group) >= self.MAX_SENTENCES:
                    break
                if new and len(group) >= self.MIN_SENTENCES and (
                    words >= self.CHUNK_WORDS
                    or (words + sentence_words > self.CHUNK_WORDS
                        and sentence_words > self.MAX_CROSSING_SENTENCE_WORDS)
                ):
                    break
                group.append(sentences[i])
                words += sentence_words
                new += 1
                i += 1
            groups.append(group)
            if with_overlap:
                # Cap leaves room for at least one new sentence under the 8-sentence maximum.
                overlap = overlap_sentences(group, self.OVERLAP_WORDS, self.MAX_SENTENCES - 1)
        return groups
