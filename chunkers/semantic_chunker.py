"""Semantic chunker - used for policies, legal, research. Split where the topic changes"""

from typing import List

import numpy as np

from bedrock_client import embed
from chunkers.chunker import Chunker
from chunkers.markdown_utils import marked_path, overlap_sentences, split_sections, split_sentences, with_prefix
from chunkers.sentence_chunker import SentenceChunker


class SemanticChunker(Chunker):
    PERCENTILE = 95
    WINDOW = 1                  # neighbours on each side embedded with a sentence
    MIN_DOCUMENT_SENTENCES = 5  # below this the percentile is meaningless -> SentenceChunker

    def __init__(self):
        self._sentence_chunker = SentenceChunker()

    def chunk(self, text: str) -> List[str]:
        sections = [(s, split_sentences(s.body)) for s in split_sections(text)]
        sections = [(section, sentences) for section, sentences in sections if sentences]
        if sum(len(sentences) for _, sentences in sections) < self.MIN_DOCUMENT_SENTENCES:
            return self._sentence_chunker.chunk(text)

        # Pass 1: distances inside each section, one threshold for the whole document.
        distances = [self._distances(sentences) for _, sentences in sections]
        all_distances = [d for section_distances in distances for d in section_distances]
        threshold = float(np.percentile(all_distances, self.PERCENTILE)) if all_distances else None

        # Pass 2: cut each section with that threshold.
        chunks = []
        for (section, sentences), section_distances in zip(sections, distances):
            breaks = [] if threshold is None else [i + 1 for i, d in enumerate(section_distances) if d > threshold]
            groups = self._split_at(sentences, breaks)
            groups = self._merge_small(groups)
            groups = [sub for group in groups
                      for sub in self._sentence_chunker.group_sentences(group, with_overlap=False)]
            groups = self._add_overlap(groups)
            prefix = marked_path(section.path)
            chunks.extend(with_prefix(prefix, " ".join(group)) for group in groups)
        return chunks

    def _distances(self, sentences: List[str]) -> List[float]:
        """d[i] = cosine distance between the windows around sentence i and i+1 (one section only)."""
        if len(sentences) < 2:
            return []  # nothing to compare - no embedding call
        windows = [" ".join(sentences[max(0, i - self.WINDOW): i + self.WINDOW + 1])
                   for i in range(len(sentences))]
        vectors = np.array([embed(window) for window in windows], dtype="float32")
        # embed() returns unit vectors, so the dot product is the cosine similarity.
        return (1 - np.sum(vectors[:-1] * vectors[1:], axis=1)).tolist()

    @staticmethod
    def _split_at(sentences: List[str], breaks: List[int]) -> List[List[str]]:
        bounds = [0] + breaks + [len(sentences)]
        return [sentences[start:end] for start, end in zip(bounds, bounds[1:]) if end > start]

    def _merge_small(self, groups: List[List[str]]) -> List[List[str]]:
        """Groups under 3 sentences merge into the previous group (the first one into the next)."""
        merged: List[List[str]] = []
        for group in groups:
            if merged and len(group) < SentenceChunker.MIN_SENTENCES:
                merged[-1] = merged[-1] + group
            else:
                merged.append(list(group))
        if len(merged) > 1 and len(merged[0]) < SentenceChunker.MIN_SENTENCES:
            merged[1] = merged[0] + merged[1]
            del merged[0]
        return merged

    def _add_overlap(self, groups: List[List[str]]) -> List[List[str]]:
        result = groups[:1]
        for previous, group in zip(groups, groups[1:]):
            tail = overlap_sentences(previous, self.OVERLAP_WORDS, SentenceChunker.MAX_SENTENCES - 1)
            result.append(tail + group)
        return result
