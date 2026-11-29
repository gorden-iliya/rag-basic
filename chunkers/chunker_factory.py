from enum import StrEnum, auto
from typing import List
from pathlib import Path

from chunkers.chunker import Chunker
from chunkers.basic_chunker import BasicChunker
from chunkers.doc_chunker import DocChunker
from chunkers.semantic_chunker import SemanticChunker
from chunkers.sentence_chunker import SentenceChunker

ROOT = Path(__file__).resolve().parent.parent

"""Chunk type enum"""
class ChunkType(StrEnum):
    BASIC = auto()
    DOC = auto()
    SENTENCE = auto()
    SEMANTIC = auto()


def get_index_path(name: str, type:str):
    return ROOT / "data" / "indexes" / f"{name}_{type}.faiss"

def get_chunks_path(name: str, type:str):
    return ROOT / "data" / "chunks" / f"{name}_{type}.json"


"""Data chunk factory class for handling various chunk types"""
class ChunkerFactory:

    _chunker: Chunker

    def make_chunks(self, text: List[str]):
        return self._chunker.chunk(text)

    def __init__(self, chunk_type: ChunkType):
        match chunk_type:
            case ChunkType.BASIC:
                self._chunker = BasicChunker()
            case ChunkType.DOC:
                self._chunker = DocChunker()
            case ChunkType.SENTENCE:
                self._chunker = SentenceChunker()
            case ChunkType.SEMANTIC:
                self._chunker = SemanticChunker()
