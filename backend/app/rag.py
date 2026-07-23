import math
import re
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional

from .models import Answer, Chunk, SearchResult


class CourseRAG:
    """A transparent offline RAG baseline using character n-gram vectors."""

    def __init__(
        self,
        min_score: float = 0.02,
        generator: Optional[Callable[[str, List[SearchResult]], str]] = None,
    ):
        self.min_score = min_score
        self.generator = generator
        self._chunks: List[Chunk] = []
        self._document_frequency: Counter = Counter()
        self._vectors: List[Dict[str, float]] = []

    def index(self, chunks: Iterable[Chunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            raise ValueError("Cannot build an index without document chunks")
        token_sets = [set(_vector_terms(chunk.text)) for chunk in self._chunks]
        self._document_frequency = Counter(
            term for token_set in token_sets for term in token_set
        )
        self._vectors = [self._tfidf(chunk.text) for chunk in self._chunks]

    def search(self, question: str, top_k: int = 5) -> List[SearchResult]:
        if not self._vectors:
            raise RuntimeError("Call index() before search()")
        if not question.strip():
            raise ValueError("Question cannot be empty")

        query = self._tfidf(question)
        scores = [_cosine(query, vector) for vector in self._vectors]
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[
            : max(1, top_k)
        ]
        return [SearchResult(self._chunks[i], scores[i]) for i in ranked]

    def _tfidf(self, text: str) -> Dict[str, float]:
        counts = Counter(_vector_terms(text))
        total = sum(counts.values()) or 1
        document_count = len(self._chunks)
        return {
            term: (count / total)
            * (math.log((1 + document_count) / (1 + self._document_frequency[term])) + 1)
            for term, count in counts.items()
        }

    def answer(self, question: str, top_k: int = 3) -> Answer:
        results = self.search(question, top_k=top_k)
        useful = [result for result in results if result.score >= self.min_score]
        if not useful:
            return Answer(
                text="当前课程资料中没有找到足够依据，无法可靠回答这个问题。",
                sources=[],
                grounded=False,
            )

        if self.generator:
            answer_text = self.generator(question, useful)
        else:
            statements = _select_statements(question, useful)
            answer_text = "根据课程资料中的相关原文：" + " ".join(statements)
        return Answer(text=answer_text, sources=useful, grounded=True)


def _select_statements(question: str, results: List[SearchResult]) -> List[str]:
    candidates = []
    question_terms = set(_ngrams(question, 2))
    asks_for_explanation = any(word in question for word in ("什么", "哪些", "如何", "怎么", "区别"))
    selection_limit = (
        1
        if any(pattern in question for pattern in ("什么是", "指的是什么", "如何定义"))
        else 2
    )
    for result in results:
        sentences = re.split(r"(?<=[。！？!?；;])\s*|\n+", result.chunk.text)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            overlap = len(question_terms.intersection(_ngrams(sentence, 2)))
            answer_cue_bonus = (
                3
                if asks_for_explanation
                and any(cue in sentence for cue in ("是指", "包括", "分为", "通过", "区别在于"))
                else 0
            )
            candidates.append((overlap + answer_cue_bonus, result.score, sentence))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: List[str] = []
    for _, _, sentence in candidates:
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) == selection_limit:
            break
    return selected


def _ngrams(text: str, size: int) -> List[str]:
    compact = re.sub(r"\s+", "", text.lower())
    return [compact[i : i + size] for i in range(max(0, len(compact) - size + 1))]


def _vector_terms(text: str) -> List[str]:
    return [
        term
        for size in (2, 3, 4)
        for term in _ngrams(text, size)
        if term.strip("，。！？、；：,.!?;:()（）[]【】")
    ]


def _cosine(left: Dict[str, float], right: Dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    common = set(left).intersection(right)
    dot = sum(left[term] * right[term] for term in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0
