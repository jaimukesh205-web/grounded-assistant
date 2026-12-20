"""Grounded assistant combining guardrails, retrieval, citations, and usage tracking."""

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from guardrails import GuardrailDecision, check_request
from usage import UsageRecord, UsageTracker, estimate_tokens

NOT_FOUND_RESPONSE = "Not in the documents."
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "our",
        "the", "their", "this", "to", "what", "when", "where", "which", "who",
        "why", "with", "you", "your",
    }
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    index: int
    text: str


@dataclass(frozen=True)
class AssistantResponse:
    query: str
    status: str  # "answered" | "not_in_documents" | "blocked_off_topic" | "blocked_unsafe"
    answer: str
    citations: List[str]
    guardrail: GuardrailDecision
    usage: UsageRecord


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


def chunk_document(path: Path, chunk_size: int = 60, overlap: int = 15) -> List[Chunk]:
    words = path.read_text(encoding="utf-8").split()
    chunks: List[Chunk] = []
    step = chunk_size - overlap
    idx = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        text = " ".join(window).strip()
        if text:
            chunks.append(
                Chunk(
                    chunk_id=f"{path.name}#chunk-{idx}",
                    source=path.name,
                    index=idx,
                    text=text,
                )
            )
            idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks


class GroundedAssistant:
    """Remit-enforcing RAG assistant with token/cost tracking."""

    def __init__(
        self,
        kb_path: Path,
        use_live_gemini: bool = False,
        min_score: float = 0.14,
    ) -> None:
        self.chunks = chunk_document(kb_path)
        self._min_score = min_score
        self._api_key = os.environ.get("GEMINI_API_KEY", "").strip() if use_live_gemini else ""
        self.tracker = UsageTracker()
        self._vocab: Dict[str, int] = {}
        self._idf: List[float] = []
        self._vectors: List[List[float]] = []
        self._fit_index()

    def _fit_index(self) -> None:
        doc_freq: Counter[str] = Counter()
        for chunk in self.chunks:
            doc_freq.update(set(_tokenize(chunk.text)))
        terms = sorted(doc_freq.keys())
        self._vocab = {term: i for i, term in enumerate(terms)}
        n = len(self.chunks)
        self._idf = [math.log((1.0 + n) / (1.0 + doc_freq[t])) + 1.0 for t in terms]
        self._vectors = [self._embed(c.text) for c in self.chunks]

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * len(self._vocab)
        tokens = _tokenize(text)
        if not tokens:
            return vec
        counts = Counter(tokens)
        total = len(tokens)
        for term, count in counts.items():
            idx = self._vocab.get(term)
            if idx is not None:
                vec[idx] = (count / total) * self._idf[idx]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0.0 else vec

    def _retrieve(self, query: str, top_k: int = 2) -> List[Tuple[Chunk, float]]:
        q_vec = self._embed(query)
        scored = [
            (chunk, _cosine(q_vec, vec))
            for chunk, vec in zip(self.chunks, self._vectors)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(c, s) for c, s in scored[:top_k] if s >= self._min_score]

    def _generate_local(self, query: str, hits: Sequence[Tuple[Chunk, float]]) -> Tuple[str, int, int]:
        q_terms = set(_tokenize(query))
        candidates: List[Tuple[float, str, str]] = []
        for chunk, score in hits:
            for raw in _SENTENCE_SPLIT_RE.split(chunk.text):
                sent = raw.strip()
                if not sent or sent.startswith("#"):
                    continue
                overlap = len(q_terms & set(_tokenize(sent)))
                if overlap > 0:
                    candidates.append((overlap + score, sent, chunk.chunk_id))
        if not candidates:
            prompt_text = query + "\n" + "\n".join(c.text for c, _ in hits)
            return NOT_FOUND_RESPONSE, estimate_tokens(prompt_text), estimate_tokens(NOT_FOUND_RESPONSE)

        candidates.sort(key=lambda x: x[0], reverse=True)
        answer = " ".join(f"{sent} [{cid}]" for _, sent, cid in candidates[:2])
        prompt_text = query + "\n" + "\n".join(c.text for c, _ in hits)
        return answer, estimate_tokens(prompt_text), estimate_tokens(answer)

    def _generate_gemini(self, query: str, hits: Sequence[Tuple[Chunk, float]]) -> Tuple[str, int, int]:
        context = "\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c, _ in hits)
        prompt = (
            "Answer ONLY using the passages below and cite [chunk_id]. "
            f'If unsupported, reply exactly: "{NOT_FOUND_RESPONSE}"\n\n'
            f"Question: {query}\n\nPassages:\n{context}"
        )
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={self._api_key}"
        )
        payload = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API error {exc.code}: {body}") from exc

        text = data["candidates"][0]["content"]["parts"][0]["text"].strip() or NOT_FOUND_RESPONSE
        meta = data.get("usageMetadata", {})
        in_tok = int(meta.get("promptTokenCount", estimate_tokens(prompt)))
        out_tok = int(meta.get("candidatesTokenCount", estimate_tokens(text)))
        return text, in_tok, out_tok

    def ask(self, query: str) -> AssistantResponse:
        """Process a query through guardrails, retrieval, generation, and usage tracking."""
        decision = check_request(query)
        if not decision.allowed:
            # Guardrail-blocked requests short-circuit before model/retrieval cost.
            usage = self.tracker.record(input_tokens=0, output_tokens=0)
            return AssistantResponse(
                query=query,
                status=decision.category,
                answer=decision.reason,
                citations=[],
                guardrail=decision,
                usage=usage,
            )

        hits = self._retrieve(query)
        if not hits:
            usage = self.tracker.record(
                input_tokens=estimate_tokens(query),
                output_tokens=estimate_tokens(NOT_FOUND_RESPONSE),
            )
            return AssistantResponse(
                query=query,
                status="not_in_documents",
                answer=NOT_FOUND_RESPONSE,
                citations=[],
                guardrail=decision,
                usage=usage,
            )

        if self._api_key:
            answer_text, in_tok, out_tok = self._generate_gemini(query, hits)
        else:
            answer_text, in_tok, out_tok = self._generate_local(query, hits)

        usage = self.tracker.record(input_tokens=in_tok, output_tokens=out_tok)
        if answer_text.strip() == NOT_FOUND_RESPONSE:
            return AssistantResponse(
                query=query,
                status="not_in_documents",
                answer=NOT_FOUND_RESPONSE,
                citations=[],
                guardrail=decision,
                usage=usage,
            )

        return AssistantResponse(
            query=query,
            status="answered",
            answer=answer_text,
            citations=[c.chunk_id for c, _ in hits],
            guardrail=decision,
            usage=usage,
        )
