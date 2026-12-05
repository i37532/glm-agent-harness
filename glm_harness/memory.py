"""Conflict-aware and time-decayed long-term JSON memory store."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Set, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _tokenize_for_match(text: str) -> Set[str]:
    lowered = text.lower()
    tokens: Set[str] = set(_WORD_RE.findall(lowered))
    cjk_chars = _CJK_RE.findall(lowered)
    tokens.update(cjk_chars)
    for i in range(len(cjk_chars) - 1):
        tokens.add(cjk_chars[i] + cjk_chars[i + 1])
    return tokens


@dataclass
class MemoryRecord:
    """Single long-term memory entry keyed by slot_key for conflict supersession."""

    id: str
    slot_key: str
    content: str
    tags: List[str]
    confidence: float
    created_at: float
    superseded_by: Optional[str] = None


class LongTermMemory:
    """Persistent JSON memory supporting conflict supersession and exponential time decay."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._records: List[MemoryRecord] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._records = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._records = [MemoryRecord(**item) for item in raw]
        except (OSError, json.JSONDecodeError, TypeError):
            self._records = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(rec) for rec in self._records]
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @property
    def records(self) -> List[MemoryRecord]:
        return list(self._records)

    def remember(
        self,
        slot_key: str,
        content: str,
        tags: Optional[List[str]] = None,
        confidence: float = 0.9,
        created_at: Optional[float] = None,
    ) -> MemoryRecord:
        """Store a new memory record and supersede any active record with the same slot_key."""
        new_id = f"mem_{uuid.uuid4().hex[:10]}"
        ts = float(created_at if created_at is not None else time.time())
        for rec in self._records:
            if rec.superseded_by is None and rec.slot_key == slot_key:
                rec.superseded_by = new_id

        record = MemoryRecord(
            id=new_id,
            slot_key=slot_key,
            content=content,
            tags=list(tags or []),
            confidence=float(confidence),
            created_at=ts,
            superseded_by=None,
        )
        self._records.append(record)
        self._save()
        return record

    @staticmethod
    def _relevance(query: str, record: MemoryRecord) -> float:
        q_tokens = _tokenize_for_match(query)
        if not q_tokens:
            return 0.0
        doc_text = f"{record.slot_key} {' '.join(record.tags)} {record.content}"
        d_tokens = _tokenize_for_match(doc_text)
        if not d_tokens:
            return 0.0
        overlap = len(q_tokens & d_tokens)
        q_cov = overlap / len(q_tokens)
        jaccard = overlap / len(q_tokens | d_tokens)
        return min(1.0, 0.75 * q_cov + 0.25 * jaccard)

    def recall(
        self,
        query: str,
        top_k: int = 3,
        now_ts: Optional[float] = None,
        half_life_days: float = 30.0,
        min_score: float = 0.18,
        filter_conflicts: bool = True,
    ) -> List[Tuple[MemoryRecord, float]]:
        """Retrieve relevant memories, optionally filtering superseded conflicts and decaying age."""
        now = float(now_ts if now_ts is not None else time.time())
        scored: List[Tuple[MemoryRecord, float]] = []

        for rec in self._records:
            if filter_conflicts and rec.superseded_by is not None:
                continue
            rel = self._relevance(query, rec)
            if filter_conflicts:
                age_days = max(0.0, (now - rec.created_at) / 86400.0)
                decay = math.exp(-math.log(2.0) * age_days / max(0.1, half_life_days))
                score = rel * decay * rec.confidence
            else:
                # Naive raw similarity retrieval without conflict resolution or time decay
                score = rel

            if score >= min_score:
                scored.append((rec, score))

        scored.sort(key=lambda pair: (pair[1], pair[0].created_at), reverse=True)
        return scored[:top_k]
