"""Conversation memory for the multi-agent skincare demo."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from math import exp
from pathlib import Path
from typing import ClassVar

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skin_ai.config import DATA_DIR
from skin_ai.image_analysis import SkinAnalysisResult
from skin_ai.recommender import CustomerProfile

SECONDS_PER_DAY = 86_400
DEFAULT_RECENCY_HALF_LIFE_DAYS = 30.0
MIN_RECENCY_WEIGHT = 0.35
SAFETY_SCORE_FLOOR = 1.2
MAX_RETRIEVAL_QUERY_CHARS = 900


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso_datetime(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _unique_extend(target: list[str], values: list[str]) -> None:
    for value in values:
        clean = value.strip()
        if clean and clean not in target:
            target.append(clean)


@dataclass(frozen=True)
class MemoryMessage:
    role: str
    content: str
    created_at: str = field(default_factory=_now_iso)


@dataclass(frozen=True)
class MemoryTurn:
    turn_id: str
    session_id: str
    user_message: str
    assistant_message: str
    created_at: str


@dataclass
class MemorySummary:
    acne_severity_history: list[str] = field(default_factory=list)
    skin_type_history: list[str] = field(default_factory=list)
    recurring_concerns: list[str] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    current_routine: list[str] = field(default_factory=list)
    disliked_products: list[str] = field(default_factory=list)
    safety_flags: list[str] = field(default_factory=list)
    preferences: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)

    def update(
        self,
        user_message: str,
        profile: CustomerProfile | None = None,
        analysis: SkinAnalysisResult | None = None,
    ) -> None:
        text = user_message.lower()
        if profile is not None:
            _unique_extend(self.allergies, [profile.allergies] if profile.allergies else [])
            _unique_extend(
                self.current_routine,
                [profile.current_routine] if profile.current_routine else [],
            )
            _unique_extend(self.preferences, [profile.budget, profile.preference])
            _unique_extend(self.preferences, profile.goals)
            _unique_extend(self.recurring_concerns, profile.symptoms)
            if profile.pregnancy_or_medication:
                _unique_extend(self.safety_flags, [profile.pregnancy_or_medication])

        if analysis is not None:
            _unique_extend(self.acne_severity_history, [analysis.acne_severity.label])
            _unique_extend(self.skin_type_history, [analysis.skin_type.label])
            _unique_extend(self.recurring_concerns, analysis.top_concerns())

        safety_terms = [
            "painful",
            "pus",
            "swelling",
            "infection",
            "bleeding",
            "burn",
            "fever",
            "pregnancy",
            "medication",
            "stinging",
        ]
        _unique_extend(self.safety_flags, [term for term in safety_terms if term in text])

        disliked_terms = ["irritated", "burning", "worse", "allergic", "breakout"]
        if any(term in text for term in disliked_terms):
            _unique_extend(self.disliked_products, [user_message[:160]])

        if "?" in user_message:
            _unique_extend(self.open_questions, [user_message[:160]])

    def summary_text(self) -> str:
        parts = []
        if self.acne_severity_history:
            parts.append(f"acne severity: {', '.join(self.acne_severity_history[-3:])}")
        if self.skin_type_history:
            parts.append(f"skin-type hints: {', '.join(self.skin_type_history[-3:])}")
        if self.recurring_concerns:
            parts.append(f"concerns: {', '.join(self.recurring_concerns[-6:])}")
        if self.allergies:
            parts.append(f"allergies: {', '.join(self.allergies[-3:])}")
        if self.current_routine:
            parts.append(f"routine: {self.current_routine[-1]}")
        if self.safety_flags:
            parts.append(f"safety flags: {', '.join(self.safety_flags[-6:])}")
        if self.preferences:
            parts.append(f"preferences: {', '.join(self.preferences[-6:])}")
        return " | ".join(parts) if parts else "No structured memory summary yet."

    def as_markdown(self) -> str:
        fields = asdict(self)
        sections = []
        for name, values in fields.items():
            if values:
                label = name.replace("_", " ").title()
                sections.append(f"- **{label}:** {', '.join(values)}")
        return "\n".join(sections) if sections else "No structured memory summary yet."


@dataclass(frozen=True)
class LongTermMemoryRecord:
    memory_id: str
    session_id: str
    created_at: str
    summary_text: str
    structured_summary: dict[str, list[str]]
    tags: list[str]
    safety_level: str
    source_turn_ids: list[str]
    memory_type: str = "episodic"
    importance: float = 1.0
    critical_health_flag: bool = False

    def search_text(self) -> str:
        structured = " ".join(" ".join(values) for values in self.structured_summary.values())
        return f"{self.memory_type} {self.summary_text} {' '.join(self.tags)} {structured}"


@dataclass(frozen=True)
class RetrievedMemory:
    record: LongTermMemoryRecord
    score: float


@dataclass
class MemoryContext:
    recent_messages: list[MemoryMessage]
    summary: MemorySummary
    retrieved_memories: list[RetrievedMemory] = field(default_factory=list)

    def as_text(self) -> str:
        recent = " ".join(
            f"{message.role}: {message.content}"
            for message in self.recent_messages
            if message.role == "user"
        )
        retrieved = " ".join(item.record.summary_text for item in self.retrieved_memories)
        return f"{self.summary.summary_text()} {recent} {retrieved}".strip()

    def as_markdown(self) -> str:
        sections = ["### Structured Summary", self.summary.as_markdown()]
        if self.recent_messages:
            sections.append("### Recent Messages")
            sections.extend(
                f"- **{message.role.title()}**: {message.content}"
                for message in self.recent_messages
            )
        if self.retrieved_memories:
            sections.append("### Similar Long-Term Memories")
            sections.extend(
                f"- [{item.record.memory_type}] {item.record.summary_text} (score: {item.score:.2f})"
                for item in self.retrieved_memories
            )
        return "\n".join(sections)

    def as_response_markdown(self) -> str:
        """Compact memory context for inclusion in the final user-facing answer."""

        sections = ["### Structured Summary", self.summary.as_markdown()]
        if self.retrieved_memories:
            sections.append("### Similar Long-Term Memories")
            sections.extend(
                f"- [{item.record.memory_type}] {item.record.summary_text} (score: {item.score:.2f})"
                for item in self.retrieved_memories
            )
        return "\n".join(sections)


@dataclass(frozen=True)
class MemoryCompressionStats:
    original_count: int = 0
    kept_count: int = 0
    removed_count: int = 0
    compression_ratio: float = 0.0
    reason: str = "not_triggered"


@dataclass(frozen=True)
class MemoryCompressionResult:
    messages: list[MemoryMessage]
    stats: MemoryCompressionStats


class MemoryCompressor:
    """Entropy-inspired short-term memory compressor for redundant context."""

    LOW_VALUE_MESSAGES = {
        "ok",
        "okay",
        "thanks",
        "thank you",
        "好的",
        "谢谢",
        "嗯",
        "嗯嗯",
        "继续",
    }

    def __init__(self, max_messages: int, near_duplicate_threshold: float = 0.92) -> None:
        self.max_messages = max_messages
        self.near_duplicate_threshold = near_duplicate_threshold

    def compress(self, messages: list[MemoryMessage]) -> MemoryCompressionResult:
        original_count = len(messages)
        if original_count <= self.max_messages:
            return MemoryCompressionResult(
                messages=messages,
                stats=MemoryCompressionStats(
                    original_count=original_count,
                    kept_count=original_count,
                ),
            )

        filtered = self._drop_exact_duplicates(messages)
        filtered = self._drop_low_value_messages(filtered)
        filtered = self._drop_near_duplicates(filtered)
        kept = filtered[-self.max_messages :]
        kept_count = len(kept)
        removed_count = max(original_count - kept_count, 0)
        ratio = round(removed_count / original_count, 3) if original_count else 0.0
        return MemoryCompressionResult(
            messages=kept,
            stats=MemoryCompressionStats(
                original_count=original_count,
                kept_count=kept_count,
                removed_count=removed_count,
                compression_ratio=ratio,
                reason="threshold_exceeded",
            ),
        )

    def _normalise(self, content: str) -> str:
        return " ".join(content.lower().split())

    def _drop_exact_duplicates(self, messages: list[MemoryMessage]) -> list[MemoryMessage]:
        seen = set()
        kept = []
        for message in messages:
            digest = hashlib.md5(
                f"{message.role}:{self._normalise(message.content)}".encode("utf-8")
            ).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            kept.append(message)
        return kept

    def _drop_low_value_messages(self, messages: list[MemoryMessage]) -> list[MemoryMessage]:
        return [
            message
            for message in messages
            if self._normalise(message.content) not in self.LOW_VALUE_MESSAGES
        ]

    def _drop_near_duplicates(self, messages: list[MemoryMessage]) -> list[MemoryMessage]:
        if len(messages) < 3:
            return messages
        try:
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
            matrix = vectorizer.fit_transform([message.content for message in messages])
            similarities = cosine_similarity(matrix)
        except ValueError:
            return messages

        keep_indices = []
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            is_duplicate = False
            for kept_index in keep_indices:
                same_role = message.role == messages[kept_index].role
                too_similar = similarities[index, kept_index] >= self.near_duplicate_threshold
                if same_role and too_similar:
                    is_duplicate = True
                    break
            if not is_duplicate:
                keep_indices.append(index)
        return [messages[index] for index in sorted(keep_indices)]


@dataclass
class ShortTermMemory:
    """Session-level short-term memory shared by all agents in the same conversation."""

    session_id: str = "default"
    max_recent_turns: int = 5
    messages: list[MemoryMessage] = field(default_factory=list)
    structured_summary: MemorySummary = field(default_factory=MemorySummary)
    _seen_hashes: set[str] = field(default_factory=set)
    compressor: MemoryCompressor = field(init=False)
    last_compression: MemoryCompressionStats = field(default_factory=MemoryCompressionStats)

    def __post_init__(self) -> None:
        self.compressor = MemoryCompressor(max_messages=self.max_recent_turns * 2)

    @property
    def summary(self) -> str:
        return self.structured_summary.summary_text()

    def _hash(self, role: str, content: str) -> str:
        normalized = " ".join(content.lower().split())
        return hashlib.md5(f"{role}:{normalized}".encode("utf-8")).hexdigest()

    def add_message(self, role: str, content: str) -> bool:
        clean_content = content.strip()
        if not clean_content:
            return False
        digest = self._hash(role, clean_content)
        if digest in self._seen_hashes:
            return False
        self._seen_hashes.add(digest)
        self.messages.append(MemoryMessage(role=role, content=clean_content))
        self._compress_if_needed()
        return True

    def record_exchange(self, user_message: str, assistant_message: str) -> None:
        self.add_message("user", user_message)
        self.add_message("assistant", assistant_message)

    def record_turn(
        self,
        user_message: str,
        assistant_message: str,
        profile: CustomerProfile | None = None,
        analysis: SkinAnalysisResult | None = None,
    ) -> MemoryTurn:
        self.record_exchange(user_message, assistant_message)
        self.structured_summary.update(user_message, profile, analysis)
        return MemoryTurn(
            turn_id=str(uuid.uuid4()),
            session_id=self.session_id,
            user_message=user_message,
            assistant_message=assistant_message,
            created_at=_now_iso(),
        )

    def _compress_if_needed(self) -> None:
        result = self.compressor.compress(self.messages)
        self.messages = result.messages
        self.last_compression = result.stats

    def recent_context(self) -> list[MemoryMessage]:
        return list(self.messages[-self.max_recent_turns * 2 :])

    def as_markdown(self) -> str:
        sections = ["### Structured Summary", self.structured_summary.as_markdown()]
        if self.last_compression.removed_count:
            sections.append(
                "### Compression\n"
                f"- Removed messages: {self.last_compression.removed_count}\n"
                f"- Compression ratio: {self.last_compression.compression_ratio:.0%}"
            )
        if self.recent_context():
            sections.append("### Recent Messages")
            sections.extend(
                f"- **{message.role.title()}**: {message.content}"
                for message in self.recent_context()
            )
        return "\n".join(sections)


class ConversationMemory(ShortTermMemory):
    """Backward-compatible alias for the previous short-term memory class."""


class LongTermMemoryStore:
    """Append-only JSONL store for cross-session summaries."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DATA_DIR / "memory" / "long_term_memory.jsonl"

    def append(self, record: LongTermMemoryRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def read_records(self) -> list[LongTermMemoryRecord]:
        if not self.path.exists():
            return []
        records = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                payload.setdefault("memory_type", "episodic")
                payload.setdefault("importance", 1.0)
                payload.setdefault("critical_health_flag", False)
                records.append(LongTermMemoryRecord(**payload))
        return records

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()


class VectorMemoryIndex:
    """Lightweight vector retrieval baseline using TF-IDF and cosine similarity."""

    def __init__(
        self,
        records: list[LongTermMemoryRecord] | None = None,
        recency_half_life_days: float = DEFAULT_RECENCY_HALF_LIFE_DAYS,
    ) -> None:
        self.records = records or []
        self.recency_half_life_days = recency_half_life_days

    def refresh(self, records: list[LongTermMemoryRecord]) -> None:
        self.records = records

    def _recency_weight(self, created_at: str, now: datetime | None = None) -> float:
        parsed = _parse_iso_datetime(created_at)
        if parsed is None:
            return MIN_RECENCY_WEIGHT
        reference = now or datetime.now(UTC)
        age_days = max((reference - parsed).total_seconds() / SECONDS_PER_DAY, 0.0)
        decay = exp(-age_days / max(self.recency_half_life_days, 1.0))
        return max(decay, MIN_RECENCY_WEIGHT)

    def _weighted_score(self, semantic_score: float, record: LongTermMemoryRecord) -> float:
        recency = self._recency_weight(record.created_at)
        importance = min(max(record.importance, 0.2), 2.0)
        base_score = float(semantic_score) * recency * importance
        is_critical = (
            record.critical_health_flag
            or record.safety_level != "none"
            or record.importance >= 1.5
        )
        safety_floor = SAFETY_SCORE_FLOOR if is_critical else 0.0
        return min(max(base_score, safety_floor), 1.0)

    def query(
        self,
        query_text: str,
        top_k: int = 3,
        memory_type: str | None = None,
    ) -> list[RetrievedMemory]:
        candidate_records = [
            record for record in self.records if memory_type is None or record.memory_type == memory_type
        ]
        if not candidate_records or not query_text.strip():
            return []
        documents = [record.search_text() for record in candidate_records]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(documents + [query_text])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        weighted_scores = [
            (index, self._weighted_score(float(score), candidate_records[index]))
            for index, score in enumerate(scores)
        ]
        ranked = sorted(weighted_scores, key=lambda item: item[1], reverse=True)[:top_k]
        return [
            RetrievedMemory(record=candidate_records[index], score=float(score))
            for index, score in ranked
            if score > 0
        ]


class MemoryManager:
    """Unified entry point for short-term, long-term, and vector memory."""

    _instances: ClassVar[dict[str, "MemoryManager"]] = {}

    def __init__(
        self,
        session_id: str = "default",
        short_term: ShortTermMemory | None = None,
        long_term: LongTermMemoryStore | None = None,
        vector_index: VectorMemoryIndex | None = None,
    ) -> None:
        self.session_id = session_id
        self.short_term = short_term or ShortTermMemory(session_id=session_id)
        self.long_term = long_term or LongTermMemoryStore()
        self.vector_index = vector_index or VectorMemoryIndex(self.long_term.read_records())
        self.last_context: MemoryContext | None = None

    @classmethod
    def for_session(cls, session_id: str = "default") -> "MemoryManager":
        if session_id not in cls._instances:
            cls._instances[session_id] = cls(session_id=session_id)
        return cls._instances[session_id]

    @classmethod
    def reset_session(cls, session_id: str = "default") -> None:
        cls._instances.pop(session_id, None)

    @property
    def messages(self) -> list[MemoryMessage]:
        return self.short_term.messages

    @property
    def summary(self) -> str:
        return self.short_term.summary

    @property
    def structured_summary(self) -> MemorySummary:
        return self.short_term.structured_summary

    def record_exchange(self, user_message: str, assistant_message: str) -> None:
        self.short_term.record_exchange(user_message, assistant_message)

    def retrieve_context(
        self,
        user_message: str,
        profile: CustomerProfile | None = None,
        analysis: SkinAnalysisResult | None = None,
        top_k: int = 3,
    ) -> MemoryContext:
        query_text = self._build_retrieval_query(user_message, profile, analysis)
        records = self.long_term.read_records()
        self.vector_index.refresh(records)
        self.last_context = MemoryContext(
            recent_messages=self.short_term.recent_context(),
            summary=self.short_term.structured_summary,
            retrieved_memories=self.vector_index.query(query_text, top_k=top_k),
        )
        return self.last_context

    def _build_retrieval_query(
        self,
        user_message: str,
        profile: CustomerProfile | None = None,
        analysis: SkinAnalysisResult | None = None,
        max_chars: int = MAX_RETRIEVAL_QUERY_CHARS,
    ) -> str:
        query_parts = [user_message]
        summary = self.short_term.structured_summary
        query_parts.extend(summary.safety_flags[-6:])
        query_parts.extend(summary.allergies[-3:])
        query_parts.extend(summary.disliked_products[-3:])
        if profile is not None:
            query_parts.extend(profile.goals)
            query_parts.extend(profile.symptoms)
            query_parts.extend(
                [
                    profile.allergies,
                    profile.pregnancy_or_medication,
                    profile.preference,
                ]
            )
        if analysis is not None:
            query_parts.extend(
                [
                    analysis.acne_severity.label,
                    analysis.skin_type.label,
                    *analysis.top_concerns(),
                ]
            )
        query_parts.append(self.summary)
        if profile is not None:
            query_parts.append(profile.free_text)

        compressed_parts: list[str] = []
        remaining = max_chars
        for part in query_parts:
            clean = " ".join(part.split()) if part else ""
            if not clean or remaining <= 0:
                continue
            if len(clean) > remaining:
                compressed_parts.append(clean[:remaining])
                break
            compressed_parts.append(clean)
            remaining -= len(clean) + 1
        return " ".join(compressed_parts)

    def record_turn(
        self,
        user_message: str,
        assistant_message: str,
        profile: CustomerProfile | None = None,
        analysis: SkinAnalysisResult | None = None,
        safety_level: str = "none",
    ) -> MemoryTurn:
        turn = self.short_term.record_turn(user_message, assistant_message, profile, analysis)
        record = LongTermMemoryRecord(
            memory_id=str(uuid.uuid4()),
            session_id=self.session_id,
            created_at=_now_iso(),
            summary_text=self.summary,
            structured_summary=asdict(self.short_term.structured_summary),
            tags=self._tags_from_summary(),
            safety_level=safety_level,
            source_turn_ids=[turn.turn_id],
            memory_type=self._memory_type_for_turn(profile, safety_level),
            importance=self._importance_for_turn(profile, safety_level),
            critical_health_flag=self._is_critical_health_flag(profile, safety_level),
        )
        self.long_term.append(record)
        self.vector_index.refresh(self.long_term.read_records())
        return turn

    def _tags_from_summary(self) -> list[str]:
        tags = []
        summary = self.short_term.structured_summary
        _unique_extend(tags, summary.acne_severity_history)
        _unique_extend(tags, summary.skin_type_history)
        _unique_extend(tags, summary.recurring_concerns)
        _unique_extend(tags, summary.safety_flags)
        _unique_extend(tags, summary.preferences)
        return tags

    def _memory_type_for_turn(
        self,
        profile: CustomerProfile | None,
        safety_level: str,
    ) -> str:
        if safety_level != "none":
            return "semantic"
        if profile is None:
            return "episodic"
        stable_fields = [
            profile.allergies,
            profile.pregnancy_or_medication,
            profile.current_routine,
        ]
        return "semantic" if any(field.strip() for field in stable_fields) else "episodic"

    def _importance_for_turn(
        self,
        profile: CustomerProfile | None,
        safety_level: str,
    ) -> float:
        importance = 1.0
        if safety_level != "none":
            importance += 0.45
        if profile is not None:
            if profile.pregnancy_or_medication.strip():
                importance += 0.30
            if profile.allergies.strip():
                importance += 0.20
            if profile.current_routine.strip():
                importance += 0.10
        return round(min(importance, 2.0), 2)

    def _is_critical_health_flag(
        self,
        profile: CustomerProfile | None,
        safety_level: str,
    ) -> bool:
        if safety_level != "none":
            return True
        if profile is None:
            return False
        return bool(profile.allergies.strip() or profile.pregnancy_or_medication.strip())

    def as_markdown(self) -> str:
        if self.last_context is not None:
            return self.last_context.as_markdown()
        return self.short_term.as_markdown()
