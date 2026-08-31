import json
from datetime import UTC, datetime, timedelta

from PIL import Image, ImageDraw

from skin_ai.agent import SkinCareAgent
from skin_ai.image_analysis import analyze_skin_image
from skin_ai.memory import LongTermMemoryRecord, LongTermMemoryStore, MemoryManager, VectorMemoryIndex
from skin_ai.recommender import CustomerProfile


def test_memory_manager_is_session_singleton() -> None:
    MemoryManager.reset_session("singleton-test")

    first = MemoryManager.for_session("singleton-test")
    second = MemoryManager.for_session("singleton-test")

    assert first is second
    assert first.short_term is second.short_term


def test_memory_manager_writes_and_reads_long_term_records(tmp_path) -> None:
    store = LongTermMemoryStore(tmp_path / "memory.jsonl")
    manager = MemoryManager(session_id="test-session", long_term=store)
    profile = CustomerProfile(goals=["hydration"], symptoms=["redness"], allergies="fragrance")
    analysis = analyze_skin_image(Image.new("RGB", (320, 320), color=(210, 170, 160)))

    manager.record_turn(
        "My redness gets worse with fragrance.",
        "Use fragrance-free barrier support.",
        profile,
        analysis,
        safety_level="none",
    )

    records = store.read_records()
    assert len(records) == 1
    assert records[0].session_id == "test-session"
    assert "redness" in records[0].tags
    assert "fragrance" in records[0].summary_text


def test_vector_memory_index_retrieves_similar_record(tmp_path) -> None:
    store = LongTermMemoryStore(tmp_path / "memory.jsonl")
    manager = MemoryManager(session_id="vector-session", long_term=store)
    profile = CustomerProfile(goals=["acne control"], symptoms=["breakouts"], budget="low")
    analysis = analyze_skin_image(Image.new("RGB", (320, 320), color=(210, 170, 160)))
    manager.record_turn("I have acne breakouts.", "Use non-comedogenic care.", profile, analysis)

    index = VectorMemoryIndex(store.read_records())
    retrieved = index.query("acne breakout routine", top_k=1)

    assert retrieved
    assert retrieved[0].score > 0


def test_long_term_memory_loads_older_records_without_new_fields(tmp_path) -> None:
    path = tmp_path / "memory.jsonl"
    payload = {
        "memory_id": "old-record",
        "session_id": "legacy-session",
        "created_at": datetime.now(UTC).isoformat(),
        "summary_text": "allergy fragrance acne",
        "structured_summary": {"allergies": ["fragrance"]},
        "tags": ["fragrance", "acne"],
        "safety_level": "none",
        "source_turn_ids": ["turn-1"],
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    records = LongTermMemoryStore(path).read_records()

    assert records[0].memory_type == "episodic"
    assert records[0].importance == 1.0
    assert not records[0].critical_health_flag


def test_time_aware_vector_index_prefers_recent_similar_memory() -> None:
    now = datetime.now(UTC)
    old_record = LongTermMemoryRecord(
        memory_id="old",
        session_id="session",
        created_at=(now - timedelta(days=180)).isoformat(),
        summary_text="acne breakout fragrance irritation",
        structured_summary={"recurring_concerns": ["acne"]},
        tags=["acne", "fragrance"],
        safety_level="none",
        source_turn_ids=["old-turn"],
    )
    recent_record = LongTermMemoryRecord(
        memory_id="recent",
        session_id="session",
        created_at=now.isoformat(),
        summary_text="acne breakout fragrance irritation",
        structured_summary={"recurring_concerns": ["acne"]},
        tags=["acne", "fragrance"],
        safety_level="none",
        source_turn_ids=["recent-turn"],
    )

    retrieved = VectorMemoryIndex([old_record, recent_record]).query("acne fragrance", top_k=2)

    assert retrieved[0].record.memory_id == "recent"


def test_vector_index_uses_importance_when_similarity_is_close() -> None:
    created_at = datetime.now(UTC).isoformat()
    low_importance = LongTermMemoryRecord(
        memory_id="routine",
        session_id="session",
        created_at=created_at,
        summary_text="pregnancy retinoid safety",
        structured_summary={"safety_flags": ["pregnancy"]},
        tags=["pregnancy", "retinoid"],
        safety_level="none",
        source_turn_ids=["routine-turn"],
        memory_type="semantic",
        importance=1.0,
    )
    high_importance = LongTermMemoryRecord(
        memory_id="safety",
        session_id="session",
        created_at=created_at,
        summary_text="pregnancy retinoid safety",
        structured_summary={"safety_flags": ["pregnancy"]},
        tags=["pregnancy", "retinoid"],
        safety_level="red_flag",
        source_turn_ids=["safety-turn"],
        memory_type="semantic",
        importance=1.8,
    )

    retrieved = VectorMemoryIndex([low_importance, high_importance]).query(
        "pregnancy retinoid safety",
        top_k=2,
    )

    assert retrieved[0].record.memory_id == "safety"


def test_critical_health_memory_has_safety_floor_even_when_old() -> None:
    old_critical = LongTermMemoryRecord(
        memory_id="allergy",
        session_id="session",
        created_at=(datetime.now(UTC) - timedelta(days=365)).isoformat(),
        summary_text="allergy to benzoyl peroxide",
        structured_summary={"allergies": ["benzoyl peroxide"]},
        tags=["allergy"],
        safety_level="none",
        source_turn_ids=["allergy-turn"],
        memory_type="semantic",
        importance=1.2,
        critical_health_flag=True,
    )

    retrieved = VectorMemoryIndex([old_critical]).query("hydration routine", top_k=1)

    assert retrieved[0].record.memory_id == "allergy"
    assert retrieved[0].score == 0.80


def test_retrieval_query_is_bounded_and_includes_multisource_signals(tmp_path) -> None:
    store = LongTermMemoryStore(tmp_path / "memory.jsonl")
    manager = MemoryManager(session_id="query-test", long_term=store)
    profile = CustomerProfile(
        goals=["acne control"],
        symptoms=["breakouts"],
        allergies="fragrance",
        pregnancy_or_medication="none",
        free_text="very long note " * 200,
    )
    analysis = analyze_skin_image(Image.new("RGB", (320, 320), color=(210, 170, 160)))

    query = manager._build_retrieval_query(
        "Can I use this serum?",
        profile,
        analysis,
        max_chars=240,
    )

    assert "Can I use this serum?" in query
    assert analysis.acne_severity.label in query
    assert "fragrance" in query
    assert len(query) <= 240


def test_assistant_cautions_do_not_trigger_future_safety_routing(tmp_path) -> None:
    store = LongTermMemoryStore(tmp_path / "memory.jsonl")
    manager = MemoryManager(session_id="routing-memory-test", long_term=store)
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))
    draw = ImageDraw.Draw(image)
    for x in range(0, 320, 8):
        shade = 150 + (x % 80)
        draw.rectangle((x, 0, x + 4, 319), fill=(shade, 130, 115))
    analysis = analyze_skin_image(image)
    agent = SkinCareAgent(memory=manager)

    agent.generate(profile, analysis, "What should I do this month to improve my skin?")
    response = agent.generate(
        profile,
        analysis,
        "Which serum or moisturizer should I use, now I have some acnes on my face?",
    )

    assert "SafetyAgent" not in response.routed_agents


def test_product_followup_uses_irritation_memory_in_direct_answer(tmp_path) -> None:
    store = LongTermMemoryStore(tmp_path / "memory.jsonl")
    manager = MemoryManager(session_id="direct-answer-memory-test", long_term=store)
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))
    draw = ImageDraw.Draw(image)
    for x in range(0, 320, 8):
        shade = 150 + (x % 80)
        draw.rectangle((x, 0, x + 4, 319), fill=(shade, 130, 115))
    analysis = analyze_skin_image(image)
    agent = SkinCareAgent(memory=manager)

    agent.generate(profile, analysis, "My skin gets irritated by fragrance. What should I avoid?")
    response = agent.generate(profile, analysis, "Can I use this serum now?")

    assert "Direct Answer" in response.message
    assert "fragrance-free" in response.message
    assert "ingredient list" in response.message
