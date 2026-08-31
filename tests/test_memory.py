from skin_ai.memory import ConversationMemory
from skin_ai.memory import MemoryCompressor, MemoryMessage
from skin_ai.recommender import CustomerProfile


def test_memory_deduplicates_messages() -> None:
    memory = ConversationMemory()

    assert memory.add_message("user", "What should I use?")
    assert not memory.add_message("user", "  what   should i use?  ")
    assert len(memory.messages) == 1


def test_memory_keeps_recent_turns() -> None:
    memory = ConversationMemory(max_recent_turns=2)

    for index in range(4):
        memory.record_exchange(f"user question {index}", f"assistant answer {index}")

    assert len(memory.messages) <= 4
    assert any(message.content == "user question 3" for message in memory.messages)


def test_memory_structured_summary_keeps_profile_signals() -> None:
    memory = ConversationMemory()
    profile = CustomerProfile(
        goals=["redness reduction"],
        symptoms=["stinging"],
        allergies="fragrance",
        current_routine="cleanser and sunscreen",
        budget="medium",
        preference="home care",
    )

    memory.record_turn("My skin is stinging after a toner?", "Use a gentler routine.", profile)

    assert "fragrance" in memory.structured_summary.allergies
    assert "stinging" in memory.structured_summary.safety_flags
    assert "cleanser and sunscreen" in memory.structured_summary.current_routine


def test_memory_compressor_filters_low_value_messages() -> None:
    memory = ConversationMemory(max_recent_turns=1)

    memory.add_message("user", "thanks")
    memory.add_message("assistant", "okay")
    memory.add_message("user", "I am allergic to fragrance")

    assert memory.last_compression.removed_count >= 1
    assert all("thanks" not in message.content.lower() for message in memory.messages)
    assert any("fragrance" in message.content.lower() for message in memory.messages)


def test_memory_compressor_drops_near_duplicates() -> None:
    compressor = MemoryCompressor(max_messages=2, near_duplicate_threshold=0.5)
    messages = [
        MemoryMessage("user", "I have acne breakouts on my cheeks"),
        MemoryMessage("user", "I have acne breakout on my cheek"),
        MemoryMessage("assistant", "Use non-comedogenic skincare"),
    ]

    result = compressor.compress(messages)

    assert result.stats.removed_count >= 1
    assert len(result.messages) <= 2
