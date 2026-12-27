"""Tests for the cache of answers."""

from cache import AnswerCache

ANSWER = {"answer": "28 days", "sources": []}


def test_the_same_question_in_another_spelling_is_found():
    cache = AnswerCache("v1")
    cache.put("How many vacation days do I get?", ANSWER)
    assert cache.get("  how many vacation  days do I get ") == ANSWER


def test_a_similar_question_is_not_found():
    cache = AnswerCache("v1")
    cache.put("How many vacation days do full-time employees get?", ANSWER)
    assert cache.get("How many vacation days do part-time employees get?") is None


def test_a_new_version_does_not_see_old_answers():
    cache = AnswerCache("v1")
    cache.put("How many days?", ANSWER)
    cache.version = "v2"
    assert cache.get("How many days?") is None


def test_an_old_answer_is_thrown_away():
    now = [0.0]
    cache = AnswerCache("v1", max_seconds=60, clock=lambda: now[0])
    cache.put("How many days?", ANSWER)
    now[0] = 61
    assert cache.get("How many days?") is None


def test_a_full_cache_keeps_what_was_used_last():
    cache = AnswerCache("v1", max_items=2)
    cache.put("one", ANSWER)
    cache.put("two", ANSWER)
    cache.get("one")
    cache.put("three", ANSWER)
    assert cache.get("one") and cache.get("three")
    assert cache.get("two") is None
