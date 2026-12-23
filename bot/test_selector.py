"""Unit tests for fufufafa-bot selector modes and helpers."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

BOT_DIR = Path(__file__).resolve().parent
RAW_DIR = BOT_DIR.parent / "raw"
CONTEXT_FILE = BOT_DIR / "quote_context.json"

if str(BOT_DIR) not in sys.path:
  sys.path.insert(0, str(BOT_DIR))

from main import matches_keywords, read_logs, write_logs
from selector import QuoteSelector, normalize_for_bm25, strip_trigger_words


class _DummyComment:
  def __init__(self, cid: str, body: str) -> None:
    self.id = cid
    self.body = body


class SelectorTests(unittest.TestCase):
  def test_strip_trigger_words(self) -> None:
    cleaned = strip_trigger_words("Gimana u/fufufafa-bot soal banjir https://example.com?")
    self.assertNotIn("fufufafa", cleaned.lower())
    self.assertNotIn("http", cleaned.lower())
    self.assertIn("banjir", cleaned.lower())

  def test_slang_normalization(self) -> None:
    tokens = normalize_for_bm25("pak wowo sama wiwi di dki")
    self.assertIn("prabowo", tokens)
    self.assertIn("jokowi", tokens)
    self.assertIn("jakarta", tokens)

  def test_random_mode_and_cooldown(self) -> None:
    selector = QuoteSelector(RAW_DIR, mode="random", recent_window=10, seed=42)
    picked_ids = [
      selector.select("halo fufufafa", record_usage=True).selected.id for _ in range(10)
    ]
    self.assertEqual(len(set(picked_ids)), 10)

  def test_bm25_mode_banjir_relevance(self) -> None:
    selector = QuoteSelector(
      RAW_DIR,
      context_path=CONTEXT_FILE,
      top_k=3,
      temperature=0.3,
      seed=1,
    )
    self.assertEqual(selector.mode, "bm25")
    ranked, engine = selector.rank(
      "gimana fufufafa?",
      post_title="Jakarta banjir lagi parah banget",
      exclude_recent=False,
    )
    self.assertEqual(engine, "bm25")
    top_quotes = " ".join(c.record.quote.lower() for c in ranked[:5])
    self.assertIn("banjir", top_quotes)

  def test_bm25_mode_low_context_fallback(self) -> None:
    selector = QuoteSelector(RAW_DIR, context_path=CONTEXT_FILE, mode="bm25", seed=1)
    res = selector.select("fufufafa", post_title="", record_usage=False)
    self.assertTrue(len(res.selected.quote) > 0)

  def test_local_mode_or_bm25_fallback(self) -> None:
    selector = QuoteSelector(
      RAW_DIR,
      context_path=CONTEXT_FILE,
      mode="local",
      seed=1,
    )
    res = selector.select(
      "fufufafa komentar soal banjir jakarta",
      post_title="Banjir Jakarta",
      record_usage=False,
    )
    self.assertIn(res.mode_used, {"bm25", "local"})
    self.assertTrue(len(res.selected.quote) > 0)

  def test_main_helpers(self) -> None:
    self.assertTrue(matches_keywords("Halo FUFUFAFA", ["fufufafa"]))
    self.assertFalse(matches_keywords("Halo dunia", ["fufufafa"]))
    with tempfile.TemporaryDirectory() as tmp:
      log_path = Path(tmp) / "logs.txt"
      seen = read_logs(log_path)
      self.assertEqual(seen, set())
      write_logs(seen, _DummyComment("c123", "test fufufafa"), log_path)
      self.assertIn("c123", seen)
      self.assertEqual(read_logs(log_path), {"c123"})


if __name__ == "__main__":
  unittest.main()
