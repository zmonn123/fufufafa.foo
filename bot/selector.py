"""Context-aware quote selector for fufufafa-bot.

Supported modes (via SELECTOR_MODE):
  - bm25 (default): Zero-dependency pure-Python BM25 + Indonesian slang normalization
    matching Reddit thread context against original Kaskus thread titles and quotes.
  - random: Original random quote selection with optional recency cooldown.
  - local: Multilingual dense embeddings (fastembed) + BM25 retrieval
    (falls back to bm25 if optional relevance dependencies are not installed).
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EXCLUDED_KEYWORDS = ["(cerita prabowo mendaki semeru)", "(pantun)"]
DEFAULT_RAW_FILES = ["list.txt", "list-2.txt"]

# Bridges modern Indonesian Reddit slang/nicknames with 2014-2019 Kaskus phrasing.
SLANG_ALIASES: dict[str, str] = {
  "wowo": "prabowo",
  "wowok": "prabowo",
  "prabs": "prabowo",
  "prabski": "prabowo",
  "gemoy": "prabowo",
  "bowo": "prabowo",
  "wiwi": "jokowi",
  "jkw": "jokowi",
  "mulyono": "jokowi",
  "panasbung": "nasbung",
  "panastak": "nastak",
  "bajer": "buzzer",
  "wapres": "wakil presiden",
  "capres": "calon presiden",
  "cawapres": "calon wakil presiden",
  "pilpres": "pemilu presiden",
  "gub": "gubernur",
  "cagub": "calon gubernur",
  "dki": "jakarta",
  "jkt": "jakarta",
  "dki1": "gubernur jakarta",
  "hrs": "rizieq",
  "wan abud": "anies",
  "gblk": "goblok",
  "bgo": "bego",
  "bgt": "banget",
  "yg": "yang",
  "gak": "tidak",
  "ga": "tidak",
  "ngga": "tidak",
  "nggak": "tidak",
  "gk": "tidak",
  "tdk": "tidak",
  "dgn": "dengan",
  "jd": "jadi",
  "bs": "bisa",
  "tp": "tapi",
  "krn": "karena",
  "org": "orang",
  "emg": "memang",
  "emang": "memang",
  "blm": "belum",
  "udh": "sudah",
  "udah": "sudah",
  "skrg": "sekarang",
  "klo": "kalau",
  "kalo": "kalau",
  "sm": "sama",
  "ama": "sama",
  "pdhl": "padahal",
  "bkn": "bukan",
  "sdh": "sudah",
}

TRIGGER_NOISE = re.compile(
  r"\b(?:u/fufufafa-bot|fufufafa-bot|fufufafa|fafafufu|fufu|fafa|bot)\b",
  flags=re.IGNORECASE,
)

STOPWORDS = {
  "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
  "tidak", "ada", "aja", "saja", "ya", "yah", "nih", "sih", "deh", "dong",
  "kok", "lah", "kan", "nya", "the", "and", "for", "that", "this", "with",
  "are", "was", "were", "have", "has", "not", "but", "what", "how", "why",
  "who", "you", "your", "about", "just", "like", "apa", "gimana", "bagaimana",
  "menurut", "tanggapan", "komentar", "komen", "pendapat", "kata", "bilang",
  "bisa", "mau", "akan", "sudah", "lagi", "juga", "atau", "kalau", "karena",
  "jadi", "sama", "buat", "para", "oleh", "lebih", "sangat", "banget", "memang",
}


@dataclass(frozen=True)
class QuoteRecord:
  id: int
  ref: str
  quote: str
  thread_title: str = ""


@dataclass(frozen=True)
class ScoredCandidate:
  record: QuoteRecord
  score: float
  ctx_sem: float = 0.0
  quo_sem: float = 0.0
  ctx_bm25: float = 0.0
  quo_bm25: float = 0.0


@dataclass(frozen=True)
class SelectionResult:
  selected: QuoteRecord
  mode_used: str
  top_candidates: list[ScoredCandidate]
  reason: str = ""


def parse_quote(line: str) -> str:
  pattern = r"\s+https?:\/\/[^\s]+"
  return re.sub(pattern, "", line).replace("|", "").strip()


def extract_ref(line: str) -> str:
  match = re.search(r"show_post/([0-9a-f]+)", line)
  return match.group(1) if match else ""


def is_valid_quote(quote: str) -> bool:
  if not quote:
    return False
  lowered = quote.lower()
  return all(x not in lowered for x in EXCLUDED_KEYWORDS)


def strip_trigger_words(text: str) -> str:
  cleaned = TRIGGER_NOISE.sub(" ", text or "")
  cleaned = re.sub(r"https?://\S+", " ", cleaned)
  return re.sub(r"\s+", " ", cleaned).strip()


def normalize_for_bm25(text: str) -> list[str]:
  lowered = (text or "").lower()
  for phrase, replacement in SLANG_ALIASES.items():
    if " " in phrase and phrase in lowered:
      lowered = lowered.replace(phrase, replacement)
  tokens = re.findall(r"[a-z0-9]+", lowered)
  normalized: list[str] = []
  for tok in tokens:
    mapped = SLANG_ALIASES.get(tok, tok)
    for subtok in mapped.split():
      if len(subtok) >= 2 and subtok not in STOPWORDS:
        normalized.append(subtok)
  return normalized


def normalize_for_embedding(text: str) -> str:
  cleaned = strip_trigger_words(text)
  if not cleaned:
    return ""
  expanded = []
  for word in cleaned.split():
    bare = re.sub(r"[^a-zA-Z0-9]", "", word).lower()
    if bare in {"wowo", "wowok", "prabs", "prabski", "bowo"}:
      expanded.append("Prabowo")
    elif bare in {"wiwi", "jkw", "mulyono"}:
      expanded.append("Jokowi")
    elif bare in {"panasbung", "nasbung"}:
      expanded.append("nasbung")
    elif bare in {"panastak", "nastak"}:
      expanded.append("nastak")
    elif bare == "wapres":
      expanded.append("wakil presiden")
    else:
      expanded.append(word)
  return " ".join(expanded)


class BM25Index:
  """Lightweight Okapi BM25 implementation using only the Python standard library."""

  def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
    self.k1 = k1
    self.b = b
    self.corpus_size = len(corpus)
    self.doc_freqs: list[Counter[str]] = []
    self.doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for doc in corpus:
      freq = Counter(doc)
      self.doc_freqs.append(freq)
      self.doc_lens.append(len(doc))
      for term in freq:
        df[term] += 1

    self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0
    self.idf: dict[str, float] = {
      term: math.log(1.0 + (self.corpus_size - count + 0.5) / (count + 0.5))
      for term, count in df.items()
    }

  def get_scores(self, query_tokens: list[str]) -> list[float]:
    if not query_tokens or self.corpus_size == 0:
      return [0.0] * self.corpus_size
    scores = [0.0] * self.corpus_size
    for term in query_tokens:
      idf = self.idf.get(term)
      if idf is None:
        continue
      for idx, freq in enumerate(self.doc_freqs):
        tf = freq.get(term, 0)
        if tf == 0:
          continue
        denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_lens[idx] / self.avgdl)
        scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
    return scores


def _scale_bm25(scores: list[float]) -> list[float]:
  max_val = max(scores) if scores else 0.0
  if max_val <= 1e-8:
    return [0.0] * len(scores)
  return [s / max_val * 3.0 for s in scores]


def load_quotes(
  raw_dir: Path,
  raw_files: list[str] | None = None,
  context_path: Path | None = None,
  max_quote_chars: int = 0,
) -> list[QuoteRecord]:
  context_map: dict[str, str] = {}
  if context_path and context_path.is_file():
    context_map = json.loads(context_path.read_text(encoding="utf-8"))

  dedup: dict[str, dict[str, object]] = {}
  for filename in raw_files or DEFAULT_RAW_FILES:
    path = raw_dir / filename
    if not path.is_file():
      continue
    for line in path.read_text(encoding="utf-8").splitlines():
      quote = parse_quote(line)
      if not is_valid_quote(quote):
        continue
      if max_quote_chars > 0 and len(quote) > max_quote_chars:
        continue
      ref = extract_ref(line)
      title = context_map.get(ref, "")
      key = quote.lower()
      if key in dedup:
        titles = dedup[key]["titles"]
        if title and title not in titles:
          titles.append(title)
      else:
        dedup[key] = {
          "ref": ref,
          "quote": quote,
          "titles": [title] if title else [],
        }

  records: list[QuoteRecord] = []
  for idx, entry in enumerate(dedup.values(), start=1):
    records.append(
      QuoteRecord(
        id=idx,
        ref=str(entry["ref"]),
        quote=str(entry["quote"]),
        thread_title=" | ".join(entry["titles"]),
      )
    )
  if not records:
    raise ValueError(f"No quotes loaded from {raw_dir}")
  return records


class QuoteSelector:
  """Selects Fufufafa quotes using random, BM25, or local multilingual embeddings."""

  def __init__(
    self,
    raw_dir: Path | str,
    *,
    raw_files: list[str] | None = None,
    context_path: Path | str | None = None,
    mode: str = "bm25",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    cache_dir: Path | str | None = None,
    max_quote_chars: int = 0,
    recent_window: int = 30,
    top_k: int = 8,
    temperature: float = 0.55,
    seed: int | None = None,
  ) -> None:
    self.raw_dir = Path(raw_dir)
    self.raw_files = raw_files or DEFAULT_RAW_FILES
    self.context_path = Path(context_path) if context_path else None
    self.mode = (mode or "bm25").strip().lower()
    self.embedding_model = embedding_model
    self.cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parent / ".cache"
    self.recent_ids: deque[int] = deque(maxlen=max(0, recent_window))
    self.top_k = max(1, top_k)
    self.temperature = max(0.05, temperature)
    self.rng = random.Random(seed)

    self.records = load_quotes(
      self.raw_dir,
      raw_files=self.raw_files,
      context_path=self.context_path,
      max_quote_chars=max_quote_chars,
    )

    self.bm25_context: BM25Index | None = None
    self.bm25_quote: BM25Index | None = None
    self._np = None
    self._embedder = None
    self._context_vecs = None
    self._quote_vecs = None

    if self.mode in {"bm25", "local"}:
      self._init_bm25()
    if self.mode == "local":
      self._try_init_embeddings()

  def _init_bm25(self) -> None:
    ctx_corpus = [normalize_for_bm25(r.thread_title or r.quote) or ["empty"] for r in self.records]
    quo_corpus = [normalize_for_bm25(r.quote) or ["empty"] for r in self.records]
    self.bm25_context = BM25Index(ctx_corpus)
    self.bm25_quote = BM25Index(quo_corpus)

  def _try_init_embeddings(self) -> None:
    try:
      import numpy as np
      from fastembed import TextEmbedding
    except ImportError:
      print(
        "[selector] Optional packages (fastembed, numpy) not installed; "
        "falling back to pure-Python BM25 retrieval. "
        "Install bot/requirements-relevance.txt to enable local embeddings."
      )
      return

    self._np = np
    self._embedder = TextEmbedding(model_name=self.embedding_model)
    self._context_vecs, self._quote_vecs = self._load_or_build_embeddings()

  def _cache_file(self) -> Path:
    digest = hashlib.sha256(
      f"{self.embedding_model}|{len(self.records)}|{self.records[0].quote}|{self.records[-1].quote}".encode("utf-8")
    ).hexdigest()[:16]
    return self.cache_dir / f"embeddings_{digest}.npz"

  def _embed_texts(self, texts: list[str]):
    np = self._np
    vecs = np.array(list(self._embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms

  def _load_or_build_embeddings(self):
    np = self._np
    cache_path = self._cache_file()
    if cache_path.is_file():
      data = np.load(cache_path)
      if (
        data["context_vecs"].shape[0] == len(self.records)
        and data["quote_vecs"].shape[0] == len(self.records)
      ):
        return data["context_vecs"], data["quote_vecs"]

    context_texts = [r.thread_title or r.quote for r in self.records]
    quote_texts = [r.quote for r in self.records]
    context_vecs = self._embed_texts(context_texts)
    quote_vecs = self._embed_texts(quote_texts)

    self.cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, context_vecs=context_vecs, quote_vecs=quote_vecs)
    return context_vecs, quote_vecs

  def mark_used(self, quote_id: int) -> None:
    if self.recent_ids.maxlen:
      self.recent_ids.append(quote_id)

  def _eligible_records(self, exclude_recent: bool = True) -> list[QuoteRecord]:
    if not exclude_recent or not self.recent_ids:
      return self.records
    recent_set = set(self.recent_ids)
    filtered = [r for r in self.records if r.id not in recent_set]
    return filtered or self.records

  def _pick_random(self, record_usage: bool = True) -> SelectionResult:
    pool = self._eligible_records(exclude_recent=True)
    chosen = self.rng.choice(pool)
    if record_usage:
      self.mark_used(chosen.id)
    return SelectionResult(
      selected=chosen,
      mode_used="random",
      top_candidates=[ScoredCandidate(chosen, 0.0)],
      reason="random selection",
    )

  def rank(
    self,
    comment_body: str,
    *,
    post_title: str = "",
    parent_body: str = "",
    exclude_recent: bool = True,
  ) -> tuple[list[ScoredCandidate], str]:
    clean_comment = normalize_for_embedding(comment_body)
    clean_title = normalize_for_embedding(post_title)
    clean_parent = normalize_for_embedding(parent_body)

    situation_query = " | ".join(p for p in [clean_title, clean_parent, clean_comment] if p)
    comment_query = " | ".join(p for p in [clean_comment, clean_parent, clean_title] if p)

    if len(situation_query) < 4:
      pool = self._eligible_records(exclude_recent=exclude_recent)
      sampled = self.rng.sample(pool, min(len(pool), max(self.top_k, 10)))
      return [ScoredCandidate(r, 0.0) for r in sampled], "random-fallback"

    sit_tokens = normalize_for_bm25(f"{post_title} {parent_body} {strip_trigger_words(comment_body)}")
    com_tokens = normalize_for_bm25(f"{strip_trigger_words(comment_body)} {parent_body}")

    ctx_bm25 = (
      _scale_bm25(self.bm25_context.get_scores(sit_tokens))
      if self.bm25_context and sit_tokens
      else [0.0] * len(self.records)
    )
    quo_bm25 = (
      _scale_bm25(self.bm25_quote.get_scores(com_tokens))
      if self.bm25_quote and com_tokens
      else [0.0] * len(self.records)
    )

    use_dense = self._embedder is not None and self._np is not None
    if use_dense:
      np = self._np
      q_vecs = self._embed_texts([situation_query, comment_query])
      raw_ctx_sem = self._context_vecs @ q_vecs[0]
      raw_quo_sem = self._quote_vecs @ q_vecs[1]

      def zscore(arr):
        std = float(np.std(arr))
        if std < 1e-8:
          return np.zeros_like(arr, dtype=np.float32)
        return ((arr - float(np.mean(arr))) / std).astype(np.float32)

      z_ctx = zscore(raw_ctx_sem)
      z_quo = zscore(raw_quo_sem)
      combined = [
        0.45 * float(z_ctx[i]) + 0.25 * float(z_quo[i]) + 0.20 * ctx_bm25[i] + 0.10 * quo_bm25[i]
        for i in range(len(self.records))
      ]
      raw_ctx_list = [float(x) for x in raw_ctx_sem]
      raw_quo_list = [float(x) for x in raw_quo_sem]
      engine = "local"
    else:
      # Pure BM25 mode: if no lexical hits exist, return shuffled fallback
      if max(ctx_bm25, default=0.0) == 0.0 and max(quo_bm25, default=0.0) == 0.0:
        pool = self._eligible_records(exclude_recent=exclude_recent)
        sampled = self.rng.sample(pool, min(len(pool), max(self.top_k, 10)))
        return [ScoredCandidate(r, 0.0) for r in sampled], "bm25-fallback"
      combined = [0.65 * ctx_bm25[i] + 0.35 * quo_bm25[i] for i in range(len(self.records))]
      raw_ctx_list = [0.0] * len(self.records)
      raw_quo_list = [0.0] * len(self.records)
      engine = "bm25"

    recent_set = set(self.recent_ids) if exclude_recent else set()
    scored: list[ScoredCandidate] = []
    for i, rec in enumerate(self.records):
      if rec.id in recent_set:
        continue
      length_adj = 0.12 if len(rec.quote) <= 90 else (0.0 if len(rec.quote) <= 160 else -0.15)
      scored.append(
        ScoredCandidate(
          record=rec,
          score=combined[i] + length_adj,
          ctx_sem=raw_ctx_list[i],
          quo_sem=raw_quo_list[i],
          ctx_bm25=ctx_bm25[i],
          quo_bm25=quo_bm25[i],
        )
      )

    if not scored:
      return self.rank(comment_body, post_title=post_title, parent_body=parent_body, exclude_recent=False)

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored, engine

  def _softmax_pick(self, candidates: list[ScoredCandidate]) -> ScoredCandidate:
    pool = candidates[: self.top_k]
    if len(pool) == 1:
      return pool[0]
    max_s = max(c.score for c in pool)
    weights = [math.exp((c.score - max_s) / self.temperature) for c in pool]
    return self.rng.choices(pool, weights=weights, k=1)[0]

  def select(
    self,
    comment_body: str,
    *,
    post_title: str = "",
    parent_body: str = "",
    record_usage: bool = True,
  ) -> SelectionResult:
    if self.mode == "random":
      return self._pick_random(record_usage=record_usage)

    ranked, engine = self.rank(comment_body, post_title=post_title, parent_body=parent_body)

    picked = self._softmax_pick(ranked)
    if record_usage:
      self.mark_used(picked.record.id)
    return SelectionResult(
      selected=picked.record,
      mode_used=engine,
      top_candidates=ranked[:5],
      reason=(
        f"score={picked.score:.2f} "
        f"(ctx_sem={picked.ctx_sem:.2f}, quo_sem={picked.quo_sem:.2f}, bm25={picked.ctx_bm25:.2f})"
      ),
    )
