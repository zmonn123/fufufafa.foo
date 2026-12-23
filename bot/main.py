import os
from pathlib import Path
import time

import praw
from dotenv import load_dotenv

from selector import DEFAULT_EMBEDDING_MODEL, QuoteSelector

BOT_DIR = Path(__file__).resolve().parent
RAW_DIR = BOT_DIR.parent / "raw"
CONTEXT_FILE = BOT_DIR / "quote_context.json"
LOG_FILE = BOT_DIR / "logs.txt"


def read_logs(log_path: Path = LOG_FILE) -> set[str]:
  if not log_path.is_file():
    return set()
  return set(log_path.read_text(encoding="utf-8").splitlines())


def write_logs(seen_ids: set[str], comment, log_path: Path = LOG_FILE) -> None:
  print(f'comment: {comment.id} "{comment.body}"')
  seen_ids.add(comment.id)
  with log_path.open("a", encoding="utf-8") as f:
    f.write(comment.id + "\n")


def extract_parent_body(comment) -> str:
  try:
    parent_id = getattr(comment, "parent_id", "") or ""
    if parent_id.startswith("t1_"):
      parent = comment.parent()
      return getattr(parent, "body", "") or ""
  except Exception as exc:
    print(f"Could not fetch parent comment for {comment.id}: {exc}")
  return ""


def matches_keywords(body: str, keywords: list[str]) -> bool:
  lowered = (body or "").lower()
  return any(keyword in lowered for keyword in keywords)


def build_selector() -> QuoteSelector:
  mode = os.getenv("SELECTOR_MODE", "bm25")
  embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
  top_k = int(os.getenv("TOP_K", "8"))
  temperature = float(os.getenv("TEMPERATURE", "0.55"))
  recent_window = int(os.getenv("RECENT_WINDOW", "30"))
  max_quote_chars = int(os.getenv("MAX_QUOTE_CHARS", "0"))
  raw_files_env = os.getenv("RAW_FILES", "")
  raw_files = [f.strip() for f in raw_files_env.split(",") if f.strip()] or None

  return QuoteSelector(
    RAW_DIR,
    raw_files=raw_files,
    context_path=CONTEXT_FILE if CONTEXT_FILE.is_file() else None,
    mode=mode,
    embedding_model=embedding_model,
    max_quote_chars=max_quote_chars,
    recent_window=recent_window,
    top_k=top_k,
    temperature=temperature,
  )


def reply(comment, selector: QuoteSelector, dry_run: bool = False) -> None:
  post_title = getattr(getattr(comment, "submission", None), "title", "") or ""
  parent_body = extract_parent_body(comment)
  result = selector.select(
    comment.body,
    post_title=post_title,
    parent_body=parent_body,
    record_usage=True,
  )
  quote = result.selected.quote
  print(f'Replying with "{quote}"... [{result.mode_used}: {result.reason}]')
  if not dry_run:
    comment.reply(quote)


def main() -> None:
  load_dotenv()
  bot_name = os.getenv("BOT_NAME")
  keywords = [k.strip().lower() for k in (os.getenv("KEYWORDS") or "").split(",") if k.strip()]
  subreddits = os.getenv("SUBREDDITS")
  dry_run = os.getenv("DRY_RUN", "false").lower() in {"1", "true", "yes"}

  selector = build_selector()
  seen_ids = read_logs()

  reddit = praw.Reddit(bot_name, config_interpolation="basic")
  my_username = ""
  try:
    me = reddit.user.me()
    my_username = (me.name if me else "").lower()
  except Exception as exc:
    print(f"Warning: could not resolve bot username: {exc}")

  print(f"Starting {bot_name} (mode={selector.mode}, dry_run={dry_run})")
  backoff = 5
  while True:
    try:
      for comment in reddit.subreddit(subreddits).stream.comments():
        backoff = 5
        author = getattr(comment, "author", None)
        if my_username and author and author.name.lower() == my_username:
          continue
        if comment.id in seen_ids:
          continue
        if matches_keywords(comment.body, keywords):
          write_logs(seen_ids, comment)
          reply(comment, selector, dry_run=dry_run)
    except KeyboardInterrupt:
      print("Shutting down.")
      break
    except Exception as exc:
      print("Exception caught: ")
      print(exc)
      time.sleep(backoff)
      backoff = min(backoff * 2, 120)


if __name__ == "__main__":
  main()
