"""Local CLI harness to test fufufafa-bot quote selection without Reddit credentials."""

from __future__ import annotations

import argparse
from pathlib import Path

from selector import DEFAULT_EMBEDDING_MODEL, QuoteSelector

BOT_DIR = Path(__file__).resolve().parent
RAW_DIR = BOT_DIR.parent / "raw"
CONTEXT_FILE = BOT_DIR / "quote_context.json"

SAMPLE_THREADS = [
  {
    "post_title": "Jakarta banjir lagi padahal baru hujan dua jam",
    "parent_body": "",
    "comment_body": "Gimana tanggapan fufufafa soal banjir jakarta hari ini?",
  },
  {
    "post_title": "Demo besar-besaran di depan gedung DPR hari ini",
    "parent_body": "Katanya massa dibayar buat ikut turun ke jalan",
    "comment_body": "Menurut fufufafa gimana nih soal demo hari ini?",
  },
  {
    "post_title": "Presiden Prabowo dikritik soal kebijakan ekonomi dan rupiah melemah",
    "parent_body": "",
    "comment_body": "Ada komentar fufufafa soal pak wowo?",
  },
  {
    "post_title": "Mantan pejabat yang dipecat ternyata masih dapat uang pensiun",
    "parent_body": "",
    "comment_body": "Enak banget ya fufufafa, udah dipecat masih digaji",
  },
  {
    "post_title": "Polisi menangkap penyebar hoaks dan ujaran kebencian di media sosial",
    "parent_body": "",
    "comment_body": "Hati-hati fufufafa nanti diciduk juga",
  },
]


def print_result(
  selector: QuoteSelector,
  post_title: str,
  parent_body: str,
  comment_body: str,
  show_top: int,
) -> None:
  res = selector.select(
    comment_body,
    post_title=post_title,
    parent_body=parent_body,
    record_usage=True,
  )
  print("=" * 72)
  if post_title:
    print(f"Post Title : {post_title}")
  if parent_body:
    print(f"Parent     : {parent_body}")
  print(f"Comment    : {comment_body}")
  print(f">>> Reply  : {res.selected.quote}")
  if res.selected.thread_title:
    print(f"    (Kaskus ctx: {res.selected.thread_title})")
  print(f"    [mode={res.mode_used} | {res.reason}]")
  if show_top > 0 and len(res.top_candidates) > 1:
    print(f"    Top {min(show_top, len(res.top_candidates))} candidates:")
    for idx, cand in enumerate(res.top_candidates[:show_top], start=1):
      print(f"      {idx}. [{cand.score:+.2f}] {cand.record.quote!r}")


def main() -> None:
  parser = argparse.ArgumentParser(description="Test fufufafa-bot quote selection locally.")
  parser.add_argument("--mode", choices=["random", "bm25", "local"], default="bm25")
  parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
  parser.add_argument("--top-k", type=int, default=5)
  parser.add_argument("--temperature", type=float, default=0.45)
  parser.add_argument("--show-top", type=int, default=3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--title", default="", help="Reddit post title")
  parser.add_argument("--parent", default="", help="Parent comment body")
  parser.add_argument("--comment", default="", help="Triggering comment body")
  parser.add_argument("--interactive", action="store_true", help="Interactive prompt loop")
  args = parser.parse_args()

  selector = QuoteSelector(
    RAW_DIR,
    context_path=CONTEXT_FILE if CONTEXT_FILE.is_file() else None,
    mode=args.mode,
    embedding_model=args.model,
    top_k=args.top_k,
    temperature=args.temperature,
    seed=args.seed,
  )

  if args.comment:
    print_result(selector, args.title, args.parent, args.comment, args.show_top)
    return

  if args.interactive:
    print("Interactive mode (Ctrl+C to exit).")
    while True:
      try:
        title = input("\nPost title (optional): ").strip()
        parent = input("Parent comment (optional): ").strip()
        comment = input("User comment: ").strip()
        if not comment:
          continue
        print_result(selector, title, parent, comment, args.show_top)
      except (KeyboardInterrupt, EOFError):
        print("\nBye!")
        break
    return

  for sample in SAMPLE_THREADS:
    print_result(
      selector,
      sample["post_title"],
      sample["parent_body"],
      sample["comment_body"],
      args.show_top,
    )


if __name__ == "__main__":
  main()
