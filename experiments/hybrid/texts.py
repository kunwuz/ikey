"""Passages of text: read them from a file, or build files of them from Wikipedia.

    python texts.py qwen7 mistral7 --out texts

writes texts/qwen7.jsonl and texts/mistral7.jsonl (what each model reads), texts/test.jsonl (to score hybrids on) and texts/paired.jsonl
(only for the reference that uses pairs). No article is in two files, so the two models never read the same text.
"""
import argparse
import json
import os


def read_texts(path):
    """Passages from a .txt file (one per line) or a .jsonl file (one {"text": ...} per line)."""
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f.read().split("\n") if line.strip()]
    return [json.loads(line)["text"] for line in lines] if path.endswith(".jsonl") else lines


def passages(article, min_chars=400, max_chars=600, at_most=3):
    """The beginnings of an article's first long paragraphs."""
    paragraphs = [p.strip() for p in article.split("\n")]
    return [p[:max_chars] for p in paragraphs if len(p) >= min_chars][:at_most]


def split_articles(articles, sizes):
    """Deal articles out in turn until every file has its number of passages. `sizes`: {file: passages}. Returns {file: [passage]}."""
    out, turn = {name: [] for name in sizes}, 0
    for article in articles:
        open_files = [name for name in sizes if len(out[name]) < sizes[name]]
        if not open_files:
            break
        found = passages(article)
        if found:
            out[open_files[turn % len(open_files)]] += found
            turn += 1
    return {name: texts[: sizes[name]] for name, texts in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="one file is built for each")
    ap.add_argument("--out", default="texts")
    ap.add_argument("--n", type=int, default=22_000, help="passages per model")
    ap.add_argument("--n-test", type=int, default=2_000, help="passages in test.jsonl and in paired.jsonl")
    a = ap.parse_args()

    from datasets import load_dataset
    wiki = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True).shuffle(seed=0, buffer_size=2_000)
    sizes = {**{m: a.n for m in a.models}, "test": a.n_test, "paired": a.n_test}
    os.makedirs(a.out, exist_ok=True)
    for name, texts in split_articles((row["text"] for row in wiki), sizes).items():
        with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(dict(text=t), ensure_ascii=False) + "\n" for t in texts)
        print(f"{a.out}/{name}.jsonl: {len(texts):,} passages")


if __name__ == "__main__":
    main()
