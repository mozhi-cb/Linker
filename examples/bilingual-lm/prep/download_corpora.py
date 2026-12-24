"""Download the Tamil + English corpora for the bilingual tiny LM.

- Tamil: wikimedia/wikipedia 20231101.ta parquet (Hugging Face), first shard.
- English: Project Gutenberg plain-text classics + Tiny Shakespeare (already local).

Writes raw text to /home/z/my-project/data/ and prints corpus statistics.
"""
import json
import pathlib
import urllib.request

DATA = pathlib.Path("/home/z/my-project/data")
DATA.mkdir(exist_ok=True)

TA_PARQUET_URL = ("https://huggingface.co/api/datasets/wikimedia/wikipedia"
                  "/parquet/20231101.ta/train/0.parquet")
EN_BOOKS = [
    # (gutenberg id, title)
    (1342, "pride_and_prejudice"),
    (1661, "adventures_of_sherlock_holmes"),
    (11, "alice_in_wonderland"),
    (345, "dracula"),
    (2600, "war_and_peace"),
    (84, "frankenstein"),
]


def fetch(url: str, dest: pathlib.Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"cached: {dest.name} ({dest.stat().st_size} bytes)")
        return
    print(f"downloading {url} -> {dest.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "linker-dataset-prep/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        total = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    print(f"  -> {total} bytes")


def main() -> None:
    fetch(TA_PARQUET_URL, DATA / "tawiki-0.parquet")
    import pyarrow.parquet as pq
    table = pq.read_table(DATA / "tawiki-0.parquet", columns=["title", "text"])
    print("tamil parquet rows:", table.num_rows)

    for gid, name in EN_BOOKS:
        fetch(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
              DATA / f"gutenberg-{name}.txt")


if __name__ == "__main__":
    main()
