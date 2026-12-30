"""Download the Constitution, split it into passages and prepare the search index."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from constqa import corpus
from constqa.retrieve import Retriever

passages = corpus.parse(corpus.download())
refs = {p.ref for p in passages}
missing = [n for n in range(1, 309) if f"Article {n}" not in refs]
if missing:
    sys.exit(f"The page layout seems to have changed: articles {missing} were not found.")
corpus.save(passages)
Retriever(passages)
print(f"{len(passages)} passages from {len(refs)} articles and schedules are ready.")
