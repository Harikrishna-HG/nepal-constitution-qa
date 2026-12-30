"""Download the Constitution of Nepal and split it into passages that keep their Article number."""
import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString

URL = "https://www.constituteproject.org/constitution/Nepal_2016?lang=en"
DATA = Path(__file__).resolve().parent.parent / "data"
PASSAGES = DATA / "passages.json"
MAX_WORDS = 220  # the embedding model reads at most 512 tokens


@dataclass
class Passage:
    ref: str  # "Article 84" or "Schedule 5": what an answer cites
    title: str
    part: str
    text: str

    @property
    def full(self) -> str:
        return f"{self.ref}. {self.title}\n{self.text}"


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _lines(node, depth=0) -> list[str]:
    """Flatten nested lists into lines, writing out the clause numbers the page keeps in CSS."""
    lines, buf = [], []

    def flush():
        text = _squash("".join(buf))
        buf.clear()
        if text:
            lines.append("  " * depth + text)

    for child in node.children:
        if isinstance(child, NavigableString):
            if type(child) is NavigableString:  # skip HTML comments
                buf.append(str(child))
        elif child.name in ("h2", "h3") or "section-topic" in child.get("class", []):
            continue  # headings are stored separately; topics are the website's own tags
        elif child.name == "ol":
            flush()
            for li in child.find_all("li", recursive=False):
                mark = re.search(r"list-style-type:\s*'([^']*?)\.?\s*'", li.get("style", ""))
                sub = _lines(li, depth + 1)
                if sub:
                    pad = "  " * depth
                    label = f"({mark.group(1)}) " if mark else ""
                    lines.append(pad + label + sub[0].strip())
                    lines.extend(sub[1:])
        elif child.name in ("div", "p"):
            flush()
            lines.extend(_lines(child, depth))
        else:
            buf.append(child.get_text())
    flush()
    return lines


def _chunks(lines: list[str]) -> list[str]:
    """Pack lines into chunks of about MAX_WORDS, starting a new one at a top-level clause where possible."""
    blocks: list[list[str]] = []
    for line in lines:
        if not blocks or not line.startswith(" "):
            blocks.append([])
        blocks[-1].append(line)

    def words(ls):
        return sum(len(x.split()) for x in ls)

    pieces = []
    for block in blocks:
        if words(block) <= MAX_WORDS:
            pieces.append(block)
            continue
        # One long clause: split it between sub-clauses and repeat its opening line for context.
        head, cur = block[0], [block[0]]
        for line in block[1:]:
            if len(cur) > 1 and words(cur) + len(line.split()) > MAX_WORDS:
                pieces.append(cur)
                cur = [head]
            cur.append(line)
        pieces.append(cur)

    out, cur = [], []
    for piece in pieces:
        if cur and words(cur) + words(piece) > MAX_WORDS:
            out.append("\n".join(cur))
            cur = []
        cur = cur + piece
    if cur:
        out.append("\n".join(cur))
    return out


def parse(html: str) -> list[Passage]:
    soup = BeautifulSoup(html, "html.parser")
    passages, part = [], ""
    for section in soup.select("div.article-title"):
        head = section.find(["h2", "h3"], recursive=False)
        if head is None:
            continue
        title = _squash(head.get_text())
        article = re.match(r"(\d+)\.\s*(.+)", title)
        schedule = re.match(r"SCHEDULE (\d+)\.\s*(.+)", title, re.I)
        if article:
            ref, name = f"Article {article[1]}", article[2]
        elif schedule:
            ref, part = f"Schedule {schedule[1]}", f"Schedule {schedule[1]}"
            name = re.sub(r"\s*\(RELAT.*", "", schedule[2], flags=re.I)
        elif title.lower() == "preamble":
            ref = name = part = "Preamble"
        else:  # a Part heading: its articles are nested inside and visited on their own
            part = title
            continue
        passages += [Passage(ref, name, part, text) for text in _chunks(_lines(section))]
    return passages


def download() -> str:
    DATA.mkdir(exist_ok=True)
    path = DATA / "constitution.html"
    if not path.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    return path.read_text(encoding="utf-8")


def save(passages: list[Passage]) -> None:
    PASSAGES.write_text(json.dumps([asdict(p) for p in passages], ensure_ascii=False, indent=1), encoding="utf-8")


def load() -> list[Passage]:
    if not PASSAGES.exists():
        raise FileNotFoundError("No passages yet. Run: python scripts/build_index.py")
    return [Passage(**p) for p in json.loads(PASSAGES.read_text(encoding="utf-8"))]
