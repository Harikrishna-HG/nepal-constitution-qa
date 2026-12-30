"""Question in, answer with cited Articles out."""
import re
from dataclasses import dataclass, field

from .corpus import Passage

NOT_FOUND = "The Constitution does not seem to answer this question."

ANSWER_PROMPT = """You answer questions about the Constitution of Nepal using only the passages you are given.
- Answer in English, in one to three plain sentences.
- End with the source in square brackets, for example [Article 12].
- Use only facts stated in the passages. Do not add anything you know from elsewhere.
- If the passages do not state the answer, reply with exactly: NOT_FOUND
  This includes passages that mention the topic but leave the actual answer to another law."""

# Official names that a small model tends to mix up when it translates.
GLOSSARY = """प्रतिनिधि सभा = House of Representatives
राष्ट्रिय सभा = National Assembly
प्रदेश सभा = Provincial Assembly
गाउँ सभा = Village Assembly
नगर सभा = Municipal Assembly
सभामुख = Speaker
मन्त्रिपरिषद् = Council of Ministers
प्रदेश प्रमुख = Provincial Head
मुख्यमन्त्री = Chief Minister
गाउँपालिका = Village Council
नगरपालिका = Municipality
सर्वोच्च अदालत = Supreme Court
उच्च अदालत = High Court
जिल्ला अदालत = District Court
प्रधान न्यायाधीश = Chief Justice
संवैधानिक इजलास = Constitutional Bench
संवैधानिक परिषद् = Constitutional Council
न्याय परिषद् = Judicial Council
राष्ट्रिय सुरक्षा परिषद् = National Defense Council
महान्यायाधिवक्ता = Attorney General
महालेखा परीक्षक = Auditor General
लोक सेवा आयोग = Public Service Commission
निर्वाचन आयोग = Election Commission
अख्तियार दुरुपयोग अनुसन्धान आयोग = Commission for the Investigation of Abuse of Authority
राष्ट्रिय मानव अधिकार आयोग = National Human Rights Commission
मौलिक हक = fundamental rights
नागरिकता = citizenship
वंशज = descent
अंगीकृत नागरिक = naturalized citizen
अध्यादेश = ordinance
विधेयक = bill
अर्थ विधेयक = finance bill
महाभियोग = impeachment
संकटकाल = state of emergency
जनमत संग्रह = referendum
विश्वासको मत = vote of confidence
अविश्वासको प्रस्ताव = no-confidence motion
समानुपातिक = proportional representation
निर्वाचन क्षेत्र = election constituency
अनुसूची = Schedule
धारा = Article"""

TRANSLATE_PROMPT = f"""Translate the user's question about the Constitution of Nepal into English.
Use these official names:
{GLOSSARY}

Keep it a question. Reply with the translation only and do not answer it."""


@dataclass
class Answer:
    question: str
    text: str
    found: bool
    cited: list[str]  # Articles the answer cites, all of which were really given to the model
    passages: list[Passage]
    search_query: str
    warnings: list[str] = field(default_factory=list)


def is_nepali(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text))


def cited_refs(text: str) -> list[str]:
    refs = []
    for group in re.findall(r"\[([^\]]+)\]", text):
        kind = "Article"
        for word, number in re.findall(r"(Articles?|Schedules?|Preamble|,|and|;)\s*-?\s*(\d+)?", group, re.I):
            if word.lower().startswith("preamble"):
                refs.append("Preamble")
                continue
            if word[0].lower() in "as" and word.lower() != "and":
                kind = "Article" if word[0].lower() == "a" else "Schedule"
            if number:
                refs.append(f"{kind} {number}")
    return list(dict.fromkeys(refs))


class QA:
    def __init__(self, retriever, llm, method: str = "meaning", k: int = 5):
        self.retriever, self.llm, self.method, self.k = retriever, llm, method, k

    def translate(self, question: str) -> str:
        return self.llm(TRANSLATE_PROMPT, question, max_new_tokens=100)

    def ask(self, question: str) -> Answer:
        query = self.translate(question) if is_nepali(question) else question
        passages = self.retriever.search(query, self.method, self.k)
        return self.answer(question, query, passages)

    def answer(self, question: str, query: str, passages: list[Passage]) -> Answer:
        context = "\n\n".join(f"[{p.ref}] {p.title}\n{p.text}" for p in passages)
        raw = self.llm(ANSWER_PROMPT, f"Passages:\n\n{context}\n\nQuestion: {query}")
        if "NOT_FOUND" in raw:
            return Answer(question, NOT_FOUND, False, [], passages, query)
        given = {p.ref for p in passages}
        refs = cited_refs(raw)
        cited = [r for r in refs if r in given]
        warnings = []
        if len(cited) < len(refs):
            warnings.append("The answer cites an Article that was not among the passages found.")
        if not cited:
            warnings.append("The answer does not cite a passage, so check it against the text below.")
        return Answer(question, raw, True, cited, passages, query, warnings)
