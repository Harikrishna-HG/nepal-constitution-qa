import numpy as np

from constqa.corpus import MAX_WORDS, Passage, parse
from constqa.pipeline import NOT_FOUND, QA, cited_refs, is_nepali
from constqa.retrieve import BM25, Retriever, tokens

LONG = " ".join(["word"] * 150)
HTML = f"""
<div class="section article-list level0 article-title"><h3>PART 1. Basics</h3>
 <div class="section article-list level1 article-title">
  <div class="section-topic"><span class="topic">Website tag</span></div>
  <h3>5. Seats</h3>
  <ol><li style="list-style-type: '1. '"><div class="section-topic">Website tag</div>There are ten seats:<!--note-->
    <ol><li style="list-style-type: 'a. '">six elected</li><li style="list-style-type: 'b. '">four appointed</li></ol></li>
   <li style="list-style-type: '2. '">{LONG}</li><li style="list-style-type: '3. '">{LONG}</li></ol>
 </div>
</div>
<div class="section article-list level0 article-title"><h3>SCHEDULE 2. Districts (RELATED TO ARTICLE 5</h3>
 <div class="article-body"><p class="content">Province 1</p><ol><li style="list-style-type: '1. '">Ilam</li></ol></div>
</div>"""


def test_parse_keeps_numbers_and_drops_website_tags():
    ps = parse(HTML)
    assert ps[0].ref == "Article 5" and ps[0].title == "Seats" and ps[0].part == "PART 1. Basics"
    assert ps[0].text.startswith("(1) There are ten seats:\n  (a) six elected\n  (b) four appointed")
    assert not any("tag" in p.text or "note" in p.text for p in ps)
    assert (ps[-1].ref, ps[-1].title, ps[-1].text) == ("Schedule 2", "Districts", "Province 1\n(1) Ilam")


def test_long_article_is_split_at_clauses_without_losing_words():
    ps = [p for p in parse(HTML) if p.ref == "Article 5"]
    assert len(ps) == 2 and all(len(p.text.split()) <= MAX_WORDS for p in ps)
    assert ps[1].text.startswith("(3)")
    assert sum(p.text.split().count("word") for p in ps) == 300


def test_bm25_prefers_the_passage_with_the_rare_word():
    s = BM25(["the president and the house", "the flag of the house", "the house"]).scores("flags")
    assert s.argmax() == 1 and s[0] == 0
    assert tokens("Members' votes") == ["member", "vote"]


PASSAGES = [Passage("Article 1", "Flag", "", "red flag"), Passage("Article 2", "Anthem", "", "a song")]


def fake_embed(texts, kind):  # places anything about music near Article 2
    return np.array([[0.0, 1.0] if "song" in t or "music" in t else [1.0, 0.0] for t in texts])


def test_search_methods():
    r = Retriever(PASSAGES, embed=fake_embed)
    assert r.search("flag", "keyword", 1)[0].ref == "Article 1"
    assert r.search("music", "meaning", 1)[0].ref == "Article 2"
    assert len(r.search("song", "hybrid", 5)) == 2


def qa(*replies):
    replies, calls = list(replies), []

    def llm(system, user, max_new_tokens=0):
        calls.append(user)
        return replies.pop(0)

    return QA(Retriever(PASSAGES, embed=fake_embed), llm, k=1), calls


def test_answer_keeps_only_citations_that_were_given():
    a = qa("It is red [Article 1].")[0].ask("What colour is the flag?")
    assert a.found and a.cited == ["Article 1"] and not a.warnings
    a = qa("It is red [Article 99].")[0].ask("What colour is the flag?")
    assert a.cited == [] and len(a.warnings) == 2


def test_refusal():
    a = qa("NOT_FOUND")[0].ask("Who won the match?")
    assert not a.found and a.text == NOT_FOUND


def test_nepali_question_is_translated_before_searching():
    q, calls = qa("What colour is the flag?", "Red [Article 1].")
    a = q.ask("झण्डाको रंग के हो?")
    assert a.search_query == "What colour is the flag?" and "What colour is the flag?" in calls[1]
    assert is_nepali("झण्डा") and not is_nepali("flag")


def test_cited_refs_formats():
    assert cited_refs("x [Article 84(1)] y [Schedule 5]") == ["Article 84", "Schedule 5"]
    assert cited_refs("x [Article 1, Article 2 and Schedule 4]") == ["Article 1", "Article 2", "Schedule 4"]
    assert cited_refs("x [Articles 84, 87]") == ["Article 84", "Article 87"]
    assert cited_refs("no source, though Article 3 is named") == []
