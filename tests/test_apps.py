import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import api
from constqa.corpus import Passage
from constqa.pipeline import Answer


class FakeQA:
    def ask(self, question):
        ps = [Passage("Article 1", "Flag", "", "red"), Passage("Article 2", "Anthem", "", "song")]
        return Answer(question, "Red [Article 1].", True, ["Article 1"], ps, question)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "load_qa", FakeQA)
    with TestClient(api.app) as c:
        yield c


def test_api_answers_and_marks_the_cited_source(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/ask", json={"question": "What colour is the flag?"}).json()
    assert r["found"] and [s["cited"] for s in r["sources"]] == [True, False]


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "     "}, {"question": "x" * 501}])
def test_api_rejects_bad_questions(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_page_shows_the_answer_and_its_source(client, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: client.post("/ask", json=json))
    page = AppTest.from_file("../app.py").run()
    page.chat_input[0].set_value("What colour is the flag?").run()
    assert not page.exception
    assert any("Red [Article 1]" in m.value for m in page.markdown)
    assert page.expander[0].label == "Article 1: Flag"


def test_page_explains_when_the_service_is_down(monkeypatch):
    def down(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", down)
    page = AppTest.from_file("../app.py").run()
    page.button[0].click().run()
    assert "not running" in page.error[0].value
