"""The question-answering service. Start it with: uvicorn api:app"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from constqa import corpus
from constqa.pipeline import QA


def load_qa() -> QA:
    from constqa.llm import LocalLLM
    from constqa.retrieve import Retriever

    return QA(Retriever(corpus.load()), LocalLLM())


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.qa = load_qa()  # load the models once, not on every request
    yield


app = FastAPI(title="Constitution of Nepal Q&A", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["How many members are in the National Assembly?"])


class Source(BaseModel):
    ref: str
    title: str
    text: str
    cited: bool


class Reply(BaseModel):
    answer: str
    found: bool
    search_query: str
    warnings: list[str]
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Question, request: Request) -> Reply:
    text = q.question.strip()
    if len(text) < 3:
        raise HTTPException(422, "Please type a question.")
    a = request.app.state.qa.ask(text)
    sources = [Source(ref=p.ref, title=p.title, text=p.text, cited=p.ref in a.cited) for p in a.passages]
    return Reply(answer=a.text, found=a.found, search_query=a.search_query, warnings=a.warnings, sources=sources)
