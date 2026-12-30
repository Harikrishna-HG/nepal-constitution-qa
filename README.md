# Ask the Constitution of Nepal

Ask a question in English or Nepali. The app finds the relevant Articles, answers from them in English, and shows the
text it used. If the Constitution does not answer the question, it says so. Everything runs on your own computer.

The main question: **can a small laptop model answer correctly from a legal text, and does it admit when the text has no answer?**

![Screenshot](docs/screenshot.png)

## Results

60 held-out questions: 40 the Constitution answers and 20 it does not (minimum wage, VAT rate, and so on).

| Setup | Correct | Wrong | Refused an answerable question | Refused an unanswerable question |
|---|---|---|---|---|
| Same model from memory, no search | 20 of 40 | 15 | 5 | 3 of 20 |
| This app, English questions | **37 of 40** (80-97%) | 2 | 1 | **20 of 20** (84-100%) |
| This app, Nepali questions | **32 of 40** (65-90%) | 4 | 4 | **20 of 20** (84-100%) |

Brackets are 95% intervals. Every correct answer from the app also cited the right Article.

- Searching first nearly doubles the correct answers, and stops the model inventing ones the text does not contain.
- Nepali questions do worse mostly because of translation: the model turns them into English before searching, and
  sometimes gets a word wrong. The app shows the translation as "Understood as", so you can catch this.

**Which search works best?** How often the right Article is among the 5 passages found:

| Search | English | Nepali, translated first | Nepali as written |
|---|---|---|---|
| Keyword (BM25) | 36 of 40 | 32 of 40 | 0 of 40 |
| Meaning (embeddings), used by the app | 38 of 40 | 37 of 40 | 30 of 40 |
| Both combined | 38 of 40 | 36 of 40 | 22 of 40 |

## Limits

- **Not legal advice.** It can be wrong while sounding sure and citing an Article. Read the Article.
- The text is an unofficial English translation that includes the 2016 amendment. The 2020 amendment, which changed the
  coat of arms in Schedule 3, is not included. The Nepali original is the authoritative version.
- It knows only the Constitution, not the Acts and regulations that settle most everyday legal questions.
- Each question is answered on its own; it does not remember the previous one.
- The test questions, their Nepali versions and the marking were done by the AI assistant that helped build this
  project, not by a lawyer or an independent Nepali speaker. Real questions may be harder.

## How it works

1. `constqa/corpus.py` downloads the text and splits it into 441 passages, each labelled with its Article.
2. `constqa/retrieve.py` finds the 5 passages closest in meaning to the question (multilingual-e5-small).
3. `constqa/llm.py` runs Qwen3-4B-Instruct, shrunk to 4 bits, on the GPU.
4. `constqa/pipeline.py` translates Nepali questions, asks for an answer based only on those passages, and warns if the
   answer cites an Article it was not given.
5. `api.py` (FastAPI) serves answers and `app.py` (Streamlit) is the web page.

## Run it

Needs Python 3.13 and an NVIDIA GPU with 4 GB of memory. The first run downloads about 3 GB of models.

```powershell
pip install -r requirements.txt
python scripts/build_index.py      # once
uvicorn api:app                    # first terminal; API docs at http://127.0.0.1:8000/docs
streamlit run app.py               # second terminal; opens http://localhost:8501
```

To test it:

```powershell
python -m pytest -q
python scripts/evaluate.py report    # score the saved answers
python scripts/evaluate.py answers   # about 10 minutes; delete runs/test-*.json first to ask everything again
```

Settings were chosen on 16 separate `dev` questions. Automatic scoring looks for the expected fact; every test answer was
then read, and the 6 that passed but were wrong are listed in [eval/review.json](eval/review.json) and counted as wrong.

## Credits

Text: [Constitute](https://www.constituteproject.org/constitution/Nepal_2016?lang=en) (translation by Nepal Law Society,
International IDEA and UNDP; site content is CC BY-NC 3.0). It is downloaded, not included here.
Models: [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT),
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache 2.0),
[4-bit copy by Unsloth](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-bnb-4bit).
The code is under the [MIT license](LICENSE).
