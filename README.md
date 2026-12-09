# rag-project-sakhan — RAG-асистент з літератури NLP (arXiv cs.CL)

Навчальний проєкт з дисципліни «Технології розробки гібридних систем штучного інтелекту» (ХНУРЕ, кафедра ПІ).
Автор: Сахан Дмитро, група ІПЗм-26-3.

## Сценарій

Магістрант або дослідник-початківець у галузі обробки природної мови (NLP) ставить запитання англійською
на кшталт *«Які роботи пропонують методи виявлення галюцинацій LLM і що саме вони роблять?»*. Система шукає
релевантні анотації статей arXiv категорії **cs.CL** (січень–лютий 2024 р.) і формує коротку відповідь,
кожне твердження якої підкріплене посиланням на конкретну статтю (номер джерела + arXiv id). Якщо в корпусі
немає відповіді, система прямо про це повідомляє, а не вигадує. Детально — `reports/lab-1/`.

## Архітектура

```
arXiv API ─► fetch ─► clean ─► chunk ─► JSONL ─► embed (all-MiniLM-L6-v2 / Ollama) ─► Chroma (HNSW)
                                           └──────────────► BM25 (rank_bm25)
запит (CLI) ─► dense + BM25 ─► RRF (k=60) ─► top-5 ─► промпт ─► qwen2.5:3b (Ollama) ─► контракт цитат ─► JSON-відповідь
```

## Стек

| Рішення | Вибір |
|---------|-------|
| Мова | Python 3.12 |
| Векторне сховище | Chroma 1.x (локально, HNSW) |
| Модель ембедингів | all-MiniLM-L6-v2 (384 вим.), через Ollama (`all-minilm`) |
| Модель генерації | Qwen 2.5 3B Instruct через Ollama (`qwen2.5:3b`) |
| Розріджений пошук | BM25 (`rank_bm25`) |

## Встановлення (Windows / Linux / macOS)

1. Python 3.12 (`py install 3.12` на Windows або python.org).
2. Ollama: https://ollama.com/download, потім
   ```bash
   ollama pull all-minilm
   ollama pull qwen2.5:3b
   ```
3. Віртуальне середовище та пакети:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Запуск

```bash
python -m src.ingest.fetch_arxiv      # Лаб. 2: завантаження корпусу
python -m src.ingest.clean            #         очищення
python -m src.ingest.chunk            #         чанкування -> data/chunks/chunks.jsonl
python -m src.ingest.stats            #         статистика для data card
python -m src.index.build_index       # Лаб. 3: ембединги + індекс Chroma
python -m src.index.search_cli "hallucination detection"
python -m src.eval.recall             #         Recall@5 / Recall@10
python -m src.rag "What methods detect hallucinations in LLM outputs?"   # Лаб. 4
python -m src.eval.lab4_demo          #         порівняння ретриверів і приклади відповідей
python -m src.eval.evaluate           # Лаб. 5: метрики на tests/gold-set.jsonl
python -m src.eval.behavioral         #         поведінкові тести (CheckList)
python -m src.eval.metamorphic        #         метаморфні тести
python -m src.eval.injection          #         проби ін'єкції промпта і захист guard.py
```

## Структура

```
config/     налаштування (settings.json)
src/ingest  отримання, очищення, чанкування даних
src/index   ембединги та векторний індекс
src/retrieval  щільний, BM25 та гібридний (RRF) пошук
src/generation промпт, виклик LLM, контракт цитат
src/eval    оцінювання та тести
tests/      оцінювальні набори
data/       корпус (JSONL)
reports/    звіти лабораторних (reports/lab-N/)
```

Кожна лабораторна зафіксована теґом `lab-N`; звіти — `reports/lab-N/report.pdf` (і `report.md`).

## Результати тестування (лаб. 5)

Recall@5 = 1,0 (27 позитивних запитів); коректні відмови поза корпусом — 4/4; відповіді з валідними цитатами — 84 %;
повністю правильні відповіді — 59 % (ручна оцінка). Головні режими відмови та їх виправлення — `reports/lab-5/`.

## Ліцензія даних

Метадані arXiv (назви, анотації, автори) поширюються за ліцензією CC0 1.0.
