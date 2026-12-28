# ПЗ 1 — Парсер PDF (v2)

Улучшенная версия парсера с нормальной обработкой таблиц и сохранением структуры текста. Реализован эмбеддинг (ПЗ 2)

## Основные возможности

- **Таблицы**: гибридное извлечение (pdfplumber + PyMuPDF), multi-line headers, Markdown, фильтр ложных таблиц.
- **Текст**: консервативная очистка — абзацы, списки и заголовки сохраняются.
- **OCR**: Tesseract (`rus+eng`) для сканов и крупных встроенных изображений (скриншоты).
- **Scenario 1**: извлечение + LLM-очистка (Heli) + semantic chunking + embeddings (MiniLM).
- **Scenario 2**: VLM-OCR через Heli (vision-модели `:free`).
- **Паспорт документа** и метрики (`metrics_report.json`).

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# OCR (рекомендуется)
sudo apt install tesseract-ocr tesseract-ocr-rus
```

## LLM через Heli (бесплатно, из РФ без VPN)

Провайдер: [Heli](https://getheli.ru) — OpenAI-совместимый API.

1. Зарегистрируйтесь на getheli.ru, создайте API-ключ.
2. В корне проекта создайте `.env` (файл в `.gitignore`):

```env
HELI_API_KEY=sk-heli-...
# опционально:
# HELI_LLM_MODEL=recursive/flint-v1.1:free
# HELI_MAX_TOKENS=4096
# HELI_REQUEST_PAUSE=4
```

3. Запуск с LLM:

```bash
python src/parser.py 113_1.pdf -o artifacts --scenario 1
```

### Бесплатные модели (суффикс `:free`)

По умолчанию парсер перебирает (при 429 — следующая):

- `recursive/flint-v1.1:free`
- `prime-intellect/intellect-4:free`
- `liquid/lfm-3-1.7b:free`
- `particle-ai/particle-1:free`
- `google/gemma-4-26b-a4b-it:free`
- `google/gemma-4-31b-it:free`
- `z-ai/glm-5.3:free`
- `nvidia/nemotron-3.5-lightning:free`

Список можно переопределить через `HELI_FREE_MODELS=model1,model2,...`.

**Важно:**
- `max_tokens` ≥ 4096 (по умолчанию; reasoning-модели сначала «думают») (reasoning-модели тратят токены на «размышление»).
- Лимит аккаунта: **10 req/min**, **100 req/day**. Между запросами пауза ~4 с.
- При 429 / ошибках — graceful degradation: warning в лог, продолжение без LLM.
- В `metrics_report.json` / `*_scenario1.json`: `llm_used`, `llm_provider`, `llm_model`, `llm_calls_*`.

### Проверка ключа

```python
import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
client = OpenAI(base_url="https://getheli.ru/v1", api_key=os.getenv("HELI_API_KEY"))
r = client.chat.completions.create(
    model="recursive/flint-v1.1:free",
    messages=[{"role": "user", "content": "Скажи «ок»"}],
    max_tokens=1000, temperature=0.2,
)
print(r.choices[0].message.content)
```

## Запуск

```bash
# Без LLM (быстро, проверка таблиц/текста)
python src/parser.py *.pdf -o artifacts --no-llm --scenario 1

# Scenario 1 с LLM-очисткой (нужен HELI_API_KEY)
python src/parser.py 113_1.pdf -o artifacts --scenario 1

# Оба сценария
python src/parser.py *.pdf -o artifacts --scenario both

# Принудительно VLM
python src/parser.py document.pdf -o artifacts --scenario 2 --force-s2 --dpi 400
```

## Структура результатов

```
artifacts/
├── metrics_report.json
├── _images/
├── scenario1/
│   ├── <stem>_cleaned.txt
│   ├── <stem>_parsed.md
│   ├── <stem>_scenario1.json
│   └── <stem>_embeddings.json
└── scenario2/
    ├── <stem>_vlm.txt
    ├── <stem>_parsed.md
    └── <stem>_vlm_cache/
```

## Эмбеддинги

После очистки текста (LLM или без) выполняется **semantic chunking** + **эмбеддинги**:

- **Модель:** `sentence-transformers/all-MiniLM-L6-v2` (384-мерные векторы, L2-нормализованные).
- **Чанкинг:** semantic, порог сходства `0.48`, максимум `1800` символов на чанк, минимум `120` (мелкие абзацы склеиваются).
- **Нормализация:** `normalize_embeddings=True` → косинусное сходство = скалярное произведение векторов.
- **Выход:** `<stem>_embeddings.json` — массив объектов.

## Зависимости

См. `requirements.txt`. Ключевые: `pymupdf`, `pdfplumber`, `openai`, `python-dotenv`, `sentence-transformers`, `pytesseract`.
