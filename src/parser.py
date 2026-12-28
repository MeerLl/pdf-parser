#!/usr/bin/env python3
"""
ПЗ 1 — Парсер PDF документов (улучшенная версия)

Исправления относительно предыдущей реализации:
- Нормальная обработка таблиц (multi-line headers, пустые формы, Markdown)
- Сохранение структуры текста (абзацы, списки, заголовки)
- Гибридное извлечение: pdfplumber + PyMuPDF
- Более консервативная очистка без «сжовывания»
- Корректное размещение изображений
- Полноценный Scenario 1 (LLM + embeddings) и Scenario 2 (VLM)
- Паспорт документа, метрики, отчёты

Зависимости: pymupdf, pdfplumber, pypdf, pillow, pytesseract (опц.),
              sentence-transformers, openai (для LLM/VLM), numpy
"""

from __future__ import annotations

import os
import re
import sys
import json
import time
import base64
import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from difflib import SequenceMatcher
from collections import defaultdict

# --- logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("parser")

# --- optional deps ---
try:
    from dotenv import load_dotenv
    for _c in (Path(".env"), Path(__file__).resolve().parent.parent / ".env"):
        if _c.exists():
            load_dotenv(_c)
            break
except ImportError:
    pass

try:
    import pymupdf as fitz
    HAS_FITZ = True
except ImportError:
    try:
        import fitz
        HAS_FITZ = True
    except ImportError:
        HAS_FITZ = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    HAS_ST = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import pytesseract
    from PIL import Image
    import io
    HAS_OCR = True
except ImportError:
    HAS_OCR = False


# ============================================================
# Config — Heli (OpenAI-compatible, free models from RF)
# ============================================================
HELI_API_KEY = os.environ.get("HELI_API_KEY", "") or os.environ.get("DASHSCOPE_API_KEY", "")
HELI_BASE_URL = os.environ.get("HELI_BASE_URL", "https://getheli.ru/v1")

# Бесплатные чат-модели Heli (суффикс :free). Порядок = приоритет перебора.
# Список может меняться — при старте можно обновить через models.list().
# Non-reasoning первыми — быстрее cleanup; flint/reasoning — в конце
FREE_MODELS = [
    m.strip() for m in os.environ.get(
        "HELI_FREE_MODELS",
        ",".join([
            "particle-ai/particle-1:free",
            "google/gemma-4-31b-it:free",
            "google/gemma-4-26b-a4b-it:free",
            "nvidia/nemotron-3.5-lightning:free",
            "liquid/lfm-3-1.7b:free",
            "prime-intellect/intellect-4:free",
            "z-ai/glm-5.3:free",
            "recursive/flint-v1.1:free",
        ]),
    ).split(",") if m.strip()
]

# Предпочтительная модель (если задана и доступна)
LLM_MODEL = os.environ.get("HELI_LLM_MODEL", os.environ.get("DASHSCOPE_LLM_MODEL", FREE_MODELS[0] if FREE_MODELS else "recursive/flint-v1.1:free"))
VLM_MODEL = os.environ.get("HELI_VLM_MODEL", os.environ.get("DASHSCOPE_VLM_MODEL", "nvidia/nemotron-3.5-super-vl:free"))

# Лимиты бесплатного тарифа: 10 req/min, 100/day
LLM_MAX_TOKENS = int(os.environ.get("HELI_MAX_TOKENS", "4096"))
LLM_REQUEST_PAUSE = float(os.environ.get("HELI_REQUEST_PAUSE", "4.0"))  # сек между запросами
LLM_MAX_RETRIES = int(os.environ.get("HELI_MAX_RETRIES", "3"))

VLM_PROMPT = """Извлеки ВЕСЬ текст со страницы PDF дословно, сохраняя порядок чтения.
Правила:
1. Колонки читай сверху вниз: сначала левая, затем правая.
2. Таблицы выводи строго в Markdown (| col | col |).
3. Формулы выводи в LaTeX ($...$ или $$...$$).
4. Заголовки помечай #, ##, ### по уровню.
5. Списки помечай -, 1., 2. или •.
6. НЕ пересказывай, НЕ сокращай, НЕ добавляй пояснений.
7. Если на странице только изображение без текста — верни [IMAGE: краткое описание].
Верни ТОЛЬКО содержимое страницы, без обрамляющих пояснений."""

CLEANUP_PROMPT = """Ты — корректор OCR/извлечённого текста из PDF.

Задача: вернуть ТОТ ЖЕ текст с минимальными правками.
Исправляй ТОЛЬКО:
- очевидные OCR-ошибки (0/O, l/1, rn/m, СО/CD, ПУ/DVD где по контексту ясно);
- разорванные переносом слова;
- явный мусор символов.

Строго запрещено:
- пересказывать, сокращать, расширять, комментировать;
- добавлять заголовки, примечания, списки «что исправлено»;
- менять Markdown-таблицы (строки с |);
- писать reasoning / «сначала разберём» / step-by-step.

Если текст уже нормальный — верни его БЕЗ ИЗМЕНЕНИЙ.
Ответ = только исправленный текст страницы, без обёрток и пояснений.
"""


# ============================================================
# Text utilities
# ============================================================
MULTI_SPACE = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
PAGE_MARKER_RE = re.compile(r"^<!--\s*page\s+(\d+)(?:\s*\(OCR\))?\s*-->$", re.MULTILINE)

# Private Use Area: Symbol / Wingdings → нормальный Unicode
# Adobe Symbol encoding часто попадает в PDF как U+F0xx
_SYMBOL_MAP = {
    # bullets / arrows
    "\uf0d8": "•",
    "\uf0b7": "•",
    "\uf0a7": "•",
    "\uf0a8": "•",
    "\uf0fc": "✓",
    "\uf0e0": "→",
    "\u25ba": "►",
    "\u25b6": "►",
    "\u25aa": "▪",
    "\u25cf": "•",
    "\u25cb": "○",
    "\u2023": "‣",
    "\u2043": "⁃",
    # math operators (Symbol font) — главные кракозябры в test4
    "\uf03d": "=",   # equals
    "\uf0d7": "×",   # multiply
    "\uf02d": "−",   # minus
    "\uf02b": "+",   # plus
    "\uf028": "(",   # left paren
    "\uf029": ")",   # right paren
    "\uf05b": "[",
    "\uf05d": "]",
    "\uf07b": "{",
    "\uf07d": "}",
    "\uf0f7": "÷",   # divide
    "\uf0b1": "±",
    "\uf03c": "<",
    "\uf03e": ">",
    "\uf0a5": "∞",
    "\uf0d6": "−",
    "\uf0de": "⇔",
    "\uf0ae": "→",
    "\uf0ac": "←",
    "\uf0ab": "↔",
    "\uf0bb": "≈",
    "\uf0b4": "×",
    "\uf0b8": "°",
    "\uf0b0": "°",
    "\uf027": "'",
    "\uf022": "″",
}
_SYMBOL_RE = re.compile("|".join(re.escape(k) for k in _SYMBOL_MAP))


def normalize_symbols(text: str) -> str:
    """Замена Symbol/Wingdings/PUA на обычный Unicode (bullet, math)."""
    if not text:
        return text
    return _SYMBOL_RE.sub(lambda m: _SYMBOL_MAP[m.group(0)], text)


def fix_mojibake(text: str) -> str:
    """Исправление типичной битой кодировки cp1251→latin1."""
    if not text:
        return text
    markers = ("Ìó", "ïðè", "ßêîâ", "Ðàáîòà", "Íîðìàòèâ")
    if any(m in text for m in markers):
        try:
            return text.encode("latin1").decode("cp1251")
        except Exception:
            pass
    return text


def dehyphenate(text: str) -> str:
    """Склейка слов, разорванных переносом: 'рас-\\nтвора' → 'раствора'."""
    # классический перенос в конце строки
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # иногда остаётся 'рас- твора' уже в одной строке
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    return text


def normalize_cell(cell: Any) -> str:
    """Нормализация содержимого ячейки таблицы."""
    if cell is None:
        return ""
    s = str(cell).replace("\r\n", "\n").replace("\r", "\n")
    s = normalize_symbols(s)
    # Перенос с дефисом: 'саха-\nрозы' → 'сахарозы'
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)
    # Перенос без дефиса, но обе части — короткие обломки слова
    # (типично для 'пу\nсто\nго'): склеиваем только если обе стороны ≤4 букв
    def _soft_join(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if len(a) <= 4 and len(b) <= 4 and a.isalpha() and b.isalpha():
            return a + b
        return a + " " + b
    s = re.sub(r"(\w{1,6})\n(\w{1,6})", _soft_join, s)
    # Оставшиеся переносы → пробел
    s = re.sub(r"\s*\n\s*", " ", s)
    # 'пу- сто' уже в одной строке
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)
    s = MULTI_SPACE.sub(" ", s).strip()
    return s


def table_to_markdown(rows: List[List[Any]], max_col_width: int = 0) -> str:
    """
    Надёжное преобразование таблицы в Markdown.
    Обрабатывает multi-line headers, пустые ячейки, разное число колонок.
    max_col_width=0 → без обрезки (полный текст ячеек).
    """
    if not rows:
        return ""

    # Нормализуем
    clean: List[List[str]] = []
    for row in rows:
        if row is None:
            continue
        clean.append([normalize_cell(c) for c in row])

    if not clean:
        return ""

    # Выравниваем число колонок
    cols = max(len(r) for r in clean)
    if cols == 0:
        return ""
    clean = [r + [""] * (cols - len(r)) for r in clean]

    # --- Постобработка multi-line headers ---
    def _is_headerish(row: List[str]) -> bool:
        non_empty = sum(1 for c in row if c)
        return non_empty > 0 and (non_empty <= cols * 0.7 or any("-" in c for c in row if c))

    if len(clean) >= 2 and (_is_headerish(clean[0]) or _is_headerish(clean[1])):
        merged = list(clean[0])
        header_rows = 1
        for ridx in range(1, min(4, len(clean))):
            nxt = clean[ridx]
            empty_ratio = sum(1 for c in nxt if not c) / cols
            if empty_ratio > 0.35 or all(len(c) < 25 for c in nxt if c):
                for i in range(cols):
                    if nxt[i]:
                        if merged[i]:
                            if nxt[i] not in merged[i]:
                                merged[i] = f"{merged[i]} {nxt[i]}"
                        else:
                            merged[i] = nxt[i]
                header_rows = ridx + 1
            else:
                break
        merged = [MULTI_SPACE.sub(" ", c).strip() for c in merged]
        clean = [merged] + clean[header_rows:]

    # Убираем полностью пустые строки данных
    if len(clean) > 1:
        clean = [clean[0]] + [r for r in clean[1:] if any(c.strip() for c in r)]

    # Формы без данных — оставляем 2 пустые строки
    if len(clean) == 1:
        clean.append([""] * cols)
        clean.append([""] * cols)

    # Обрезка ТОЛЬКО если явно запрошена (по умолчанию — полный текст)
    if max_col_width and max_col_width > 0:
        def trunc(s: str) -> str:
            if len(s) > max_col_width:
                return s[: max_col_width - 1] + "…"
            return s
        display = [[trunc(c) for c in row] for row in clean]
    else:
        display = clean

    # В Markdown | внутри ячейки нужно экранировать
    def esc(s: str) -> str:
        return s.replace("|", "\\|")

    header = "| " + " | ".join(esc(c) for c in display[0]) + " |"
    sep = "|" + "|".join(["---"] * cols) + "|"
    body = ["| " + " | ".join(esc(c) for c in r) + " |" for r in display[1:]]
    return "\n".join([header, sep] + body)


def is_likely_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 120:
        return False
    # Короткий, без точки в конце, начинается с заглавной / цифры / №
    if re.match(r"^(#{1,3}\s|ПРИЛОЖЕНИЕ|РАБОТА\s+\d|Таблица\s+\d|Глава|Раздел)", line, re.I):
        return True
    if len(line.split()) <= 8 and not re.search(r"[.!?]$", line) and line[0].isupper():
        return True
    return False


def is_list_item(line: str) -> bool:
    return bool(re.match(
        r"^(\d+[\.\)]\s|[-–—•✓✔]\s|[а-яА-Яa-zA-Z][\.\)]\s)",
        line.strip()
    ))


def clean_text_structure_preserving(text: str) -> str:
    """
    Очистка текста с максимальным сохранением структуры.
    В отличие от предыдущей версии — почти не склеивает строки.
    """
    if not text:
        return ""

    text = fix_mojibake(text)
    text = normalize_symbols(text)
    text = dehyphenate(text)

    # Базовые OCR-исправления
    text = re.sub(r"\bNe\s*(\d+)", r"№ \1", text, flags=re.IGNORECASE)
    text = re.sub(r"\bN\s*(\d+)", r"№ \1", text, flags=re.IGNORECASE)
    text = text.replace("Nº", "№")
    text = re.sub(r"\bСО,\s*РУО\b", "CD, DVD", text)
    text = re.sub(r"\bСД,\s*ДВД\b", "CD, DVD", text)
    text = re.sub(r"\bСО,\s*ПУ\b", "CD, DVD", text)
    text = re.sub(r"\bСО,\s*РУО\b", "CD, DVD", text)
    text = re.sub(r"\bит\.\s*п\.", "и т. п.", text)
    # 100–1050С → 100–105°C (потерянный ° в текстовом слое)
    text = re.sub(r"(\d)\s*0\s*([СC])\b", r"\1°\2", text)
    text = re.sub(r"(\d+)0([СC])\b", r"\1°\2", text)
    # OCR-даты без точек: 16052025 → 16.05.2025 (только 8 цифр подряд)
    text = re.sub(
        r"(?<!\d)(0[1-9]|[12]\d|3[01])(0[1-9]|1[0-2])((?:19|20)\d{2})(?!\d)",
        r"\1.\2.\3",
        text,
    )
    # OCR: латинская r после даты → кириллическая г.
    text = re.sub(r"(\d{4})\s*r\.", r"\1 г.", text)
    text = re.sub(r"(\d{2}\.\d{2}\.\d{4})\s*r\.", r"\1 г.", text)

    # Фильтр OCR-мусора штампа — только явный шум, короткие метки сохраняем
    def _is_ocr_junk(line: str) -> bool:
        s = line.strip()
        if not s or len(s) < 2:
            return False
        if s.startswith(("<!--", "**", "|", "#", "[", "http", "•", "-", "–", "—")):
            return False
        # цифры / формулы / проценты / номера
        if re.search(r"\d", s):
            return False
        # любая кириллица — не мусор (в т.ч. «Ф. И. О.», «Пример», «Ит»)
        if re.search(r"[а-яА-ЯёЁ]", s):
            return False
        # латинские аббревиатуры CD, DVD, ISBN…
        if re.search(r"[A-Za-z]{2,}", s):
            return False
        # кавычки / скобки формы
        if re.search(r"[«»\"\"''()]", s):
            return False
        # остальное: короткий символьный мусор штампа
        letters = sum(1 for c in s if c.isalpha())
        if letters <= 4 and re.search(r"[\[\]|/\\]", s):
            return True
        if len(s) <= 12 and letters <= 3:
            return True
        return False

    lines = [ln for ln in text.splitlines() if not _is_ocr_junk(ln)]
    text = "\n".join(lines)

    lines = text.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = MULTI_SPACE.sub(" ", raw).strip()

        # Пустая строка
        if not line:
            if out and out[-1] != "":
                out.append("")
            i += 1
            continue

        # Маркер страницы — никогда не трогаем
        if PAGE_MARKER_RE.match(line) or line.startswith("<!--"):
            out.append(line)
            i += 1
            continue

        # Таблица — собираем целиком
        if line.startswith("|"):
            table_lines = [line]
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if nxt.startswith("|") or re.match(r"^\|?[-:| ]+\|?$", nxt):
                    table_lines.append(nxt)
                    i += 1
                else:
                    break
            out.append("\n".join(table_lines))
            continue

        # Заголовок / элемент списка — не склеиваем
        if is_likely_heading(line) or is_list_item(line):
            out.append(line)
            i += 1
            continue

        # Обычная строка: склеиваем ТОЛЬКО если явно mid-sentence wrap
        # (предыдущая не заканчивается на . ! ? и следующая начинается со строчной)
        if out and out[-1] and not out[-1].startswith("|") and not out[-1].startswith("<!--"):
            prev = out[-1]
            ends_sentence = bool(re.search(r"[.!?…:]$", prev)) or prev.endswith("...")
            starts_lower = line and line[0].islower()
            # Не склеиваем, если prev — короткий заголовок
            prev_is_short = len(prev.split()) <= 6 and not ends_sentence

            if not ends_sentence and starts_lower and not prev_is_short and not is_list_item(prev):
                out[-1] = prev + " " + line
                i += 1
                continue

        out.append(line)
        i += 1

    # Финальная нормализация пустых строк
    result = "\n".join(out)
    result = MULTI_NL.sub("\n\n", result)
    return result.strip()


def page_of_position(text: str, pos: int) -> int:
    page = 1
    for m in PAGE_MARKER_RE.finditer(text):
        if m.start() <= pos:
            page = int(m.group(1))
        else:
            break
    return page


# ============================================================
# Passport
# ============================================================
def get_passport(pdf_path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "file": pdf_path.name,
        "size_bytes": pdf_path.stat().st_size,
        "pages": 0,
        "pages_with_text": 0,
        "pages_with_images": 0,
        "tables_detected": 0,
        "images_count": 0,
        "has_text_layer": False,
        "doc_type": "unknown",
        "metadata": {},
        "errors": [],
        "page_stats": [],
    }

    if HAS_PYPDF:
        try:
            r = PdfReader(str(pdf_path))
            info["pages"] = len(r.pages)
            info["metadata"] = {k: str(v) for k, v in (r.metadata or {}).items() if v}
        except Exception as e:
            info["errors"].append(f"pypdf: {e}")

    if HAS_FITZ:
        try:
            doc = fitz.open(str(pdf_path))
            info["pages"] = doc.page_count
            for pno in range(doc.page_count):
                page = doc.load_page(pno)
                blocks = [b for b in page.get_text("blocks") if b[6] == 0]
                txt_len = sum(len(b[4]) for b in blocks)
                imgs = len(page.get_images(full=True))
                try:
                    tabs = len(page.find_tables().tables)
                except Exception:
                    tabs = 0
                info["page_stats"].append({
                    "page": pno + 1,
                    "text_chars": txt_len,
                    "images": imgs,
                    "tables": tabs,
                })
                if txt_len > 40:
                    info["pages_with_text"] += 1
                if imgs > 0:
                    info["pages_with_images"] += 1
                info["images_count"] += imgs
                info["tables_detected"] += tabs
            doc.close()
        except Exception as e:
            info["errors"].append(f"fitz: {e}")

    if info["pages"]:
        info["has_text_layer"] = info["pages_with_text"] / info["pages"] >= 0.55

    if info["page_stats"]:
        avg_t = sum(s["text_chars"] for s in info["page_stats"]) / len(info["page_stats"])
        avg_i = sum(s["images"] for s in info["page_stats"]) / len(info["page_stats"])
        if avg_i >= 0.6 and avg_t < 500:
            info["doc_type"] = "presentation_or_scan"
        elif avg_t >= 1200:
            info["doc_type"] = "article_or_book"
        else:
            info["doc_type"] = "document"

    return info


# ============================================================
# Table extraction helpers
# ============================================================
def _cell_str(c: Any) -> str:
    if c is None:
        return ""
    return str(c).strip()


def is_real_table(rows: List[List[Any]]) -> bool:
    """
    Фильтр ложных срабатываний find_tables / extract_tables.

    Отсекаем:
    - 1 колонку или < 2 строк
    - «таблицы», где почти все ячейки — длинные предложения (это абзацы)
    - очень разреженные сетки без структуры заголовка
    - сетки, где одна колонка содержит >80% всего текста
    """
    if not rows or len(rows) < 2:
        return False

    # нормализуем ширину
    cols = max(len(r) for r in rows if r is not None)
    if cols < 2:
        return False

    grid: List[List[str]] = []
    for r in rows:
        if r is None:
            continue
        cells = [_cell_str(c) for c in r]
        cells += [""] * (cols - len(cells))
        grid.append(cells[:cols])

    if len(grid) < 2:
        return False

    total_cells = len(grid) * cols
    non_empty = [(i, j, grid[i][j]) for i in range(len(grid)) for j in range(cols) if grid[i][j]]
    n_non_empty = len(non_empty)

    if n_non_empty == 0:
        return False

    # --- 1. Длинные «прозаические» ячейки в ТЕЛЕ → скорее абзац ---
    # (длинные заголовки в шапке для форм — нормальны)
    long_prose_body = 0
    for i, j, txt in non_empty:
        if i == 0:
            continue  # шапку не считаем
        words = txt.split()
        if len(words) >= 10 and re.search(r"[.!,;:]", txt):
            long_prose_body += 1
        elif len(words) >= 15:
            long_prose_body += 1
        elif len(txt) > 120:
            long_prose_body += 1
    if long_prose_body >= 1:
        return False

    # --- 2. Одна колонка доминирует по объёму текста ---
    col_chars = [0] * cols
    for _, j, txt in non_empty:
        col_chars[j] += len(txt)
    total_chars = sum(col_chars) or 1
    if max(col_chars) / total_chars > 0.80 and cols >= 2:
        # исключение: форма с длинным заголовком в одной ячейке
        if not (len(grid) >= 3 and sum(1 for c in grid[0] if c) >= 3):
            return False

    # --- 3. Слишком разреженная сетка ---
    fill_ratio = n_non_empty / total_cells
    header_filled = sum(1 for c in grid[0] if c)
    body_filled = sum(1 for i in range(1, len(grid)) for c in grid[i] if c)
    header_short = sum(1 for c in grid[0] if c and len(c.split()) <= 8)

    # бланк-форма:
    #  - ≥3 заголовка (могут быть длинными — это нормально для форм)
    #  - тело почти пустое
    #  - нет прозаических абзацев в шапке (уже отсечено выше)
    is_form_like = (
        header_filled >= 3
        and cols >= 3
        and body_filled <= max(2, (len(grid) - 1) * cols * 0.25)
        and len(grid) >= 2
    )

    if fill_ratio < 0.12 and not is_form_like:
        return False

    # --- 4. Мало строк с контентом ---
    rows_with_content = sum(1 for r in grid if any(c for c in r))
    if rows_with_content < 2 and not is_form_like:
        return False

    # --- 5. Явный признак: ≥2 коротких заголовка ---
    if header_short >= 2 and header_filled >= 2:
        if not any(len(c.split()) > 15 for c in grid[0] if c):
            return True

    # --- 6. Числовые/короткие данные в теле ---
    short_data = 0
    for i in range(1, len(grid)):
        for c in grid[i]:
            if not c:
                continue
            if len(c.split()) <= 4 or re.match(r"^[\d\s.,–—%±+\-]+$", c):
                short_data += 1
    if short_data >= 2 and header_filled >= 2:
        return True

    # --- 7. Форма-бланк ---
    if is_form_like:
        return True

    return False


def extract_tables_pdfplumber(page) -> List[List[List[Any]]]:
    """Извлечение таблиц через pdfplumber + фильтр ложных."""
    tables = []
    try:
        raw = page.extract_tables() or []
        for t in raw:
            if t and is_real_table(t):
                tables.append(t)
    except Exception as e:
        log.debug("pdfplumber tables fail: %s", e)
    return tables


def extract_tables_fitz(page) -> List[List[List[Any]]]:
    """Извлечение таблиц через PyMuPDF find_tables + фильтр ложных."""
    tables = []
    try:
        found = page.find_tables()
        for t in found.tables:
            rows = t.extract()
            if rows and is_real_table(rows):
                tables.append(rows)
    except Exception as e:
        log.debug("fitz tables fail: %s", e)
    return tables


def _table_quality_score(rows: List[List[Any]]) -> float:
    """Оценка «хорошести» таблицы для выбора между источниками."""
    if not rows:
        return 0.0
    cols = max((len(r) for r in rows if r), default=0)
    if cols < 2:
        return 0.0
    non_empty = sum(1 for r in rows if r for c in r if _cell_str(c))
    header_cells = sum(1 for c in (rows[0] or []) if _cell_str(c))
    # бонус за заполненную шапку и умеренную ширину
    score = len(rows) * 0.4 + cols * 0.5 + non_empty * 0.3 + header_cells * 0.8
    # штраф за очень широкие «таблицы» (часто ложные)
    if cols > 10:
        score *= 0.5
    return score


def merge_table_candidates(
    plumber_tables: List[List[List[Any]]],
    fitz_tables: List[List[List[Any]]],
) -> List[List[List[Any]]]:
    """
    Выбираем лучший набор таблиц.
    Оба источника уже прошли is_real_table.
    Предпочитаем pdfplumber при близком качестве.
    """
    # дедуп: если таблицы сильно пересекаются по содержимому — берём одну
    def fingerprint(rows: List[List[Any]]) -> str:
        parts = []
        for r in rows[:3]:
            if not r:
                continue
            parts.append("|".join(_cell_str(c)[:30] for c in r[:6]))
        return "||".join(parts)

    candidates: List[Tuple[float, str, List[List[Any]]]] = []
    for src, tabs in (("plumber", plumber_tables), ("fitz", fitz_tables)):
        for t in tabs:
            sc = _table_quality_score(t)
            if sc > 0:
                # небольшой бонус pdfplumber
                if src == "plumber":
                    sc += 0.5
                candidates.append((sc, fingerprint(t), t))

    candidates.sort(key=lambda x: -x[0])

    seen_fp: set = set()
    result: List[List[List[Any]]] = []
    for sc, fp, t in candidates:
        # пропускаем почти идентичные
        if fp and fp in seen_fp:
            continue
        # также отсекаем, если fingerprint — префикс уже взятого
        if any(fp.startswith(s) or s.startswith(fp) for s in seen_fp if s):
            continue
        seen_fp.add(fp)
        result.append(t)

    return result


# ============================================================
# Main text + table + image extraction
# ============================================================
def _bbox_overlap(b1, b2, margin: float = 2.0) -> bool:
    """Проверка пересечения двух bbox (x0,y0,x1,y1)."""
    return not (
        b1[2] + margin < b2[0] or b2[2] + margin < b1[0]
        or b1[3] + margin < b2[1] or b2[3] + margin < b1[1]
    )


def extract_page_content(
    pdf_path: Path,
    page_index: int,
    out_dir: Path,
    dpi_ocr: int = 300,
) -> Dict[str, Any]:
    """
    Извлекает текст, таблицы и изображения с одной страницы.
    Текст старается не включать содержимое таблиц (таблицы идут отдельным MD-блоком).
    """
    result = {
        "page": page_index + 1,
        "text": "",
        "tables_md": [],
        "tables_raw": [],
        "images": [],
        "method": [],
    }

    stem = pdf_path.stem
    img_dir = out_dir / "_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    text_parts: List[str] = []
    # таблицы с y-позицией для сортировки сверху вниз
    plumber_tables: List[Tuple[float, List[List[Any]]]] = []  # (y0, rows)
    fitz_tables: List[Tuple[float, List[List[Any]]]] = []

    # --- 1. pdfplumber: таблицы + полный текст ---
    # Текст НЕ вырезаем по bbox таблиц — иначе теряются соседние абзацы
    # («Материалы и оборудование» и т.п.). Дубли заголовков таблиц
    # подчищаются позже эвристикой.
    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                if page_index < len(pdf.pages):
                    pp = pdf.pages[page_index]
                    found = pp.find_tables() or []
                    for t in found:
                        rows = t.extract() if hasattr(t, "extract") else None
                        if rows is None:
                            continue
                        if is_real_table(rows):
                            y0 = float(t.bbox[1]) if t.bbox else 0.0
                            plumber_tables.append((y0, rows))

                    if not plumber_tables:
                        for rows in extract_tables_pdfplumber(pp):
                            plumber_tables.append((0.0, rows))

                    txt = pp.extract_text(layout=True) or ""
                    if txt.strip():
                        text_parts.append(txt)
                        result["method"].append("pdfplumber_text")
        except Exception as e:
            log.debug("pdfplumber page %d: %s", page_index + 1, e)

    # --- 2. PyMuPDF: текст, таблицы (с y), картинки, OCR ---
    if HAS_FITZ:
        try:
            doc = fitz.open(str(pdf_path))
            page = doc.load_page(page_index)

            try:
                for t in page.find_tables().tables:
                    rows = t.extract()
                    if rows and is_real_table(rows):
                        y0 = float(t.bbox[1]) if t.bbox else 0.0
                        fitz_tables.append((y0, rows))
            except Exception:
                pass

            if not fitz_tables:
                for rows in extract_tables_fitz(page):
                    fitz_tables.append((0.0, rows))

            # Текст: все блоки, без вырезания по bbox (не теряем соседний текст)
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            blocks.sort(key=lambda b: (round(b[1] / 10), b[0]))
            lines: List[str] = []
            for b in blocks:
                t = b[4].strip()
                if t:
                    lines.append(t)
            fitz_txt = "\n".join(lines)

            current = "\n".join(text_parts).strip()
            if len(fitz_txt.strip()) > max(len(current) * 0.7, 50):
                text_parts = [fitz_txt]
                result["method"].append("fitz_text")
            elif not current and fitz_txt.strip():
                text_parts = [fitz_txt]
                result["method"].append("fitz_text")

            # Изображения + умный OCR (без дублей полностраничных сканов)
            layer_text = "\n".join(text_parts).strip()
            page_aspect = page.rect.width / max(page.rect.height, 1.0)
            img_metas: List[Dict[str, Any]] = []

            for i, im in enumerate(page.get_images(full=True)):
                xref = im[0]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n > 4:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    img_name = f"{stem}_p{page_index + 1}_img{i}.png"
                    img_path = img_dir / img_name
                    pix.save(str(img_path))
                    w, h = pix.width, pix.height
                    result["images"].append({
                        "path": f"_images/{img_name}",
                        "xref": xref,
                        "width": w,
                        "height": h,
                    })
                    img_metas.append({
                        "i": i, "w": w, "h": h, "area": w * h,
                        "aspect": w / max(h, 1),
                        "pix_bytes": pix.tobytes("png"),
                    })
                except Exception:
                    pass

            def _is_fullpage_scan(m: Dict[str, Any]) -> bool:
                if m["area"] < 200_000:
                    return False
                ratio = m["aspect"] / page_aspect if page_aspect else 1.0
                return 0.75 <= ratio <= 1.35

            sparse_layer = len(layer_text) < 120
            has_fullpage = sparse_layer and any(_is_fullpage_scan(m) for m in img_metas)

            ocr_candidates: List[Dict[str, Any]] = []

            if has_fullpage and HAS_OCR:
                # Один проход: предпочитаем крупнейший embedded image (hi-res скан)
                try:
                    best = max(img_metas, key=lambda m: m["area"]) if img_metas else None
                    if best and best["area"] >= 200_000:
                        img = Image.open(io.BytesIO(best["pix_bytes"]))
                        src = f"img{best['i']}"
                    else:
                        pix = page.get_pixmap(dpi=max(dpi_ocr, 300))
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        src = "page"
                    img = img.convert("L")
                    ocr_text = pytesseract.image_to_string(
                        img, lang="rus+eng", config="--psm 3"
                    ).strip()
                    if len(ocr_text) > len(layer_text):
                        text_parts[:] = [ocr_text]
                        result["method"].append("tesseract_ocr")
                        log.info(
                            "  [OCR-page] стр.%d: %d симв. (fullpage via %s)",
                            page_index + 1, len(ocr_text), src,
                        )
                except Exception as e:
                    log.warning("  [OCR-page] стр.%d ошибка: %s", page_index + 1, e)
            elif HAS_OCR:
                for m in sorted(img_metas, key=lambda x: -x["area"]):
                    w, h, area = m["w"], m["h"], m["area"]
                    if w < 400 or h < 200 or area < 80000:
                        continue
                    if _is_fullpage_scan(m) and sparse_layer:
                        continue
                    try:
                        img = Image.open(io.BytesIO(m["pix_bytes"]))
                        img = img.convert("L")
                        if max(w, h) < 900:
                            img = img.resize(
                                (w * 2, h * 2), Image.Resampling.LANCZOS
                            )
                        ocr_txt = pytesseract.image_to_string(
                            img, lang="rus+eng", config="--psm 6"
                        ).strip()
                        if len(ocr_txt) < 40:
                            continue
                        alnum = sum(1 for c in ocr_txt if c.isalnum())
                        if alnum / max(len(ocr_txt), 1) < 0.25:
                            continue
                        ocr_candidates.append({
                            "i": m["i"], "area": area,
                            "text": ocr_txt, "alnum": alnum,
                        })
                        log.info(
                            "  [OCR-img] стр.%d img%d: %d симв. (%dx%d)",
                            page_index + 1, m["i"], len(ocr_txt), w, h,
                        )
                    except Exception as e:
                        log.debug(
                            "  [OCR-img] стр.%d img%d fail: %s",
                            page_index + 1, m["i"], e,
                        )

                # Дедуп похожих OCR-блоков — оставляем лучший
                kept: List[Dict[str, Any]] = []
                for cand in sorted(ocr_candidates, key=lambda x: -x["alnum"]):
                    dup = False
                    for k in kept:
                        ratio = SequenceMatcher(
                            None, cand["text"][:800], k["text"][:800]
                        ).ratio()
                        if ratio >= 0.55:
                            dup = True
                            break
                        if cand["text"][:200] in k["text"] or k["text"][:200] in cand["text"]:
                            dup = True
                            break
                    if not dup:
                        kept.append(cand)

                if kept:
                    blocks = [
                        f"[OCR изображения {c['i'] + 1}]\n{c['text']}"
                        for c in sorted(kept, key=lambda x: x["i"])
                    ]
                    text_parts.append("\n\n".join(blocks))
                    result["method"].append("image_ocr")

            # Fallback: полностраничный OCR, если текста всё ещё мало
            current_text = "\n".join(text_parts).strip()
            if (
                len(current_text) < 100
                and HAS_OCR
                and "tesseract_ocr" not in result["method"]
            ):
                try:
                    pix = page.get_pixmap(dpi=dpi_ocr)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_text = pytesseract.image_to_string(img, lang="rus+eng").strip()
                    if len(ocr_text) > len(current_text):
                        text_parts[:] = [ocr_text]
                        result["method"].append("tesseract_ocr")
                        log.info("  [OCR] стр.%d: %d симв.", page_index + 1, len(ocr_text))
                except Exception as e:
                    log.warning("  [OCR] стр.%d ошибка: %s", page_index + 1, e)

            doc.close()
        except Exception as e:
            log.debug("fitz page %d: %s", page_index + 1, e)


    # --- 3. Выбор лучших таблиц, сортировка сверху вниз ---
    # merge_table_candidates ожидает List[List[List]], передаём только rows
    best_rows = merge_table_candidates(
        [rows for _, rows in plumber_tables],
        [rows for _, rows in fitz_tables],
    )
    # восстанавливаем y для сортировки
    y_by_fp: Dict[str, float] = {}
    for y0, rows in plumber_tables + fitz_tables:
        fp = "||".join(
            "|".join(_cell_str(c)[:30] for c in (r or [])[:6])
            for r in rows[:3]
        )
        if fp not in y_by_fp or y0 < y_by_fp[fp]:
            y_by_fp[fp] = y0

    def _y_of(rows: List[List[Any]]) -> float:
        fp = "||".join(
            "|".join(_cell_str(c)[:30] for c in (r or [])[:6])
            for r in rows[:3]
        )
        return y_by_fp.get(fp, 0.0)

    best_tables = sorted(best_rows, key=_y_of)

    for t_idx, rows in enumerate(best_tables):
        md = table_to_markdown(rows)
        if md:
            result["tables_md"].append(md)
            result["tables_raw"].append({
                "page": page_index + 1,
                "table_index": t_idx,
                "y0": _y_of(rows),
                "data": [[normalize_cell(c) for c in row] for row in rows],
            })
            result["method"].append("table")

    # --- 4. Сборка текста страницы ---
    page_text = "\n".join(text_parts).strip()

    # Убираем из plain-текста только явный мусор шапок (не целые предложения)
    if result["tables_md"] and page_text:
        cleaned_lines = []
        for ln in page_text.splitlines():
            s = ln.strip()
            if not s:
                cleaned_lines.append(ln)
                continue
            # контекстные заголовки оставляем
            if re.match(r"^(Таблица\s+\d|1\.\s|2\.\s|3\.\s|\*\*Таблица)", s):
                cleaned_lines.append(ln)
                continue
            # не трогаем нормальные предложения (с концом)
            if len(s) > 60 and re.search(r"[.!?…]$", s):
                cleaned_lines.append(ln)
                continue
            # короткие/средние обломки шапок таблиц (не формулы и не даты!)
            words = s.split()
            is_debris = (
                (
                    len(words) <= 8
                    and re.search(
                        r"(Вес бюкса|с высеч|после высуш|Кол[–-]\s*во|% общей|"
                        r"% свобод|Растение\s*$|пустого|исходходн|сахахароз)",
                        s,
                    )
                    and not re.search(r"\d+[.,]\d+|[=×/+]", s)
                )
                # длинная сжованная шапка журнала сверки (№ п/п + Дата сверки + …)
                or (
                    re.search(r"№\s*п/п", s)
                    and re.search(r"Дата сверки|Выявлено изданий", s)
                    and not s.startswith("|")
                )
                or (
                    re.search(r"Выявлено изданий", s)
                    and re.search(r"иностранн", s, re.I)
                    and not s.startswith("|")
                    and len(s) < 250
                )
                # продолжение сжованной шапки: "(ФИО, дата) иностранных…"
                or (
                    re.search(r"\(?\s*ФИО\s*,?\s*дата\s*\)?", s, re.I)
                    and re.search(r"иностранн|агент|Реестр", s, re.I)
                    and not s.startswith("|")
                )
                or (
                    re.fullmatch(r"\(?\s*ФИО\s*,?\s*дата\s*\)?\.?", s, re.I)
                )
                # "имеющих отношение к …" / "лицам, признанным…" — части сжованной шапки
                or (
                    re.search(r"имеющих отношение к", s)
                    and not s.startswith("|")
                    and len(s) < 250
                )
                or (
                    re.search(r"лицам,\s*признанным|лицам,\s*исключенн", s, re.I)
                    and not s.startswith("|")
                    and len(s) < 200
                )
                or (
                    re.search(r"ответственного\s+лицам|исключенным\s+лица", s, re.I)
                    and not s.startswith("|")
                )
                or (
                    re.fullmatch(r"иностранными агентами из Реестра\.?", s, re.I)
                )
                or (
                    re.search(r"^иностранными агентами", s, re.I)
                    and len(s) < 60
                    and not s.startswith("|")
                )
            )
            # только "г г г г" без цифр
            if re.fullmatch(r"[гсм\s]+", s) and len(words) >= 2:
                is_debris = True
            if is_debris:
                continue
            cleaned_lines.append(ln)
        page_text = "\n".join(cleaned_lines).strip()

    if result["tables_md"]:
        tables_block = "\n\n".join(
            f"**Таблица {i + 1}**\n\n{md}" for i, md in enumerate(result["tables_md"])
        )
        page_text = (page_text + "\n\n" + tables_block).strip() if page_text else tables_block

    # Изображения — только в сводной секции отчёта, не в поток текста

    result["text"] = page_text
    result["method"] = list(dict.fromkeys(result["method"]))
    return result


def extract_document(
    pdf_path: Path,
    out_dir: Path,
    dpi_ocr: int = 300,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Полное извлечение документа.
    Возвращает (full_text_with_markers, all_tables_raw, all_images_info).
    """
    if not HAS_FITZ and not HAS_PDFPLUMBER:
        raise RuntimeError("Нужен хотя бы pymupdf или pdfplumber")

    # Определяем число страниц
    n_pages = 0
    if HAS_FITZ:
        doc = fitz.open(str(pdf_path))
        n_pages = doc.page_count
        doc.close()
    elif HAS_PDFPLUMBER:
        with pdfplumber.open(str(pdf_path)) as pdf:
            n_pages = len(pdf.pages)

    parts: List[str] = []
    all_tables: List[Dict[str, Any]] = []
    all_images: List[Dict[str, Any]] = []

    for pno in range(n_pages):
        log.info("  извлечение стр. %d/%d …", pno + 1, n_pages)
        page_res = extract_page_content(pdf_path, pno, out_dir, dpi_ocr=dpi_ocr)
        marker = f"<!-- page {pno + 1} -->"
        if "tesseract_ocr" in page_res["method"]:
            marker = f"<!-- page {pno + 1} (OCR) -->"
        parts.append(f"{marker}\n{page_res['text']}")
        all_tables.extend(page_res["tables_raw"])
        for img in page_res["images"]:
            img["page"] = pno + 1
            all_images.append(img)

    full_text = "\n\n".join(parts)
    return full_text, all_tables, all_images


# ============================================================
# LLM / VLM helpers — Heli
# ============================================================

# Глобальная статистика LLM для metrics_report
_LLM_STATS: Dict[str, Any] = {
    "provider": "heli",
    "used": False,
    "model": None,
    "calls_ok": 0,
    "calls_fail": 0,
    "errors": [],
    "last_error": None,
}


def _mask_key(key: str) -> str:
    if not key:
        return "(empty)"
    if len(key) <= 10:
        return key[:3] + "***"
    return key[:8] + "***"


def get_client() -> Optional["OpenAI"]:
    if not HAS_OPENAI:
        log.warning("openai SDK не установлен")
        return None
    if not HELI_API_KEY:
        log.warning("HELI_API_KEY не задан (.env) — LLM отключён")
        return None
    log.info("Heli client: %s @ %s", _mask_key(HELI_API_KEY), HELI_BASE_URL)
    return OpenAI(api_key=HELI_API_KEY, base_url=HELI_BASE_URL)


def get_response_text(resp, *, allow_reasoning: bool = False) -> str:
    """
    Достаёт итоговый ответ из message.content.
    reasoning подставляется ТОЛЬКО если allow_reasoning=True (не для cleanup:
    иначе при исчерпании max_tokens на «размышление» в cleaned уезжает цепочка think).
    """
    try:
        msg = resp.choices[0].message
    except Exception:
        return ""
    content = (getattr(msg, "content", None) or "").strip()
    if content:
        return content
    if allow_reasoning:
        for attr in ("reasoning", "reasoning_content"):
            val = getattr(msg, attr, None)
            if val and str(val).strip():
                return str(val).strip()
    return ""


def _looks_like_reasoning(text: str) -> bool:
    """Эвристика: ответ — цепочка размышлений, а не исправленный текст.

    Строгие маркеры (начало ответа) + мягкие по всему тексту при явном meta-talk.
    Не ловим обычные «step-by-step» в методичках: только в связке с analyze/user.
    """
    body = text.lstrip()
    head = body[:600].lower()
    strong = (
        "analyze the user's", "analyze the user", "user's request",
        "1. analyze", "1) analyze", "thinking process:",
        "chain of thought", "let me think step",
        "сначала разберём запрос", "давайте разберём запрос",
    )
    if any(m in head for m in strong):
        return True
    # meta-reasoning в начале + очень короче входа маловероятно здесь —
    # дополнительно: «I need to» + «the user asked» в первых 600
    if "the user" in head and ("i need to" in head or "my task is" in head):
        return True
    return False


def _is_rate_limit(exc: Exception) -> bool:
    name = type(exc).__name__
    if "RateLimit" in name:
        return True
    msg = str(exc).lower()
    return "rate limit" in msg or "429" in msg or "перегружена" in msg or "rate limited" in msg


def llm_chat(
    client,
    messages: List[Dict[str, Any]],
    *,
    models: Optional[List[str]] = None,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = 0.2,
    allow_reasoning: bool = False,
    require_content: bool = True,
) -> Optional[str]:
    """
    chat.completions с перебором FREE_MODELS и backoff на 429.
    require_content=True: пустой content → retry с большим max_tokens, не брать reasoning.
    """
    if client is None:
        return None
    model_list = list(models or [])
    if not model_list:
        preferred = LLM_MODEL
        model_list = [preferred] + [m for m in FREE_MODELS if m != preferred]

    last_err = None
    for model in model_list:
        tokens = max_tokens
        for attempt in range(LLM_MAX_RETRIES):
            try:
                if _LLM_STATS["calls_ok"] + _LLM_STATS["calls_fail"] > 0:
                    time.sleep(LLM_REQUEST_PAUSE)
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=tokens,
                )
                text = get_response_text(resp, allow_reasoning=allow_reasoning and not require_content)
                if not text:
                    # content пуст — reasoning-модель съела бюджет; увеличиваем max_tokens
                    last_err = "empty_content"
                    if tokens < 8192:
                        tokens = min(tokens * 2, 8192)
                        log.warning(
                            "  [LLM] %s: пустой content, retry max_tokens=%d",
                            model, tokens,
                        )
                        continue
                    log.warning("  [LLM] %s: пустой content после retry", model)
                    break
                if require_content and _looks_like_reasoning(text):
                    last_err = "reasoning_leak"
                    log.warning("  [LLM] %s: ответ похож на reasoning, skip", model)
                    break
                _LLM_STATS["used"] = True
                _LLM_STATS["model"] = model
                _LLM_STATS["calls_ok"] += 1
                log.info("  [LLM] %s OK (%d симв., max_tokens=%d)", model, len(text), tokens)
                return text
            except Exception as e:
                last_err = str(e)[:200]
                _LLM_STATS["calls_fail"] += 1
                _LLM_STATS["last_error"] = last_err
                if len(_LLM_STATS["errors"]) < 20:
                    _LLM_STATS["errors"].append({"model": model, "error": last_err})
                if _is_rate_limit(e):
                    wait = min(15 * (2 ** attempt), 120)
                    log.warning("  [LLM] %s rate-limit, wait %ds (attempt %d)", model, wait, attempt + 1)
                    time.sleep(wait)
                    continue
                log.warning("  [LLM] %s fail: %s", model, last_err)
                break
    log.warning("LLM: все модели недоступны (%s)", last_err)
    return None


def llm_cleanup(client, text: str, model: str = None) -> str:
    if client is None or len(text.strip()) < 40:
        return text
    # Не трогаем куски с таблицами
    if "|---|" in text or text.count("|") > 8:
        return text

    # Порядок моделей: non-reasoning сначала (FREE_MODELS уже так),
    # если явно передали model — она первая, но остальные по приоритету FREE
    if model:
        models = [model] + [m for m in FREE_MODELS if m != model]
    else:
        models = list(FREE_MODELS)

    payload = text[:8000]
    in_len = len(payload)
    max_tok = max(LLM_MAX_TOKENS, min(8192, int(in_len * 1.5) + 1500))

    cleaned = llm_chat(
        client,
        messages=[
            {"role": "system", "content": CLEANUP_PROMPT},
            {"role": "user", "content": payload},
        ],
        models=models,
        max_tokens=max_tok,
        temperature=0.1,
        allow_reasoning=False,
        require_content=True,
    )
    if not cleaned:
        return text

    # Отрезаем возможные хвосты-пояснения модели
    for sep in ("\n\n---\n", "\n\nПримечание:", "\n\nNote:", "\n\nExplanation:"):
        if sep in cleaned and sep not in text[:500]:
            cleaned = cleaned.split(sep, 1)[0].strip()

    # 1) длина: cleanup не должен раздувать текст > +40%
    if len(cleaned) > len(text) * 1.4 + 80:
        log.warning(
            "  [LLM] cleanup rejected (length %d → %d)",
            len(text), len(cleaned),
        )
        return text

    # 2) similarity: head + mid + tail (или full для коротких)
    if len(text) <= 3000 and len(cleaned) <= 4000:
        ratio_full = SequenceMatcher(None, text, cleaned).ratio()
        ratio_head = ratio_full
        ratio_mid = ratio_full
    else:
        ratio_head = SequenceMatcher(None, text[:1500], cleaned[:1500]).ratio()
        mid_s = max(0, len(text) // 2 - 750)
        mid_c = max(0, len(cleaned) // 2 - 750)
        ratio_mid = SequenceMatcher(
            None, text[mid_s:mid_s + 1500], cleaned[mid_c:mid_c + 1500]
        ).ratio()
        ratio_full = SequenceMatcher(None, text[-1500:], cleaned[-1500:]).ratio()
    if ratio_head < 0.82 or min(ratio_mid, ratio_full) < 0.50:
        log.warning(
            "  [LLM] cleanup rejected (sim head=%.2f mid=%.2f tail=%.2f)",
            ratio_head, ratio_mid, ratio_full,
        )
        return text

    return cleaned


def vlm_read_page(client, image_b64: str, model: str) -> str:
    # Сначала только content; если vision-модель reasoning — второй проход с allow_reasoning
    text = llm_chat(
        client,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": VLM_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ],
        }],
        models=[model] + [m for m in FREE_MODELS if m != model],
        max_tokens=max(LLM_MAX_TOKENS, 4096),
        temperature=0.0,
        allow_reasoning=False,
        require_content=True,
    )
    if not text:
        text = llm_chat(
            client,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                ],
            }],
            models=[model],
            max_tokens=max(LLM_MAX_TOKENS, 4096),
            temperature=0.0,
            allow_reasoning=True,
            require_content=False,
        )
    return text or ""


# ============================================================
# Semantic chunker
# ============================================================
class SemanticChunker:
    def __init__(self, threshold: float = 0.48, max_chars: int = 1800, min_chunk_chars: int = 120):
        self.model = None
        if HAS_ST:
            try:
                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                log.info("MiniLM loaded")
            except Exception as e:
                log.warning("MiniLM unavailable: %s", e)
        self.threshold = threshold
        self.max_chars = max_chars
        self.min_chunk_chars = min_chunk_chars

    def chunk(self, text: str) -> List[Dict[str, Any]]:
        # Разбиваем по двойным переводам + по маркерам страниц
        raw_paras = re.split(r"\n\s*\n", text)
        paras = []
        for p in raw_paras:
            p = p.strip()
            if not p:
                continue
            # Не режем таблицы
            if p.startswith("|") or "**Таблица" in p[:40]:
                paras.append(p)
            else:
                paras.append(p)

        if len(paras) <= 1:
            return [{"header": "Документ", "text": text, "page": 1}] if text.strip() else []

        if self.model is None or not HAS_NUMPY:
            return self._fallback(paras, text)

        try:
            embs = self.model.encode(paras, normalize_embeddings=True)
        except Exception:
            return self._fallback(paras, text)

        positions, cursor = [], 0
        for p in paras:
            i = text.find(p, cursor)
            positions.append(i if i >= 0 else cursor)
            cursor = (i + len(p)) if i >= 0 else cursor + len(p)

        chunks: List[Dict[str, Any]] = []
        buf = [paras[0]]
        buf_start = positions[0]

        for i in range(1, len(paras)):
            sim = float(embs[i] @ embs[i - 1])
            size = sum(len(x) for x in buf)
            is_table = paras[i].startswith("|") or "**Таблица" in paras[i][:40]
            # Не режем слишком мелко: пока чанк меньше min_chunk_chars — склеиваем
            too_small = size < self.min_chunk_chars
            should_split = (
                is_table
                or (not too_small and sim < self.threshold)
                or size + len(paras[i]) > self.max_chars
            )
            if should_split:
                chunks.append({
                    "header": "Фрагмент",
                    "text": "\n\n".join(buf),
                    "page": page_of_position(text, buf_start),
                })
                buf = [paras[i]]
                buf_start = positions[i]
            else:
                buf.append(paras[i])

        if buf:
            chunks.append({
                "header": "Фрагмент",
                "text": "\n\n".join(buf),
                "page": page_of_position(text, buf_start),
            })
        return chunks

    def _fallback(self, paras: List[str], text: str) -> List[Dict[str, Any]]:
        chunks, buf, size = [], [], 0
        for p in paras:
            if size + len(p) > self.max_chars and buf:
                chunks.append({"header": "Фрагмент", "text": "\n\n".join(buf), "page": 1})
                buf, size = [], 0
            buf.append(p)
            size += len(p)
        if buf:
            chunks.append({"header": "Фрагмент", "text": "\n\n".join(buf), "page": 1})
        return chunks


# ============================================================
# Scenario 1
# ============================================================
def run_scenario1(
    pdf_path: Path,
    out_dir: Path,
    client,
    chunker: SemanticChunker,
    use_llm: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    log.info("[S1] %s", pdf_path.name)

    # метрики LLM на файл (дельта от глобального счётчика)
    _stats_before = {
        "ok": _LLM_STATS.get("calls_ok", 0),
        "fail": _LLM_STATS.get("calls_fail", 0),
        "used": _LLM_STATS.get("used", False),
        "model": _LLM_STATS.get("model"),
        "err": _LLM_STATS.get("last_error"),
    }

    raw_text, tables, images = extract_document(pdf_path, out_dir)
    method = "hybrid (pdfplumber + fitz)"
    # эвристика OCR: маркеры страниц (OCR) или блоки [OCR изображения
    if "(OCR)" in raw_text or "[OCR изображения" in raw_text:
        method += " + OCR"

    text = clean_text_structure_preserving(raw_text)

    # LLM cleanup по страницам (не трогаем таблицы)
    if use_llm and client is not None:
        segments = re.split(r"(<!--\s*page\s+\d+.*-->)", text)
        rebuilt = []
        for seg in segments:
            if PAGE_MARKER_RE.match(seg.strip()) or not seg.strip():
                rebuilt.append(seg)
            elif "|---|" in seg or seg.count("|") > 10:
                rebuilt.append(seg)
            else:
                rebuilt.append(llm_cleanup(client, seg, LLM_MODEL))
        text = "".join(rebuilt)
        # LLM strip'ает \n вокруг маркеров → прилипают к тексту;
        # вернём маркеры на отдельные строки для page_of_position / чанкера
        text = re.sub(
            r"\s*(<!--\s*page\s+\d+(?:\s*\(OCR\))?\s*-->)\s*",
            r"\n\n\1\n",
            text,
        ).strip()

    chunks = chunker.chunk(text)
    dt = time.time() - t0
    stem = pdf_path.stem
    s1_dir = out_dir / "scenario1"
    s1_dir.mkdir(parents=True, exist_ok=True)

    (s1_dir / f"{stem}_cleaned.txt").write_text(text, encoding="utf-8")

    # Embeddings
    if chunker.model is not None and chunks:
        log.info("  [S1] embeddings…")
        try:
            emb_vecs = chunker.model.encode(
                [c["text"] for c in chunks], normalize_embeddings=True
            )
            emb_data = [
                {
                    "chunk_id": i + 1,
                    "page": c["page"],
                    "text_snippet": c["text"][:120].replace("\n", " "),
                    "vector": [round(float(x), 5) for x in vec],
                }
                for i, (c, vec) in enumerate(zip(chunks, emb_vecs))
            ]
            (s1_dir / f"{stem}_embeddings.json").write_text(
                json.dumps(emb_data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:
            log.warning("  embeddings error: %s", e)

    # Markdown report
    md_lines = [
        f"# {pdf_path.name} — Сценарий 1",
        "",
        f"**Метод:** {method}",
        f"**Символов (clean):** {len(text)}",
        f"**Чанков:** {len(chunks)}",
        f"**Таблиц:** {len(tables)}",
        f"**Изображений:** {len(images)}",
        f"**Время:** {dt:.1f} с",
        "",
        "---",
        "",
    ]
    for ch in chunks:
        md_lines += [f"## Фрагмент (стр. {ch['page']})", "", ch["text"], ""]

    if tables:
        md_lines += ["---", "## Все таблицы (сводка)", ""]
        for t in tables:
            md_lines += [
                f"### Таблица (стр. {t['page']}, #{t['table_index'] + 1})",
                "",
                table_to_markdown(t["data"]),
                "",
            ]

    if images:
        md_lines += ["---", "## Изображения", ""]
        for img in images:
            md_lines += [f"![{img['path']}]({img['path']})", ""]

    (s1_dir / f"{stem}_parsed.md").write_text("\n".join(md_lines), encoding="utf-8")

    payload = {
        "scenario": 1,
        "file": pdf_path.name,
        "method": method,
        "use_llm": use_llm,
        "llm_used": bool(_LLM_STATS.get("used") and (
            _LLM_STATS.get("calls_ok", 0) > _stats_before["ok"]
        )) if use_llm else False,
        "llm_provider": "heli" if use_llm else None,
        "llm_model": _LLM_STATS.get("model") if use_llm else None,
        "llm_calls_ok": max(0, _LLM_STATS.get("calls_ok", 0) - _stats_before["ok"]) if use_llm else 0,
        "llm_calls_fail": max(0, _LLM_STATS.get("calls_fail", 0) - _stats_before["fail"]) if use_llm else 0,
        "llm_last_error": _LLM_STATS.get("last_error") if use_llm else None,
        "raw_chars": len(raw_text),
        "cleaned_chars": len(text),
        "chunks_count": len(chunks),
        "tables_count": len(tables),
        "images_count": len(images),
        "processing_sec": round(dt, 2),
        "chunks": chunks,
        "tables": tables,
        "images": images,
    }
    (s1_dir / f"{stem}_scenario1.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("  [S1] готово: %d симв, %d чанков, %d таблиц, %.1f с",
             len(text), len(chunks), len(tables), dt)
    return payload


# ============================================================
# Scenario 2 (VLM)
# ============================================================
def run_scenario2(
    pdf_path: Path,
    out_dir: Path,
    client,
    dpi: int = 400,
    vlm_model: str = VLM_MODEL,
    cache: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    log.info("[S2] VLM-OCR %s (dpi=%d)", pdf_path.name, dpi)
    if client is None:
        raise RuntimeError("VLM недоступен (нет API-ключа или openai)")
    if not HAS_FITZ:
        raise RuntimeError("VLM требует PyMuPDF")

    stem = pdf_path.stem
    s2_dir = out_dir / "scenario2"
    cache_dir = s2_dir / f"{stem}_vlm_cache"
    s2_dir.mkdir(parents=True, exist_ok=True)
    if cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    total = doc.page_count
    doc.close()

    pages_text: List[str] = []
    for pno in range(total):
        cache_file = cache_dir / f"page_{pno + 1:03d}.txt"
        if cache and cache_file.exists():
            page_txt = cache_file.read_text(encoding="utf-8")
            log.info("  [S2] стр.%d — из кэша", pno + 1)
        else:
            b64 = None
            try:
                doc = fitz.open(str(pdf_path))
                page = doc.load_page(pno)
                mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
                doc.close()
            except Exception as e:
                log.warning("  [S2] render стр.%d: %s", pno + 1, e)

            page_txt = ""
            if b64:
                for attempt in (1, 2):
                    try:
                        page_txt = vlm_read_page(client, b64, vlm_model)
                        break
                    except Exception as e:
                        log.warning("  [S2] стр.%d attempt %d: %s", pno + 1, attempt, e)
                        time.sleep(1.5)
            if cache:
                cache_file.write_text(page_txt, encoding="utf-8")
            log.info("  [S2] стр.%d — %d симв.", pno + 1, len(page_txt))
        pages_text.append(page_txt)

    full = "\n\n".join(
        f"<!-- page {i + 1} -->\n{t}" for i, t in enumerate(pages_text)
    )
    dt = time.time() - t0

    (s2_dir / f"{stem}_vlm.txt").write_text(full, encoding="utf-8")

    md = [
        f"# {pdf_path.name} — Сценарий 2 (VLM)",
        "",
        f"**Модель:** {vlm_model}",
        f"**dpi:** {dpi}",
        f"**Страниц:** {total}",
        f"**Время:** {dt:.1f} с",
        "",
        "---",
        "",
    ]
    for pno, ptxt in enumerate(pages_text):
        md += [f"## Страница {pno + 1}", "", ptxt, ""]
    (s2_dir / f"{stem}_parsed.md").write_text("\n".join(md), encoding="utf-8")

    log.info("  [S2] готово: %d симв, %.1f с", len(full), dt)
    return {
        "scenario": 2,
        "file": pdf_path.name,
        "vlm_model": vlm_model,
        "dpi": dpi,
        "pages": total,
        "cleaned_chars": len(full),
        "processing_sec": round(dt, 2),
        "pages_text": pages_text,
    }


# ============================================================
# Metrics (basic)
# ============================================================
def compute_basic_metrics(
    s1: Optional[Dict],
    s2: Optional[Dict],
    passport: Dict,
) -> Dict[str, Any]:
    m: Dict[str, Any] = {
        "pages": passport.get("pages", 0),
        "has_text_layer": passport.get("has_text_layer"),
        "tables_detected_passport": passport.get("tables_detected", 0),
    }
    if s1:
        m["s1_chars"] = s1.get("cleaned_chars", 0)
        m["s1_chunks"] = s1.get("chunks_count", 0)
        m["s1_tables"] = s1.get("tables_count", 0)
        m["s1_images"] = s1.get("images_count", 0)
        m["s1_sec"] = s1.get("processing_sec", 0)
    if s2:
        m["s2_chars"] = s2.get("cleaned_chars", 0)
        m["s2_sec"] = s2.get("processing_sec", 0)
    return m


# ============================================================
# Orchestrator
# ============================================================
def process_pdf(
    pdf_path: Path,
    out_dir: Path,
    scenario: str,
    client,
    chunker: SemanticChunker,
    use_llm: bool,
    dpi: int,
    force_s2: bool = False,
) -> Dict[str, Any]:
    log.info(">>> %s", pdf_path.name)
    passport = get_passport(pdf_path)
    log.info(
        "  паспорт: %d стр., text-layer=%s, tables≈%d, images=%d, type=%s",
        passport["pages"],
        passport["has_text_layer"],
        passport["tables_detected"],
        passport["images_count"],
        passport["doc_type"],
    )

    res: Dict[str, Any] = {
        "file": pdf_path.name,
        "passport": passport,
        "scenario": scenario,
        "s1": None,
        "s2": None,
        "metrics": {},
    }

    if scenario in ("1", "both"):
        try:
            res["s1"] = run_scenario1(pdf_path, out_dir, client, chunker, use_llm=use_llm)
        except Exception as e:
            log.exception("  [S1] ошибка")
            res["s1"] = {"error": str(e)}

    if scenario in ("2", "both"):
        skip = (
            not force_s2
            and passport["has_text_layer"]
            and scenario == "both"
        )
        if skip:
            log.info("  [S2] пропуск (есть текстовый слой). --force-s2 чтобы включить")
        else:
            try:
                res["s2"] = run_scenario2(pdf_path, out_dir, client, dpi=dpi)
            except Exception as e:
                log.exception("  [S2] ошибка")
                res["s2"] = {"error": str(e)}

    res["metrics"] = compute_basic_metrics(res["s1"], res["s2"], passport)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(
        description="ПЗ 1 — Парсер PDF (улучшенная версия: таблицы, структура, VLM)"
    )
    ap.add_argument("files", nargs="*", default=[])
    ap.add_argument("-o", "--outdir", default="./artifacts")
    ap.add_argument("--scenario", choices=["1", "2", "both"], default="1")
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--no-llm", action="store_true", help="Отключить LLM и VLM")
    ap.add_argument("--force-s2", action="store_true")
    args = ap.parse_args()

    files_to_process = list(args.files)
    if not files_to_process:
        found = sorted(p for p in Path(".").glob("*.pdf") if p.is_file())
        files_to_process = [str(p) for p in found]
        log.info("Найдено PDF: %d", len(files_to_process))
        for f in files_to_process:
            log.info("  • %s", f)
        if not files_to_process:
            log.error("Нет PDF для обработки")
            return 1

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_llm = not args.no_llm
    scenario = "1" if args.no_llm else args.scenario

    print("=" * 64)
    print("ПЗ 1 — Парсер PDF (v2: таблицы + структура)")
    print("=" * 64)
    if not use_llm:
        print("⚙️  Режим: БЕЗ ИИ")
    if not HAS_OCR:
        print("⚠️  pytesseract не установлен — сканы без текстового слоя могут быть пустыми")
    else:
        print("✅ OCR (Tesseract) доступен")
    if not HAS_PDFPLUMBER:
        print("⚠️  pdfplumber не установлен — таблицы будут только через PyMuPDF")
    if not HAS_FITZ:
        print("⚠️  PyMuPDF не установлен")

    # сброс статистики LLM на прогон
    _LLM_STATS.update({
        "used": False, "model": None, "calls_ok": 0, "calls_fail": 0,
        "errors": [], "last_error": None,
    })
    client = None if not use_llm else get_client()
    if use_llm and client is None:
        print("⚠️  LLM недоступен (нет HELI_API_KEY или openai) — работаем без LLM")
    elif use_llm and client is not None:
        print(f"🤖 LLM: Heli ({HELI_BASE_URL}), model={LLM_MODEL}")
    chunker = SemanticChunker()

    all_results = []
    for f in files_to_process:
        p = Path(f)
        if not p.exists():
            log.warning("Файл не найден: %s", f)
            continue
        res = process_pdf(
            p, out_dir, scenario, client, chunker,
            use_llm=use_llm, dpi=args.dpi, force_s2=args.force_s2,
        )
        all_results.append(res)

    # Сводный отчёт
    report_path = out_dir / "metrics_report.json"
    report_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("Сводный отчёт: %s", report_path)
    print("\nГотово. Результаты в", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
