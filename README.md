# AishaAI (Курсовой проект) + My Local RAG (Лабораторные работы)

Единое локальное веб-приложение на Flask, объединяющее курсовой проект по строительному контролю (**AishaAI**) и лабораторные работы по локальному RAG, компьютерному зрению и распознаванию речи (**My Local RAG**). Переключение между разделами доступно прямо в шапке интерфейса.

## Структура проекта

```text
.
├── web_ui_bridge.py              # Единственная точка входа Flask
├── requirements.txt              # Зависимости Python
├── core/
│   └── shared.py                 # Общая загрузка моделей (YOLOv8, YOLO-World, Vosk) и утилиты
├── coursework/                   # Курсовой проект AishaAI
│   ├── routes.py                 # Blueprint: "/", /api/analyze, /api/compare, /api/chat
│   ├── vision.py                 # Детекция объектов, сегментация поверхностей, «Было/Стало»
│   ├── knowledge.py              # База знаний СП/ГОСТ и экспертный чат
│   └── templates/
│       └── coursework.html       # Интерфейс курсового
└── labs/                         # Лабораторные работы (My Local RAG)
    ├── routes.py                 # Blueprint: "/labs", /api/labs/chat, /api/vision, /api/video
    ├── vision.py                 # Распознавание 80 классов COCO для фото и видео
    ├── templates/
    │   └── labs.html             # Интерфейс лаб
    ├── rag/                      # Скрипты RAG и SQL
    │   ├── init_rag.sql
    │   ├── create_rag_lab.py
    │   ├── rag_answer_lab.py
    │   └── evaluate_rag.py
    ├── data/                     # Тексты базы знаний
    └── experiments/              # Результаты экспериментов (CSV)
```

## Установка и запуск

1. Создайте и активируйте виртуальное окружение (при необходимости) и установите зависимости:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Запустите сервер:

```bash
python3 web_ui_bridge.py
```

3. Откройте в браузере:
   - **Курсовой (AishaAI):** http://localhost:3000
   - **Лабы (My Local RAG):** http://localhost:3000/labs

> Веса моделей (`yolov8n.pt`, `yolov8s-worldv2.pt` и русская модель `Vosk`) загружаются автоматически при первом запуске и не хранятся в репозитории.

## Настройка RAG (PostgreSQL + Ollama)

Для работы RAG-чата в разделе **Лабы** и общих вопросов в **AishaAI** требуются локальная `Ollama` (модели `nomic-embed-text` и `qwen2.5:1.5b`) и PostgreSQL с расширением `pgvector`:

```bash
python3 labs/rag/create_rag_lab.py labs/data/lecture.txt 800 200

# Запуск оценки качества RAG
python3 labs/rag/evaluate_rag.py
```
