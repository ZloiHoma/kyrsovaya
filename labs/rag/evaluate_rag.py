import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_answer_lab import rag_answer


TESTS = [
    {"question": "Что такое переобучение модели?", "expected_keywords": ["обуч", "обобщ", "шум"]},
    {"question": "Для чего используется разделение данных на обучающую и тестовую выборки?", "expected_keywords": ["обуч", "тест", "оценк"]},
    {"question": "Что такое градиентный спуск?", "expected_keywords": ["градиент", "оптимиз", "минимум"]},
    {"question": "Как бороться с переобучением?", "expected_keywords": ["регуляриз", "dropout", "остановк"]},
    {"question": "Что измеряет функция потерь?", "expected_keywords": ["потерь", "отлич", "предсказан"]},
    {"question": "Какие бывают выборки данных?", "expected_keywords": ["обучающ", "валидац", "тест"]},
    {"question": "Что такое машинное обучение?", "expected_keywords": ["интеллект", "алгоритм", "данных"]},
    {"question": "Для чего используется валидационная выборка?", "expected_keywords": ["гиперпараметр", "настройк", "оценк"]},
    {"question": "Что такое регуляризация L1?", "expected_keywords": ["L1", "Lasso", "разрежен"]},
    {"question": "Что такое точность и полнота?", "expected_keywords": ["точн", "полн", "precision"]},
    {"question": "Что такое обучение с учителем?", "expected_keywords": ["размеченн", "ответ", "признак"]},
    {"question": "Что такое обучение без учителя?", "expected_keywords": ["неразмеченн", "структур", "группировк"]},
    {"question": "Что такое мини-пакетный градиентный спуск?", "expected_keywords": ["пакет", "батч", "компромисс"]},
    {"question": "Что такое кросс-валидация?", "expected_keywords": ["фолд", "част", "усредня"]},
    {"question": "Что такое F1-мера?", "expected_keywords": ["гармоническ", "средн", "баланс"]},
    {"question": "Какая столица Франции?", "expected_keywords": []},
    {"question": "Сколько планет в Солнечной системе?", "expected_keywords": []},
    {"question": "Кто написал роман Война и мир?", "expected_keywords": []},
    {"question": "Какой сегодня день недели?", "expected_keywords": []},
    {"question": "Что такое квантовая запутанность?", "expected_keywords": []},
]


def keyword_score(answer, keywords):
    answer = answer.lower()

    if not keywords:
        return 0.0

    found = sum(
        1 for keyword in keywords
        if keyword.lower() in answer
    )

    return found / len(keywords)


def evaluate(k=5):
    results = []

    for number, test in enumerate(TESTS, start=1):
        result = rag_answer(
            question=test["question"],
            k=k,
        )

        score = keyword_score(
            result["answer"],
            test["expected_keywords"],
        )

        row = {
            "number": number,
            "question": test["question"],
            "answer": result["answer"],
            "score": score,
            "time": result["time"],
        }

        results.append(row)

        print("=" * 70)
        print(f"Вопрос {number}: {test['question']}")
        print(f"Ответ: {result['answer']}")
        print(f"Score: {score:.2f}")
        print(f"Time: {result['time']:.2f} sec")

    return results


def save_csv(results, filename="rag_results.csv"):
    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "number",
                "question",
                "answer",
                "score",
                "time",
            ],
        )

        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    for k in [1, 3, 5, 10]:
        print("\n\n")
        print("#" * 70)
        print(f"TOP-K = {k}")
        print("#" * 70)

        results = evaluate(k=k)

        avg_score = statistics.mean(
            item["score"] for item in results
        )
        avg_time = statistics.mean(
            item["time"] for item in results
        )

        print("\n=== ИТОГО ===")
        print(f"Top-K: {k}")
        print(f"Средний score: {avg_score:.2f}")
        print(f"Среднее время: {avg_time:.2f} sec")

        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
        os.makedirs(out_dir, exist_ok=True)
        save_csv(
            results,
            filename=os.path.join(out_dir, f"rag_results_k{k}.csv"),
        )
