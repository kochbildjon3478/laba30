import sys
import joblib

# Лабораторная работа 30. Пользовательский интерфейс помощника.

model = joblib.load("model.joblib")

LABELS = {
    0: "negative",
    1: "positive"
}


def classify(text):
    """Проверяет сообщение и возвращает класс и вероятности."""
    text = text.strip().lower()

    if not 1 <= len(text) <= 200:
        return "Некорректный ввод: длина сообщения должна быть от 1 до 200 символов."

    # Получаем вероятности для обоих классов.
    probabilities = model.predict_proba([text])[0]
    predicted_class = int(model.predict([text])[0])

    answer = LABELS[predicted_class]
    negative_probability = probabilities[0]
    positive_probability = probabilities[1]

    return (
        f"Категория: {answer}\n"
        f"Вероятность negative: {negative_probability:.1%}\n"
        f"Вероятность positive: {positive_probability:.1%}"
    )


if "--interactive" in sys.argv:
    print("Введите отзыв об игре (от 1 до 200 символов).")
    user_text = input("Отзыв: ")
    print(classify(user_text))
else:
    # Несколько примеров для быстрой проверки.
    examples = [
        "отличная игра, мне очень понравилось",
        "игра постоянно зависает и вылетает",
        ""
    ]

    for example in examples:
        print(repr(example), "->")
        print(classify(example))
        print()
