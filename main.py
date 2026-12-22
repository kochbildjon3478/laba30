import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Лабораторная работа 30. Итоговый проект: интеллектуальный помощник.
# Тема проекта: определение тональности короткого отзыва об игре.

# Задание 1. Подготавливаем и проверяем данные.
df = pd.read_csv("reviews.csv")

df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str).str.strip().str.lower()

# Удаляем пустые сообщения.
df = df[df["text"] != ""]

# Один и тот же текст не должен иметь разные метки.
if (df.groupby("text")["label"].nunique() > 1).any():
    raise ValueError("Исправьте противоречивые метки для одинакового текста.")

# Удаляем повторяющиеся отзывы.
df = df.drop_duplicates(subset="text")

if set(df["label"]) != {0, 1}:
    raise ValueError("В данных должны быть оба класса: 0 и 1.")

if df["label"].value_counts().min() < 8:
    raise ValueError("Нужно минимум 8 примеров каждого класса.")

df["label"] = df["label"].astype(int)
df.to_csv("clean.csv", index=False)

print("Чистых отзывов:", len(df))
print("Количество отзывов по классам:")
print(df["label"].value_counts().sort_index())

# Задание 2. Обучаем модель и проверяем её на тестовой выборке.
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.25,
    stratify=df["label"],
    random_state=42
)

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000, random_state=42)
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
score = accuracy_score(y_test, predictions)
matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

result = (
    f"Accuracy: {score:.3f}\n"
    f"Confusion matrix (labels 0, 1):\n{matrix}\n"
)

print("\nРезультат проверки:")
print(result)

with open("metrics.txt", "w", encoding="utf-8") as file:
    file.write(result)

# Сохраняем весь Pipeline: TF-IDF и классификатор.
joblib.dump(model, "model.joblib")
print("Модель сохранена в model.joblib")

# Задание 3 находится в predict.py:
# там добавлен вывод вероятностей обоих классов.
print("Для проверки помощника запустите: python predict.py")
print("Для своего сообщения запустите: python predict.py --interactive")
