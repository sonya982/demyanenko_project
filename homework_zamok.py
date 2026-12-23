import re
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# загружаем замок тест
with open("zamok.test.txt", "r", encoding="utf-8-sig") as f:
    lines = [line.strip() for line in f if line.strip()]
print(f"Строк: {len(lines)}")

# размечаем
CASTLE_RE = re.compile(r"за`мок", re.IGNORECASE)
LOCK_RE   = re.compile(r"замо`к", re.IGNORECASE)

data, skipped = [], 0
for line in lines:
    c, l = bool(CASTLE_RE.search(line)), bool(LOCK_RE.search(line))
    if c and not l:
        data.append((line, "castle"))
    elif l and not c:
        data.append((line, "lock"))
    else:
        skipped += 1

df = pd.DataFrame(data, columns=["text", "label"])
print(f"Размечено: {len(df)}, пропущено: {skipped}")
print(df["label"].value_counts())

# предобработка
def preprocess(text):
    text = str(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s`]", " ", text, flags=re.UNICODE)
    return text.lower().split()

df["tokens"] = df["text"].apply(preprocess)

# TF-IDF по словам контекста БЕЗ целевого токена
TARGET = {"за`мок", "замо`к"}

def join_context(tokens):
    return " ".join(t for t in tokens if t not in TARGET)

df["context"] = df["tokens"].apply(join_context)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["context"]).astype(float)
print("Матрица:", X.shape)

# Понижение размерности -> "эмбеддинги"
svd = TruncatedSVD(n_components=100, random_state=42)
X_emb = svd.fit_transform(X)
print("Эмбеддинги:", X_emb.shape)

# Покажем словарь векторного представления слов
word_vecs = svd.components_.T   # строки = слова, столбцы = компоненты
word_vectors = {w: word_vecs[i] for w, i in vectorizer.vocabulary_.items()}

# Проверим близость омографов, если они попали в словарь
for w in ["за`мок", "замо`к"]:
    if w in word_vectors:
        print(f"Вектор {w}: dim={word_vectors[w].shape}")

# классификатор
y = np.asarray(df["label"].values)
X_emb = np.asarray(X_emb, dtype=np.float32)   # гарантированно numpy

X_tr, X_te, y_tr, y_te = train_test_split(
    X_emb, y, test_size=0.2, random_state=42, stratify=y
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_tr, y_tr)
print("\n=== Качество ===")
print(classification_report(y_te, clf.predict(X_te)))

# соханяем
joblib.dump(vectorizer, "vectorizer_zamok.joblib")
joblib.dump(svd,        "svd_zamok.joblib")
joblib.dump(clf,        "classifier_zamok.joblib")
print("Сохранено.")