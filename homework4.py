import re
import emoji
from bs4 import BeautifulSoup
from collections import Counter
from datasets import load_dataset
import pymorphy3

# загрузка датасета
ds = load_dataset("Megnis/ru_sentiment_dataset-9000")
ds_train = ds['train']

text_col = 'text'
label_col = 'sentiment'

# убираем лишнюю колонку-индекс
if 'Unnamed: 0' in ds_train.column_names:
    ds_train = ds_train.remove_columns(['Unnamed: 0'])

print("Колонки после очистки:", ds_train.column_names)
print("Всего строк:", len(ds_train))

# стоп-слова
STOPWORDS = {
    'и','в','во','не','что','он','на','я','с','со','как','а','то','все','она','так','его','но','да',
    'ты','к','у','же','вы','за','бы','по','только','ее','мне','было','вот','от','меня','еще','нет',
    'о','из','ему','теперь','когда','даже','ну','вдруг','ли','если','уже','или','ни','быть','был',
    'него','до','вас','нибудь','опять','уж','вам','ведь','там','потом','себя','ничего','ей','может',
    'они','тут','где','есть','надо','ней','для','мы','тебя','их','чем','была','сам','чтоб','без',
    'будто','чего','раз','тоже','себе','под','будет','ж','тогда','кто','этот','того','потому','этого',
    'какой','совсем','ним','здесь','этом','один','почти','мой','тем','чтобы','нее','сейчас','были',
    'куда','зачем','всех','никогда','можно','при','наконец','два','об','другой','хоть','после','над',
    'больше','тот','через','эти','нас','про','всего','них','какая','много','разве','три','эту','моя',
    'впрочем','хорошо','свою','этой','перед','иногда','лучше','чуть','том','нельзя','такой','им',
    'более','всегда','конечно','всю','между',
    'the','a','is','to','of','and','in','on','for','that','this','it','as','with','be','are'
}

# функции предобработки
def remove_html(text):
    return BeautifulSoup(text, 'html.parser').get_text(separator=' ')

def remove_urls(text):
    return re.sub(r'https?://\S+|www\.\S+', ' ', text)

def remove_emojis(text):
    text = emoji.demojize(text, delimiters=(' ', ' '))
    text = re.sub(r':[a-z_\-]+:', ' ', text)
    text = re.sub(r'[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]+', ' ', text)
    return text

def remove_numbers(text):
    return re.sub(r'\d+', ' ', text)

def remove_punctuation(text):
    return re.sub(r'[^\w\s]', ' ', text, flags=re.UNICODE)

morph = pymorphy3.MorphAnalyzer()

def lemmatize(tokens):
    return [morph.parse(tok)[0].normal_form for tok in tokens]

def stem(tokens):
    endings = ('иями','ями','ами','ого','его','ому','ему','ыми','ими','ая','яя','ое','ее','ые','ие',
               'ой','ей','ую','юю','ий','ый','ов','ев','ах','ях','ом','ем','ам','ям','ы','и','а','я',
               'о','е','у','ю','ь')
    res = []
    for t in tokens:
        for e in endings:
            if len(t) > len(e) + 3 and t.endswith(e):
                t = t[:-len(e)]
                break
        res.append(t)
    return res

def preprocess(text):
    text = str(text).lower()               # 1. нижний регистр
    text = remove_html(text)               # 2. html-теги
    text = remove_urls(text)               # 3. url
    text = remove_emojis(text)             # 4. эмодзи
    text = remove_numbers(text)            # 5. цифры
    text = remove_punctuation(text)        # 6. пунктуация
    tokens = text.split()                  # 7. токенизация
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 2]  # 8. стоп-слова
    tokens = lemmatize(tokens)             # 9. лемматизация
    tokens = stem(tokens)                  # 10. стемминг
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 2]
    return tokens

# применяем эти функции
print("\nОбработка 9000 отзывов... (может занять 1-3 минуты)")
texts = ds_train[text_col]
tokens_list = [preprocess(t) for t in texts]
ds_train = ds_train.add_column("tokens", tokens_list)

# удаление высоко- и низкочастотных
all_tokens = [w for toks in tokens_list for w in toks]
freq = Counter(all_tokens)

HIGH_THRESHOLD = 100   # слово встречается >= 100 раз -> удаляем
LOW_THRESHOLD = 1      # слово встречается 1 раз -> удаляем

high_freq = {w for w, c in freq.items() if c >= HIGH_THRESHOLD}
low_freq  = {w for w, c in freq.items() if c <= LOW_THRESHOLD}

filtered = [[w for w in toks if w not in high_freq and w not in low_freq] for toks in tokens_list]

ds_train = ds_train.add_column("tokens_filtered", filtered)
ds_train = ds_train.add_column("clean_text", [" ".join(t) for t in filtered])

print(f"Удалено высокочастотных слов: {len(high_freq)}")
print(f"Удалено низкочастотных (гапаксов): {len(low_freq)}")

# частотный анализ по классам
labels = sorted(set(ds_train[label_col]))
print("\nКлассы:", labels)

for label in labels:
    subset = [t for t, l in zip(ds_train["tokens_filtered"], ds_train[label_col]) if l == label]
    toks = [w for t in subset for w in t]
    top = Counter(toks).most_common(20)
    print(f"\n=== ТОП-20 [{label}] (отзывов: {len(subset)}) ===")
    for w, c in top:
        print(f"{w:<20} {c}")

# сохранение
df_out = ds_train.select_columns([text_col, label_col, "clean_text"]).to_pandas()
df_out.to_csv("preprocessed_dataset.csv", index=False)
print("\nСохранено: preprocessed_dataset.csv") 