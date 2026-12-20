import time
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

t0 = time.time()
parquet_path = "portuguese-00000-of-00001.parquet"
print(f"Lendo '{parquet_path}'...")

df = pd.read_parquet(parquet_path)
perguntas, respostas = [], []
for _, row in df.iterrows():
    conv = row["conversations"]
    for i in range(len(conv) - 1):
        a1 = conv[i].get("from") or conv[i].get("role", "")
        a2 = conv[i+1].get("from") or conv[i+1].get("role", "")
        if a1 in ("human", "user") and a2 in ("gpt", "assistant"):
            t1 = str(conv[i].get("value") or conv[i].get("content", "")).strip()
            t2 = str(conv[i+1].get("value") or conv[i+1].get("content", "")).strip()
            if t1 and t2:
                perguntas.append(t1)
                respostas.append(t2)

stop_pt = [
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "pelo", "pela", "para", "com", "sem", "sob",
    "e", "ou", "mas", "que", "se", "como", "qual", "quais", "quem", "onde", "quando",
    "porque", "por que", "é", "são", "foi", "foram", "ser", "estar", "ter", "voce",
    "você", "eu", "ele", "ela", "nos", "eles", "elas", "meu", "minha", "seu", "sua",
    "isso", "isto", "aquilo", "muito", "mais", "menos", "ja", "já", "tambem", "também",
    "sobre", "pode", "poderia", "gostaria", "saber", "explicar", "falar", "dizer",
    "funciona", "funcionam", "fazer", "faz", "feito", "forma", "maneira", "tipo",
    "tipos", "exemplo", "exemplos", "claro", "certeza", "ola", "olá", "obrigado"
]

print(f"Vetorizando {len(perguntas):,} pares em 256D...")
tfidf = TfidfVectorizer(
    max_features=35000,
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{2,}\b",
    stop_words=stop_pt,
    sublinear_tf=True,
    dtype=np.float32
)
svd = TruncatedSVD(n_components=256, random_state=42)

tfidf.fit(perguntas + respostas)
X_in_tfidf = tfidf.transform(perguntas)
V_in = svd.fit_transform(X_in_tfidf).astype(np.float32)
V_in /= (np.linalg.norm(V_in, axis=1, keepdims=True) + 1e-8)

V_out = svd.transform(tfidf.transform(respostas)).astype(np.float32)
V_out /= (np.linalg.norm(V_out, axis=1, keepdims=True) + 1e-8)

with open("espaco.pkl", "wb") as f:
    pickle.dump({
        "tfidf": tfidf,
        "svd": svd,
        "perguntas": perguntas,
        "respostas": respostas,
        "X_in_tfidf": X_in_tfidf,
        "V_in": V_in,
        "V_out": V_out
    }, f)

print(f"Concluído! 'espaco.pkl' gerado em {time.time() - t0:.1f}s.")


