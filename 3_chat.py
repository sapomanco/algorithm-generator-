import time, pickle, datetime, unicodedata, re
from collections import defaultdict, Counter
import numpy as np
from motor_matricial import NeuronioConceitual, executar_sequencia

t_init = time.time()
with open("espaco.pkl", "rb") as f:
    dados = pickle.load(f)
with open("cerebro.pkl", "rb") as f:
    cerebro = pickle.load(f)

neuronios = cerebro["neuronios"]
matrizes = cerebro["matrizes"]
macros_aprendidas = cerebro.get("macros", {})

tfidf, svd = dados["tfidf"], dados["svd"]
X_in_tfidf = dados["X_in_tfidf"]
V_out_all, perguntas, respostas = dados["V_out"], dados["perguntas"], dados["respostas"]

ativos = [n for n in neuronios if n.algoritmos and np.linalg.norm(n.centro_in) > 0.5]
centros = np.array([n.centro_in for n in ativos], dtype=np.float32)

vocab = tfidf.vocabulary_
vetores_palavras = svd.components_.T.astype(np.float32)
vetores_palavras_norm = vetores_palavras / (np.linalg.norm(vetores_palavras, axis=1, keepdims=True) + 1e-8)

IGNORAR_TEMA = {"seria", "foram", "eram", "estava", "tenho", "tinha", "fazer", "coisa", "algo", "sobre", "qual", "quais"}

def sem_acento(txt):
    return unicodedata.normalize("NFKD", txt.lower()).encode("ascii", "ignore").decode()

mapa_sem_acento = defaultdict(list)
for termo in vocab.keys():
    if " " not in termo:
        mapa_sem_acento[sem_acento(termo)].append(termo)

def normalizar_consulta(texto):
    palavras = re.findall(r"[a-zA-ZÀ-ÿ0-9]+", texto.lower())
    expandidas = list(palavras)
    for p in palavras:
        sa = sem_acento(p)
        if sa in mapa_sem_acento:
            expandidas.extend(mapa_sem_acento[sa])
    return " ".join(expandidas)

def limpar_muletas(texto):
    texto = re.sub(r"^(certamente|absolutamente|com certeza|claro|sim|olá|oi)[!.,:\s-]+", "", texto.strip(), flags=re.IGNORECASE)
    return texto.strip()

def gerar_com_memoria(v_alvo, textos_base, palavras_tema, max_palavras=36):
    transicoes_bi = defaultdict(Counter)
    transicoes_tri = defaultdict(Counter)
    inicios = Counter()
    proibidas = ("como modelo de linguagem", "não tenho opiniões", "como uma ia", "sou um modelo", "infelizmente, o artigo", "passagem fornecida")

    for texto in textos_base:
        if any(p in texto.lower() for p in proibidas):
            continue
        trecho = limpar_muletas(texto[:450].replace("\n", " "))
        tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9-]+|[.,!?]", trecho.lower())
        if len(tokens) < 6:
            continue
        if len(tokens[0]) > 1 and tokens[0] not in (".", ",", "!", "?"):
            inicios[tokens[0]] += 1
        for i in range(len(tokens) - 1):
            if i == 0 and tokens[i+1] in (".", "!", "?"):
                continue
            transicoes_bi[tokens[i]][tokens[i+1]] += 1
            if i < len(tokens) - 2:
                transicoes_tri[(tokens[i], tokens[i+1])][tokens[i+2]] += 1

    if not inicios:
        return limpar_muletas(textos_base[0][:350])

    melhor_ini = max(
        inicios.keys(),
        key=lambda w: (
            np.log1p(inicios[w]) * 0.25
            + (float(np.dot(vetores_palavras_norm[vocab[w]], v_alvo)) * 2.5 if w in vocab else 0.0)
            + (1.5 if sem_acento(w) in palavras_tema else 0.0)
        )
    )

    v_restante = v_alvo.copy()
    frase, usadas, atual = [melhor_ini], [melhor_ini], melhor_ini

    for passo in range(max_palavras):
        if len(frase) >= 2 and (frase[-2], frase[-1]) in transicoes_tri:
            opcoes = transicoes_tri[(frase[-2], frase[-1])].most_common(30)
        else:
            opcoes = transicoes_bi[atual].most_common(35)

        if not opcoes:
            break

        v_guia = 0.55 * v_restante + 0.45 * v_alvo
        v_guia /= (np.linalg.norm(v_guia) + 1e-8)

        melhor_p, melhor_score = None, -999.0
        for cand, freq in opcoes:
            if cand in usadas[-8:] and len(cand) > 3:
                continue
            if cand in (".", "!", "?") and passo < 10:
                continue

            score_gram = np.log1p(freq) * 0.30
            if cand in vocab:
                sim_vet = float(np.dot(vetores_palavras_norm[vocab[cand]], v_guia))
                bonus_tema = 1.0 if sem_acento(cand) in palavras_tema else 0.0
                score_sem = sim_vet * 2.8 + bonus_tema
            else:
                score_sem = (0.55 + (passo - 15) * 0.12) if (cand == "." and passo >= 15) else 0.35

            total = score_gram + score_sem + np.random.normal(0, 0.04)
            if total > melhor_score:
                melhor_score, melhor_p = total, cand

        if not melhor_p:
            break

        frase.append(melhor_p)
        usadas.append(melhor_p)

        if melhor_p in vocab:
            v_restante = v_restante - 0.12 * vetores_palavras_norm[vocab[melhor_p]]
            nr = np.linalg.norm(v_restante)
            if nr > 1e-6:
                v_restante /= nr

        atual = melhor_p
        if atual in (".", "!", "?") and passo >= 12:
            break

    texto_final = ""
    for tok in frase:
        texto_final += tok if tok in (".", ",", "!", "?") else ((" " if texto_final else "") + tok)
    if texto_final and texto_final[-1] not in ".!?":
        texto_final += "."
    return texto_final.capitalize()

print(f"Cérebro Matricial v2 pronto em {time.time() - t_init:.2f}s! ({len(ativos)} neurônios | {len(matrizes)} matrizes | {len(macros_aprendidas)} macros)")
print("Digite 'sair' para encerrar.\n")

vetor_contexto = None

while True:
    perg = input("\nVocê: ").strip()
    if perg.lower() in ("sair", "exit", "quit"):
        break
    if not perg:
        continue

    simples = sem_acento(perg).strip(" ?!.,")
    if simples in ("oi", "ola", "bom dia", "boa tarde", "boa noite"):
        print("IA: Olá! Sobre o que vamos conversar hoje?")
        continue
    if simples in ("qual o dia", "que dia e hoje"):
        print(f"IA: Hoje é {datetime.date.today():%d/%m/%Y}.")
        continue

    t0 = time.time()
    palavras_tema = {
        sem_acento(p) for p in re.findall(r"[a-zA-ZÀ-ÿ]{3,}", perg)
        if sem_acento(p) not in IGNORAR_TEMA
    }
    consulta_expandida = normalizar_consulta(perg)
    palavras_perg = tfidf.transform([consulta_expandida])
    v_in = svd.transform(palavras_perg)[0].astype(np.float32)

    if np.linalg.norm(v_in) < 1e-6:
        print("IA: Não reconheci palavras suficientes.")
        continue
    v_in /= np.linalg.norm(v_in)

    # Reduzido peso do histórico para não contaminar mudanças bruscas de assunto
    v_in_ctx = (0.92 * v_in + 0.08 * vetor_contexto) if vetor_contexto is not None else v_in
    v_in_ctx /= (np.linalg.norm(v_in_ctx) + 1e-8)

    # 1. Seleção do Neurônio + Execução da Sequência de Matrizes
    sims = centros @ v_in_ctx
    idx_n = int(np.argmax(sims))
    n_atual = ativos[idx_n]
    alg = max(n_atual.algoritmos, key=lambda k: n_atual.algoritmos[k]["forca"])

    v_alg = executar_sequencia(alg.split(" -> "), v_in_ctx, matrizes, macros_aprendidas)
    v_pensamento = 0.55 * v_alg + 0.45 * v_in_ctx
    v_pensamento /= (np.linalg.norm(v_pensamento) + 1e-8)

    # 2. Recuperação com Filtro de Pontaria Temática (Top 4)
    sim_perguntas = (X_in_tfidf @ palavras_perg.T).toarray().ravel()
    top_pool = np.argsort(sim_perguntas)[-1000:] if np.max(sim_perguntas) > 0.05 else np.argsort(V_out_all @ v_pensamento)[-1000:]

    bonus_exato = np.zeros(len(top_pool), dtype=np.float32)
    for i, idx_mem in enumerate(top_pool):
        texto_mem_sa = sem_acento(perguntas[idx_mem] + " " + respostas[idx_mem])
        matches = sum(1 for pt in palavras_tema if pt in texto_mem_sa)
        bonus_exato[i] = matches * 2.5

    scores_conceito = V_out_all[top_pool] @ v_pensamento
    final = 1.5 * scores_conceito + 2.0 * sim_perguntas[top_pool] + bonus_exato

    top_4_idx = top_pool[np.argsort(final)[-4:]]
    memorias_ativas = [respostas[j] for j in top_4_idx]

    # 3. Síntese da resposta
    resposta_gerada = gerar_com_memoria(v_pensamento, memorias_ativas, palavras_tema)
    dt = (time.time() - t0) * 1000
    vetor_contexto = v_in.copy()

    print(f"\n[Neurônio]: '{n_atual.exemplo}...' (Ressonância: {sims[idx_n]:.2f})")
    print(f"[Pensamento]: {alg} ({dt:.1f}ms)")
    print(f"IA: {resposta_gerada}")

