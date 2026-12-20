import json, time, pickle
from collections import Counter
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from motor_matricial import NeuronioConceitual, executar_sequencia

with open("espaco.pkl", "rb") as f:
    dados = pickle.load(f)

V_in_all, V_out_all, perguntas = dados["V_in"], dados["V_out"], dados["perguntas"]
dim = V_in_all.shape[1]
total_pares = len(perguntas)

def inicializar_matrizes(V_in, V_out, n_dados=6, n_livres=6, reg=1.0):
    matrizes = {}
    kmeans = MiniBatchKMeans(n_clusters=n_dados, random_state=42, n_init="auto")
    clusters = kmeans.fit_predict(V_in)
    I = np.eye(dim, dtype=np.float32) * reg

    for k in range(n_dados):
        mask = (clusters == k)
        X_k, Y_k = V_in[mask], V_out[mask]
        W_k = np.linalg.solve(X_k.T @ X_k + I, X_k.T @ Y_k).astype(np.float32)
        matrizes[f"M_DADO_{k}"] = W_k

    for k in range(n_livres):
        Q, _ = np.linalg.qr(np.random.randn(dim, dim).astype(np.float32))
        matrizes[f"M_LIVRE_{k}"] = Q

    return matrizes

print("Inicializando banco de matrizes primitivas...")
matrizes = inicializar_matrizes(V_in_all, V_out_all)
nomes_ops = list(matrizes.keys())
# Tensor 3D empilhado para avaliação paralela em C/BLAS (sem loops Python)
W_banco = np.stack([matrizes[k] for k in nomes_ops], axis=0)

neuronios = []
macros_aprendidas = {}
podados = 0
buscas_evitadas = 0

def buscar_algoritmo_barato(v_in, v_out, passos=3):
    """Matching Pursuit: acha a melhor cadeia de matrizes em O(K * passos)."""
    v_atual = v_in.copy()
    sequencia = []
    melhor_score = float(np.dot(v_atual, v_out))

    for _ in range(passos):
        # Testa TODAS as matrizes simultaneamente
        transicoes = np.tanh(np.einsum('d,kdm->km', v_atual, W_banco))
        candidatos = 0.70 * v_atual + 0.30 * transicoes
        candidatos /= (np.linalg.norm(candidatos, axis=1, keepdims=True) + 1e-8)

        scores = candidatos @ v_out
        melhor_idx = int(np.argmax(scores))
        novo_score = float(scores[melhor_idx])

        # Só adiciona o passo se houver ganho real (poda antecipada)
        if novo_score > melhor_score + 0.01:
            sequencia.append(nomes_ops[melhor_idx])
            v_atual = candidatos[melhor_idx]
            melhor_score = novo_score
        else:
            break

    return sequencia, melhor_score

def aglutinar():
    i = 0
    while i < len(neuronios):
        j = i + 1
        while j < len(neuronios):
            if np.dot(neuronios[i].centro_in, neuronios[j].centro_in) > 0.82:
                neuronios[i].forca = min(100.0, neuronios[i].forca + neuronios[j].forca)
                neuronios[i].algoritmos.update(neuronios[j].algoritmos)
                neuronios.pop(j)
            else:
                j += 1
        i += 1

def consolidar_macros():
    contagem = Counter()
    for n in neuronios:
        for seq, info in n.algoritmos.items():
            if info["forca"] > 10.0 and "->" in seq and not seq.startswith("MACRO_"):
                contagem[seq] += 1
    for idx, (seq, _) in enumerate(contagem.most_common(10), 1):
        macros_aprendidas[f"MACRO_{idx}"] = seq.split(" -> ")

def salvar():
    consolidar_macros()
    with open("cerebro.pkl", "wb") as f:
        pickle.dump({
            "neuronios": neuronios,
            "matrizes": matrizes,
            "macros": macros_aprendidas
        }, f)
    top = sorted(neuronios, key=lambda n: n.forca, reverse=True)[:50]
    with open("cerebro_resumo.json", "w", encoding="utf-8") as f:
        json.dump({
            "macros": macros_aprendidas,
            "top_neuronios": [
                {"exemplo": n.exemplo, "forca": round(n.forca, 2), "algoritmos": n.algoritmos}
                for n in top if n.algoritmos
            ]
        }, f, indent=2, ensure_ascii=False)

ciclos, lote = 30000, 512
t0 = time.time()
print(f"Iniciando {ciclos:,} ciclos com Busca Guiada (Ctrl+C para salvar e sair)...")

try:
    for ciclo in range(1, ciclos + 1):
        indices = np.random.randint(0, total_pares, size=lote)
        centros = np.array([n.centro_in for n in neuronios]) if neuronios else None

        for idx in indices:
            v_in, v_out = V_in_all[idx], V_out_all[idx]

            if centros is not None and len(centros) > 0:
                sims = centros @ v_in
                m_idx = int(np.argmax(sims))
                maior_sim, melhor_n = float(sims[m_idx]), neuronios[m_idx]
            else:
                maior_sim, melhor_n = -1.0, None

            if melhor_n and maior_sim >= 0.45:
                neuronio = melhor_n
                neuronio.atualizar(v_in, v_out)
            else:
                neuronio = NeuronioConceitual(v_in, v_out, perguntas[idx])
                # HERANÇA DE VIZINHO: já nasce com o melhor algoritmo do vizinho mais próximo
                if melhor_n and melhor_n.algoritmos:
                    melhor_alg_viz = max(melhor_n.algoritmos, key=lambda k: melhor_n.algoritmos[k]["forca"])
                    neuronio.algoritmos[melhor_alg_viz] = {"forca": 1.2}
                    buscas_evitadas += 1
                neuronios.append(neuronio)
                centros = np.array([n.centro_in for n in neuronios])

            melhor_score = -1.0
            if neuronio.algoritmos:
                chave = max(neuronio.algoritmos, key=lambda k: neuronio.algoritmos[k]["forca"])
                ops_atuais = chave.split(" -> ")
                v_pred = executar_sequencia(ops_atuais, v_in, matrizes, macros_aprendidas)
                melhor_score = float(np.dot(v_pred, v_out))

                if melhor_score >= 0.42:
                    neuronio.algoritmos[chave]["forca"] += 1.0
                    ultima_op = ops_atuais[-1]
                    if ultima_op in matrizes:
                        erro = v_out - np.tanh(v_in @ matrizes[ultima_op])
                        matrizes[ultima_op] += 0.002 * np.outer(v_in, erro)
                        # Mantém o tensor 3D sincronizado com a matriz atualizada
                        W_banco[nomes_ops.index(ultima_op)] = matrizes[ultima_op]
                else:
                    neuronio.algoritmos[chave]["forca"] *= 0.65
                    if neuronio.algoritmos[chave]["forca"] < 0.35:
                        del neuronio.algoritmos[chave]
                        podados += 1

            # BUSCA GUIADA: só roda se o algoritmo atual não atingiu o alvo
            if melhor_score < 0.48:
                seq_otima, score_otimo = buscar_algoritmo_barato(v_in, v_out, passos=3)
                if seq_otima and score_otimo > max(0.42, melhor_score):
                    neuronio.algoritmos[" -> ".join(seq_otima)] = {"forca": 1.5}

        if ciclo % 500 == 0:
            aglutinar()
            vel = ciclo / (time.time() - t0)
            print(f"Ciclo {ciclo:5d}/{ciclos} | {vel:.0f} c/s | Neurônios: {len(neuronios):3d} | Heranças: {buscas_evitadas:,} | Podados: {podados:,}")
        if ciclo % 5000 == 0:
            salvar()

except KeyboardInterrupt:
    print("\nInterrompido pelo usuário! Salvando progresso...")

salvar()
print(f"Treino finalizado! {len(neuronios)} neurônios salvos em 'cerebro.pkl'.")

