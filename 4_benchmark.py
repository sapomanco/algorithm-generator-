import time
import pickle
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from motor_matricial import NeuronioConceitual, executar_sequencia

print("Carregando 'espaco.pkl'...")
with open("espaco.pkl", "rb") as f:
    dados = pickle.load(f)

V_in_all, V_out_all, perguntas = dados["V_in"], dados["V_out"], dados["perguntas"]
dim = V_in_all.shape[1]

# 1. Divisão 90% Treino / 10% Teste Inédito
np.random.seed(42)
indices_emb = np.random.permutation(len(V_in_all))
corte = int(len(V_in_all) * 0.90)

V_in_train, V_out_train = V_in_all[indices_emb[:corte]], V_out_all[indices_emb[:corte]]
V_in_test, V_out_test = V_in_all[indices_emb[corte:corte+2000]], V_out_all[indices_emb[corte:corte+2000]]
perg_train = [perguntas[i] for i in indices_emb[:corte]]

print(f"Divisão: {len(V_in_train):,} Treino | {len(V_in_test):,} Teste Cego\n")

def treinar_rapido(nome_var, usar_dados=True, usar_livres=True, ciclos=2500):
    t0 = time.time()
    matrizes = {}
    if usar_dados:
        kmeans = MiniBatchKMeans(n_clusters=6, random_state=42, n_init="auto")
        clusters = kmeans.fit_predict(V_in_train)
        I = np.eye(dim, dtype=np.float32) * 1.0
        for k in range(6):
            mask = (clusters == k)
            X_k, Y_k = V_in_train[mask], V_out_train[mask]
            matrizes[f"M_DADO_{k}"] = np.linalg.solve(X_k.T @ X_k + I, X_k.T @ Y_k).astype(np.float32)

    if usar_livres:
        for k in range(6):
            Q, _ = np.linalg.qr(np.random.randn(dim, dim).astype(np.float32))
            matrizes[f"M_LIVRE_{k}"] = Q

    nomes_ops = list(matrizes.keys())
    W_banco = np.stack([matrizes[k] for k in nomes_ops], axis=0) # (K, 256, 256)
    neuronios = []

    for ciclo in range(1, ciclos + 1):
        batch = np.random.randint(0, len(V_in_train), size=256)
        centros = np.array([n.centro_in for n in neuronios]) if neuronios else None

        for idx in batch:
            v_in, v_out = V_in_train[idx], V_out_train[idx]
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
                neuronio = NeuronioConceitual(v_in, v_out, perg_train[idx])
                if melhor_n and melhor_n.algoritmos:
                    melhor_viz = max(melhor_n.algoritmos, key=lambda k: melhor_n.algoritmos[k]["forca"])
                    neuronio.algoritmos[melhor_viz] = {"forca": 1.2}
                neuronios.append(neuronio)
                centros = np.array([n.centro_in for n in neuronios])

            melhor_score = -1.0
            if neuronio.algoritmos:
                chave = max(neuronio.algoritmos, key=lambda k: neuronio.algoritmos[k]["forca"])
                ops = chave.split(" -> ")
                v_pred = executar_sequencia(ops, v_in, matrizes)
                melhor_score = float(np.dot(v_pred, v_out))
                if melhor_score >= 0.42:
                    neuronio.algoritmos[chave]["forca"] += 1.0
                    u_op = ops[-1]
                    erro = v_out - np.tanh(v_in @ matrizes[u_op])
                    matrizes[u_op] += 0.005 * np.outer(v_in, erro)
                    W_banco[nomes_ops.index(u_op)] = matrizes[u_op]
                else:
                    neuronio.algoritmos[chave]["forca"] *= 0.65
                    if neuronio.algoritmos[chave]["forca"] < 0.35:
                        del neuronio.algoritmos[chave]

            # Busca guiada rápida (2 passos) sem einsum lento
            if melhor_score < 0.48:
                v_atual = v_in.copy()
                seq = []
                sc_best = float(np.dot(v_atual, v_out))
                for _ in range(2):
                    # Produto matricial nativo BLAS (muito mais rápido que einsum)
                    trans = np.tanh(np.matmul(W_banco.transpose(0, 2, 1), v_atual))
                    cands = 0.70 * v_atual + 0.30 * trans
                    cands /= (np.linalg.norm(cands, axis=1, keepdims=True) + 1e-8)
                    scores = cands @ v_out
                    m_i = int(np.argmax(scores))
                    if float(scores[m_i]) > sc_best + 0.01:
                        seq.append(nomes_ops[m_i])
                        v_atual = cands[m_i]
                        sc_best = float(scores[m_i])
                    else:
                        break
                if seq and sc_best > max(0.42, melhor_score):
                    neuronio.algoritmos[" -> ".join(seq)] = {"forca": 1.5}

        # Aglutinação periódica (mantém o número de neurônios baixo e rápido!)
        if ciclo % 250 == 0:
            i = 0
            while i < len(neuronios):
                j = i + 1
                while j < len(neuronios):
                    if np.dot(neuronios[i].centro_in, neuronios[j].centro_in) > 0.80:
                        neuronios[i].algoritmos.update(neuronios[j].algoritmos)
                        neuronios.pop(j)
                    else:
                        j += 1
                i += 1
            print(f"  [{nome_var}] Ciclo {ciclo}/{ciclos} ({time.time()-t0:.1f}s) | Neurônios: {len(neuronios)}")

    ativos = [n for n in neuronios if n.algoritmos]
    return ativos, matrizes

def avaliar_modelo(nome, funcao_predicao):
    t0 = time.time()
    preds = np.array([funcao_predicao(v) for v in V_in_test], dtype=np.float32)
    dt_ms = ((time.time() - t0) / len(V_in_test)) * 1000

    cos_sim = float(np.mean(np.sum(preds * V_out_test, axis=1)))
    matriz_afinidade = preds @ V_out_test.T
    acertos_top1, acertos_top10 = 0, 0
    for i in range(len(V_in_test)):
        ranking = np.argsort(matriz_afinidade[i])[::-1]
        if ranking[0] == i:
            acertos_top1 += 1
        if i in ranking[:10]:
            acertos_top10 += 1

    r1 = (acertos_top1 / len(V_in_test)) * 100
    r10 = (acertos_top10 / len(V_in_test)) * 100
    print(f"{nome:<35} | CosSim: {cos_sim:.4f} | Top-1: {r1:5.2f}% | Top-10: {r10:5.2f}% | {dt_ms:.3f} ms/perg")

ativos_livres, mat_livres = treinar_rapido("1. Livres", usar_dados=False, usar_livres=True)
ativos_dados, mat_dados = treinar_rapido("2. Dados", usar_dados=True, usar_livres=False)
ativos_hibrido, mat_hibrido = treinar_rapido("3. Híbrido", usar_dados=True, usar_livres=True)

def criar_preditor(ativos, matrizes):
    centros = np.array([n.centro_in for n in ativos])
    def predizer(v_in):
        idx = int(np.argmax(centros @ v_in))
        n = ativos[idx]
        alg = max(n.algoritmos, key=lambda k: n.algoritmos[k]["forca"])
        v_alg = executar_sequencia(alg.split(" -> "), v_in, matrizes)
        v_p = 0.55 * v_alg + 0.45 * v_in
        return v_p / (np.linalg.norm(v_p) + 1e-8)
    return predizer

print("\n" + "="*95)
print(f"{'ARQUITETURA (TESTE CEGO - 2.000 PERGUNTAS INÉDITAS)':<35} | {'CosSim':<14} | {'Top-1':<12} | {'Top-10':<13} | {'Latência'}")
print("="*95)
avaliar_modelo("0. Baseline (Sem Matrizes / SVD)", lambda v: v)
avaliar_modelo("1. Só Matrizes Livres (M_LIVRE)", criar_preditor(ativos_livres, mat_livres))
avaliar_modelo("2. Só Matrizes Dados (M_DADO)", criar_preditor(ativos_dados, mat_dados))
avaliar_modelo("3. Modelo Completo (DADO + LIVRE)", criar_preditor(ativos_hibrido, mat_hibrido))
print("="*95)

