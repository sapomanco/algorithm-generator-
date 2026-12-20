import time
import pickle
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from motor_matricial import NeuronioConceitual, executar_sequencia

print("Carregando 'espaco.pkl' para Experimento de Escala...")
with open("espaco.pkl", "rb") as f:
    dados = pickle.load(f)

V_in_all, V_out_all, perguntas = dados["V_in"], dados["V_out"], dados["perguntas"]
dim = V_in_all.shape[1]

np.random.seed(42)
indices_emb = np.random.permutation(len(V_in_all))
corte = int(len(V_in_all) * 0.90)

V_in_full, V_out_full = V_in_all[indices_emb[:corte]], V_out_all[indices_emb[:corte]]
perg_full = [perguntas[i] for i in indices_emb[:corte]]

# Conjunto de teste fixo (2.000 perguntas inéditas) para comparação justa
V_in_test, V_out_test = V_in_all[indices_emb[corte:corte+2000]], V_out_all[indices_emb[corte:corte+2000]]

def rodar_experimento(fracao_dados, ciclos):
    t0 = time.time()
    n_amostras = int(len(V_in_full) * fracao_dados)
    V_in_tr = V_in_full[:n_amostras]
    V_out_tr = V_out_full[:n_amostras]
    perg_tr = perg_full[:n_amostras]

    matrizes = {}
    kmeans = MiniBatchKMeans(n_clusters=6, random_state=42, n_init="auto")
    clusters = kmeans.fit_predict(V_in_tr)
    I = np.eye(dim, dtype=np.float32) * 1.0

    for k in range(6):
        mask = (clusters == k)
        X_k, Y_k = V_in_tr[mask], V_out_tr[mask]
        matrizes[f"M_DADO_{k}"] = np.linalg.solve(X_k.T @ X_k + I, X_k.T @ Y_k).astype(np.float32)

    for k in range(6):
        Q, _ = np.linalg.qr(np.random.randn(dim, dim).astype(np.float32))
        matrizes[f"M_LIVRE_{k}"] = Q

    nomes_ops = list(matrizes.keys())
    W_banco = np.stack([matrizes[k] for k in nomes_ops], axis=0)
    neuronios = []

    for ciclo in range(1, ciclos + 1):
        batch = np.random.randint(0, len(V_in_tr), size=256)
        centros = np.array([n.centro_in for n in neuronios]) if neuronios else None

        for idx in batch:
            v_in, v_out = V_in_tr[idx], V_out_tr[idx]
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
                neuronio = NeuronioConceitual(v_in, v_out, perg_tr[idx])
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

            if melhor_score < 0.48:
                v_atual = v_in.copy()
                seq = []
                sc_best = float(np.dot(v_atual, v_out))
                for _ in range(2):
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

    ativos = [n for n in neuronios if n.algoritmos]
    centros = np.array([n.centro_in for n in ativos])

    # Avaliação no teste cego fixo
    preds = []
    for v_in in V_in_test:
        idx = int(np.argmax(centros @ v_in))
        n = ativos[idx]
        alg = max(n.algoritmos, key=lambda k: n.algoritmos[k]["forca"])
        v_alg = executar_sequencia(alg.split(" -> "), v_in, matrizes)
        v_p = 0.55 * v_alg + 0.45 * v_in
        preds.append(v_p / (np.linalg.norm(v_p) + 1e-8))
    preds = np.array(preds, dtype=np.float32)

    cos_sim = float(np.mean(np.sum(preds * V_out_test, axis=1)))
    afinidade = preds @ V_out_test.T
    top1 = sum(1 for i in range(len(V_in_test)) if np.argmax(afinidade[i]) == i) / len(V_in_test) * 100
    top10 = sum(1 for i in range(len(V_in_test)) if i in np.argsort(afinidade[i])[-10:]) / len(V_in_test) * 100
    tempo = time.time() - t0

    print(f"Dados: {int(fracao_dados*100):3d}% ({n_amostras:6,}) | Ciclos: {ciclos:5d} | CosSim: {cos_sim:.4f} | Top-1: {top1:5.2f}% | Top-10: {top10:5.2f}% | Tempo: {tempo:4.1f}s")

print("\n" + "="*95)
print("CURVA DE ESCALA (DADOS vs. TEMPO DE TREINO)")
print("="*95)
# 1. Efeito da quantidade de dados (ciclos fixos em 2.500)
rodar_experimento(fracao_dados=0.10, ciclos=2500)
rodar_experimento(fracao_dados=0.50, ciclos=2500)
rodar_experimento(fracao_dados=1.00, ciclos=2500)
print("-" * 95)
# 2. Efeito do tempo de treino (100% dos dados, dobrando e quadruplicando os ciclos)
rodar_experimento(fracao_dados=1.00, ciclos=5000)
rodar_experimento(fracao_dados=1.00, ciclos=10000)
print("="*95)

