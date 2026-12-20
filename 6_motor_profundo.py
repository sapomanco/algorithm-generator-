import numpy as np

def executar_profundo(ops, v_in, matrizes):
    """Executa uma pilha profunda de matrizes com decaimento de passo por camada."""
    v = v_in.copy()
    for camada_idx, op in enumerate(ops):
        if op in matrizes:
            # Passo largo nas primeiras camadas, ajuste fino nas camadas profundas
            alpha = 0.45 / (1.0 + 0.30 * camada_idx)
            v = v + alpha * np.tanh(v @ matrizes[op])
            v /= (np.linalg.norm(v) + 1e-8)
    return v

def buscar_caminho_profundo(v_in, v_out, W_banco, nomes_ops, n_camadas=6, beam_width=3):
    """Beam Search Vetorizado: explora múltiplos caminhos profundos sem explosão de custo."""
    n_ops, dim, _ = W_banco.shape
    W_trans = W_banco.transpose(0, 2, 1) # Pré-alinhado para matmul rápido

    # Cada item do feixe: (score, vetor_atual, lista_de_ops)
    feixe = [(float(np.dot(v_in, v_out)), v_in.copy(), [])]
    melhor_geral = feixe[0]

    for camada_idx in range(n_camadas):
        alpha = 0.45 / (1.0 + 0.30 * camada_idx)
        novos_candidatos = []

        for score_ant, v_atual, seq_ant in feixe:
            # Avalia todas as matrizes de uma vez para este ramo do feixe
            trans = np.tanh(np.matmul(W_trans, v_atual)) # (n_ops, dim)
            cands = v_atual + alpha * trans
            cands /= (np.linalg.norm(cands, axis=1, keepdims=True) + 1e-8)
            scores = cands @ v_out

            # Pega apenas as top `beam_width` matrizes deste ramo
            top_k = np.argsort(scores)[-beam_width:]
            for idx in top_k:
                sc = float(scores[idx])
                novos_candidatos.append((sc, cands[idx], seq_ant + [nomes_ops[idx]]))

        # Ordena todos os ramos gerados e mantém apenas os `beam_width` melhores
        novos_candidatos.sort(key=lambda x: x[0], reverse=True)
        feixe = novos_candidatos[:beam_width]

        if feixe[0][0] > melhor_geral[0] + 0.005:
            melhor_geral = feixe[0]
        else:
            break # Poda antecipada se a profundidade extra não trouxer ganho real

    return melhor_geral[2], melhor_geral[0]

