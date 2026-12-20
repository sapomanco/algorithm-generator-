import numpy as np

class NeuronioConceitual:
    def __init__(self, vetor_in, vetor_out, exemplo_txt):
        self.centro_in = vetor_in.copy()
        self.memoria_out = vetor_out.copy()
        self.exemplo = exemplo_txt[:80]
        self.forca = 1.0
        self.algoritmos = {}

    def atualizar(self, v_in, v_out, taxa=0.05):
        self.centro_in = (1 - taxa) * self.centro_in + taxa * v_in
        self.centro_in /= (np.linalg.norm(self.centro_in) + 1e-8)
        self.memoria_out = (1 - taxa) * self.memoria_out + taxa * v_out
        self.memoria_out /= (np.linalg.norm(self.memoria_out) + 1e-8)
        self.forca = min(100.0, self.forca + 0.5)

def executar_sequencia(ops, v_in, matrizes, macros=None):
    """Aplica uma cadeia de matrizes com não-linearidade (tanh) e conexão residual."""
    v = v_in.copy()
    seq_expandida = []
    for op in ops:
        if macros and op in macros:
            seq_expandida.extend(macros[op])
        else:
            seq_expandida.append(op)

    for op in seq_expandida:
        if op in matrizes:
            # Desvio geométrico contínuo (evita colapso linear entre matrizes)
            v = 0.70 * v + 0.30 * np.tanh(v @ matrizes[op])
    return v / (np.linalg.norm(v) + 1e-8)


