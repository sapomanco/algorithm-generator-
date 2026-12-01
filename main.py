import random
import math
import time
import matplotlib.pyplot as plt
from IPython.display import display, clear_output

TOTAL_CICLOS = 15000
ATUALIZAR_A_CADA = 50
LIMIAR_PODA = 0.35
CHANCE_DUVIDA = 0.05

# ==========================================
# APENAS FUNCOES MATEMATICAS PURAS (ZERO ALGORITMOS)
# x = valor atual no rascunho | n = numero original do problema
# ==========================================
FUNCOES_PURAS = {
    "x + n":     lambda x, n: x + n,
    "x - n":     lambda x, n: x - n,
    "n - x":     lambda x, n: n - x,
    "x * n":     lambda x, n: x * n,
    "x / n":     lambda x, n: x / n if abs(n) > 1e-6 else 999999.0,
    "n / x":     lambda x, n: n / x if abs(x) > 1e-6 else 999999.0,
    "x * x":     lambda x, n: x * x,
    "x * 0.5":   lambda x, n: x * 0.5,
    "x + 1":     lambda x, n: x + 1.0,
    "x - 1":     lambda x, n: x - 1.0,
    "abs(x)":    lambda x, n: abs(x),
}

# ==========================================
# AMBIENTE: DESAFIOS MATEMATICOS OCULTOS
# ==========================================
def enxergar_problema(funcao_oculta):
    # A IA olha para 3 exemplos na tela (ex: n=2, n=4, n=9)
    amostras = [2.0, 4.0, 9.0]
    saidas = [funcao_oculta(n) for n in amostras]

    # Extrai caracteristicas visuais da curva (proporcao e crescimento)
    taxa_1 = round(saidas[0] / amostras[0], 2)
    taxa_2 = round(saidas[1] / amostras[1], 2)
    curvatura = round((saidas[2] - saidas[1]) / (saidas[1] - saidas[0] + 1e-6), 2)

    # Cria o ID visual do que ela esta vendo (ex: "(4.0, 16.0, 5.21)")
    visao_id = (taxa_1, taxa_2, curvatura)
    return visao_id, amostras, saidas

# ==========================================
# MENTE SINTETIZADORA DE ALGORITMOS
# ==========================================
class MenteMatematica:
    def __init__(self):
        self.memorias = {}          # (desafio, receita, reps) -> valencia
        self.algoritmos_criados = {} # desafio -> lista de formulas descobertas
        self.podados = 0
        self.executados = 0
        self.janela_acerto = []
        self.janela_cego = []
        self.hist_ia = []
        self.hist_cego = []
        self.hist_poda = []
        self.ultimo_log = "Iniciando exploracao matematica..."

    def gerar_receitas(self, desafio):
        receitas = []
        nomes_fn = list(FUNCOES_PURAS.keys())

        # 1. Tenta receitas ja descobertas para este tipo de problema
        for (des, rec, reps), val in self.memorias.items():
            if des == desafio and val > 0:
                receitas.append((rec, reps))

        # 2. Cria novas combinacoes de 1 a 3 funcoes puras (com ou sem loop)
        for _ in range(25):
            tam = random.choice([1, 2, 3])
            rec = tuple(random.choices(nomes_fn, k=tam))
            reps = random.choice([1, 1, 4]) # Pode testar executar 1x ou repetir em loop 4x
            receitas.append((rec, reps))

        return list(dict.fromkeys(receitas))

    def consultar_instinto(self, desafio, rec, reps):
        chave = (desafio, rec, reps)
        if chave in self.memorias:
            return self.memorias[chave]
        return 0.0

    def registrar(self, desafio, rec, reps, sucesso, erro):
        chave = (desafio, rec, reps)

        # Recupera a identidade atual (comeca neutra em 0.0)
        identidade = self.memorias.get(chave, 0.0)

        if sucesso:
            # Ganho baseado na precisao (quanto menor o erro, mais perto de 1.0)
            forca_ganho = max(0.1, 1.0 - (erro / 0.05))
            # Aproxima assintoticamente de +1.0, preservando marcas nas casas decimais
            identidade = identidade + (1.0 - identidade) * (0.28 * forca_ganho)
        else:
            # Trauma proporcional ao tamanho do erro (0.15 a 0.95)
            severidade_trauma = min(0.95, 0.15 + (erro / 25.0))
            # Puxa a identidade para baixo; se ja era positiva, deixa uma cicatriz decimal
            identidade = identidade - (identidade + 1.0) * (0.35 * severidade_trauma)

        # Mantem 7 casas decimais para formar a identidade unica (ex: 0.9587453)
        identidade = round(max(-0.9999999, min(0.9999999, identidade)), 7)
        self.memorias[chave] = identidade

        # So promove para algoritmo inventado se a identidade passar de 0.85
        if sucesso and identidade > 0.85:
            loop_txt = f" (repetir {reps}x)" if reps > 1 else ""
            # Remove versao antiga da lista para atualizar o numero da identidade na tela
            self.algoritmos_criados.setdefault(desafio, [])
            prefixo = f"[{desafio}] x = {' -> '.join(rec)}{loop_txt}"
            self.algoritmos_criados[desafio] = [
                f for f in self.algoritmos_criados[desafio] if not f.startswith(prefixo)
            ]
            self.algoritmos_criados[desafio].append(f"{prefixo} | ID: {identidade:.7f}")

    def ciclo(self, n, desafio):
        receitas = self.gerar_receitas(desafio)

        # Controle sem memoria (2 chutes aleatorios)
        acertou_cego = 0
        for rec_c, reps_c in random.sample(receitas, min(2, len(receitas))):
            ok_c, _ = avaliar_algoritmo(n, rec_c, desafio, reps_c)
            if ok_c:
                acertou_cego = 1
                break

        # Escolha da IA com poda por trauma
        escolhida = None
        melhor_nota = -999.0

        for rec, reps in receitas:
            instinto = self.consultar_instinto(desafio, rec, reps)
            if instinto < -LIMIAR_PODA and random.random() > CHANCE_DUVIDA:
                self.podados += 1
                continue

            nota = instinto + random.uniform(-0.15, 0.25)
            if nota > melhor_nota:
                melhor_nota = nota
                escolhida = (rec, reps)

        if escolhida is None:
            escolhida = random.choice(receitas)

        rec_esc, reps_esc = escolhida
        self.executados += 1
        sucesso, erro = avaliar_algoritmo(n, rec_esc, desafio, reps_esc)
        self.registrar(desafio, rec_esc, reps_esc, sucesso, erro)

        # Atualiza historico
        self.janela_acerto.append(1 if sucesso else 0)
        self.janela_cego.append(acertou_cego)
        if len(self.janela_acerto) > 60:
            self.janela_acerto.pop(0)
            self.janela_cego.pop(0)

        self.hist_ia.append((sum(self.janela_acerto) / len(self.janela_acerto)) * 100)
        self.hist_cego.append((sum(self.janela_cego) / len(self.janela_cego)) * 100)
        total = self.executados + self.podados
        self.hist_poda.append((self.podados / max(1, total)) * 100)

        status = "RESOLVIDO" if sucesso else "TRAUMA"
        self.ultimo_log = f"{status} ({desafio}, n={n}): {' -> '.join(rec_esc)}"

# ==========================================
# EXECUCAO E PAINEL EM TEMPO REAL
# ==========================================
mente = MenteMatematica()
desafios = ["RAIZ_QUADRADA", "CUBO", "MEDIA_HARMONICA_1"]

plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={'width_ratios': [1.2, 1.1]})
inicio = time.time()

for ciclo in range(1, TOTAL_CICLOS + 1):
    desafio = random.choice(desafios)
    n = random.randint(2, 25)
    mente.ciclo(n, desafio)

    if ciclo % ATUALIZAR_A_CADA == 0 or ciclo == TOTAL_CICLOS:
        clear_output(wait=True)
        ax1.clear()
        ax2.clear()

        ax1.plot(mente.hist_ia, color='#00ff88', linewidth=2, label='Sua IA (Func. Puras) %')
        ax1.plot(mente.hist_cego, color='#ff4444', linestyle=':', linewidth=1.5, label='Controle Aleatorio %')
        ax1.plot(mente.hist_poda, color='#00ccff', linestyle='--', linewidth=1.5, label='Formulas Podadas (%)')

        ax1.set_ylim(0, 105)
        ax1.set_title(f"DESCOBERTA DE ALGORITMOS COM FUNCOES PURAS | {ciclo}/{TOTAL_CICLOS}", fontweight='bold')
        ax1.set_xlabel("Desafios Enfrentados")
        ax1.set_ylabel("Percentual (%)")
        ax1.grid(True, alpha=0.2)
        ax1.legend(loc='lower right', fontsize=8)

        ax2.axis('off')
        descobertas = []
        for lista in mente.algoritmos_criados.values():
            descobertas.extend(lista[-3:])
        txt_descobertas = "\n  * ".join(descobertas[-8:]) if descobertas else "Testando funcoes..."

        painel = (
            f"TEMPO: {time.time() - inicio:.2f}s | FUNCOES DISPONIVEIS: {len(FUNCOES_PURAS)}\n"
            f"ULTIMO EVENTO:\n  {mente.ultimo_log}\n\n"
            f"DESEMPENHO COGNITIVO:\n"
            f"  * Precisao Atual:      {mente.hist_ia[-1]:.1f}%\n"
            f"  * Controle Sem Memoria:{mente.hist_cego[-1]:.1f}%\n"
            f"  * Formulas Podadas:    {mente.podados} ({mente.hist_poda[-1]:.1f}%)\n\n"
            f"ALGORITMOS INVENTADOS DO ZERO:\n"
            f"  * {txt_descobertas}"
        )
        ax2.text(0.01, 0.96, painel, transform=ax2.transAxes, fontsize=8.5,
                 verticalalignment='top', family='monospace',
                 bbox=dict(boxstyle='round', facecolor='#111111', edgecolor='#00ff88', alpha=0.9))

        display(fig)

plt.close()
