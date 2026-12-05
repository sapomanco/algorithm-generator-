import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# =====================================================================
# 1. DEFINIÇÃO DA ARQUITETURA (MenteHibrida)
# =====================================================================
class MenteHibrida(nn.Module):
    def __init__(self, nano_bert, device, limiar_reconhecimento=0.82):
        super().__init__()
        self.nano_bert = nano_bert.to(device)
        self.device = device
        self.limiar_reconhecimento = limiar_reconhecimento
        self.neuronios = []  # Lista de dicionários: {'vetor': Tensor, 'valencia': Tensor}

    def _extrair_embedding(self, input_ids, attention_mask):
        # Extrai a representação semântica do Nano-BERT
        outputs = self.nano_bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        # Usa o token [CLS] da última camada escondida
        cls_emb = outputs.hidden_states[-1][:, 0, :]
        return F.normalize(cls_emb, p=2, dim=-1)

    @torch.no_grad()
    def consolidar_experiencia(self, input_ids, attention_mask, labels):
        self.nano_bert.eval()
        embeddings = self._extrair_embedding(input_ids, attention_mask)
        logits = self.nano_bert(input_ids=input_ids, attention_mask=attention_mask).logits
        num_classes = logits.shape[-1]

        for emb, label in zip(embeddings, labels):
            alvo_onehot = F.one_hot(label, num_classes=num_classes).float()

            if len(self.neuronios) == 0:
                self.neuronios.append({'vetor': emb.clone(), 'valencia': alvo_onehot})
                continue

            # Compara com neurônios existentes (Similaridade de Cosseno)
            matriz_vetores = torch.stack([n['vetor'] for n in self.neuronios])
            similaridades = torch.matmul(matriz_vetores, emb)
            max_sim, idx = torch.max(similaridades, dim=0)

            if max_sim.item() >= self.limiar_reconhecimento:
                # Atualiza o neurônio existente (média móvel do conceito e da valência)
                self.neuronios[idx]['vetor'] = F.normalize(0.8 * self.neuronios[idx]['vetor'] + 0.2 * emb, p=2, dim=-1)
                self.neuronios[idx]['valencia'] = 0.8 * self.neuronios[idx]['valencia'] + 0.2 * alvo_onehot
            else:
                # Cria um novo Neurônio de Conceito
                self.neuronios.append({'vetor': emb.clone(), 'valencia': alvo_onehot})

    @torch.no_grad()
    def prever_hibrido(self, input_ids, attention_mask, peso_memoria=0.45):
        self.nano_bert.eval()
        logits_puro = self.nano_bert(input_ids=input_ids, attention_mask=attention_mask).logits
        probs_puro = F.softmax(logits_puro, dim=-1)

        if len(self.neuronios) == 0:
            return probs_puro.argmax(dim=-1).cpu().numpy()

        embeddings = self._extrair_embedding(input_ids, attention_mask)
        matriz_vetores = torch.stack([n['vetor'] for n in self.neuronios])
        matriz_valencias = torch.stack([n['valencia'] for n in self.neuronios])

        # Calcula afinidade com a memória associativa
        similaridades = torch.matmul(embeddings, matriz_vetores.T)
        pesos_atencao = F.softmax(similaridades * 10.0, dim=-1)
        probs_memoria = torch.matmul(pesos_atencao, matriz_valencias)

        # Combina a previsão neural do Nano-BERT com a memória de valência
        probs_final = ((1 - peso_memoria) * probs_puro) + (peso_memoria * probs_memoria)
        return probs_final.argmax(dim=-1).cpu().numpy()

# =====================================================================
# 2. EXECUÇÃO DO TREINO / CONSOLIDAÇÃO
# =====================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Rodando no dispositivo: {device}")

# ATENÇÃO: Aqui você deve ter carregado seu 'student' (Nano-BERT), 'train_loader' e 'val_loader'
mente = MenteHibrida(nano_bert=student, device=device, limiar_reconhecimento=0.82)

# Passa os dados de treino 1 vez para formar os Neurônios de Conceito e Valência
for batch in train_loader:
    mente.consolidar_experiencia(
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["labels"].to(device)
    )

print(f"Conceitos consolidados na memória: {len(mente.neuronios)} neurônios")

# =====================================================================
# 3. AVALIAÇÃO E SALVAMENTO EM ARQUIVO NA VM
# =====================================================================
acertos_puro, acertos_hibrido, total = 0, 0, 0

for batch in val_loader:
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    labels = batch["labels"].numpy()

    with torch.no_grad():
        preds_puro = student(ids, mask).logits.argmax(dim=-1).cpu().numpy()

    preds_hib = mente.prever_hibrido(ids, mask, peso_memoria=0.45)

    acertos_puro += (preds_puro == labels).sum()
    acertos_hibrido += (preds_hib == labels).sum()
    total += len(labels)

print(f"Acurácia Nano-BERT Puro (~1.0M) : {(acertos_puro / total) * 100:.2f}%")
print(f"Acurácia Híbrida (+ Valência)   : {(acertos_hibrido / total) * 100:.2f}%")

# Salva o arquivo definitivo no disco da sua VM
caminho_arquivo = "mente_hibrida_treinada.pt"
torch.save({
    'student_state_dict': student.state_dict(),
    'mente_neuronios': mente.neuronios,
    'limiar': mente.limiar_reconhecimento
}, caminho_arquivo)

print(f"Modelo e memória salvos com sucesso em: {caminho_arquivo}")
