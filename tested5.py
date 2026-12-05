import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertConfig, BertForSequenceClassification, AutoTokenizer

# =====================================================================
# 1. GERANDO O NANO-BERT (~1.0M DE PARÂMETROS)
# =====================================================================
# Usamos um tokenizador leve em português (ou multilíngue) e reduzimos o vocabulário/dimensões
tokenizer = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")

config = BertConfig(
    vocab_size=tokenizer.vocab_size, # ~29.794 tokens
    hidden_size=32,                  # Camada oculta compacta (32 * 29794 ≈ 953k parâmetros)
    num_hidden_layers=2,             # 2 camadas Transformer
    num_attention_heads=2,           # 2 cabeças de atenção
    intermediate_size=64,            # Camada feed-forward
    max_position_embeddings=128,
    num_labels=2                     # Exemplo: 2 classes (0 = Negativo, 1 = Positivo)
)

# Cria o modelo Nano-BERT do zero!
student = BertForSequenceClassification(config)

total_params = sum(p.numel() for p in student.parameters())
print(f"Nano-BERT gerado com sucesso! Total de parâmetros: {total_params:,}")

# =====================================================================
# 2. DEFINIÇÃO DA MENTE HÍBRIDA
# =====================================================================
class MenteHibrida(nn.Module):
    def __init__(self, nano_bert, device, limiar_reconhecimento=0.82):
        super().__init__()
        self.nano_bert = nano_bert.to(device)
        self.device = device
        self.limiar_reconhecimento = limiar_reconhecimento
        self.neuronios = []

    def _extrair_embedding(self, input_ids, attention_mask):
        outputs = self.nano_bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        cls_emb = outputs.hidden_states[-1][:, 0, :]
        return F.normalize(cls_emb, p=2, dim=-1)

    @torch.no_grad()
    def consolidar_experiencia(self, input_ids, attention_mask, labels):
        self.nano_bert.eval()
        embeddings = self._extrair_embedding(input_ids, attention_mask)
        num_classes = self.nano_bert.config.num_labels

        for emb, label in zip(embeddings, labels):
            alvo_onehot = F.one_hot(label, num_classes=num_classes).float()
            if len(self.neuronios) == 0:
                self.neuronios.append({'vetor': emb.clone(), 'valencia': alvo_onehot})
                continue

            matriz_vetores = torch.stack([n['vetor'] for n in self.neuronios])
            similaridades = torch.matmul(matriz_vetores, emb)
            max_sim, idx = torch.max(similaridades, dim=0)

            if max_sim.item() >= self.limiar_reconhecimento:
                self.neuronios[idx]['vetor'] = F.normalize(0.8 * self.neuronios[idx]['vetor'] + 0.2 * emb, p=2, dim=-1)
                self.neuronios[idx]['valencia'] = 0.8 * self.neuronios[idx]['valencia'] + 0.2 * alvo_onehot
            else:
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

        similaridades = torch.matmul(embeddings, matriz_vetores.T)
        pesos_atencao = F.softmax(similaridades * 10.0, dim=-1)
        probs_memoria = torch.matmul(pesos_atencao, matriz_valencias)

        probs_final = ((1 - peso_memoria) * probs_puro) + (peso_memoria * probs_memoria)
        return probs_final.argmax(dim=-1).cpu().numpy()

# =====================================================================
# 3. DADOS DE EXEMPLO E TREINO RÁPIDO DO NANO-BERT
# =====================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
student.to(device)

# Substitua estas listas pelos seus dados reais depois
textos_treino = ["O produto é excelente e chegou rápido", "Adorei o atendimento, muito bom", "Péssima qualidade, não recomendo", "Horrível, quebrou no primeiro dia"]
labels_treino = [1, 1, 0, 0]

textos_val = ["Muito bom, gostei bastante", "Produto ruim e atrasado"]
labels_val = [1, 0]

def criar_loader(textos, labels, batch_size=2):
    enc = tokenizer(textos, padding=True, truncation=True, max_length=64, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))
    return DataLoader(ds, batch_size=batch_size)

train_loader = criar_loader(textos_treino, labels_treino)
val_loader = criar_loader(textos_val, labels_val)

# Treino básico de 5 épocas no Nano-BERT antes de acoplar a Mente Híbrida
optimizer = torch.optim.AdamW(student.parameters(), lr=5e-4)
student.train()
for epoca in range(5):
    for ids, mask, lbl in train_loader:
        optimizer.zero_grad()
        loss = student(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lbl.to(device)).loss
        loss.backward()
        optimizer.step()

# =====================================================================
# 4. CONSOLIDAÇÃO NA MENTE HÍBRIDA, AVALIAÇÃO E SALVAMENTO
# =====================================================================
mente = MenteHibrida(nano_bert=student, device=device, limiar_reconhecimento=0.82)

for ids, mask, lbl in train_loader:
    mente.consolidar_experiencia(ids.to(device), mask.to(device), lbl.to(device))

print(f"Conceitos consolidados na memória: {len(mente.neuronios)} neurônios")

acertos_puro, acertos_hibrido, total = 0, 0, 0
for ids, mask, lbl in val_loader:
    ids, mask = ids.to(device), mask.to(device)
    labels_np = lbl.numpy()

    with torch.no_grad():
        preds_puro = student(ids, mask).logits.argmax(dim=-1).cpu().numpy()

    preds_hib = mente.prever_hibrido(ids, mask, peso_memoria=0.45)

    acertos_puro += (preds_puro == labels_np).sum()
    acertos_hibrido += (preds_hib == labels_np).sum()
    total += len(labels_np)

print(f"Acurácia Nano-BERT Puro (~1.0M) : {(acertos_puro / total) * 100:.2f}%")
print(f"Acurácia Híbrida (+ Valência)   : {(acertos_hibrido / total) * 100:.2f}%")

# Salva o arquivo final na pasta atual da sua VM
torch.save({
    'config': config,
    'student_state_dict': student.state_dict(),
    'mente_neuronios': mente.neuronios,
    'limiar': mente.limiar_reconhecimento
}, "nano_bert_mente_hibrida.pt")

print("Arquivo 'nano_bert_mente_hibrida.pt' salvo no disco da VM!")
