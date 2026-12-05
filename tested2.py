import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertConfig, BertForSequenceClassification, AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")

# 1. Nano-BERT (~1.0M)
config = BertConfig(
    vocab_size=tokenizer.vocab_size,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    intermediate_size=64,
    max_position_embeddings=128,
    num_labels=2
)
student = BertForSequenceClassification(config).to(device)

# 2. Motor Lógico de Valência (MenteHibrida)
class MenteHibrida(nn.Module):
    def __init__(self, nano_bert, device, limiar_reconhecimento=0.98):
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
    def prever_hibrido(self, input_ids, attention_mask, peso_memoria=0.60):
        self.nano_bert.eval()
        logits_puro = self.nano_bert(input_ids=input_ids, attention_mask=attention_mask).logits
        probs_puro = F.softmax(logits_puro, dim=-1)

        if len(self.neuronios) == 0:
            return probs_puro.argmax(dim=-1).cpu().numpy(), probs_puro.cpu().numpy()

        embeddings = self._extrair_embedding(input_ids, attention_mask)
        matriz_vetores = torch.stack([n['vetor'] for n in self.neuronios])
        matriz_valencias = torch.stack([n['valencia'] for n in self.neuronios])

        similaridades = torch.matmul(embeddings, matriz_vetores.T)
        pesos_atencao = F.softmax(similaridades * 15.0, dim=-1)
        probs_memoria = torch.matmul(pesos_atencao, matriz_valencias)

        probs_final = ((1 - peso_memoria) * probs_puro) + (peso_memoria * probs_memoria)
        return probs_final.argmax(dim=-1).cpu().numpy(), probs_final.cpu().numpy()

# 3. Treino rápido para separar o espaço vetorial
textos = [
    "O produto é excelente e chegou rápido",
    "Adorei o atendimento, muito bom e maravilhoso",
    "Perfeito, superou todas as expectativas",
    "Péssima qualidade, horrível e não recomendo",
    "Terrível, quebrou no primeiro dia e atrasou",
    "Muito ruim, odiei a experiência"
]
labels = [1, 1, 1, 0, 0, 0]

enc = tokenizer(textos, padding=True, truncation=True, max_length=64, return_tensors="pt")
loader = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels)), batch_size=2, shuffle=True)

optimizer = torch.optim.AdamW(student.parameters(), lr=2e-3)
student.train()
for _ in range(60):
    for ids, mask, lbl in loader:
        optimizer.zero_grad()
        loss = student(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lbl.to(device)).loss
        loss.backward()
        optimizer.step()

# 4. Consolida na Mente Híbrida e exibe os neurônios formados
mente = MenteHibrida(nano_bert=student, device=device, limiar_reconhecimento=0.98)
for ids, mask, lbl in loader:
    mente.consolidar_experiencia(ids.to(device), mask.to(device), lbl.to(device))

print(f"\n=== NEURÔNIOS CONSOLIDADOS ({len(mente.neuronios)}) ===")
for i, n in enumerate(mente.neuronios):
    print(f"Neurônio {i+1} | Valência [Neg, Pos]: {n['valencia'].cpu().numpy().round(2)}")

# 5. Testa frases novas
frases_teste = [
    "O atendimento foi muito bom e rápido",
    "Péssima experiência, horrível e ruim"
]
inputs = tokenizer(frases_teste, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
classes, probs = mente.prever_hibrido(inputs["input_ids"], inputs["attention_mask"], peso_memoria=0.60)

print("\n=== TESTE DO MOTOR HÍBRIDO ===")
for frase, c, p in zip(frases_teste, classes, probs):
    print(f"Frase: '{frase}' -> Classe: {c} | Probabilidades [Neg, Pos]: {p.round(2)}")
