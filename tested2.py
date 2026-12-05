import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertForSequenceClassification, AutoTokenizer

# =====================================================================
# 1. DEFINIÇÃO DA CLASSE (Necessária para o Python entender a estrutura)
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
    def prever_hibrido(self, input_ids, attention_mask, peso_memoria=0.45):
        self.nano_bert.eval()
        logits_puro = self.nano_bert(input_ids=input_ids, attention_mask=attention_mask).logits
        probs_puro = F.softmax(logits_puro, dim=-1)

        if len(self.neuronios) == 0:
            return probs_puro.argmax(dim=-1).cpu().numpy()

        embeddings = self._extrair_embedding(input_ids, attention_mask)
        matriz_vetores = torch.stack([n['vetor'].to(self.device) for n in self.neuronios])
        matriz_valencias = torch.stack([n['valencia'].to(self.device) for n in self.neuronios])

        similaridades = torch.matmul(embeddings, matriz_vetores.T)
        pesos_atencao = F.softmax(similaridades * 10.0, dim=-1)
        probs_memoria = torch.matmul(pesos_atencao, matriz_valencias)

        probs_final = ((1 - peso_memoria) * probs_puro) + (peso_memoria * probs_memoria)
        return probs_final.argmax(dim=-1).cpu().numpy()

# =====================================================================
# 2. CARREGANDO O SEU ARQUIVO .PT
# =====================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nome_arquivo = "SEU_ARQUIVO.pt"  # <--- COLOQUE AQUI O NOME DO SEU .PT

checkpoint = torch.load(nome_arquivo, map_location=device, weights_only=False)

# Reconstrói o Nano-BERT com a config e os pesos exatos do arquivo
student = BertForSequenceClassification(checkpoint["config"])
student.load_state_dict(checkpoint["student_state_dict"])

# Acopla a MenteHibrida e restaura os neurônios salvos
mente = MenteHibrida(
    nano_bert=student,
    device=device,
    limiar_reconhecimento=checkpoint["limiar"]
)
mente.neuronios = checkpoint["mente_neuronios"]

print(f"Tudo carregado! Neurônios ativos na memória: {len(mente.neuronios)}")

# =====================================================================
# 3. TESTANDO UMA PREVISÃO NA PRÁTICA
# =====================================================================
tokenizer = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")

frases_teste = [
    "O atendimento foi muito bom e rápido",
    "Péssima experiência, não gostei"
]

inputs = tokenizer(frases_teste, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
resultados = mente.prever_hibrido(inputs["input_ids"], inputs["attention_mask"], peso_memoria=0.45)

for frase, classe in zip(frases_teste, resultados):
    print(f"Frase: '{frase}' -> Classe prevista: {classe}")
