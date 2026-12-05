import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================================
# 1. CARREGANDO O SEU NANO-BERT (.PT) DA PASTA
# =====================================================================
arquivo_nano_bert = "SEU_ARQUIVO_NANO_BERT.pt"  # <--- COLOQUE O NOME EXATO DO SEU .PT AQUI
dados_salvos = torch.load(arquivo_nano_bert, map_location=device, weights_only=False)

# Verifica como o seu .pt foi salvo
if isinstance(dados_salvos, nn.Module):
    # Caso o arquivo .pt já contenha a estrutura completa do modelo
    student = dados_salvos.to(device)
    print("Nano-BERT completo carregado direto do .pt!")
elif isinstance(dados_salvos, dict):
    print("O .pt contém um dicionário com as chaves:", list(dados_salvos.keys()))
    # Se for apenas state_dict, precisamos instanciar a arquitetura antes (veja nota abaixo)
    raise ValueError("Seu .pt contém apenas os pesos (state_dict). Veja a instrução abaixo para instanciar a arquitetura.")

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
        # Pega o [CLS] da última camada (funciona tanto em HuggingFace quanto em modelos customizados)
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            cls_emb = outputs.hidden_states[-1][:, 0, :]
        else:
            cls_emb = outputs[0][:, 0, :]
        return F.normalize(cls_emb, p=2, dim=-1)

    @torch.no_grad()
    def consolidar_experiencia(self, input_ids, attention_mask, labels):
        self.nano_bert.eval()
        embeddings = self._extrair_embedding(input_ids, attention_mask)
        out = self.nano_bert(input_ids, attention_mask)
        logits = out.logits if hasattr(out, "logits") else out
        num_classes = logits.shape[-1]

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
        out = self.nano_bert(input_ids, attention_mask)
        logits_puro = out.logits if hasattr(out, "logits") else out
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
# 3. INICIALIZA E TREINA A MENTE HÍBRIDA COM SEU NANO-BERT
# =====================================================================
mente = MenteHibrida(nano_bert=student, device=device, limiar_reconhecimento=0.82)

# (Aqui entra o seu loop de train_loader e val_loader original!)

