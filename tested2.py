import torch

# Coloque o nome exato do seu arquivo .pt
pesos = torch.load("SEU_ARQUIVO_NANO_BERT.pt", map_location="cpu", weights_only=False)

# Se os pesos estiverem dentro de uma sub-chave (ex: 'model_state_dict' ou 'state_dict'), extrai ela
if "model_state_dict" in pesos:
    pesos = pesos["model_state_dict"]
elif "state_dict" in pesos:
    pesos = pesos["state_dict"]

print("=== DIMENSÕES DO SEU NANO-BERT ===")
for nome, tensor in pesos.items():
    print(f"{nome} -> {list(tensor.shape)}")
