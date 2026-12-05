import torch

# Coloque o nome exato do seu arquivo .pt
arquivo = torch.load("SEU_ARQUIVO_NANO_BERT.pt", map_location="cpu", weights_only=False)

print("=== CONTEÚDO DO ARQUIVO .PT ===")
for chave, valor in arquivo.items():
    if isinstance(valor, torch.Tensor):
        print(f"[TENSOR] {chave} -> {list(valor.shape)}")
    elif isinstance(valor, dict):
        print(f"[DICIONÁRIO] {chave} -> contém {len(valor)} itens")
        # Mostra os primeiros 10 tensores dentro desse dicionário
        for sub_chave, sub_valor in list(valor.items())[:10]:
            if isinstance(sub_valor, torch.Tensor):
                print(f"    - {sub_chave} -> {list(sub_valor.shape)}")
            else:
                print(f"    - {sub_chave} -> {type(sub_valor).__name__}: {sub_valor}")
    else:
        print(f"[OUTRO] {chave} -> {type(valor).__name__}: {valor}")
