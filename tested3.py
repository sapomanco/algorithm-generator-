# 1. Inicializa a Mente Híbrida acoplada ao seu Nano-BERT já destilado
mente = MenteHibrida(nano_bert=student, device=device, limiar_reconhecimento=0.82)

# 2. Passa os dados de treino 1 vez para formar os Neurônios de Conceito e Valência
for batch in train_loader:
    mente.consolidar_experiencia(
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["labels"].to(device)
    )

print(f"Conceitos consolidados na memória: {len(mente.neuronios)} neurônios")

# 3. Avalia na validação comparando: Nano-BERT puro vs. Nano-BERT + MenteHibrida
acertos_puro, acertos_hibrido, total = 0, 0, 0

for batch in val_loader:
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    labels = batch["labels"].numpy()

    # Previsão pura do Nano-BERT
    with torch.no_grad():
        preds_puro = student(ids, mask).argmax(dim=-1).cpu().numpy()

    # Previsão híbrida (Nano-BERT + Valência)
    preds_hib = mente.prever_hibrido(ids, mask, peso_memoria=0.45)

    acertos_puro += (preds_puro == labels).sum()
    acertos_hibrido += (preds_hib == labels).sum()
    total += len(labels)

print(f"Acurácia Nano-BERT Puro (~1.0M) : {(acertos_puro / total) * 100:.2f}%")
print(f"Acurácia Híbrida (+ Valência)   : {(acertos_hibrido / total) * 100:.2f}%")

