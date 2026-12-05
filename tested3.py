from datasets import load_dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertForSequenceClassification

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Executando em: {device}")

# 1. Dataset Real: SST-2 (Análise de Sentimento - Positivo vs Negativo)
dataset = load_dataset("nyu-mll/glue", "sst2")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def tokenize_fn(batch):
  return tokenizer(
      batch["sentence"], padding="max_length", truncation=True, max_length=64
  )


# Usamos um subconjunto rápido para o experimento rodar em ~1 minuto na GPU (ou poucos min na CPU)
train_data = (
    dataset["train"].select(range(8000)).map(tokenize_fn, batched=True)
)
val_data = (
    dataset["validation"].select(range(800)).map(tokenize_fn, batched=True)
)

train_data.set_format(
    type="torch", columns=["input_ids", "attention_mask", "label"]
)
val_data.set_format(
    type="torch", columns=["input_ids", "attention_mask", "label"]
)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=64)

# 2. Carregar o Teacher Antigo (~109.5 Milhões de parâmetros)
# Já vem pré-ajustado na tarefa para economizar tempo de treino do Teacher
teacher_name = "textattack/bert-base-uncased-SST-2"
teacher = AutoModelForSequenceClassification.from_pretrained(teacher_name).to(
    device
)
teacher.eval()

# 3. Construir o Student Micro-BERT (~5 Milhões de parâmetros - 95% menor!)
student_config = BertConfig(
    vocab_size=teacher.config.vocab_size,  # 30.522 tokens
    hidden_size=128,  # Cortado de 768 -> 128 (6x menor)
    num_hidden_layers=4,  # Cortado de 12 -> 4 (3x menor)
    num_attention_heads=4,  # Cortado de 12 -> 4
    intermediate_size=512,  # Cortado de 3072 -> 512
    max_position_embeddings=128,
    num_labels=2,
)
student = BertForSequenceClassification(student_config).to(device)


def count_params(model):
  return sum(p.numel() for p in model.parameters())


def evaluate(model, loader):
  model.eval()
  correct, total = 0, 0
  with torch.no_grad():
    for batch in loader:
      ids = batch["input_ids"].to(device)
      mask = batch["attention_mask"].to(device)
      labels = batch["label"].to(device)
      preds = model(input_ids=ids, attention_mask=mask).logits.argmax(dim=-1)
      correct += (preds == labels).sum().item()
      total += labels.size(0)
  return (correct / total) * 100


t_params = count_params(teacher)
s_params = count_params(student)
print(f"\nTeacher (BERT-base) : {t_params:,} parâmetros")
print(f"Student (Micro-BERT): {s_params:,} parâmetros")
print(
    f"Corte de Tamanho    : {(1 - s_params/t_params)*100:.2f}%"
    f" ({t_params/s_params:.1f}x menor)\n"
)

# 4. Treinamento por Destilação (Transferindo o algoritmo do BERT 109M para o de 5M)
optimizer = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=0.01)
T = 3.0  # Temperatura para suavizar as decisões do Teacher
alpha = 0.7  # 70% aprendendo a lógica do Teacher, 30% gabarito real

for epoch in range(6):
  student.train()
  total_loss = 0
  for batch in train_loader:
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    labels = batch["label"].to(device)

    optimizer.zero_grad()

    s_logits = student(input_ids=ids, attention_mask=mask).logits
    with torch.no_grad():
      t_logits = teacher(input_ids=ids, attention_mask=mask).logits

    # Destilação KL
    soft_targets = F.softmax(t_logits / T, dim=-1)
    soft_prob = F.log_softmax(s_logits / T, dim=-1)
    distill_loss = F.kl_div(soft_prob, soft_targets, reduction="batchmean") * (
        T**2
    )

    # Loss tradicional
    hard_loss = F.cross_entropy(s_logits, labels)

    loss = alpha * distill_loss + (1 - alpha) * hard_loss
    loss.backward()
    optimizer.step()
    total_loss += loss.item()

  acc = evaluate(student, val_loader)
  print(
      f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Acurácia"
      f" Validação: {acc:.2f}%"
  )

print("\n=== RESULTADO FINAL ===")
print(f"Acurácia Teacher (109.5M): {evaluate(teacher, val_loader):.2f}%")
print(f"Acurácia Student (  ~4.7M): {evaluate(student, val_loader):.2f}%")
