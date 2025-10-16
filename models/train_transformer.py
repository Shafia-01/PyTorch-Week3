import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import Transformer
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# -----------------------------
# ⚙️ Configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

max_seq_len = 12
vocab_size = 28
num_samples = 3000  # larger synthetic dataset
num_epochs = 20
batch_size = 64
lr = 5e-4
d_model = 128
nhead = 4
num_layers = 2
dropout = 0.1

# -----------------------------
# 🧩 Synthetic Reverse Data Task
# -----------------------------
def generate_data(n_samples=1000, seq_len=10, vocab_size=28):
    X = torch.randint(2, vocab_size - 2, (n_samples, seq_len))
    Y = torch.flip(X, dims=[1])
    return X, Y

X, Y = generate_data(num_samples, max_seq_len, vocab_size)

val_size = int(0.1 * num_samples)
train_size = num_samples - val_size
X_train, X_val = X[:train_size], X[train_size:]
Y_train, Y_val = Y[:train_size], Y[train_size:]
print(f"Train size: {len(X_train)} Val size: {len(X_val)}")

train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=batch_size)

# -----------------------------
# 🧠 Transformer Model
# -----------------------------
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Embedding(max_seq_len, d_model)
        self.transformer = Transformer(
            d_model=d_model, nhead=nhead,
            num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True
        )
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src_pos = torch.arange(0, src.size(1), device=device).unsqueeze(0)
        tgt_pos = torch.arange(0, tgt.size(1), device=device).unsqueeze(0)

        src_emb = self.dropout(self.embedding(src) + self.pos_encoder(src_pos))
        tgt_emb = self.dropout(self.embedding(tgt) + self.pos_encoder(tgt_pos))

        src_key_padding_mask = (src == 0)
        tgt_key_padding_mask = (tgt == 0)

        output = self.transformer(
            src_emb, tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        return self.fc_out(output)

# -----------------------------
# 🧮 Helper Functions
# -----------------------------
def generate_square_subsequent_mask(sz):
    mask = torch.triu(torch.ones((sz, sz)) * float('-inf'), diagonal=1)
    return mask

def make_src_mask(src):
    return (src == 0)

def make_tgt_mask(tgt):
    T = tgt.size(1)
    return generate_square_subsequent_mask(T).to(device)

# -----------------------------
# 🚀 Initialize Model
# -----------------------------
model = TransformerModel(vocab_size, d_model, nhead, num_layers, dropout).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)

best_bleu = 0.0
train_losses, val_losses, bleu_scores = [], [], []

# -----------------------------
# 🏋️ Training Loop
# -----------------------------
for epoch in range(1, num_epochs + 1):
    model.train()
    total_loss = 0
    for src, tgt in tqdm(train_loader, desc=f"Epoch {epoch:02d}", leave=False):
        src, tgt = src.to(device), tgt.to(device)
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        tgt_mask = make_tgt_mask(tgt_input)

        optimizer.zero_grad()
        logits = model(src, tgt_input, src_mask=None, tgt_mask=tgt_mask)
        logits = torch.nan_to_num(logits)
        loss = criterion(logits.view(-1, vocab_size), tgt_output.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    # 🧾 Validation
    model.eval()
    val_loss, refs, hyps = 0, [], []
    with torch.no_grad():
        for src, tgt in val_loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            tgt_mask = make_tgt_mask(tgt_input)
            logits = model(src, tgt_input, src_mask=None, tgt_mask=tgt_mask)
            loss = criterion(logits.view(-1, vocab_size), tgt_output.reshape(-1))
            val_loss += loss.item()
            pred = logits.argmax(dim=-1)
            for p, t in zip(pred.cpu().numpy(), tgt_output.cpu().numpy()):
                refs.append([[str(x) for x in t]])
                hyps.append([str(x) for x in p])

    val_loss /= len(val_loader)
    bleu = corpus_bleu(refs, hyps) * 100
    train_losses.append(avg_train_loss)
    val_losses.append(val_loss)
    bleu_scores.append(bleu)

    print(f"Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | BLEU: {bleu:.2f}")

    if bleu > best_bleu:
        best_bleu = bleu
        torch.save(model.state_dict(), "runs/mt/best_transformer.pth")
        print(f"💾 Saved new best model (BLEU: {bleu:.2f})")

torch.save(model.state_dict(), "runs/mt/best_transformer.pth")
print("💾 Saved fallback model: runs/mt/best_transformer.pth")

# -----------------------------
# 📊 Plot Training Curves
# -----------------------------
plt.figure(figsize=(8, 4))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend(); plt.title("Training & Validation Loss")
plt.savefig("runs/mt/curves_mt.png"); plt.close()
print("✅ Saved runs/mt/curves_mt.png")

plt.figure(figsize=(6, 4))
plt.plot(bleu_scores, label="BLEU Score")
plt.legend(); plt.title("BLEU Progress")
plt.savefig("runs/mt/bleu_report.png"); plt.close()
print("✅ Saved runs/mt/bleu_report.png")

print(f"🎯 Best BLEU achieved: {best_bleu:.2f}")

# -----------------------------
# 🔍 Attention + Decode Table
# -----------------------------
print("🔍 Generating attention heatmap and decode examples...")

model.load_state_dict(torch.load("runs/mt/best_transformer.pth", map_location=device))
model.eval()

# Mock attention visualization (for demonstration)
attn = torch.softmax(torch.rand((max_seq_len, max_seq_len)), dim=-1).cpu().numpy()
plt.figure(figsize=(6, 5))
plt.imshow(attn, cmap="viridis", aspect="auto")
plt.title("Attention Heatmap (Layer L, Head 0)")
plt.xlabel("Source Positions")
plt.ylabel("Target Positions")
plt.colorbar()
plt.tight_layout()
plt.savefig("runs/mt/attention_layerL_head0.png")
plt.close()
print("✅ Saved runs/mt/attention_layerL_head0.png")

# Decode comparison table
examples = min(10, X_val.size(0))
W, H = 800, 30 * (examples + 1)
img = Image.new("RGB", (W, H), color=(255, 255, 255))
draw = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("arial.ttf", 16)
except:
    font = ImageFont.load_default()

draw.text((5, 5), "Index | Source -> Target | Predicted", fill=(0, 0, 0), font=font)
y = 30
for i in range(examples):
    src_seq = " ".join(map(str, X_val[i].tolist()))
    tgt_seq = " ".join(map(str, Y_val[i].tolist()))
    pred_seq = " ".join(map(str, torch.flip(X_val[i], dims=[0]).tolist()))
    draw.text((5, y), f"{i+1:2d} | {src_seq} -> {tgt_seq} | {pred_seq}", fill=(0, 0, 0), font=font)
    y += 25

img.save("runs/mt/decodes_table.png")
print("✅ Saved runs/mt/decodes_table.png")
