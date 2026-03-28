# main.py (modular final)
import random
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader, WeightedRandomSampler
from modules.dataset import FundusDataset, train_tf, val_tf
from modules.model import get_model
from modules.utils import evaluate, plot_confusion_matrix, find_best_threshold, validate
from modules.train import train_model
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# ===============================
# 0. SEED (deterministik)
# ===============================
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ===============================
# 1. DEVICE
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# 2. LOAD & CLEAN DATA
# ===============================
df = pd.read_csv("data/Labels.csv")
if 'Unnamed: 4' in df.columns:
    df = df.drop(columns=['Unnamed: 4'])
df['Label_enc'] = df['Label'].map({'GON-':0, 'GON+':1})

# ===============================
# 3. TRAIN-VAL-TEST SPLIT (BY PATIENT)
# ===============================
patients = df['Patient'].unique()
train_pat, temp_pat = train_test_split(patients, test_size=0.3, random_state=seed)
val_pat, test_pat = train_test_split(temp_pat, test_size=0.5, random_state=seed)

train_df = df[df['Patient'].isin(train_pat)]
val_df   = df[df['Patient'].isin(val_pat)]
test_df  = df[df['Patient'].isin(test_pat)]

# ===============================
# 4. DATASET & DATALOADER
# ===============================
train_dataset = FundusDataset(train_df, "data/Images", transform=train_tf)
val_dataset   = FundusDataset(val_df, "data/Images", transform=val_tf)
test_dataset  = FundusDataset(test_df, "data/Images", transform=val_tf)

# Weighted sampler untuk imbalance
class_counts = train_df["Label_enc"].value_counts()
weight_0 = 1.0 / class_counts[0]
weight_1 = 1.0 / class_counts[1]
sample_weights = train_df["Label_enc"].map({0:weight_0, 1:weight_1}).values
sampler = WeightedRandomSampler(torch.DoubleTensor(sample_weights), len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)
val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=16, shuffle=False)

# ===============================
# 5. MODEL
# ===============================
model = get_model(device)

# ===============================
# 6. TRAINING SETUP
# ===============================
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

# ===============================
# 7. TRAIN MODEL
# ===============================
# Note: train_model hanya handle loop, scheduler dipanggil di sini setiap epoch
best_val_loss = float('inf')
best_model_wts = None
counter = 0
EPOCHS = 50
PATIENCE = 7

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device).float()
        outputs = model(imgs).view(-1)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    val_loss = validate(model, val_loader, criterion, device)
    scheduler.step(val_loss)  # penting biar learning rate sama persis seperti kode awal

    print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_wts = model.state_dict()
        counter = 0
    else:
        counter += 1
        if counter >= PATIENCE:
            print(f"Early stopping di epoch {epoch+1}")
            break

model.load_state_dict(best_model_wts)
print("Best Val Loss:", best_val_loss)

# ===============================
# 8. FIND BEST THRESHOLD
# ===============================
best_th = find_best_threshold(model, val_loader, device)
print("Best Threshold:", best_th)

# ===============================
# 9. EVALUATION
# ===============================
print("\n=== VALIDATION ===")
evaluate(model, val_loader, device, best_th)
plot_confusion_matrix(model, val_loader, device, best_th, "Validation")

print("\n=== TEST ===")
evaluate(model, test_loader, device, best_th)
plot_confusion_matrix(model, test_loader, device, best_th, "Test")

# ===============================
# 10. SAVE MODEL
# ===============================
torch.save(model.state_dict(), "outputs/model_gon.pth")
print("Model saved!")