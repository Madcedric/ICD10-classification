# train_icd10_mlp_single.py
import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


EMB_FILES = [r"D:\projkts\iit\icd10Classification\embeddings_1.npy", r"D:\projkts\iit\icd10Classification\embeddings_2.npy"]
LABEL_FILES = [r"D:\projkts\iit\icd10Classification\icd_codes_1.txt", r"D:\projkts\iit\icd10Classification\icd_codes_2.txt"]
TEST_FILE = r"D:\projkts\iit\icd10Classification\test_data.npy"

EPOCHS = 50
BATCH_SIZE = 512    
LR = 1e-3
PATIENCE = 5
RANDOM_STATE = 42

#! Using the CUDA for quicker Training due to low spec and hardware compatibility

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

def load_labels_file(path):
    with open(path, "r", encoding="utf8") as f:
        lines = [line.strip() for line in f]
    return [[p.strip() for p in l.split(";") if p.strip()] for l in lines]

def load_all_data(emb_files, label_files):
    X_parts, y_parts = [], []
    for emb_f, lab_f in zip(emb_files, label_files):
        print(f"Loading {emb_f} {lab_f}")
        X_parts.append(np.load(emb_f))
        y_parts.extend(load_labels_file(lab_f))
    X = np.vstack(X_parts).astype(np.float32)
    return X, y_parts


X, y_lists = load_all_data(EMB_FILES, LABEL_FILES)
print("Feature shape:", X.shape)

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(y_lists)
joblib.dump(mlb, "mlb_classes.joblib")

n_classes = Y.shape[1]
print("Total samples:", X.shape[0], "Classes:", n_classes)

# Train/Val Split

X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.1, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "Val:", X_val.shape)


class ICDDataset(torch.utils.data.Dataset):
    def _init_(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
    def _len_(self): return len(self.X)
    def _getitem_(self, idx): return self.X[idx], self.Y[idx]

train_loader = torch.utils.data.DataLoader(ICDDataset(X_train, Y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader = torch.utils.data.DataLoader(ICDDataset(X_val, Y_val), batch_size=BATCH_SIZE)

#MLP Model

class MLPICD(nn.Module):
    def _init_(self, input_dim, output_dim):
        super()._init_()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim)
        )
    def forward(self, x):
        return self.net(x)

model = MLPICD(X.shape[1], n_classes).to(device)
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
criterion = nn.BCEWithLogitsLoss()


# Training

best_f1, patience_counter = 0, 0
best_state = None

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    preds_list, true_list = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = torch.sigmoid(logits).cpu().numpy()
            preds_list.append(preds)
            true_list.append(yb.numpy())
    val_preds = np.vstack(preds_list)
    val_true = np.vstack(true_list)

    val_bin = (val_preds >= 0.5).astype(int)
    f1 = f1_score(val_true, val_bin, average="micro", zero_division=0)
    scheduler.step(f1)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f} - Val Micro-F1: {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        patience_counter = 0
        best_state = model.state_dict()
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

# Load best model
model.load_state_dict(best_state)


# Threshold Scaling

print("\nOptimizing global threshold scaling...")
logits = np.clip(val_preds, 1e-6, 1-1e-6)
logits = np.log(logits / (1 - logits))
best_scale, best_f1 = 1.0, 0
for s in np.linspace(0.2, 2.0, 50):
    scaled = 1 / (1 + np.exp(-logits * s))
    val_bin = (scaled >= 0.5).astype(int)
    f1_s = f1_score(Y_val, val_bin, average="micro", zero_division=0)
    if f1_s > best_f1:
        best_f1, best_scale = f1_s, s
print(f"Best scale: {best_scale:.3f} -> F1: {best_f1:.4f}")


# Predict test set

print("\nPredicting test set...")
X_test = np.load(TEST_FILE).astype(np.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

model.eval()
with torch.no_grad():
    logits = model(X_test_tensor)
    test_probs = torch.sigmoid(logits * best_scale).cpu().numpy()

test_preds = (test_probs >= 0.5).astype(int)
top1_idx = np.argmax(test_probs, axis=1)
for i in range(test_preds.shape[0]):
    if test_preds[i].sum() == 0:
        test_preds[i, top1_idx[i]] = 1

mlb = joblib.load("mlb_classes.joblib")
pred_strings = [";".join(mlb.classes_[row.astype(bool)]) for row in test_preds]

submission = pd.DataFrame({"id": np.arange(len(pred_strings)), "labels": pred_strings})
submission.to_csv("trail_submission.csv", index=False)
print("File Saved succesfully as trail_submission.csv")