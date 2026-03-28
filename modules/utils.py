import torch
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device).float()
            outputs = model(imgs).view(-1)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
    return val_loss / len(loader)

def find_best_threshold(model, loader, device):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs).view(-1)
            probs = torch.sigmoid(outputs)
            y_prob.extend(probs.cpu().numpy())
            y_true.extend(labels.numpy())
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    best_idx = (tpr - fpr).argmax()
    return thresholds[best_idx]

def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs).view(-1)
            probs = torch.sigmoid(outputs)
            y_prob.extend(probs.cpu().numpy())
            y_pred.extend((probs > threshold).cpu().numpy())
            y_true.extend(labels.numpy())
    print(classification_report(y_true, y_pred))
    print("ROC-AUC:", roc_auc_score(y_true, y_prob))
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    print("PR-AUC:", pr_auc)
    plt.figure()
    plt.plot(recall, precision, label=f'PR curve (AUC={pr_auc:.2f})')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.show()

def plot_confusion_matrix(model, loader, device, threshold, title):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs).view(-1)
            probs = torch.sigmoid(outputs)
            preds = (probs > threshold).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{title} (threshold={threshold:.2f})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
    print("TN, FP, FN, TP:", cm.ravel())