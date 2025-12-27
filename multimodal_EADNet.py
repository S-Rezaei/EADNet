
import os
import random
import math
import time
import gc
from typing import List, Tuple, Optional
import cv2

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import timm
from torchvision import transforms

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_fscore_support
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split

from xgboost import XGBClassifier

# -------------------------
# Config 
# -------------------------
IMG_SIZE = (256, 256)             # resize MRIs to this
BATCH_SIZE = 16
EPOCHS = 35
LEARNING_RATE = 1e-4
SEED = 42
NUM_CLASSES = 3

# Attention mode: "MM_BA" (cross bi-attn), "MM_SA" (self-attn), "MM_SA_BA", or "None"
ATTENTION_MODE = "MM_SA_BA"
root = "D:\\fusion\\fagatMRI"

ROOT = root
new_csv = os.path.join(ROOT,'results_new.csv')
TRAIN_CSV = os.path.join(ROOT, "MRIswithMissedClinical_train.csv")
TEST_CSV = os.path.join(ROOT, "MRIswithMissedClinical_test.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CHECKPOINT = "best_multimodal_torch.pth"
EARLY_STOPPING_PATIENCE = 50

# Per-backbone output dims 
OUT_FEAT_DIM_EFF = 128
OUT_FEAT_DIM_VIT = 128
OUT_FEAT_DIM_DIL = 128


def set_seed(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

def infer_label_column(df: pd.DataFrame) -> str:
    
    if 'label' in df.columns:
        return 'label'
    if 'AD' in df.columns:
        return 'AD'
    
    return df.columns[-1]

def infer_clinical_columns(df: pd.DataFrame, label_col: str) -> List[str]:
    """Return list of clinical columns (exclude image path and label-like columns)."""
    exclude = set([label_col, 'img_path', 'file_name', 'filename', 'image', 'path'])
    candidates = [c for c in df.columns if c not in exclude]
    return candidates

def load_and_preprocess_image_pil(path: str, img_size=IMG_SIZE) -> np.ndarray:
    img = Image.open(path).convert('RGB')
    img = img.resize(img_size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr

# -------------------------
# XGBoost clinical training
# -------------------------
def train_xgb_on_clinical(train_df: pd.DataFrame, clinical_cols: List[str], label_col: str) -> Tuple[XGBClassifier, np.ndarray, np.ndarray]:
    """
    Train XGBoost classifier on rows with clinical data present.
    Returns trained model, probability array for all rows (NaN for missing), and boolean mask array.
    """
    if len(clinical_cols) == 0:
        raise ValueError("No clinical columns inferred. Check dataframe columns.")
    non_missing_mask = train_df[clinical_cols].notna().all(axis=1).values
    X_train_clin = train_df.loc[non_missing_mask, clinical_cols].values
    y_train_clin = train_df.loc[non_missing_mask, label_col].values
    print(f"[XGBoost] Training on {X_train_clin.shape[0]} rows with clinical data.")
    if X_train_clin.shape[0] == 0:
        raise ValueError("No rows with clinical data to train XGBoost on. Check your CSVs or clinical columns.")

    xgb = XGBClassifier(use_label_encoder=False, num_class=NUM_CLASSES, eval_metric='mlogloss', random_state=SEED, n_jobs=4)
    xgb.fit(X_train_clin, y_train_clin)

    probs = np.full((train_df.shape[0], NUM_CLASSES), np.nan, dtype=np.float32)
    present_idx = np.where(non_missing_mask)[0]
    if present_idx.size > 0:
        probs[present_idx] = xgb.predict_proba(train_df.loc[non_missing_mask, clinical_cols].values)
    return xgb, probs, non_missing_mask

class MissingClinicalEmbedding(nn.Module):
    """
    Replace clinical_proba input with projection when present else use a trainable vector.
    clinical_input: (batch, n_probs)
    mask: (batch,1) - 1 if present else 0
    returns (batch, output_dim)
    """
    def __init__(self, n_probs:int, output_dim:int=64):
        super().__init__()
        self.output_dim = output_dim
        self.proj = nn.Sequential(
            nn.Linear(n_probs, output_dim),
            nn.ReLU()
        )
        # trainable missing vector
        self.missing_vector = nn.Parameter(torch.randn(1, output_dim) * 0.1)

    def forward(self, clinical_proba: torch.Tensor, mask: torch.Tensor):
        # clinical_proba may contain NaNs: replace with zeros for projection
        clinical_clean = torch.where(torch.isnan(clinical_proba), torch.zeros_like(clinical_proba), clinical_proba)
        projected = self.proj(clinical_clean)  # (B, output_dim)
        mask = mask.view(-1, 1).to(projected.dtype)
        # mask values should be 1.0 or 0.0
        out = mask * projected + (1.0 - mask) * self.missing_vector
        return out

class CrossSelfAttentionFusion(nn.Module):
    """
    Implements cross-modal attention and self-attention fusion operations.
    Modes supported: "MM_BA", "MM_SA", "MM_SA_BA", "None"
    """
    def __init__(self, img_dim:int, clin_dim:int, attn_dim:int=64, num_heads:int=4, mode:str="MM_SA_BA"):
        super().__init__()
        self.mode = mode
        self.attn_dim = attn_dim
        self.num_heads = num_heads

        # projectors to same attention dimension
        self.proj_img = nn.Linear(img_dim, attn_dim) if img_dim != attn_dim else nn.Identity()
        self.proj_clin = nn.Linear(clin_dim, attn_dim) if clin_dim != attn_dim else nn.Identity()

        # MultiheadAttention (batch_first=True for (B,L,E))
        self.mha = nn.MultiheadAttention(embed_dim=attn_dim, num_heads=num_heads, batch_first=True)

    def single_self_attn(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D) -> (B,1,D)
        x_seq = x.unsqueeze(1)
        attn_out, _ = self.mha(x_seq, x_seq, x_seq)
        return attn_out.squeeze(1)

    def cross_attn_pair(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        # Cross attention: query attends to key/value
        q_seq = q_in.unsqueeze(1)
        kv_seq = kv_in.unsqueeze(1)
        out, _ = self.mha(q_seq, kv_seq, kv_seq)
        return out.squeeze(1)

    def forward(self, img_feat: torch.Tensor, clin_feat: torch.Tensor):
        """
        img_feat: (B, img_dim)
        clin_feat: (B, clin_dim)
        returns concatenated fused vector depending on mode
        """
        img_proj = self.proj_img(img_feat)   # (B, attn_dim)
        clin_proj = self.proj_clin(clin_feat)  # (B, attn_dim)

        if self.mode == "MM_BA":
            vt_att = self.cross_attn_pair(img_proj, clin_proj)
            av_att = self.cross_attn_pair(clin_proj, img_proj)
            merged = torch.cat([vt_att, av_att, img_feat, clin_feat], dim=1)
            return merged

        elif self.mode == "MM_SA":
            vv_att = self.single_self_attn(img_proj)
            tt_att = self.single_self_attn(clin_proj)
            merged = torch.cat([vv_att, tt_att, img_feat, clin_feat], dim=1)
            return merged

        elif self.mode == "MM_SA_BA":
            vv_att = self.single_self_attn(img_proj)
            tt_att = self.single_self_attn(clin_proj)
            vt_att = self.cross_attn_pair(vv_att, tt_att)
            av_att = self.cross_attn_pair(tt_att, vv_att)
            merged = torch.cat([vt_att, av_att, vv_att, tt_att, img_feat, clin_feat], dim=1)
            return merged

        elif self.mode == "None":
            return torch.cat([img_feat, clin_feat], dim=1)

        else:
            raise ValueError(f"Unsupported attention mode: {self.mode}")

# -------------------------
# Backbone builders
# -------------------------
def build_timm_backbone(model_name: str, pretrained=True, out_dim:int=128):
    """
    Returns a torch.nn.Module that maps img tensor (B,3,H,W) to (B, out_dim)
    using timm model + global pooling + linear projection.
    """
    # create model with num_classes=0 to get feature extractor backbone
    try:
        base = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg')
    except Exception as e:
        # fallback to a common model if requested name not available
        print(f"[build_timm_backbone] Warning: couldn't create '{model_name}', falling back to 'resnet50'. Exception: {e}")
        base = timm.create_model('resnet50', pretrained=pretrained, num_classes=0, global_pool='avg')

    
    if hasattr(base, 'num_features') and base.num_features:
        feat_dim = base.num_features
    elif hasattr(base, 'num_features'):
        feat_dim = base.num_features
    elif hasattr(base, 'num_features',):
        feat_dim = getattr(base, 'num_features', 1024)
    else:
        
        feat_dim = getattr(base, 'fc', None)
        if isinstance(feat_dim, nn.Linear):
            feat_dim = feat_dim.in_features
        else:
            feat_dim = getattr(base, 'num_classes', 1024)

    head = nn.Sequential(
        base,
        nn.Linear(feat_dim, 256),
        nn.ReLU(),
        nn.Dropout(0.4),#0.3
        nn.Linear(256, out_dim),
        nn.ReLU()
    )
    return head

def build_dilated_cnn_backbone(img_size, out_dim=128):
    class DilatedCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, padding=1, dilation=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, padding=2, dilation=2),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, kernel_size=3, padding=4, dilation=4),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1,1)),
                nn.Flatten(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(128, out_dim),
                nn.ReLU()
            )
        def forward(self, x):
            return self.net(x)
    return DilatedCNN()

class MRIClinicalDataset(Dataset):
    def __init__(self,img_dir, df: pd.DataFrame, clinical_cols: List[str], xgb_probs: np.ndarray, clinical_present_mask: np.ndarray, img_size=IMG_SIZE, transforms=None, label_col:str='AD'):
        """
        df: dataframe with 'img_path' or 'file_name' column & label column.
        xgb_probs: (N, NUM_CLASSES) with NaN rows for missing clinical
        clinical_present_mask: boolean array length N
        """
        self.df = df.reset_index(drop=True)

        self.img_dir = img_dir
        self.labels = df[label_col].astype(int).values
        self.xgb_probs = xgb_probs
        self.clin_mask = clinical_present_mask.astype(np.float32)
        self.clinical_cols = clinical_cols
        self.img_size = img_size
        self.transforms = transforms_basic(img_size)
        self.num_samples = len(df)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.img_dir, row['file_name'])
        # read with cv2 (BGR) -> convert to RGB
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.transforms(image)  # tensor (3,H,W)
        probs = self.xgb_probs[idx] if self.xgb_probs is not None else np.full((NUM_CLASSES,), np.nan, dtype=np.float32)
        mask = np.array([1.0], dtype=np.float32) if self.clin_mask[idx] else np.array([0.0], dtype=np.float32)
        label = np.int64(self.labels[idx])
        # convert probs to float32 tensor, keep NaNs where missing
        probs_tensor = torch.from_numpy(np.array(probs, dtype=np.float32))
        mask_tensor = torch.from_numpy(mask.astype(np.float32))
        return image, probs_tensor, mask_tensor, label

def transforms_basic(img_size):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((img_size[0], img_size[1])),
    ])

class MultimodalModel(nn.Module):
    def __init__(self, img_shape=(3,256,256), clinical_prob_dim=NUM_CLASSES, attention_mode="MM_SA_BA"):
        super().__init__()
        self.attention_mode = attention_mode

        
        try:
            self.eff_backbone = build_timm_backbone('tf_efficientnet_b5_ns', pretrained=True, out_dim=OUT_FEAT_DIM_EFF)
        except Exception:
            self.eff_backbone = build_timm_backbone('efficientnet_b5', pretrained=True, out_dim=OUT_FEAT_DIM_EFF)

        try:
            self.vit_backbone = build_timm_backbone('vit_betwixt_patch16_reg4_gap_256.sbb_in1k', pretrained=True, out_dim=OUT_FEAT_DIM_VIT)
        except Exception:
            self.vit_backbone = build_timm_backbone('deit_base_patch16_224', pretrained=True, out_dim=OUT_FEAT_DIM_VIT)

        self.dilated_backbone = build_dilated_cnn_backbone(img_shape[1:], out_dim=OUT_FEAT_DIM_DIL)

        self.clinical_embed = MissingClinicalEmbedding(n_probs=clinical_prob_dim, output_dim=64)

        self.img_feat_dim = OUT_FEAT_DIM_EFF + OUT_FEAT_DIM_VIT + OUT_FEAT_DIM_DIL
        self.clin_dim = 64

        self.fusion = CrossSelfAttentionFusion(img_dim=self.img_feat_dim, clin_dim=self.clin_dim, attn_dim=64, num_heads=4, mode=attention_mode)

        if attention_mode == "MM_BA":
            fused_dim = 64 + 64 + self.img_feat_dim + self.clin_dim  # vt_att + av_att + img_feat + clin_feat
        elif attention_mode == "MM_SA":
            fused_dim = 64 + 64 + self.img_feat_dim + self.clin_dim  # vv_att + tt_att + ...
        elif attention_mode == "MM_SA_BA":
            fused_dim = 64 + 64 + 64 + 64 + self.img_feat_dim + self.clin_dim  # vt + av + vv + tt + img + clin
        elif attention_mode == "None":
            fused_dim = self.img_feat_dim + self.clin_dim
        else:
            raise ValueError("Unsupported attention mode")

        self.head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),#0.4
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_CLASSES)
        )

    def forward(self, img, clinical_proba, clin_mask):
        # img: (B,3,H,W)
        # pass through three backbones
        eff_feat = self.eff_backbone(img)    # (B, OUT_FEAT_DIM_EFF)
        vit_feat = self.vit_backbone(img)    # (B, OUT_FEAT_DIM_VIT)
        dil_feat = self.dilated_backbone(img)  # (B, OUT_FEAT_DIM_DIL)

        # concatenate MRI embeddings
        img_feat = torch.cat([eff_feat, vit_feat, dil_feat], dim=1)  # (B, img_feat_dim)

        clin_feat = self.clinical_embed(clinical_proba, clin_mask)  # (B, clin_dim)
        fused = self.fusion(img_feat, clin_feat)  # (B, fused_dim)
        logits = self.head(fused)
        return logits

def compute_metrics_and_plots(y_true, y_probs, out_prefix="run"):
    y_true = np.array(y_true)
    y_probs = np.array(y_probs)
    y_pred = np.argmax(y_probs, axis=1)

    print("Classification report:")
    print(classification_report(y_true, y_pred, digits=4))

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    specificity = []
    sensitivity = []
    for i in range(NUM_CLASSES):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = cm.sum() - (TP + FP + FN)
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        sensitivity.append(sens)
        specificity.append(spec)
    print("Sensitivity (per class):", sensitivity)
    print("Specificity (per class):", specificity)

    # ROC AUC per-class
    y_bin = label_binarize(y_true, classes=np.arange(NUM_CLASSES))
    aucs = {}
    for i in range(NUM_CLASSES):
        if np.unique(y_bin[:, i]).size == 1:
            aucs[i] = np.nan
        else:
            aucs[i] = roc_auc_score(y_bin[:, i], y_probs[:, i])
    valid_aucs = [v for v in aucs.values() if not np.isnan(v)]
    macro_auc = np.mean(valid_aucs) if valid_aucs else np.nan
    print("ROC AUC per class:", aucs)
    print("ROC AUC macro:", macro_auc)

    # ROC Curves
    plt.figure(figsize=(8,6))
    for i in range(NUM_CLASSES):
        if np.unique(y_bin[:, i]).size == 1:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        plt.plot(fpr, tpr, lw=2, label=f"Class {i} (AUC = {aucs[i]:.3f})")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(f"{out_prefix}_roc_28Mehr_gray_12aban.png")
    plt.close()

    rep = precision_recall_fscore_support(y_true, y_pred)
    rep = np.array(rep).T
    avg = np.mean(rep, axis=0)
    avg[-1] = np.sum(rep[:, -1])
    rep = np.vstack([rep, avg])
    xticks = ['precision', 'recall', 'f1-score', 'support']
    yticks = [f"Class {i}" for i in range(NUM_CLASSES)] + ['avg']
    plt.figure(figsize=(6,6))
    sns.heatmap(rep, annot=True, cbar=False, xticklabels=xticks, yticklabels=yticks, cmap="Blues")
    plt.savefig(f"{out_prefix}_classification_report_heatmap.png")
    plt.close()

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0
    for imgs, clin_probas, clin_masks, labels in dataloader:
        imgs = imgs.to(device)
        clin_probas = clin_probas.to(device)
        clin_masks = clin_masks.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs, clin_probas, clin_masks)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = torch.argmax(logits, dim=1)
        total += imgs.size(0)
        correct += (preds == labels).sum().item()
    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for imgs, clin_probas, clin_masks, labels in dataloader:
            imgs = imgs.to(device)
            clin_probas = clin_probas.to(device)
            clin_masks = clin_masks.to(device)
            labels = labels.to(device)

            logits = model(imgs, clin_probas, clin_masks)
            loss = criterion(logits, labels)

            running_loss += loss.item() * imgs.size(0)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())
            preds = np.argmax(probs, axis=1)
            total += imgs.size(0)
            correct += (preds == labels.cpu().numpy()).sum().item()
    avg_loss = running_loss / total
    acc = correct / total
    all_probs = np.vstack(all_probs)
    all_labels = np.concatenate(all_labels)
    return avg_loss, acc, all_labels, all_probs

def main():
    print("Device:", DEVICE)
    # read CSVs
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    label_col = infer_label_column(train_df)
    print("Using label column:", label_col)
    clinical_cols = infer_clinical_columns(train_df, label_col)
    print("Clinical columns inferred:", clinical_cols)

    # train XGBoost
    xgb_model, train_probs, train_present_mask = train_xgb_on_clinical(train_df, clinical_cols, label_col=label_col)

    # test probs for rows with clinical
    test_non_missing_mask = test_df[clinical_cols].notna().all(axis=1).values
    test_probs = np.full((len(test_df), NUM_CLASSES), np.nan, dtype=np.float32)
    if test_non_missing_mask.sum() > 0:
        test_probs[test_non_missing_mask] = xgb_model.predict_proba(test_df.loc[test_non_missing_mask, clinical_cols].values)

    img_shape = (3, IMG_SIZE[0], IMG_SIZE[1])
    train_ds = MRIClinicalDataset(os.path.join(root, "train_2_round_missingClinical"),train_df, clinical_cols, train_probs, train_present_mask, img_size=IMG_SIZE, label_col=label_col)
    test_ds = MRIClinicalDataset(os.path.join(root, "test_2_round_missingClinical"),test_df, clinical_cols, test_probs, test_non_missing_mask, img_size=IMG_SIZE, label_col=label_col)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = MultimodalModel(img_shape=img_shape, clinical_prob_dim=NUM_CLASSES, attention_mode=ATTENTION_MODE)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = -1.0
    epochs_no_improve = 0
    history = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}

    for epoch in range(1, EPOCHS+1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc, _, _ = validate(model, test_loader, criterion, DEVICE)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch}/{EPOCHS} - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f} | val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f} | time: {time.time()-t0:.1f}s")

        # checkpoint & early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'epoch': epoch}, MODEL_CHECKPOINT)
            print(f"  Saved best model (val_acc: {val_acc:.4f}) -> {MODEL_CHECKPOINT}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after {epoch} epochs (no improvement in {EARLY_STOPPING_PATIENCE} epochs).")
                break

    # load best and evaluate fully on test set
    print("Loading best model for final evaluation...")
    ckpt = torch.load(MODEL_CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    all_probs = []
    all_labels = []
    with torch.no_grad():
        for imgs, clin_probas, clin_masks, labels in test_loader:
            imgs = imgs.to(DEVICE)
            clin_probas = clin_probas.to(DEVICE)
            clin_masks = clin_masks.to(DEVICE)
            logits = model(imgs, clin_probas, clin_masks)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    all_probs = np.vstack(all_probs)
    all_labels = np.concatenate(all_labels)

    compute_metrics_and_plots(all_labels, all_probs, out_prefix="final_test_torch")

    # save training curves
    plt.figure(); plt.plot(history['train_acc'], label='train_acc'); plt.plot(history['val_acc'], label='val_acc'); plt.legend(); plt.title('Accuracy'); plt.savefig('training_accuracy_torch.png'); plt.close()
    plt.figure(); plt.plot(history['train_loss'], label='train_loss'); plt.plot(history['val_loss'], label='val_loss'); plt.legend(); plt.title('Loss'); plt.savefig('training_loss_torch.png'); plt.close()

    # cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
