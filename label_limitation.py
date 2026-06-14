# ============================================================
# calibrate_thresholds.py
# 仅搜索最优阈值，不训练模型
# 输出：thresholds.json（用于网页标红）
# ============================================================

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
import timm
from datasets import load_from_disk
from sklearn.metrics import f1_score
from tqdm import tqdm
import torch.nn as nn
# ----------------------
# 配置（直接使用你训练好的模型）
# ----------------------
DATA_A = "NIH_A_patient"
DATA_B = "NIH_B_patient"

BEST_MODEL_PATH = "/home/lhj/cxr_diffusion/full_classifier_model.pt"  # 最优模型
THRESH_SAVE_PATH = "/home/lhj/cxr_diffusion/soft_engineer/thresholds.json"  # 输出阈值
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
NUM_WORKERS = 4
VAL_SPLIT = 0.15

# ----------------------
# 疾病标签（必须和模型一致）
# ----------------------
DISEASE_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
]
NUM_CLASSES = len(DISEASE_LABELS)
label2id = {l: i for i, l in enumerate(DISEASE_LABELS)}

# ----------------------
# 验证集预处理
# ----------------------
val_tf = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

# ----------------------
# 数据集（和训练一致）
# ----------------------
class CXRDataset(Dataset):
    def __init__(self, hf_dataset, transform=None):
        self.ds = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["image"]
        if self.transform:
            img = self.transform(img)

        label_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        for l in item["label"]:
            if l == "No Finding": continue
            if l in label2id:
                label_vec[label2id[l]] = 1.0
        return img, torch.tensor(label_vec)

# ----------------------
# 模型结构（必须和训练完全一样）
# ----------------------
class DenseNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        model = models.densenet121(weights="IMAGENET1K_V1")
        self.features = model.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = 1024
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return x.flatten(1)

class ViTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch8_224", pretrained=True, num_classes=0)
        self.out_dim = 384
    def forward(self, x):
        x = nn.functional.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        return self.vit(x)

class AttentionFusion(nn.Module):
    def __init__(self, dim1=1024, dim2=384, embed_dim=256):
        super().__init__()
        self.proj1 = nn.Linear(dim1, embed_dim)
        self.proj2 = nn.Linear(dim2, embed_dim)
        self.attn = nn.Sequential(nn.Linear(embed_dim*2, embed_dim), nn.Sigmoid())
    def forward(self, f1, f2):
        f1 = self.proj1(f1)
        f2 = self.proj2(f2)
        w = self.attn(torch.cat([f1,f2], dim=-1))
        return f1*w + f2*(1-w)

class SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = DenseNetEncoder()
        self.vit = ViTEncoder()
        self.fusion = AttentionFusion()
    def forward(self, x):
        return self.fusion(self.dense(x), self.vit(x))

class ClassifierHead(nn.Module):
    def __init__(self, embed_dim=256, num_classes=14):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(embed_dim, num_classes)
        )
    def forward(self, x):
        return self.head(x)

class CXRClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SharedEncoder()
        self.classifier = ClassifierHead(num_classes=NUM_CLASSES)
    def forward(self, x):
        return self.classifier(self.encoder(x))

# ----------------------
# 主函数：只加载模型 + 推理 + 搜阈值
# ----------------------
def main():
    # 1. 加载验证集
    print("Loading validation data...")
    dsA = load_from_disk(DATA_A)
    dsB = load_from_disk(DATA_B)
    full_ds = CXRDataset(dsA["train"], val_tf) + CXRDataset(dsB["train"], val_tf)

    val_len = int(len(full_ds) * VAL_SPLIT)
    train_len = len(full_ds) - val_len
    _, val_ds = random_split(full_ds, [train_len, val_len])

    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # 2. 加载训练好的模型
    print("Loading best model...")
    model = CXRClassifier().to(DEVICE)
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
    model.eval()

    # 3. 推理收集概率
    print("Collecting predictions...")
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for imgs, labels in tqdm(val_loader):
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # 4. 搜索每个疾病最优阈值（最大化F1）
    print("Searching optimal thresholds...")
    thresholds = {}
    for c, name in enumerate(DISEASE_LABELS):
        best_f1 = -1
        best_t = 0.5
        for t in np.linspace(0.01, 0.99, 99):
            pred = (all_probs[:, c] > t).astype(int)
            f1 = f1_score(all_targets[:, c], pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = round(float(t), 2)
        thresholds[name] = best_t
        print(f"{name:20s} | threshold={best_t:.2f} | F1={best_f1:.3f}")

    # 5. 保存为 JSON（给网页标红用）
    with open(THRESH_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=4)

    print(f"\n✅ Thresholds saved to: {THRESH_SAVE_PATH}")

if __name__ == "__main__":
    main()