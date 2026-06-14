import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, models
import timm
import numpy as np
from datasets import load_from_disk
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

# =========================================================
# Config
# =========================================================

DATA_A = "/home/lhj/cxr_diffusion/data/NIH_A_patient"
DATA_B = "/home/lhj/cxr_diffusion/data/NIH_B_patient"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 8
EPOCHS = 10
LR = 1e-4
NUM_WORKERS = 4

SAVE_PATH = "/home/lhj/cxr_diffusion/shared_encoder.pt"
MODEL_SAVE_PATH = "/home/lhj/cxr_diffusion/soft_engineer/full_classifier_model.pt"  # 完整模型保存

# =========================================================
# Labels (14 diseases)
# =========================================================

DISEASE_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
]

label2id = {l: i for i, l in enumerate(DISEASE_LABELS)}
NUM_CLASSES = len(DISEASE_LABELS)

# =========================================================
# Transform
# =========================================================

train_tf = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

# =========================================================
# Dataset
# =========================================================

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
            if l == "No Finding":
                continue
            if l in label2id:
                label_vec[label2id[l]] = 1.0

        return img, torch.tensor(label_vec)

# =========================================================
# Asymmetric Loss
# =========================================================

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_pos=1, gamma_neg=4):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        pos_loss = -targets * torch.log(p + 1e-8) * ((1 - p) ** self.gamma_pos)
        neg_loss = -(1 - targets) * torch.log(1 - p + 1e-8) * (p ** self.gamma_neg)
        return (pos_loss + neg_loss).mean()

# =========================================================
# Dense Encoder
# =========================================================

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

# =========================================================
# ViT Encoder
# =========================================================

class ViTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch8_224", pretrained=True, num_classes=0)
        self.out_dim = 384

    def forward(self, x):
        x = nn.functional.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        return self.vit(x)

# =========================================================
# Attention Fusion
# =========================================================

class AttentionFusion(nn.Module):
    def __init__(self, dim1=1024, dim2=384, embed_dim=256):
        super().__init__()
        self.proj1 = nn.Linear(dim1, embed_dim)
        self.proj2 = nn.Linear(dim2, embed_dim)
        self.attn = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.Sigmoid())

    def forward(self, f1, f2):
        f1 = self.proj1(f1)
        f2 = self.proj2(f2)
        concat = torch.cat([f1, f2], dim=-1)
        w = self.attn(concat)
        return f1 * w + f2 * (1 - w)

# =========================================================
# Shared Encoder (特征提取，无分类层)
# =========================================================

class SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = DenseNetEncoder()
        self.vit = ViTEncoder()
        self.fusion = AttentionFusion()

    def forward(self, x):
        f1 = self.dense(x)
        f2 = self.vit(x)
        emb = self.fusion(f1, f2)
        return emb

# =========================================================
# ✅ 新增：独立分类头模块（符合软件工程规范）
# =========================================================

class ClassifierHead(nn.Module):
    def __init__(self, embed_dim=256, num_classes=14):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        return self.head(x)

# =========================================================
# ✅ 最终完整分类模型 = 编码器 + 独立分类头
# =========================================================

class CXRClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SharedEncoder()
        self.classifier = ClassifierHead(embed_dim=256, num_classes=NUM_CLASSES)

    def forward(self, x):
        feat = self.encoder(x)
        out = self.classifier(feat)
        return out

# =========================================================
# Train
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for imgs, labels in tqdm(loader):
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# =========================================================
# Main
# =========================================================

def main():
    print("Loading datasets...")
    dsA = load_from_disk(DATA_A)
    dsB = load_from_disk(DATA_B)

    trainA = CXRDataset(dsA["train"], train_tf)
    trainB = CXRDataset(dsB["train"], train_tf)
    train_dataset = ConcatDataset([trainA, trainB])

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    # ✅ 使用完整分类模型
    model = CXRClassifier().to(DEVICE)
    criterion = AsymmetricLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    print("Training full classification model...")

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, criterion)
        print(f"Epoch {epoch+1:2d} | Loss: {loss:.4f}")

    # 保存特征编码器
    torch.save({
        "dense": model.encoder.dense.state_dict(),
        "vit": model.encoder.vit.state_dict(),
        "fusion": model.encoder.fusion.state_dict()
    }, SAVE_PATH)

    # ✅ 保存完整分类模型（可直接用于医疗平台预测）
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print("Shared encoder saved to:", SAVE_PATH)
    print("Full classifier model saved to:", MODEL_SAVE_PATH)

if __name__ == "__main__":
    main()