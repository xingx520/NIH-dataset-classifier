import torch
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DISEASE_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
]
NUM_CLASSES = len(DISEASE_LABELS)

# 网络结构复刻
class DenseNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision import models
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
        import timm
        self.vit = timm.create_model("vit_small_patch8_224", pretrained=True, num_classes=0)
        self.out_dim = 384
    def forward(self, x):
        x = F.interpolate(x, (224,224), mode="bilinear", align_corners=False)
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
        w = self.attn(torch.cat([f1,f2],-1))
        return f1*w + f2*(1-w)

class SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = DenseNetEncoder()
        self.vit = ViTEncoder()
        self.fusion = AttentionFusion()
    def forward(self,x):
        return self.fusion(self.dense(x), self.vit(x))

class ClassifierHead(nn.Module):
    def __init__(self, embed_dim=256, num_classes=14):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embed_dim,embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim,num_classes)
        )
    def forward(self,x):
        return self.head(x)

class CXRClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SharedEncoder()
        self.classifier = ClassifierHead()
    def forward(self,x):
        return self.classifier(self.encoder(x))

# 图片预处理
predict_transform = transforms.Compose([
    transforms.Resize((512,512)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

# 加载模型
def load_model(weight_path="/home/lhj/cxr_diffusion/soft_engineer/full_classifier_model.pt"):
    model = CXRClassifier().to(DEVICE)
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    model.eval()
    return model

# 预测函数
def predict_image(model, img):
    img_tensor = predict_transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
    res = {DISEASE_LABELS[i]: round(float(probs[i]),4) for i in range(NUM_CLASSES)}
    return res