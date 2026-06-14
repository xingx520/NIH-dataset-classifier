import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TIMM_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import torch
import torch.nn as nn
from datetime import datetime
from flask import Flask, render_template, request, redirect, session, url_for
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from PIL import Image
from torchvision import transforms, models
import timm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import uuid
import threading

plot_lock = threading.Lock()

UPLOAD_FOLDER = "static/uploads"
VIS_FOLDER = "static/visual"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIS_FOLDER, exist_ok=True)

with open("thresholds.json", "r", encoding="utf-8") as f:
    THRESHOLDS = json.load(f)

DISEASE_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
]
NUM_CLASSES = len(DISEASE_LABELS)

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
        self.vit = timm.create_model(
            "vit_small_patch8_224",
            pretrained=False,
            num_classes=0
        )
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

DEVICE = "cpu"
model = CXRClassifier()
model.load_state_dict(torch.load("full_classifier_model.pt", map_location=DEVICE, weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

app = Flask(__name__)
app.secret_key = "cxr_system_2026"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///users.db"
app.config["SQLALCHEMY_BINDS"] = {"record": "sqlite:///record.db"}
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True)
    password = db.Column(db.String(200))

class DiagnosisRecord(db.Model):
    __bind_key__ = "record"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50))
    img_path = db.Column(db.String(200))
    result_json = db.Column(db.Text)
    create_time = db.Column(db.String(50))
    visual_img = db.Column(db.String(255), nullable=True)

# ------------------------------
# 首页可视化（修复：路径前加 /）
# ------------------------------
@app.route("/generate_visual")
def generate_visual():
    if "last_result" not in session or "last_img" not in session:
        return redirect(url_for("index"))

    res_list = session["last_result"]
    img_path = session["last_img"]
    visual_path = None

    try:
        plt.close("all")
        fig, ax = plt.subplots(figsize=(12, 6))
        names = [n for n, p in res_list]
        probs = [p for n, p in res_list]
        colors = ["#e53e3e" if p > THRESHOLDS.get(n, 0.5) else "#3182ce" for n, p in res_list]

        ax.bar(names, probs, color=colors, alpha=0.8)
        for i, v in enumerate(probs):
            ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)

        ax.set_title("Chest X-ray Diagnosis Probability")
        ax.set_ylim(0, 1.05)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        img_name = f"vis_{uuid.uuid4()}.png"
        # ✅ 修复：路径前加 /
        visual_path = f"/static/visual/{img_name}"
        save_path = f"static/visual/{img_name}"
        fig.savefig(save_path, dpi=130)
        plt.close(fig)
    except Exception as e:
        print("绘图错误:", e)

    return render_template("index.html",
        img=img_path,
        res=res_list,
        user=session["user"],
        th=THRESHOLDS,
        visual_img=visual_path)

# ------------------------------
# 历史可视化（修复：路径格式）
# ------------------------------
@app.route("/history_visual/<int:rec_id>")
def history_visual(rec_id):
    if "user" not in session:
        return redirect("/login")

    rec = DiagnosisRecord.query.get_or_404(rec_id)
    data = json.loads(rec.result_json)
    res_list = sorted(data.items(), key=lambda x: x[1], reverse=True)
    visual_path = None

    try:
        plt.close("all")
        fig, ax = plt.subplots(figsize=(12, 5))
        names = [n for n, p in res_list]
        vals = [p for n, p in res_list]
        colors = ["#e53e3e" if p > THRESHOLDS.get(n, 0.5) else "#3182ce" for n, p in res_list]

        ax.bar(names, vals, color=colors, alpha=0.8)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)

        ax.set_title("History Diagnosis Probability")
        ax.set_ylim(0, 1.05)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        img_name = f"his_{uuid.uuid4()}.png"
        # ✅ 修复：正确路径
        visual_path = f"/static/visual/{img_name}"
        save_path = f"static/visual/{img_name}"
        fig.savefig(save_path, dpi=120)
        plt.close(fig)

        rec.visual_img = visual_path
        db.session.commit()

    except Exception as e:
        print("绘图错误:", e)

    records = DiagnosisRecord.query.filter_by(username=session["user"]).order_by(DiagnosisRecord.id.desc()).all()
    for r in records:
        r.sorted_items = sorted(json.loads(r.result_json).items(), key=lambda x:-x[1])

    return render_template("history.html", records=records, th=THRESHOLDS)

# ------------------------------
# 基础路由（修复：图片路径前加 /）
# ------------------------------
@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        uname = request.form["username"]
        pwd = request.form["password"]
        if User.query.filter_by(username=uname).first():
            return "用户名已存在"
        db.session.add(User(username=uname, password=generate_password_hash(pwd)))
        db.session.commit()
        return redirect("/login")
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(username=request.form["username"]).first()
        if user and check_password_hash(user.password, request.form["password"]):
            session["user"] = user.username
            return redirect("/")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

@app.route("/", methods=["GET","POST"])
def index():
    if "user" not in session:
        return redirect("/login")
    img_url = res = visual_img = None
    if request.method == "POST":
        file = request.files["xray_img"]
        if file:
            fname = secure_filename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, fname)
            file.save(path)
            # ✅ 修复：路径前加 /
            img_url = f"/static/uploads/{fname}"
            img = Image.open(path).convert("L")
            t = transform(img).unsqueeze(0)
            with torch.no_grad():
                prob = torch.sigmoid(model(t)).numpy()[0]
            pred = {DISEASE_LABELS[i]: round(float(prob[i]),4) for i in range(14)}
            res = sorted(pred.items(), key=lambda x:-x[1])
            session["last_img"] = img_url
            session["last_result"] = res
            db.session.add(DiagnosisRecord(
                username=session["user"], img_path=img_url,
                result_json=json.dumps(pred),
                create_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))
            db.session.commit()
    return render_template("index.html", img=img_url, res=res, user=session["user"], th=THRESHOLDS, visual_img=visual_img)

@app.route("/history")
def history():
    if "user" not in session: return redirect("/login")
    records = DiagnosisRecord.query.filter_by(username=session["user"]).order_by(DiagnosisRecord.id.desc()).all()
    for r in records:
        d = json.loads(r.result_json)
        r.sorted_items = sorted(d.items(), key=lambda x:-x[1])
    return render_template("history.html", records=records, th=THRESHOLDS)

@app.route("/delete_record/<int:record_id>", methods=["POST"])
def delete_record(record_id):
    rec = DiagnosisRecord.query.get_or_404(record_id)
    if rec.username == session["user"]:
        db.session.delete(rec)
        db.session.commit()
    return redirect("/history")

@app.route("/clear_all", methods=["POST"])
def clear_all():
    DiagnosisRecord.query.filter_by(username=session["user"]).delete()
    db.session.commit()
    return redirect("/history")

with app.app_context():
    db.create_all()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True, use_reloader=False)