"""
Flask Web 部署 — NWPU 遥感场景分类

启动方式：
    python app.py          # 默认 http://localhost:5000
    python app.py --port 8080  # 自定义端口
"""
import os
import sys
import time
import json
import argparse

import torch
from PIL import Image
from torchvision import transforms
from flask import Flask, request, jsonify, render_template, send_from_directory

# ── 项目路径 ─────────────────────────────────────────────────
_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJ_ROOT)

# ── 命令行参数 ──────────────────────────────────────────────
parser = argparse.ArgumentParser(description="NWPU-RESISC45 遥感图像分类 Web 服务")
parser.add_argument("--port", type=int, default=5000, help="服务端口号（默认: 5000）")
parser.add_argument("--host", type=str, default="0.0.0.0", help="监听地址（默认: 0.0.0.0）")
parser.add_argument("--device", type=str, default="cpu", help="推理设备 cpu/cuda（默认: cpu）")
args, _ = parser.parse_known_args()

# ── 配置 ────────────────────────────────────────────────────
CLASS_NAMES = [
    "airplane", "airport", "baseball_diamond", "basketball_court", "beach",
    "bridge", "chaparral", "church", "circular_farmland", "cloud",
    "commercial_area", "dense_residential", "desert", "forest", "freeway",
    "golf_course", "ground_track_field", "harbor", "industrial_area", "intersection",
    "island", "lake", "meadow", "medium_residential", "mobile_home_park",
    "mountain", "overpass", "palace", "parking_lot", "railway",
    "railway_station", "rectangular_farmland", "river", "roundabout", "runway",
    "sea_ice", "ship", "snowberg", "sparse_residential", "stadium",
    "storage_tank", "tennis_court", "terrace", "thermal_power_station", "wetland",
]
CLASS_NAMES_CN = [
    "飞机", "机场", "棒球场", "篮球场", "海滩",
    "桥梁", "灌木丛", "教堂", "圆形农田", "云",
    "商业区", "密集住宅区", "沙漠", "森林", "高速公路",
    "高尔夫球场", "田径场", "港口", "工业区", "十字路口",
    "岛屿", "湖泊", "草地", "中等密度住宅区", "移动房屋区",
    "山地", "立交桥", "宫殿", "停车场", "铁路",
    "火车站", "矩形农田", "河流", "环岛", "跑道",
    "海冰", "船舶", "雪山", "稀疏住宅区", "体育场",
    "储油罐", "网球场", "梯田", "火电站", "湿地",
]
CLASS_MAP = dict(zip(CLASS_NAMES, CLASS_NAMES_CN))
NUM_CLASSES = 45
DEVICE = torch.device(args.device)
MODELS_DIR = os.path.join(_PROJ_ROOT, "output")

# 模型注册表（名称 → 权重文件名）
_MODEL_REGISTRY = [
    ("CustomCNN", "CustomCNN_NWPU_best.pth"),
    ("VisionTransformer", "ViT_NWPU_best.pth"),
    ("CNN+CBAM", "CNN_CBAM_NWPU_best.pth"),
    ("CNN+LSTM", "CNN_LSTM_NWPU_best.pth"),
]
_MODEL_NAMES = [name for name, _ in _MODEL_REGISTRY]

# 图像预处理
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── Flask 应用 ──────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

# 允许跨域访问（VS Code 内置浏览器 / 前端调试）
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

# ── 模型加载（单例）─────────────────────────────────────────
_model_cache = {}

def load_model(model_name):
    """加载指定模型（带缓存）"""
    if model_name in _model_cache:
        return _model_cache[model_name]

    # 查找注册表
    weight_name = None
    for name, wname in _MODEL_REGISTRY:
        if name == model_name:
            weight_name = wname
            break
    if weight_name is None:
        return None

    from models.torch_models import CustomCNN, VisionTransformer, CNNWithCBAM, CNNWithLSTM

    if model_name == "CustomCNN":
        model = CustomCNN(num_classes=NUM_CLASSES)
    elif model_name == "VisionTransformer":
        model = VisionTransformer(num_classes=NUM_CLASSES)
    elif model_name == "CNN+CBAM":
        model = CNNWithCBAM(num_classes=NUM_CLASSES)
    elif model_name == "CNN+LSTM":
        model = CNNWithLSTM(num_classes=NUM_CLASSES)
    else:
        return None

    weight_path = os.path.join(MODELS_DIR, weight_name)
    if not os.path.exists(weight_path):
        return None

    try:
        state_dict = torch.load(weight_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        model.to(DEVICE)
        model.eval()
        _model_cache[model_name] = model
        return model
    except Exception as e:
        print(f"[WARN] 加载 {model_name} 失败: {e}")
        return None


# ── 路由：首页 ──────────────────────────────────────────────
@app.route("/")
def index():
    # 检查可用模型
    available = []
    for name, wname in _MODEL_REGISTRY:
        if os.path.exists(os.path.join(MODELS_DIR, wname)):
            available.append(name)
    return render_template("index.html",
                           classes=CLASS_NAMES,
                           classes_cn=CLASS_NAMES_CN,
                           models=json.dumps(available))


# ── 路由：模型列表 ──────────────────────────────────────────
@app.route("/api/models")
def list_models():
    available = []
    for name, wname in _MODEL_REGISTRY:
        weight_path = os.path.join(MODELS_DIR, wname)
        if os.path.exists(weight_path):
            available.append({
                "name": name,
                "size_mb": round(os.path.getsize(weight_path) / (1024 * 1024), 1),
            })
    return jsonify({"models": available})


# ── 路由：预测 ──────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "缺少图像文件"}), 400

    model_name = request.form.get("model", "CustomCNN")
    if model_name not in _MODEL_NAMES:
        return jsonify({"error": f"不支持的模型: {model_name}"}), 400

    # 加载模型
    model = load_model(model_name)
    if model is None:
        return jsonify({"error": f"模型 {model_name} 加载失败，请先训练"}), 500

    # 读取图像
    file = request.files["image"]
    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "图像格式不支持"}), 400

    # 预处理 + 推理
    t0 = time.perf_counter()
    tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)  # 单标签：softmax
    elapsed = time.perf_counter() - t0

    # 按概率降序排列 Top-5
    sorted_indices = torch.argsort(probs, descending=True)
    top5 = [
        {"class_id": int(idx), "class_name": CLASS_NAMES[int(idx)],
         "class_name_cn": CLASS_NAMES_CN[int(idx)],
         "probability": round(float(probs[int(idx)]), 4)}
        for idx in sorted_indices[:5]
    ]

    # 预测类别（概率最高的一个）
    pred_idx = int(sorted_indices[0])
    predicted_class = {
        "class_id": pred_idx,
        "class_name": CLASS_NAMES[pred_idx],
        "class_name_cn": CLASS_NAMES_CN[pred_idx],
        "probability": round(float(probs[pred_idx]), 4),
    }

    return jsonify({
        "model": model_name,
        "predicted_class": predicted_class,  # 单标签预测结果
        "top5": top5,
        "inference_time_ms": round(elapsed * 1000, 2),
    })


# ── 路由：多模型对比 ────────────────────────────────────────
@app.route("/api/predict/compare", methods=["POST"])
def predict_compare():
    if "image" not in request.files:
        return jsonify({"error": "缺少图像文件"}), 400

    file = request.files["image"]
    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "图像格式不支持"}), 400

    tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    results = []

    for model_name in _MODEL_NAMES:
        model = load_model(model_name)
        if model is None:
            continue
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)  # 单标签：softmax
        elapsed = time.perf_counter() - t0

        sorted_indices = torch.argsort(probs, descending=True)
        top3 = [
            {"class_name": CLASS_NAMES[int(idx)],
             "class_name_cn": CLASS_NAMES_CN[int(idx)],
             "probability": round(float(probs[int(idx)]), 3)}
            for idx in sorted_indices[:3]
        ]

        # 预测类别（概率最高的一个）
        pred_idx = int(sorted_indices[0])
        predicted_class = {
            "class_name": CLASS_NAMES[pred_idx],
            "class_name_cn": CLASS_NAMES_CN[pred_idx],
            "probability": round(float(probs[pred_idx]), 3),
        }
        results.append({
            "model": model_name,
            "predicted_class": predicted_class,
            "top3": top3,
            "time_ms": round(elapsed * 1000, 2),
        })

    return jsonify({"results": results})


# ── 静态文件：上传目录 ──────────────────────────────────────
UPLOAD_DIR = os.path.join(_PROJ_ROOT, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# ── 入口 ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("  NWPU-RESISC45 遥感场景分类 Web 服务")
    print("  =============================")
    print(f"  * 地址: http://localhost:{args.port}")
    print(f"  * 设备: {DEVICE}")
    print("  * 可用模型:")
    for name, wname in _MODEL_REGISTRY:
        weight_path = os.path.join(MODELS_DIR, wname)
        if os.path.exists(weight_path):
            size_mb = os.path.getsize(weight_path) / (1024 * 1024)
            print(f"    - {name:20s} ({size_mb:.0f} MB)")
        else:
            print(f"    - {name:20s} [未训练]")
    print("  =============================")
    print("  * 预热加载模型中...")
    for name, _ in _MODEL_REGISTRY:
        if load_model(name):
            print(f"    - {name:20s} ✅ 已加载")
        else:
            print(f"    - {name:20s} ❌ 加载失败")
    print("  =============================")
    print(f"  🚀 服务就绪，请访问 http://localhost:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
