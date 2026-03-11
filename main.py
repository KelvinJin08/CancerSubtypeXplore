# ml_backend/main.py
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Union, Literal
from pathlib import Path

import pandas as pd
import numpy as np
# NEW: PCA + clustering for biomarker-only visualization
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import roc_curve, auc
from config import DATASET_ROOTS, OMICS_PREFIX, DEFAULT_PROJECTS_VAL

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # for CUDA >=10.2 deterministic cuBLAS
import torch, platform
print("torch:", torch.__version__, "cuda?", torch.cuda.is_available(), "cuda_ver:", torch.version.cuda)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), "count:", torch.cuda.device_count())
print("python:", platform.python_version())

# ==== 静态托管前端（提前定义，避免训练里引用时报 NameError） ====================
STATIC_DIR = Path(__file__).parent / "static"

def _pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

_DEVICE = _pick_device()

# 小优化：矩阵加速 & cudnn 提速
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass
if _DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True

# ==== App & CORS =============================================================
app = FastAPI(title="Cancer ML API")

# 同源托管前端其实不需要 CORS，但保留宽松设置便于调试
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ——可选：暴露一个设备检查端点——
@app.get("/device")
def device_info():
    info = {
        "torch_version": torch.__version__,
        "device": str(_DEVICE),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()),
    }
    if torch.cuda.is_available():
        info.update({
            "cuda_device_name": torch.cuda.get_device_name(0),
            "cuda_device_count": torch.cuda.device_count(),
        })
    return info


# ==== Part 2: 经典 ML =======================================================
# —— 模型池 ——
MODEL_POOL = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "RandomForest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "RidgeClassifier": RidgeClassifier(),
    "NaiveBayes": GaussianNB(),
}

# —— Pydantic 请求/响应（Part 2） ——
class RunRequest(BaseModel):
    project: str
    omics_combos: List[List[str]]      # 例: [["1"],["1","2","3"]]
    models: List[str]                  # 例: ["SVM","RandomForest"]
    dataset_root_key: str = "val"      # "val" | "pretrain"

class RunResponseRow(BaseModel):
    project: str
    omics: str
    model: str
    acc: float
    f1w: float
    f1m: float
    n_train: int
    n_test: int

class RunResponse(BaseModel):
    rows: List[RunResponseRow]

# —— 工具函数（Part 2） ——
def list_projects_by_root(root_key: str) -> List[str]:
    """根据根目录自动扫描项目文件夹名。"""
    root = DATASET_ROOTS.get(root_key)
    if not root:
        raise HTTPException(status_code=400, detail=f"Unknown dataset root: {root_key}")
    if not root.exists():
        raise HTTPException(status_code=404, detail=f"Dataset root not found: {root}")
    return sorted([p.name for p in root.iterdir() if p.is_dir()])

def load_data(project_dir: Path, omic_code: str):
    tr = pd.read_csv(project_dir / f"{omic_code}_tr.csv", index_col=0)
    te = pd.read_csv(project_dir / f"{omic_code}_te.csv", index_col=0)
    return tr, te

def load_labels(project_dir: Path):
    y_tr = pd.read_csv(project_dir / "labels_tr.csv")
    y_te = pd.read_csv(project_dir / "labels_te.csv")
    y_tr = y_tr.drop_duplicates(subset="pid").set_index("pid").loc[:, "Label"]
    y_te = y_te.drop_duplicates(subset="pid").set_index("pid").loc[:, "Label"]
    return y_tr, y_te

def evaluate_model(model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    acc = float(accuracy_score(y_test, pred))
    f1w = float(f1_score(y_test, pred, average="weighted"))
    f1m = float(f1_score(y_test, pred, average="macro"))
    return acc, f1w, f1m

# —— 元数据：返回根键/模型/组合选项（不含项目列表） ——
@app.get("/datasets")
def list_datasets():
    return {
        "dataset_roots": list(DATASET_ROOTS.keys()),  # ["val","pretrain"]
        "models": list(MODEL_POOL.keys()),
        "omics_options": [
            {"code": "1", "name": OMICS_PREFIX["1"]},
            {"code": "2", "name": OMICS_PREFIX["2"]},
            {"code": "3", "name": OMICS_PREFIX["3"]},
        ],
        "default_combos": [
            ["1"], ["2"], ["3"],
            ["1","2"], ["1","3"], ["2","3"],
            ["1","2","3"]
        ],
    }

# —— 新增接口：按根目录获取项目列表 ——
@app.get("/projects")
def get_projects(root: str = Query(..., description="dataset root key: independent | cross_cancer")):
    try:
        return {"root": root, "projects": list_projects_by_root(root)}
    except HTTPException as e:
        raise e

# —— 运行 ML ——
@app.post("/run-ml", response_model=RunResponse)
def run_ml(req: RunRequest):
    if req.dataset_root_key not in DATASET_ROOTS:
        raise HTTPException(status_code=400, detail=f"Unknown dataset root key: {req.dataset_root_key}")

    for m in req.models:
        if m not in MODEL_POOL:
            raise HTTPException(status_code=400, detail=f"Unknown model: {m}")

    project_dir = DATASET_ROOTS[req.dataset_root_key] / req.project
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail=f"Project folder not found: {project_dir}")

    y_tr, y_te = load_labels(project_dir)

    results: List[Dict[str, Any]] = []
    for combo in req.omics_combos:
        try:
            x_tr_parts, x_te_parts = [], []
            for om in combo:
                tr, te = load_data(project_dir, om)
                x_tr_parts.append(tr)
                x_te_parts.append(te)
            x_tr = pd.concat(x_tr_parts, axis=1)
            x_te = pd.concat(x_te_parts, axis=1)

            common_tr = x_tr.index.intersection(y_tr.index)
            common_te = x_te.index.intersection(y_te.index)
            x_tr = x_tr.loc[common_tr]
            y_tr_aligned = y_tr.loc[common_tr]
            x_te = x_te.loc[common_te]
            y_te_aligned = y_te.loc[common_te]

            scaler = StandardScaler()
            x_tr_scaled = scaler.fit_transform(x_tr)
            x_te_scaled = scaler.transform(x_te)

            for model_name in req.models:
                model = MODEL_POOL[model_name]
                acc, f1w, f1m = evaluate_model(model, x_tr_scaled, y_tr_aligned, x_te_scaled, y_te_aligned)
                results.append({
                    "project": req.project,
                    "omics": "+".join(combo),
                    "model": model_name,
                    "acc": acc,
                    "f1w": f1w,
                    "f1m": f1m,
                    "n_train": int(x_tr.shape[0]),
                    "n_test": int(x_te.shape[0]),
                })
        except Exception as e:
            results.append({
                "project": req.project,
                "omics": "+".join(combo),
                "model": "—",
                "acc": np.nan, "f1w": np.nan, "f1m": np.nan,
                "n_train": 0, "n_test": 0,
                "error": str(e)
            })
    return {"rows": results}

@app.get("/health")
def health():
    return {"ok": True}


# ==== Part 3: 深度学习（DL） =================================================
import uuid, json
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models_nn import build_model  # 与你的项目结构一致
import numpy as _np
import re

_JOBS_DL: Dict[str, Dict[str, Any]] = {}

def _grad_importance_all_features(model: nn.Module, val_loader: DataLoader, device: torch.device) -> _np.ndarray:
    """
    对验证集计算输入特征的梯度重要性：
      score_j = mean(|∂logit_true/∂x_j|)
    返回长度为总特征数的 numpy 数组。
    """
    model.eval()
    feat_sum = None
    n_total = 0
    for xb, yb in val_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        xb.requires_grad_(True)

        logits = model(xb)
        chosen = logits.gather(1, yb.view(-1, 1)).sum()

        model.zero_grad(set_to_none=True)
        if xb.grad is not None:
            xb.grad.zero_()
        chosen.backward()

        g = xb.grad.detach().abs().sum(dim=0)
        feat_sum = g if feat_sum is None else (feat_sum + g)
        n_total += xb.size(0)

        xb.requires_grad_(False)

    imp = (feat_sum / max(n_total, 1)).detach().cpu().numpy()
    return imp

def _parse_combo_str(combo: Optional[str]) -> List[str]:
    """兼容 '1+2'、'1,2'、'1 2'；空/ALL => ['1','2','3']。"""
    if combo is None:
        return ["1", "2", "3"]
    s = str(combo).strip()
    if not s or s.upper() == "ALL":
        return ["1", "2", "3"]
    parts = re.split(r"[+,;|\s]+", s)
    codes = [p for p in parts if p in {"1", "2", "3"}]
    return codes or ["1", "2", "3"]

def _load_combo_dataframe(project_dir: Path, combo: Optional[str]):
    """
    读取一个 omics 组合并与标签对齐。
    返回：
      x_tr_df, x_te_df, y_tr_s, y_te_s, mrna_slice, mrna_featnames
    """
    codes = _parse_combo_str(combo)
    x_tr_parts, x_te_parts = [], []

    total_cols = 0
    mrna_slice = None
    mrna_featnames: List[str] = []

    for om in codes:
        tr = pd.read_csv(project_dir / f"{om}_tr.csv", index_col=0)
        te = pd.read_csv(project_dir / f"{om}_te.csv", index_col=0)

        if om == "1":
            mrna_slice = (total_cols, total_cols + tr.shape[1])
            feat_path = project_dir / "1_featname.csv"
            if feat_path.exists():
                fn = pd.read_csv(feat_path, header=None)
                mrna_featnames = fn.iloc[:, 0].astype(str).tolist()

        x_tr_parts.append(tr)
        x_te_parts.append(te)
        total_cols += tr.shape[1]

    x_tr_df = pd.concat(x_tr_parts, axis=1)
    x_te_df = pd.concat(x_te_parts, axis=1)

    y_tr = pd.read_csv(project_dir / "labels_tr.csv")
    y_te = pd.read_csv(project_dir / "labels_te.csv")
    y_tr_s = y_tr.drop_duplicates(subset="pid").set_index("pid").loc[:, "Label"]
    y_te_s = y_te.drop_duplicates(subset="pid").set_index("pid").loc[:, "Label"]

    common_tr = x_tr_df.index.intersection(y_tr_s.index)
    common_te = x_te_df.index.intersection(y_te_s.index)
    x_tr_df = x_tr_df.loc[common_tr]
    y_tr_s  = y_tr_s.loc[common_tr]
    x_te_df = x_te_df.loc[common_te]
    y_te_s  = y_te_s.loc[common_te]

    return x_tr_df, x_te_df, y_tr_s, y_te_s, mrna_slice, mrna_featnames

def _standardize_trainval(Xtr: torch.Tensor, Xv: torch.Tensor):
    mu = Xtr.mean(dim=0, keepdim=True)
    std = Xtr.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (Xtr - mu) / std, (Xv - mu) / std

def _pca_kmeans_from_topk(
    Xv: torch.Tensor,
    mrna_slice: tuple,
    top_indices_in_mrna: _np.ndarray,
    pids: List[str],
    labels: List[str],
    kmeans_k: int,
    random_state: int = 0,
) -> Dict[str, Any]:
    """
    Use ONLY top-k mRNA biomarker features to compute PCA(2D) and KMeans clustering on validation set.

    Args:
      Xv: torch tensor [N, F_total] validation features (already aligned with pids/labels)
      mrna_slice: (s,e) slice in concatenated feature space for mRNA
      top_indices_in_mrna: indices within [0, e-s) chosen as top-k biomarkers
      pids: sample ids for Xv rows
      labels: subtype labels for Xv rows (string)
      kmeans_k: number of clusters
      random_state: for KMeans reproducibility
    Returns:
      dict with points + explained variance ratio
    """
    s, e = mrna_slice
    if e <= s:
        return {"points": [], "explained_variance_ratio": [0.0, 0.0], "kmeans_k": int(kmeans_k)}

    # X_mrna: [N, mRNA_dim]
    X_mrna = Xv[:, s:e].detach().cpu().numpy()
    if X_mrna.size == 0:
        return {"points": [], "explained_variance_ratio": [0.0, 0.0], "kmeans_k": int(kmeans_k)}

    # select only top-k biomarker columns (within mRNA slice)
    cols = top_indices_in_mrna.astype(int).tolist()
    cols = [c for c in cols if 0 <= c < X_mrna.shape[1]]
    if len(cols) < 2:
        # PCA(2D) needs >=2 features (though sklearn can still run with 1, but it is not meaningful)
        return {"points": [], "explained_variance_ratio": [0.0, 0.0], "kmeans_k": int(kmeans_k)}

    X_sel = X_mrna[:, cols]  # [N, k]

    # standardize per feature
    scaler = StandardScaler()
    X_sel = scaler.fit_transform(X_sel)

    # PCA 2D
    pca = PCA(n_components=2, random_state=random_state)
    X_2d = pca.fit_transform(X_sel)
    evr = pca.explained_variance_ratio_.tolist()
    if len(evr) < 2:
        evr = (evr + [0.0, 0.0])[:2]

    # KMeans clustering
    kk = int(max(2, min(kmeans_k, X_sel.shape[0])))  # at least 2 clusters; cannot exceed N
    try:
        km = KMeans(n_clusters=kk, random_state=random_state, n_init="auto")
    except TypeError:
        km = KMeans(n_clusters=kk, random_state=random_state, n_init=10)
    cl = km.fit_predict(X_2d).astype(int).tolist()

    # points
    points = []
    n = X_2d.shape[0]
    for i in range(n):
        points.append({
            "pid": str(pids[i]) if i < len(pids) else str(i),
            "label": str(labels[i]) if i < len(labels) else "—",
            "cluster": int(cl[i]),
            "pc1": float(X_2d[i, 0]),
            "pc2": float(X_2d[i, 1]),
        })

    return {
        "points": points,
        "explained_variance_ratio": [float(evr[0]), float(evr[1])],
        "kmeans_k": int(kk),
        "n_samples": int(n),
        "n_features": int(len(cols)),
    }

# ---------- Pydantic 配置 ----------
class _BaseCfg(BaseModel):
    name: str = "MyDLRun"
    input_dim: int
    num_classes: int
    seed: Optional[int] = 42

class _LinearCfg(_BaseCfg):
    kind: Literal["linear"]

class _MLPCfg(_BaseCfg):
    kind: Literal["simple_mlp"]
    hidden_dims: List[int] = [256, 128, 64]
    dropout: float = 0.2
    activation: Literal["relu", "gelu", "elu", "leaky_relu"] = "relu"
    batch_norm: bool = True

class _AttCfg(_BaseCfg):
    kind: Literal["attention"]
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 2
    ff_multiplier: int = 2
    dropout: float = 0.1
    max_len: Optional[int] = None

AnyCfg = Union[_LinearCfg, _MLPCfg, _AttCfg]

class _TrainCfgDL(BaseModel):
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 200
    balanced: bool = True
    standardize: bool = True

class DLTrainRequest(BaseModel):
    model: Union[AnyCfg, Dict[str, Any]]
    train: _TrainCfgDL
    dataset_id: str
    dataset_root_key: str = "val"
    omics_combos: Optional[List[str]] = None

    # NEW: how many top mRNA biomarkers to return/export
    biomarker_topk: int = 50

    # reproducibility
    seeds: Optional[List[int]] = None
    deterministic: bool = True

@app.get("/model/kinds")
def dl_kinds():
    return {"kinds": ["linear", "simple_mlp", "attention"]}

def _dl_set_seed(seed: Optional[int], deterministic: bool = True):
    if seed is None:
        return
    import random, numpy as _np, torch as _torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    _np.random.seed(seed)
    _torch.manual_seed(seed)
    _torch.cuda.manual_seed_all(seed)

    if deterministic:
        _torch.backends.cudnn.deterministic = True
        _torch.backends.cudnn.benchmark = False
        try:
            _torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            try:
                _torch.use_deterministic_algorithms(True)
            except Exception:
                pass
        except Exception:
            pass


@app.post("/model/train")
def dl_train(req: DLTrainRequest):
    job_id = str(uuid.uuid4())
    _JOBS_DL[job_id] = {"status": "queued", "step": "queued"}

    try:
        # ---- parse configs ----
        if isinstance(req.model, dict):
            base_model_cfg = req.model
        else:
            base_model_cfg = req.model.model_dump() if hasattr(req.model, "model_dump") else req.model.dict()
        train_cfg = req.train.model_dump() if hasattr(req.train, "model_dump") else req.train.dict()

        per_combo_epochs = int(train_cfg.get("epochs", 20))
        combos: List[Optional[str]] = (req.omics_combos or [])
        if not combos:
            combos = [None]

        base_seed = int(base_model_cfg.get("seed", 42))
        seeds: List[int] = [int(s) for s in (req.seeds or [base_seed])]
        deterministic = bool(getattr(req, "deterministic", True))

        total_epochs = per_combo_epochs * len(combos) * len(seeds)

        rows: List[Dict[str, Any]] = []
        biomarkers: List[Dict[str, Any]] = []
        curves: List[Dict[str, Any]] = []
        best_overall = -1.0

        # ROC (minimal, binary-only, never crash training)
        roc_global: Optional[Dict[str, Any]] = None
        roc_global_error: Optional[str] = None

        # download dir
        out_static_dir = (STATIC_DIR / "downloads" / job_id)
        out_static_dir.mkdir(parents=True, exist_ok=True)

        root_key = getattr(req, "dataset_root_key", "val")
        project_dir = DATASET_ROOTS[root_key] / req.dataset_id
        if not project_dir.exists():
            raise HTTPException(status_code=404, detail=f"Project folder not found: {project_dir}")

        # ---- early stopping params (minimal hardcode; stable) ----
        use_es = True
        patience = int(train_cfg.get("patience", 15))          # you can expose this later
        min_delta = float(train_cfg.get("min_delta", 0.0))     # must improve by > min_delta

        global_epoch = 0

        for seed_idx, seed in enumerate(seeds, start=1):
            _dl_set_seed(seed, deterministic=deterministic)

            for combo_idx, combo in enumerate(combos, start=1):
                combo_disp = "+".join(_parse_combo_str(combo))

                x_tr_df, x_te_df, y_tr_s, y_te_s, mrna_slice, mrna_featnames = _load_combo_dataframe(project_dir, combo)

                # keep pid/label aligned with validation set (for PCA scatter)
                pids_te = [str(x) for x in x_te_df.index.tolist()]
                labels_te = [str(v) for v in y_te_s.tolist()]

                Xtr = torch.tensor(x_tr_df.values, dtype=torch.float32)
                Xv  = torch.tensor(x_te_df.values, dtype=torch.float32)

                classes = sorted(set(map(str, y_tr_s.tolist() + y_te_s.tolist())))
                cls2id = {c: i for i, c in enumerate(classes)}
                ytr = torch.tensor([cls2id[str(v)] for v in y_tr_s.tolist()], dtype=torch.long)
                yv  = torch.tensor([cls2id[str(v)] for v in y_te_s.tolist()], dtype=torch.long)
                num_classes = len(classes)

                model_cfg = dict(base_model_cfg)
                model_cfg["input_dim"] = int(Xtr.shape[1])
                model_cfg["num_classes"] = int(num_classes)

                if bool(train_cfg.get("standardize", True)):
                    Xtr, Xv = _standardize_trainval(Xtr, Xv)

                bs = int(train_cfg.get("batch_size", 64))
                g = torch.Generator()
                g.manual_seed(int(seed))
                train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True, generator=g)
                val_loader = DataLoader(TensorDataset(Xv, yv), batch_size=256, shuffle=False)

                model = build_model(model_cfg).to(_DEVICE)
                criterion = nn.CrossEntropyLoss()

                if model_cfg.get("kind") == "linear":
                    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg.get("lr", 5e-4)))
                else:
                    optimizer = torch.optim.AdamW(
                        model.parameters(),
                        lr=float(train_cfg.get("lr", 1e-3)),
                        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
                    )

                # ---- loss curves + early stop state ----
                train_losses: List[float] = []
                val_losses: List[float] = []
                val_accs: List[float] = []

                best_val_loss = float("inf")
                best_epoch = 0
                bad_count = 0
                best_state = None

                # ---- training loop ----
                for ep in range(1, per_combo_epochs + 1):
                    global_epoch += 1

                    # train loss
                    model.train()
                    running = 0.0
                    n_tr = 0
                    for xb, yb in train_loader:
                        xb, yb = xb.to(_DEVICE), yb.to(_DEVICE)
                        optimizer.zero_grad()
                        logits = model(xb)
                        loss = criterion(logits, yb)
                        loss.backward()
                        optimizer.step()

                        bs_now = int(xb.size(0))
                        running += float(loss.item()) * bs_now
                        n_tr += bs_now

                    train_loss = running / max(n_tr, 1)
                    train_losses.append(float(train_loss))

                    # val loss + val acc
                    model.eval()
                    correct, total = 0, 0
                    val_running = 0.0
                    n_val = 0
                    with torch.no_grad():
                        for xb, yb in val_loader:
                            xb, yb = xb.to(_DEVICE), yb.to(_DEVICE)
                            logits = model(xb)
                            vloss = criterion(logits, yb)

                            pred = logits.argmax(dim=1)
                            correct += int((pred == yb).sum().item())
                            total += int(len(xb))

                            bs_now = int(xb.size(0))
                            val_running += float(vloss.item()) * bs_now
                            n_val += bs_now

                    val_acc = correct / max(total, 1)
                    val_loss = val_running / max(n_val, 1)
                    val_accs.append(float(val_acc))
                    val_losses.append(float(val_loss))

                    # early stopping (monitor val_loss)
                    improved = (best_val_loss - val_loss) > min_delta
                    if improved:
                        best_val_loss = float(val_loss)
                        best_epoch = int(ep)
                        bad_count = 0
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    else:
                        bad_count += 1

                    best_overall = max(best_overall, float(val_acc))

                    # progress update
                    _JOBS_DL[job_id] = {
                        "status": "running",
                        "step": f"seed {seed_idx}/{len(seeds)} | combo {combo_idx}/{len(combos)}",
                        "epoch": global_epoch,
                        "epochs": total_epochs,
                        "metrics": {
                            "train_loss": float(train_loss),
                            "val_loss": float(val_loss),
                            "val_acc": float(val_acc),
                            "best_val_loss": float(best_val_loss) if best_epoch > 0 else None,
                            "best_epoch": int(best_epoch),
                            "bad_count": int(bad_count),
                            "patience": int(patience),
                        },
                        "current_combo": combo_disp,
                        "current_seed": int(seed),
                    }

                    if use_es and bad_count >= patience:
                        break

                # restore best checkpoint before metrics/biomarkers
                if best_state is not None:
                    model.load_state_dict(best_state)
                    model.to(_DEVICE)
                    model.eval()

                trained_epochs = len(train_losses)
                curves.append({
                    "combo": combo_disp,
                    "seed": int(seed),
                    "epochs": list(range(1, trained_epochs + 1)),
                    "train_loss": train_losses,
                    "val_loss": val_losses,
                    "val_acc": val_accs,
                    "best_epoch": int(best_epoch),
                    "best_val_loss": float(best_val_loss) if best_epoch > 0 else None,
                    "stopped_early": bool(trained_epochs < per_combo_epochs),
                })

                # ---- final metrics per combo (acc/f1) + ROC/AUC (binary-only) ----
                y_true_list, y_pred_list, y_prob_list = [], [], []
                model.eval()
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(_DEVICE)
                        logits = model(xb)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()  # [B, C]

                        y_prob_list.append(probs)
                        y_pred_list.append(np.argmax(probs, axis=1))
                        y_true_list.append(yb.cpu().numpy())

                y_true = np.concatenate(y_true_list, axis=0)
                y_pred = np.concatenate(y_pred_list, axis=0)
                y_prob = np.concatenate(y_prob_list, axis=0)  # [N, C]

                acc = float(accuracy_score(y_true, y_pred))
                f1w = float(f1_score(y_true, y_pred, average="weighted"))
                f1m = float(f1_score(y_true, y_pred, average="macro"))

                # ROC/AUC minimal, safe
                roc_pack = None
                roc_err = None
                try:
                    C = int(y_prob.shape[1])
                    if C == 2:
                        y_score = y_prob[:, 1]
                        fpr, tpr, _ = roc_curve(y_true, y_score)
                        auc_val = float(auc(fpr, tpr))
                        roc_pack = {
                            "mode": "binary",
                            "auc": auc_val,
                            "curves": [{
                                "name": "ROC (pos=1)",
                                "fpr": fpr.tolist(),
                                "tpr": tpr.tolist(),
                                "auc": auc_val,
                            }],
                            "note": "Binary-only ROC/AUC (minimal mode). Multi-class is skipped.",
                        }
                    else:
                        roc_pack = {"mode": "skip_multiclass", "note": f"Skip ROC/AUC for multi-class (C={C}) in minimal mode."}
                except Exception as e:
                    roc_err = str(e)
                    roc_pack = {"mode": "error", "note": "ROC/AUC failed but training is unaffected."}

                roc_global = {"combo": combo_disp, "seed": int(seed), **(roc_pack or {})}
                roc_global_error = roc_err

                rows.append({
                    "project": req.dataset_id,
                    "omics": combo_disp,
                    "model": model_cfg.get("kind", "mlp"),
                    "seed": int(seed),
                    "acc": acc,
                    "f1w": f1w,
                    "f1m": f1m,
                    "n_train": int(Xtr.shape[0]),
                    "n_test": int(Xv.shape[0]),
                    "trained_epochs": int(trained_epochs),
                    "best_epoch": int(best_epoch),
                    "best_val_loss": float(best_val_loss) if best_epoch > 0 else None,
                })

                # ---- biomarkers + PCA (only if combo contains mRNA) ----
                if mrna_slice is not None:
                    imp_all = _grad_importance_all_features(model, val_loader, _DEVICE)
                    s, e = mrna_slice
                    mrna_scores = imp_all[s:e] if e > s else _np.array([])

                    if len(mrna_featnames) == (e - s):
                        names = mrna_featnames
                    else:
                        names = [f"mrna_{i}" for i in range(e - s)]

                    k = int(getattr(req, "biomarker_topk", 50) or 50)
                    if k < 1:
                        k = 50
                    k = min(k, 10000)

                    if mrna_scores.size > 0:
                        order = _np.argsort(-mrna_scores)[:k]
                        top = []
                        for r, idx in enumerate(order, start=1):
                            top.append({
                                "rank": int(r),
                                "feature": str(names[idx]),
                                "score": float(mrna_scores[idx]),
                            })

                        df_top = pd.DataFrame(top)
                        fname = f"biomarkers_mrna_top{k}_seed{int(seed)}_combo-{combo_disp.replace('+', '-')}.csv"
                        df_top.to_csv(out_static_dir / fname, index=False, encoding="utf-8")

                        # PCA (requires helper _pca_kmeans_from_topk already defined in your file)
                        pca_pack = None
                        try:
                            pca_pack = _pca_kmeans_from_topk(
                                Xv=Xv,
                                mrna_slice=mrna_slice,
                                top_indices_in_mrna=order,
                                pids=pids_te,
                                labels=labels_te,
                                kmeans_k=num_classes,
                                random_state=int(seed),
                            )
                        except Exception:
                            pca_pack = {"points": [], "note": "PCA failed (ignored)."}

                        biomarkers.append({
                            "combo": combo_disp,
                            "seed": int(seed),
                            "top_k": k,
                            "csv": f"/downloads/{job_id}/{fname}",
                            "top": top,
                            "top50": top,
                            "pca": pca_pack,
                        })
                    else:
                        biomarkers.append({
                            "combo": combo_disp,
                            "seed": int(seed),
                            "top_k": k,
                            "csv": None,
                            "top": [],
                            "top50": [],
                            "pca": {"points": [], "note": "No mRNA scores."},
                        })

        # build summary table (optional)
        summary_rows: List[Dict[str, Any]] = []
        try:
            df = pd.DataFrame(rows)
            if not df.empty and "seed" in df.columns:
                summary = (
                    df.groupby(["project", "omics", "model"], dropna=False)
                      .agg(
                        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                        f1w_mean=("f1w", "mean"), f1w_std=("f1w", "std"),
                        f1m_mean=("f1m", "mean"), f1m_std=("f1m", "std"),
                        n_runs=("seed", "count"),
                      )
                      .reset_index()
                )
                summary = summary.replace({np.nan: None})
                summary_rows = summary.to_dict(orient="records")
        except Exception:
            summary_rows = []

        _JOBS_DL[job_id] = {
            "status": "succeeded",
            "step": "done",
            "epoch": total_epochs,
            "epochs": total_epochs,
            "metrics": {"best_val_acc": float(best_overall)},
            "rows": rows,
            "summary_rows": summary_rows,
            "seeds": seeds,
            "deterministic": deterministic,
            "biomarkers": biomarkers,
            "curves": curves,
            "selected_omics": req.omics_combos or None,
            "requested_biomarker_topk": int(getattr(req, "biomarker_topk", 50) or 50),
            "roc": roc_global,
            "roc_error": roc_global_error,
        }

    except Exception as e:
        _JOBS_DL[job_id] = {"status": "failed", "message": str(e)}

    return {"job_id": job_id, "status": _JOBS_DL[job_id]["status"]}
@app.get("/model/train/{job_id}")
def dl_progress(job_id: str):
    return _JOBS_DL.get(job_id, {"status": "failed", "message": "not found"})


# ==== 静态托管前端 ===========================================================
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
else:
    @app.get("/")
    def root():
        return {"ok": True, "msg": "Static UI not found. API is running."}