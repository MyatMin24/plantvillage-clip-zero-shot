from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)
from transformers import CLIPModel, CLIPProcessor

SEED = 42
torch.manual_seed(SEED)
IMG_ROOT = Path("data/PlantVillage-Dataset")
MODEL_ID = "openai/clip-vit-base-patch32"
BATCH = 32
device = "cuda" if torch.cuda.is_available() else "cpu"
Path("results/tables").mkdir(parents=True, exist_ok=True)
Path("results/figures").mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Target_Spot",
    "Tomato___healthy",
]
SHORT = [c.replace("Tomato___", "") for c in CLASSES]

# Prompts are fixed here, BEFORE looking at any test result. Do not edit them afterwards 
TEXT = {
    "Tomato___Early_blight": {
        "name": "tomato early blight",
        "photo": "a photo of a tomato leaf with early blight",
        "desc": "a photo of a tomato leaf with dark brown spots with concentric rings",
    },
    "Tomato___Late_blight": {
        "name": "tomato late blight",
        "photo": "a photo of a tomato leaf with late blight",
        "desc": "a photo of a tomato leaf with large irregular dark brown water-soaked patches",
    },
    "Tomato___Septoria_leaf_spot": {
        "name": "tomato septoria leaf spot",
        "photo": "a photo of a tomato leaf with septoria leaf spot",
        "desc": "a photo of a tomato leaf with many small round spots with dark edges and pale centers",
    },
    "Tomato___Target_Spot": {
        "name": "tomato target spot",
        "photo": "a photo of a tomato leaf with target spot",
        "desc": "a photo of a tomato leaf with brown circular lesions with light centers and ring patterns",
    },
    "Tomato___healthy": {
        "name": "healthy tomato leaf",
        "photo": "a photo of a healthy tomato leaf",
        "desc": "a photo of a healthy green tomato leaf with no spots",
    },
}

STRATEGIES = {
    "A_name": ["name"],
    "B_photo": ["photo"],
    "C_description": ["desc"],
    "D_ensemble": ["name", "photo", "desc"],
}

processor = CLIPProcessor.from_pretrained(MODEL_ID)
model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()

@torch.no_grad()
def image_features(paths):
    feats = []
    for i in range(0, len(paths), BATCH):
        imgs = [Image.open(IMG_ROOT / p).convert("RGB") for p in paths[i:i + BATCH]]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        out = model.vision_model(pixel_values=inputs["pixel_values"])
        f = model.visual_projection(out.pooler_output)
        feats.append(F.normalize(f, dim=-1).cpu())
        print(f" images {min(i + BATCH, len(paths))}/{len(paths)}")
    return torch.cat(feats)

@torch.no_grad()
def text_features(texts):
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    out = model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    f = model.text_projection(out.pooler_output)
    return F.normalize(f,dim=-1).cpu()

def class_matrix(keys):
    rows = []
    for cls in CLASSES:
        f = text_features([TEXT[cls][k] for k in keys])
        rows.append(F.normalize(f.mean(dim=0), dim=-1))
    return torch.stack(rows)

sub = pd.read_csv("data/subset.csv")
sub = sub[sub["role"].isin(["val", "test"])].reset_index(drop=True)
sub["y"] = sub["class"].map({c: i for i, c in enumerate(CLASSES)})
assert sub["y"].notna().all(), f"Unmatched classes: {sorted(set(sub['class']) - set(CLASSES))}"
print("Images to classify:", len(sub))

print("Computing image features (first run downloads the model)...")
img_feats = image_features(sub["path"].tolist())

results, preds = [], sub[["role", "class", "path"]].copy()
for name, keys in STRATEGIES.items():
    pred = (img_feats @ class_matrix(keys).T).argmax(dim=1).numpy()
    preds[name] = [CLASSES[i] for i in pred]
    for role in ["val", "test"]:
        m = (sub["role"] == role).values
        results.append({
            "strategy": name, "split": role,
            "accuracy": accuracy_score(sub["y"][m], pred[m]),
            "macro_f1": f1_score(sub["y"][m], pred[m], average="macro"),
        })

res = pd.DataFrame(results)
res.to_csv("results/tables/clip_results.csv", index=False)
preds.to_csv("results/tables/clip_predictions.csv", index=False)
print("\n", res.pivot(index="strategy", columns="split", values=["accuracy", "macro_f1"]).round(3).to_string())

# Choose the strategy using VALIDATION only, then report it on the test set
best = res[res["split"] == "val"].sort_values("macro_f1").iloc[-1]["strategy"]
print("\nBest stretagy on validation:", best)
m = (sub["role"] == "test").values
best_pred = [CLASSES.index(c) for c in preds.loc[m, best]]
print(classification_report(sub["y"][m], best_pred, target_names=SHORT, digits=3, zero_division=0))

fig, ax = plt.subplots(figsize=(6,5))
ConfusionMatrixDisplay.from_predictions(
    sub["y"][m], best_pred, display_labels=SHORT, xticks_rotation=30, ax=ax)
ax.set_title(f"CLIP zero-shot, {best} (test set)")
fig.savefig("results/figures/clip_confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved results/figures/clip_confusion_matrix.png")

cm = pd.crosstab(
    pd.Series([SHORT[int(i)] for i in sub["y"][m]], name="true"),
    pd.Series([SHORT[int(i)] for i in best_pred], name="predicted"),
)
print(cm.to_string())