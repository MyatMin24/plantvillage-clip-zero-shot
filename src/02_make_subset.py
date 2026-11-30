from pathlib import Path

import pandas as pd

SEED = 42
CROP = "Tomato"
KEYS = ["Early_blight", "Late_blight", "Septoria_leaf_spot", "Target_Spot", "healthy"]
#CLASSES = [
#    "Tomato__Early_blight",
 #   "Tomato__Late_blight",
 #   "Tomato__Septoria_leaf_spot",
#    "Tomato__Target_spot",
#    "Tomato__healthy",
#]
N_TEST, N_VAL, N_POOL = 100, 20, 20
IMG_ROOT = Path("data/PlantVillage-Dataset")

df = pd.read_csv("data/color_manifest.csv", keep_default_na=False, dtype=str)
print("Manifest rows:", len(df))

all_classes = sorted(df["class"].unique())
CLASSES = []
for key in KEYS:
    matches = [c for c in all_classes if c.startswith(CROP) and key.lower() in c.lower()]
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly 1 class for '{key}', found: {matches}")
    CLASSES.append(matches[0])
print("Using classes:", CLASSES)

parts = []
for cls in CLASSES:
    train = df[(df["class"] == cls) & (df["split"] == "train")].sample(frac=1, random_state=SEED)
    test = df[(df["class"] == cls) & (df["split"] == "test")].sample(frac=1, random_state=SEED)

    t = test.head(N_TEST).assign(role="test")
    v = train.iloc[:N_VAL]. assign(role="val")
    p = train.iloc[N_VAL:N_VAL + N_POOL].assign(role="pool")
    p = p.assign(pool_rank=range(len(p))) # first k per class = k-shot set
    parts += [t, v, p]

subset = pd.concat(parts, ignore_index=True)
print("Rows with missing path:", int(subset["path"].isna().sum()))
subset["exists"] = subset["path"].apply(
    lambda x: isinstance(x, str) and (IMG_ROOT / x).exists()
)
subset.to_csv("data/subset.csv", index=False)

print(subset.groupby(["class", "role"]).size().unstack(fill_value=0))
print("\nImages found on disk:", int(subset["exists"].sum()), "of", len(subset))