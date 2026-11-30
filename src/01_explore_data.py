from pathlib import Path

import pandas as pd
from datasets import load_dataset

Path("data").mkdir(exist_ok=True)
Path("results/tables").mkdir(parents=True, exist_ok=True)

ds = load_dataset("mohanty/PlantVillage", "default")

# Each row is a file path, one per image, already split into train and test
for split_name in ds:
    print(split_name, "- first 3 rows:", ds[split_name]["text"][:3])

rows = []
for split_name in ds:
    for path in ds[split_name]["text"]:
        parts = path.strip().split("/")
        # expected format: raw/color/<class>/<file>
        if len(parts) >= 4 and parts[1] == "color":
            rows.append(
                {"split": split_name, "class": parts[2], "file": parts[3], "path": path.strip()}
            )

df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("No color rows found - paste the 'first 3 rows' lines above to me.")

df.to_csv("data/color_manifest.csv", index=False)

counts = df.pivot_table(index="class", columns="split", values="file",
                        aggfunc="count", fill_value=0)
print()
print(counts.to_string())
counts.to_csv("results/tables/class_counts.csv")
print("\nTotal color images:", len(df))