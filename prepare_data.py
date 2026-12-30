"""Merge the season CSV files in data/raw into data/paddy.csv."""
import glob
import os
import re

import pandas as pd

# National total, and Mahaweli schemes that are not districts
NOT_DISTRICTS = ["SRI_LANKA", "TOTAL", "UDA_WALAWE", "UDAWALAWE", "MAHAWELI_H", "MAHAWELI"]

frames = []
for path in glob.glob("data/raw/*.csv"):
    name = os.path.basename(path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df[["District", "All_Schemes_Sown", "Average_Yield"]]
    df.columns = ["district", "sown_area_ha", "yield_kg_per_ha"]
    df["district"] = df["district"].str.replace("*", "", regex=False).str.strip().str.upper().str.replace(" ", "_")
    df["season"] = "Yala" if "Yala" in name else "Maha"
    # harvest year: Maha 2004-2005 is recorded as 2005
    df["year"] = int(re.findall(r"20\d\d", name)[-1])
    frames.append(df)

data = pd.concat(frames)
data = data[~data["district"].isin(NOT_DISTRICTS)]
for col in ["sown_area_ha", "yield_kg_per_ha"]:
    data[col] = pd.to_numeric(data[col].astype(str).str.replace(",", ""), errors="coerce")
data = data.dropna().sort_values(["year", "season", "district"])
data = data[["district", "season", "year", "sown_area_ha", "yield_kg_per_ha"]]
data.to_csv("data/paddy.csv", index=False)
print(len(data), "rows,", data["district"].nunique(), "districts")
print(data["district"].value_counts().to_string())
print(data[["sown_area_ha", "yield_kg_per_ha"]].describe().round(0))
