import os
import re
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
RANDOM_STATE = 42

# Chart style used throughout
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})
BLUE = "#2F5D8A"
ORANGE = "#D9822B"
GREY = "#9AA5B1"

# ---- Option 1: type the paths to your CSVs here (leave blank to auto-detect) ----
PLAN_REVIEW_PATH = ""        # e.g. "/content/drive/MyDrive/MSIS/Plan_Review_20261123.csv"
BUILDING_PERMITS_PATH = ""   # e.g. "/content/drive/MyDrive/MSIS/Building_Permits_20261123.csv"
MOUNT_GOOGLE_DRIVE = False   # set True if the CSVs are in your Google Drive

import glob

def csv_kind(path):
    # Read only the header row and decide which dataset this file is
    try:
        cols = {re.sub(r"[^a-z0-9]", "", c.lower()) for c in pd.read_csv(path, nrows=0).columns}
    except Exception:
        return None
    if {"permitnum", "reviewcycle", "reviewresultdesc"} <= cols:
        return "plan_review"
    if {"permitnum", "estprojectcost"} <= cols:
        return "building_permits"
    return None

def find_csvs(folders):
    found = {}
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for path in glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)[:500]:
            kind = csv_kind(path)
            if kind and kind not in found:
                found[kind] = path
    return found

paths = {}
if PLAN_REVIEW_PATH:
    paths["plan_review"] = PLAN_REVIEW_PATH
if BUILDING_PERMITS_PATH:
    paths["building_permits"] = BUILDING_PERMITS_PATH

# ---- Option 2: look for the files automatically ----
if MOUNT_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
search_folders = [os.getcwd(), "/content", "/content/drive/MyDrive"]
for kind, path in find_csvs(search_folders).items():
    paths.setdefault(kind, path)

# ---- Option 3: upload box (Colab only) ----
if len(paths) < 2:
    try:
        from google.colab import files
        print("Could not find both CSVs. Choose the Plan Review and Building Permits CSV files to upload:")
        for name in files.upload():
            kind = csv_kind(name)
            if kind:
                paths.setdefault(kind, name)
    except ImportError:
        pass

# ---- Option 4: download from the data.seattle.gov API (SODA) ----
# The old "rows.csv?accessType=DOWNLOAD" export links are deprecated by the portal, so we page
# through each dataset's API endpoint instead (50,000 rows per request, no API key needed).
SODA_DATASETS = {"plan_review": "tqk8-y2z5", "building_permits": "76t5-zqzr"}

def soda_download(dataset_id, out_path, page_size=50000):
    import urllib.parse
    parts, offset = [], 0
    while True:
        query = urllib.parse.urlencode({"$limit": page_size, "$offset": offset, "$order": ":id"})
        url = f"https://data.seattle.gov/resource/{dataset_id}.csv?{query}"
        part = pd.read_csv(url, low_memory=False)
        parts.append(part)
        print(f"  rows {offset:,}-{offset + len(part):,}")
        if len(part) < page_size:
            break
        offset += page_size
    pd.concat(parts, ignore_index=True).to_csv(out_path, index=False)

for kind, dataset_id in SODA_DATASETS.items():
    if kind not in paths:
        try:
            print(f"Downloading {kind} ({dataset_id}) from the data.seattle.gov API ...")
            soda_download(dataset_id, f"{kind}.csv")
            paths[kind] = f"{kind}.csv"
        except Exception as err:
            print(f"  download failed: {err}")

assert "building_permits" in paths, "Missing the Building Permits CSV. Set the path at the top of this cell."
if "plan_review" not in paths:
    print("No Plan Review CSV found: the notebook will run in permits-only mode (see section 3).")
for kind, path in paths.items():
    print(f"{kind:17s} -> {path} ({os.path.getsize(path)/1e6:.1f} MB)")

def clean_col(name):
    # 'PermitNum' -> 'permitnum', 'Development Site' -> 'developmentsite'
    return re.sub(r"[^a-z0-9]", "", name.lower())

review_raw = (pd.read_csv(paths["plan_review"], low_memory=False) if "plan_review" in paths else pd.DataFrame())
permits_raw = pd.read_csv(paths["building_permits"], low_memory=False)
review_raw.columns = [clean_col(c) for c in review_raw.columns]
permits_raw.columns = [clean_col(c) for c in permits_raw.columns]

PERMITS_ONLY = len(review_raw) == 0
if PERMITS_ONLY:
    # The Plan Review export came through empty (or was not provided). Building Permits carries its own
    # review summary per permit (number of review cycles, review dates, city review days), so we build
    # one "review record" per permit from it. More than one review cycle = the city asked for corrections.
    # What is lost: which review teams saw each permit, and SDCI's complexity rating.
    bp = permits_raw.copy()
    bp["_cycles"] = pd.to_numeric(bp["numberreviewcycles"], errors="coerce")
    bp = bp[bp["planreviewcompletedate"].notna() & (bp["_cycles"] >= 1)]
    keep_cols = ["permitnum", "permitclass", "permitclassmapped", "permittypemapped", "permittypedesc", "description",
                 "totaldaysplanreview", "daysinitialplanreview", "daysplanreviewcity", "daysoutcorrections",
                 "numberreviewcycles", "applieddate", "initialreviewcompletedate", "planreviewcompletedate",
                 "relatedmup", "housingunitsremoved", "housingunitsadded", "housingunits", "zoning",
                 "dwellingunittype", "standardplan", "originalzip", "contractorcompanyname", "latitude",
                 "longitude", "housingcategory"]
    review_raw = bp[[c for c in keep_cols if c in bp.columns]].copy()
    review_raw["reviewcycle"] = 1
    review_raw["reviewtype"] = "All reviews"
    review_raw["reviewteam"] = "All reviews"
    review_raw["reviewteamassigndate"] = review_raw["applieddate"]
    review_raw["reviewerfinishdate"] = review_raw["planreviewcompletedate"]
    review_raw["reviewresultdesc"] = np.where(bp["_cycles"] >= 2, "Corrections Required", "Approved")
    for c in ["reviewcomplexitydesc", "reviewpriority", "greenbuildingproject"]:
        review_raw[c] = np.nan
    review_raw = review_raw.reset_index(drop=True)
    print("PERMITS-ONLY MODE: Plan Review has no rows, so review outcomes come from Building Permits.")
    print(f"  {len(review_raw):,} permits with a completed plan review and at least one review cycle.")

print(f"Plan Review:      {review_raw.shape[0]:,} rows x {review_raw.shape[1]} columns")
print(f"Building Permits: {permits_raw.shape[0]:,} rows x {permits_raw.shape[1]} columns")
print(f"Distinct permits in Plan Review: {review_raw['permitnum'].nunique():,}")
review_raw.head(3)

def to_date(s):
    try:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce")

date_cols_review = ["reviewteamassigndate", "reviewerassigndate", "reviewerfinishdate", "applieddate",
                    "initialreviewcompletedate", "planreviewcompletedate", "readyissuedate", "issueddate"]
for c in date_cols_review:
    if c in review_raw.columns:
        review_raw[c] = to_date(review_raw[c])
for c in ["applieddate", "issueddate", "completeddate"]:
    if c in permits_raw.columns:
        permits_raw[c] = to_date(permits_raw[c])

num_cols_review = ["reviewcycle", "totaldaysplanreview", "daysinitialplanreview", "daysplanreviewcity",
                   "daysoutcorrections", "numberreviewcycles", "housingunitsremoved", "housingunitsadded",
                   "housingunits", "latitude", "longitude"]
for c in num_cols_review:
    if c in review_raw.columns:
        review_raw[c] = pd.to_numeric(review_raw[c], errors="coerce")
permits_raw["estprojectcost"] = pd.to_numeric(permits_raw.get("estprojectcost"), errors="coerce")

audit = []
audit.append(("Plan Review: negative 'days in plan review'", int((review_raw["totaldaysplanreview"] < 0).sum())))
audit.append(("Plan Review: applied dates before 2000 (placeholders)", int((review_raw["applieddate"] < "2000-01-01").sum())))
audit.append(("Building Permits: applied dates before 2000", int((permits_raw["applieddate"] < "2000-01-01").sum())))
audit.append(("Building Permits: cost <= $0", int((permits_raw["estprojectcost"] <= 0).sum())))
audit.append(("Building Permits: cost > $1 billion", int((permits_raw["estprojectcost"] > 1e9).sum())))
audit.append(("Building Permits: cost missing", int(permits_raw["estprojectcost"].isna().sum())))
print(pd.DataFrame(audit, columns=["Issue", "Rows"]).to_string(index=False))

# Missingness of key fields in Plan Review
miss = (review_raw.isna().mean() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
miss.head(15).sort_values().plot.barh(ax=ax, color=BLUE)
ax.set_xlabel("% of rows missing")
ax.set_title("Plan Review: 15 most incomplete columns")
plt.tight_layout(); plt.show()

rv = review_raw.copy()
rv = rv[rv["permitnum"].notna()]
rv = rv[rv["applieddate"] >= "2018-01-01"]  # review-day fields are reliable from 2018 on

# ---- Target, built per permit ----
MIN_REVIEW_CYCLES = 3   # 3 cycles = initial review + two rounds of corrections

rv["is_correction"] = (rv["reviewresultdesc"].astype(str).str.strip().str.lower() == "corrections required").astype(int)
target = rv.groupby("permitnum").agg(
    any_correction=("is_correction", "max"),
    max_cycle=("reviewcycle", "max"),
    review_done=("planreviewcompletedate", lambda s: s.notna().any()),
    review_complete_date=("planreviewcompletedate", "max"),
    applieddate=("applieddate", "min"),
    city_days=("daysplanreviewcity", "max"),
    n_cycles=("numberreviewcycles", "max"),
)
target["n_cycles"] = target["n_cycles"].fillna(target["max_cycle"])
target["needs_corrections"] = (target["n_cycles"] >= MIN_REVIEW_CYCLES).astype(int)

# ---- Censoring filter ----
data_end = min(rv["reviewerfinishdate"].max(), pd.Timestamp.today().normalize())
cutoff = data_end - pd.Timedelta(days=365)
print(f"Data runs to {data_end.date()}. Keeping applications on or before {cutoff.date()} with completed review.")
keep = target[(target["review_done"]) & (target["applieddate"] <= cutoff)].index
print(f"Permits after filters: {len(keep):,} (from {target.shape[0]:,})")

# ---- Features known at intake ----
rv_keep = rv[rv["permitnum"].isin(keep)]

# Permit-level descriptive fields, taken from cycle-1 rows only so that permits with more
# review cycles do not get more chances to fill in a field (that would leak the outcome)
c1 = rv_keep[rv_keep["reviewcycle"] == 1]

# Routing features must also be known at intake. About 1 in 5 cycle-1 review tasks is assigned weeks after
# the application, often because a reviewer found a problem; counting those would leak the outcome.
# So routing and complexity only use review tasks assigned within INTAKE_DAYS of the application date.
INTAKE_DAYS = 7
_lag = (c1["reviewteamassigndate"] - c1["applieddate"]).dt.days
c1_route = c1[_lag.isna() | (_lag <= INTAKE_DAYS)]
static_cols = ["permitclass", "permitclassmapped", "permittypemapped", "permittypedesc", "housingunitsadded",
               "housingunitsremoved", "housingcategory", "zoning", "dwellingunittype", "standardplan",
               "relatedmup", "contractorcompanyname", "greenbuildingproject", "reviewpriority",
               "originalzip", "latitude", "longitude"]
static_cols = [c for c in static_cols if c in rv_keep.columns]
perm = c1.groupby("permitnum")[static_cols].first().reindex(keep)

# Zoning sometimes repeats the same code ("NR3, NR3"); keep each code once, and treat "UNKNOWN" as missing
def clean_zoning(z):
    if pd.isna(z):
        return z
    parts = [t.strip() for t in str(z).split(",") if t.strip() and t.strip().upper() != "UNKNOWN"]
    return ", ".join(dict.fromkeys(parts)) if parts else np.nan
perm["zoning"] = perm["zoning"].map(clean_zoning)

# Yes/no flags from sparse text fields
perm["has_related_landuse"] = perm["relatedmup"].notna().astype(int)
perm["has_contractor"] = perm["contractorcompanyname"].notna().astype(int)
contractor_name = perm["contractorcompanyname"].astype("object").where(perm["contractorcompanyname"].notna())
contractor_name = contractor_name.str.upper().str.strip()  # saved for the contractor-history features in 5c
perm["is_green_building"] = perm["greenbuildingproject"].notna().astype(int)
perm["has_priority"] = perm["reviewpriority"].notna().astype(int)
perm["standard_dadu_plan"] = perm["standardplan"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes", "y"]).astype(int)
perm = perm.drop(columns=["relatedmup", "contractorcompanyname", "greenbuildingproject", "reviewpriority", "standardplan"])

# Routing at intake: which review teams the permit was sent to in cycle 1
perm["n_review_types"] = c1_route.groupby("permitnum")["reviewtype"].nunique()
top_types = c1_route["reviewtype"].value_counts().head(10).index
routing = pd.crosstab(c1_route["permitnum"], c1_route["reviewtype"])[top_types].clip(upper=1).reindex(keep).fillna(0)
routing.columns = ["review_" + clean_col(str(c)) for c in routing.columns]
perm = perm.join(routing)
perm["complexity"] = c1_route.sort_values("reviewteamassigndate").groupby("permitnum")["reviewcomplexitydesc"].first()

# Timing
perm = perm.join(target[["applieddate", "needs_corrections"]])
perm["applied_year"] = perm["applieddate"].dt.year
perm["applied_month"] = perm["applieddate"].dt.month

# Workload: how many permits (all permits, not just kept ones) applied in the 30 days before this one
all_dates = np.sort(target["applieddate"].dropna().values)
d = perm["applieddate"].values
perm["backlog_30d"] = np.searchsorted(all_dates, d) - np.searchsorted(all_dates, d - np.timedelta64(30, "D"))

# ---- Join estimated project cost from Building Permits ----
cost = permits_raw[["permitnum", "estprojectcost"]].drop_duplicates("permitnum").set_index("permitnum")
perm = perm.join(cost)
perm.loc[perm["estprojectcost"] <= 0, "estprojectcost"] = np.nan
cap = perm["estprojectcost"].quantile(0.995)
perm["estprojectcost"] = perm["estprojectcost"].clip(upper=cap)
perm["log_cost"] = np.log10(perm["estprojectcost"] + 1)
perm["cost_missing"] = perm["estprojectcost"].isna().astype(int)
print(f"Cost matched for {perm['estprojectcost'].notna().mean():.0%} of permits; capped at ${cap:,.0f}")

perm["originalzip"] = perm["originalzip"].astype(str).str.extract(r"(\d{5})")[0]
df = perm.reset_index()
print(f"\nModeling table: {df.shape[0]:,} permits x {df.shape[1]} columns")
df.head()

SMOOTH_K = 5  # how many "average" permits to blend in for contractors with little history

# Every permit whose review finished: outcome + completion date (the history pool)
hist = target[target["review_done"] & target["review_complete_date"].notna()][["review_complete_date", "needs_corrections"]].copy()

# Citywide correction rate known at each moment (only reviews finished before that moment)
city = hist.sort_values("review_complete_date")
city_dates = city["review_complete_date"].values
city_cum = np.cumsum(city["needs_corrections"].values)

def citywide_rate_before(dates):
    idx = np.searchsorted(city_dates, dates, side="left")
    rate_known = np.where(idx > 0, city_cum[np.maximum(idx - 1, 0)] / np.maximum(idx, 1), np.nan)
    return np.where(np.isnan(rate_known), hist["needs_corrections"].mean(), rate_known)

# Contractor name for every permit in the history pool (cycle-1 rows, same as the main table)
c1_all = rv[rv["reviewcycle"] == 1]
name_all = c1_all.groupby("permitnum")["contractorcompanyname"].first().str.upper().str.strip()
hist = hist.join(name_all.rename("contractor"))

prior_n = pd.Series(0, index=df["permitnum"].values, dtype=float)
prior_corr = pd.Series(0, index=df["permitnum"].values, dtype=float)
lookup = df.set_index("permitnum")["applieddate"]
names_now = contractor_name.reindex(df["permitnum"].values)

for name, grp in hist.dropna(subset=["contractor"]).groupby("contractor"):
    mine = names_now[names_now == name].index
    if len(mine) == 0:
        continue
    g = grp.sort_values("review_complete_date")
    done_dates = g["review_complete_date"].values
    cum = np.cumsum(g["needs_corrections"].values)
    idx = np.searchsorted(done_dates, lookup.loc[mine].values, side="left")
    prior_n.loc[mine] = idx
    prior_corr.loc[mine] = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0)

city_rate_then = citywide_rate_before(lookup.values)
df["contractor_prior_permits"] = prior_n.values
df["contractor_prior_corr_rate"] = (prior_corr.values + SMOOTH_K * city_rate_then) / (prior_n.values + SMOOTH_K)
df["contractor_repeat"] = (df["contractor_prior_permits"] > 0).astype(int)

print(f"Permits with a named contractor: {df['has_contractor'].mean():.1%}")
print(f"Permits whose contractor had earlier finished reviews: {df['contractor_repeat'].mean():.1%}")
print(f"Distinct contractors: {names_now.nunique():,}")

# Does contractor experience relate to correction risk?
sub = df[df["has_contractor"] == 1].copy()
bins = [-1, 0, 2, 9, 49, np.inf]
labels = ["First permit", "1-2 prior", "3-9 prior", "10-49 prior", "50+ prior"]
sub["experience"] = pd.cut(sub["contractor_prior_permits"], bins=bins, labels=labels)
g = sub.groupby("experience", observed=False)["needs_corrections"].agg(["mean", "size"])

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(g.index.astype(str), g["mean"] * 100, color=BLUE)
ax.axhline(df["needs_corrections"].mean() * 100, color=GREY, ls="--", lw=1, label="All permits")
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    if n > 0:
        ax.text(i, m * 100, f"n={n:,}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("% needing repeat corrections"); ax.legend(frameon=False, loc="lower right")
ax.set_title("Repeat-correction rate by contractor's prior permits (permits with a named contractor)")
plt.tight_layout(); plt.show()

cyc = target.loc[keep, ["n_cycles", "city_days"]].copy()
cyc = cyc[cyc["n_cycles"] >= 1]
cyc["cycles"] = cyc["n_cycles"].clip(upper=6).astype(int).astype(str).replace({"6": "6+"})
any_corr_rate = float((cyc["n_cycles"] >= 2).mean())
share = cyc["cycles"].value_counts(normalize=True).sort_index()
days = cyc[cyc["city_days"] >= 0].groupby("cycles")["city_days"].median().reindex(share.index)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
colors = [BLUE if int(c[0]) < MIN_REVIEW_CYCLES else ORANGE for c in share.index]
axes[0].bar(share.index, share.values * 100, color=colors)
axes[0].set_title("Review cycles per permit")
axes[0].set_xlabel("Review cycles (orange = target: repeat corrections)"); axes[0].set_ylabel("% of permits")
for i, v in enumerate(share.values):
    axes[0].text(i, v * 100, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
axes[1].plot(days.index, days.values, color=ORANGE, marker="o")
axes[1].set_title("Each extra cycle adds weeks of city review")
axes[1].set_xlabel("Review cycles"); axes[1].set_ylabel("Median days under city control")
for i, v in enumerate(days.values):
    axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout(); plt.show()
print(f"{any_corr_rate:.1%} of permits needed at least one round of corrections (2+ cycles).")
print(f"{(cyc['n_cycles'] >= MIN_REVIEW_CYCLES).mean():.1%} needed {MIN_REVIEW_CYCLES}+ cycles: this is the target.")
print("Median city review days by cycles: " + ", ".join(f"{k}: {v:.0f}" for k, v in days.items()))

rate = df["needs_corrections"].mean()
print(f"Share of permits needing repeat corrections ({MIN_REVIEW_CYCLES}+ review cycles): {rate:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
counts = df["needs_corrections"].map({0: "Approved first cycle", 1: "Needed corrections"}).value_counts()
axes[0].bar(counts.index, counts.values, color=[BLUE if "Approved" in i else ORANGE for i in counts.index])
axes[0].set_title("Target balance")
axes[0].set_ylabel("Permits")
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f"{v:,}\n({v/counts.sum():.0%})", ha="center", va="bottom", fontsize=9)

trend = df.groupby(df["applieddate"].dt.to_period("Q"))["needs_corrections"].mean()
axes[1].plot(trend.index.to_timestamp(), trend.values * 100, color=BLUE, marker="o", ms=3)
axes[1].set_title("Repeat-correction rate by application quarter")
axes[1].set_ylabel("% needing repeat corrections")
plt.tight_layout(); plt.show()

def rate_chart(col, ax, title, top=8, min_n=50):
    g = df.groupby(col)["needs_corrections"].agg(["mean", "size"])
    g = g[g["size"] >= min_n].sort_values("size", ascending=False).head(top).sort_values("mean")
    ax.barh([str(i)[:32] for i in g.index], g["mean"] * 100, color=BLUE)
    ax.axvline(rate * 100, color=GREY, ls="--", lw=1)
    ax.set_title(title); ax.set_xlabel("% needing repeat corrections")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
rate_chart("permitclass", axes[0, 0], "By permit class")
rate_chart("permittypedesc", axes[0, 1], "By permit type")
rate_chart("housingcategory", axes[1, 0], "By housing category")
if df["complexity"].notna().any():
    rate_chart("complexity", axes[1, 1], "By review complexity")
else:
    rate_chart("dwellingunittype", axes[1, 1], "By dwelling unit type")
plt.suptitle("Repeat-correction rate by project type (dashed line = overall rate)", y=1.01, fontweight="bold")
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Number of review teams at intake (needs the Plan Review data)
g = df.groupby("n_review_types")["needs_corrections"].agg(["mean", "size"])
g = g[g["size"] >= 30]
if PERMITS_ONLY:
    g = df.groupby(df["housingunitsadded"].clip(upper=10).fillna(-1).astype(int))["needs_corrections"].agg(["mean", "size"])
    g = g[(g["size"] >= 30) & (g.index >= 0)]
    g.index = [("10+" if i == 10 else str(i)) for i in g.index]
axes[0].bar(g.index.astype(str), g["mean"] * 100, color=BLUE)
axes[0].set_title("Housing units added" if PERMITS_ONLY else "More review teams, more repeat corrections?")
axes[0].set_xlabel("Housing units added" if PERMITS_ONLY else "Number of review teams in cycle 1"); axes[0].set_ylabel("% needing repeat corrections")

# Project cost deciles
sub = df[df["estprojectcost"].notna()].copy()
sub["cost_decile"] = pd.qcut(sub["estprojectcost"], 10, labels=False, duplicates="drop") + 1
g2 = sub.groupby("cost_decile")["needs_corrections"].mean()
axes[1].plot(g2.index, g2.values * 100, color=ORANGE, marker="o")
axes[1].set_title("Repeat-correction rate by project cost decile")
axes[1].set_xlabel("Cost decile (1 = cheapest 10%)"); axes[1].set_ylabel("% needing repeat corrections")
plt.tight_layout(); plt.show()

# Where the risk is: correction rate on a map grid
geo = df.dropna(subset=["latitude", "longitude"])
geo = geo[(geo["latitude"].between(47.48, 47.74)) & (geo["longitude"].between(-122.44, -122.22))]
fig, ax = plt.subplots(figsize=(6, 7))
hb = ax.hexbin(geo["longitude"], geo["latitude"], C=geo["needs_corrections"] * 100,
               reduce_C_function=np.mean, gridsize=35, mincnt=10, cmap="YlOrBr")
plt.colorbar(hb, ax=ax, label="% needing repeat corrections")
ax.set_title("Repeat-correction rate across Seattle\n(hexagons with 10+ permits)")
ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()

numeric_features = ["housingunitsadded", "housingunitsremoved", "n_review_types", "log_cost", "cost_missing",
                    "backlog_30d", "applied_year", "applied_month", "latitude", "longitude",
                    "has_related_landuse", "has_contractor", "is_green_building", "has_priority",
                    "standard_dadu_plan", "contractor_prior_permits", "contractor_prior_corr_rate",
                    "contractor_repeat"] + list(routing.columns)
categorical_features = ["permitclass", "permitclassmapped", "permittypemapped", "permittypedesc",
                        "housingcategory", "zoning", "dwellingunittype", "complexity", "originalzip"]
numeric_features = [c for c in numeric_features if c in df.columns]
categorical_features = [c for c in categorical_features if c in df.columns]

X = df[numeric_features + categorical_features].copy()
for c in categorical_features:
    X[c] = X[c].astype("object").where(X[c].notna(), "Unknown").astype(str)
y = df["needs_corrections"]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE)
print(f"Training:   {len(X_train):,} permits ({y_train.mean():.1%} need repeat corrections)")
print(f"Validation: {len(X_valid):,} permits ({y_valid.mean():.1%} need repeat corrections)")
print(f"Predictors: {len(numeric_features)} numeric + {len(categorical_features)} categorical")

def make_preprocessor(scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=15), categorical_features),
    ])

# Tune the tree depth on validation data (a key data mining step)
depths = range(2, 16)
tree_scores = []
for dpt in depths:
    m = Pipeline([("prep", make_preprocessor(False)),
                  ("model", DecisionTreeClassifier(max_depth=dpt, min_samples_leaf=50, random_state=RANDOM_STATE))])
    m.fit(X_train, y_train)
    tree_scores.append((dpt, roc_auc_score(y_train, m.predict_proba(X_train)[:, 1]),
                        roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1])))
ts = pd.DataFrame(tree_scores, columns=["depth", "train_auc", "valid_auc"])
best_depth = int(ts.loc[ts["valid_auc"].idxmax(), "depth"])

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ts["depth"], ts["train_auc"], color=GREY, marker="o", label="Training")
ax.plot(ts["depth"], ts["valid_auc"], color=BLUE, marker="o", label="Validation")
ax.axvline(best_depth, color=ORANGE, ls="--", lw=1)
ax.set_xlabel("Tree depth"); ax.set_ylabel("AUC"); ax.legend(frameon=False)
ax.set_title(f"Choosing tree depth: validation AUC peaks at depth {best_depth}")
plt.tight_layout(); plt.show()

models = {
    "Baseline (majority)": Pipeline([("prep", make_preprocessor(False)),
                                     ("model", DummyClassifier(strategy="most_frequent"))]),
    "Logistic regression": Pipeline([("prep", make_preprocessor(True)),
                                     ("model", LogisticRegression(max_iter=3000))]),
    "Classification tree": Pipeline([("prep", make_preprocessor(False)),
                                     ("model", DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=50,
                                                                      random_state=RANDOM_STATE))]),
    "Random forest": Pipeline([("prep", make_preprocessor(False)),
                               ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                                n_jobs=-1, random_state=RANDOM_STATE))]),
}

rows, probs = [], {}
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict_proba(X_valid)[:, 1]
    pred = (p >= 0.5).astype(int)
    probs[name] = p
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_valid, pred),
        "Precision": precision_score(y_valid, pred, zero_division=0),
        "Recall": recall_score(y_valid, pred, zero_division=0),
        "F1": f1_score(y_valid, pred, zero_division=0),
        "AUC": roc_auc_score(y_valid, p) if len(np.unique(p)) > 1 else 0.5,
    })
results = pd.DataFrame(rows).set_index("Model")
results.round(3)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Metric comparison
plot_metrics = results[["Accuracy", "Recall", "AUC"]]
x = np.arange(len(plot_metrics))
w = 0.26
for i, (col, colr) in enumerate(zip(plot_metrics.columns, [GREY, ORANGE, BLUE])):
    axes[0].bar(x + (i - 1) * w, plot_metrics[col], w, label=col, color=colr)
axes[0].set_xticks(x); axes[0].set_xticklabels([n.replace(" (", "\n(") for n in plot_metrics.index], fontsize=8)
axes[0].set_ylim(0, 1); axes[0].legend(frameon=False, ncol=3, loc="upper left")
axes[0].set_title("Validation performance")

# ROC curves
for name, colr in zip(["Logistic regression", "Classification tree", "Random forest"], [GREY, ORANGE, BLUE]):
    fpr, tpr, _ = roc_curve(y_valid, probs[name])
    axes[1].plot(fpr, tpr, color=colr, label=f"{name} (AUC {results.loc[name, 'AUC']:.2f})")
axes[1].plot([0, 1], [0, 1], color="black", ls=":", lw=1, label="Random guess")
axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
axes[1].set_title("ROC curves"); axes[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, name in zip(axes, ["Logistic regression", "Classification tree", "Random forest"]):
    cm = confusion_matrix(y_valid, (probs[name] >= 0.5).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["0-1 rounds", "Repeat"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.set_title(name)
plt.tight_layout(); plt.show()

best_name = results.drop("Baseline (majority)")["AUC"].idxmax()

def gains(y_true, p):
    order = np.argsort(-p)
    y_sorted = np.asarray(y_true)[order]
    cum = np.cumsum(y_sorted) / y_sorted.sum()
    pct = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    return pct, cum

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, colr in zip(["Logistic regression", "Classification tree", "Random forest"], [GREY, ORANGE, BLUE]):
    pct, cum = gains(y_valid, probs[name])
    axes[0].plot(pct * 100, cum * 100, color=colr, label=name)
axes[0].plot([0, 100], [0, 100], color="black", ls=":", lw=1, label="Random order")
axes[0].set_xlabel("% of applications screened (highest risk first)")
axes[0].set_ylabel("% of repeat-correction cases caught")
axes[0].set_title("Cumulative gains"); axes[0].legend(frameon=False, fontsize=8)

# Decile lift for the best model
order = np.argsort(-probs[best_name])
dec = pd.DataFrame({"y": np.asarray(y_valid)[order]})
dec["decile"] = np.arange(len(dec)) * 10 // len(dec) + 1
lift = dec.groupby("decile")["y"].mean() / y_valid.mean()
axes[1].bar(lift.index, lift.values, color=BLUE)
axes[1].axhline(1, color="black", ls=":", lw=1)
axes[1].set_xlabel("Risk decile (1 = riskiest 10%)"); axes[1].set_ylabel("Lift vs. average")
axes[1].set_title(f"Decile lift: {best_name}")
plt.tight_layout(); plt.show()

pct, cum = gains(y_valid, probs[best_name])
caught_20 = cum[int(0.2 * len(cum)) - 1]
caught_40 = cum[int(0.4 * len(cum)) - 1]
print(f"{best_name}: screening the riskiest 20% catches {caught_20:.0%} of repeat-correction cases "
      f"({caught_20/0.2:.1f}x random); the riskiest 40% catches {caught_40:.0%}.")

def feature_names(pipe):
    return pipe.named_steps["prep"].get_feature_names_out()

# Random forest importance, rolled back up to the original variable
rf = models["Random forest"]
names = feature_names(rf)
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
base = {}
for n, v in imp.items():
    raw = n.split("__", 1)[1]
    orig = next((c for c in categorical_features if raw.startswith(c + "_")), raw)
    base[orig] = base.get(orig, 0) + v
imp_orig = pd.Series(base).sort_values(ascending=False).head(12)

# Logistic regression: biggest odds ratios (numeric features are standardized)
lr = models["Logistic regression"]
coefs = pd.Series(lr.named_steps["model"].coef_[0], index=[n.split("__", 1)[1] for n in feature_names(lr)])
odds = np.exp(coefs).sort_values()
top_odds = pd.concat([odds.head(6), odds.tail(6)])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
imp_orig.sort_values().plot.barh(ax=axes[0], color=BLUE)
axes[0].set_title("Random forest: most important variables"); axes[0].set_xlabel("Importance")
axes[1].barh([s[:38] for s in top_odds.index], top_odds.values,
             color=[ORANGE if v > 1 else BLUE for v in top_odds.values])
axes[1].axvline(1, color="black", lw=1)
axes[1].set_xscale("log")
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
axes[1].set_title("Logistic regression: odds ratios\n(>1 raises repeat-correction risk, <1 lowers it)")
plt.tight_layout(); plt.show()

# A readable 3-level tree for the slides (the full tuned tree is too big to show)
small = Pipeline([("prep", make_preprocessor(False)),
                  ("model", DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=RANDOM_STATE))])
small.fit(X_train, y_train)
fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(small.named_steps["model"], feature_names=[n.split("__", 1)[1] for n in feature_names(small)],
          class_names=["0-1 rounds", "Repeat"], filled=True, rounded=True, impurity=False,
          proportion=True, fontsize=8, ax=ax)
ax.set_title("Intake rules: three-level classification tree", fontweight="bold")
plt.tight_layout(); plt.show()

def make_prep(num_cols, cat_cols, scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=15), cat_cols),
    ])

contractor_feats = ["contractor_prior_permits", "contractor_prior_corr_rate", "contractor_repeat"]
num_no_contractor = [c for c in numeric_features if c not in contractor_feats]

ablation = []
for name, est, scale in [("Logistic regression", LogisticRegression(max_iter=3000), True),
                         ("Random forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                                  n_jobs=-1, random_state=RANDOM_STATE), False)]:
    m = Pipeline([("prep", make_prep(num_no_contractor, categorical_features, scale)), ("model", est)])
    m.fit(X_train, y_train)
    auc_without = roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1])
    ablation.append({"Model": name, "Without contractor history": auc_without,
                     "With contractor history": results.loc[name, "AUC"]})
ablation = pd.DataFrame(ablation).set_index("Model")
ablation["AUC gain"] = ablation["With contractor history"] - ablation["Without contractor history"]

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(ablation))
ax.bar(x - 0.18, ablation["Without contractor history"], 0.36, color=GREY, label="Without contractor history")
ax.bar(x + 0.18, ablation["With contractor history"], 0.36, color=BLUE, label="With contractor history")
ax.set_xticks(x); ax.set_xticklabels(ablation.index)
lo = ablation[["Without contractor history", "With contractor history"]].values.min()
ax.set_ylim(max(0.5, lo - 0.05), min(1, ablation.values[:, :2].max() + 0.03))
ax.set_ylabel("Validation AUC"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Value of contractor history")
plt.tight_layout(); plt.show()
ablation.round(3)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df["city_days"] = target["city_days"].reindex(df["permitnum"]).values
n_neg = int((df["city_days"] < 0).sum())
reg_ok = df["city_days"].notna() & (df["city_days"] >= 0)
day_cap = df.loc[reg_ok, "city_days"].quantile(0.99)
y_days = df["city_days"].clip(upper=day_cap)

tr_idx = X_train.index[reg_ok.loc[X_train.index]]
va_idx = X_valid.index[reg_ok.loc[X_valid.index]]
Xr_train, Xr_valid = X.loc[tr_idx], X.loc[va_idx]
yr_train, yr_valid = y_days.loc[tr_idx], y_days.loc[va_idx]
print(f"Dropped {n_neg:,} permits with negative day counts; capped at {day_cap:,.0f} days.")
print(f"Regression training: {len(tr_idx):,} permits | validation: {len(va_idx):,} permits")
print(f"Median city review time: {y_days[reg_ok].median():.0f} days (mean {y_days[reg_ok].mean():.0f})")

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(y_days[reg_ok], bins=60, color=BLUE)
ax.axvline(y_days[reg_ok].median(), color=ORANGE, ls="--", label=f"Median {y_days[reg_ok].median():.0f} days")
ax.set_xlabel("Days under city control"); ax.set_ylabel("Permits"); ax.legend(frameon=False)
ax.set_title("Plan review time is right-skewed: most permits are quick, a long tail is not")
plt.tight_layout(); plt.show()

# Tune regression tree depth on validation MAE
reg_depth_scores = []
for dpt in range(2, 16):
    m = Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                  ("model", DecisionTreeRegressor(max_depth=dpt, min_samples_leaf=50, random_state=RANDOM_STATE))])
    m.fit(Xr_train, yr_train)
    reg_depth_scores.append((dpt, mean_absolute_error(yr_valid, m.predict(Xr_valid))))
best_reg_depth = min(reg_depth_scores, key=lambda t: t[1])[0]

reg_models = {
    "Baseline (average)": Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                                    ("model", DummyRegressor(strategy="mean"))]),
    "Linear regression (log days)": TransformedTargetRegressor(
        regressor=Pipeline([("prep", make_prep(numeric_features, categorical_features, True)),
                            ("model", LinearRegression())]),
        func=np.log1p, inverse_func=np.expm1),
    "Regression tree": Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                                 ("model", DecisionTreeRegressor(max_depth=best_reg_depth, min_samples_leaf=50,
                                                                 random_state=RANDOM_STATE))]),
    "Random forest": Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                               ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=20,
                                                               n_jobs=-1, random_state=RANDOM_STATE))]),
}

reg_rows, reg_preds = [], {}
for name, m in reg_models.items():
    m.fit(Xr_train, yr_train)
    p = np.clip(m.predict(Xr_valid), 0, None)
    reg_preds[name] = p
    reg_rows.append({
        "Model": name,
        "MAE (days)": mean_absolute_error(yr_valid, p),
        "RMSE (days)": np.sqrt(mean_squared_error(yr_valid, p)),
        "R2": r2_score(yr_valid, p),
        "Within 30 days": np.mean(np.abs(yr_valid - p) <= 30),
    })
reg_results = pd.DataFrame(reg_rows).set_index("Model")
best_reg = reg_results.drop("Baseline (average)")["MAE (days)"].idxmin()
print(f"Regression tree depth chosen on validation MAE: {best_reg_depth}")
reg_results.round(3)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].barh(reg_results.index, reg_results["MAE (days)"],
             color=[GREY if "Baseline" in n else (ORANGE if n == best_reg else BLUE) for n in reg_results.index])
axes[0].invert_yaxis()
axes[0].set_xlabel("Mean absolute error (days, lower is better)")
axes[0].set_title("Validation error by model")

samp = np.random.default_rng(RANDOM_STATE).choice(len(yr_valid), size=min(3000, len(yr_valid)), replace=False)
axes[1].scatter(yr_valid.values[samp], reg_preds[best_reg][samp], s=6, alpha=0.35, color=BLUE)
lim = [0, day_cap]
axes[1].plot(lim, lim, color="black", ls=":", lw=1)
axes[1].set_xlabel("Actual days"); axes[1].set_ylabel("Predicted days")
axes[1].set_title(f"{best_reg}: predicted vs. actual")

rf_r = reg_models["Random forest"]
imp_r = pd.Series(rf_r.named_steps["model"].feature_importances_, index=rf_r.named_steps["prep"].get_feature_names_out())
base_r = {}
for n, v in imp_r.items():
    raw = n.split("__", 1)[1]
    orig = next((c for c in categorical_features if raw.startswith(c + "_")), raw)
    base_r[orig] = base_r.get(orig, 0) + v
imp_r_orig = pd.Series(base_r).sort_values(ascending=False).head(10)
imp_r_orig.sort_values().plot.barh(ax=axes[2], color=BLUE)
axes[2].set_title("Random forest: drivers of review time"); axes[2].set_xlabel("Importance")
plt.tight_layout(); plt.show()

time_split_date = df["applieddate"].max() - pd.Timedelta(days=365)
is_test = (df["applieddate"] > time_split_date).values
Xt_train, Xt_test = X[~is_test], X[is_test]
yt_train, yt_test = y[~is_test], y[is_test]
print(f"Train: applications before {time_split_date.date()} ({len(Xt_train):,} permits, "
      f"{yt_train.mean():.1%} need repeat corrections)")
print(f"Test:  applications after  {time_split_date.date()} ({len(Xt_test):,} permits, "
      f"{yt_test.mean():.1%} need repeat corrections)")

def caught_at(y_true, p, share=0.2):
    pct, cum = gains(y_true, p)
    return cum[max(int(share * len(cum)) - 1, 0)]

temporal = []
for name in ["Logistic regression", "Classification tree", "Random forest"]:
    m = clone(models[name])
    m.fit(Xt_train, yt_train)
    p = m.predict_proba(Xt_test)[:, 1]
    temporal.append({
        "Model": name,
        "AUC (random split)": results.loc[name, "AUC"],
        "AUC (train past, test newest year)": roc_auc_score(yt_test, p),
        "Caught in top 20% (random split)": caught_at(y_valid, probs[name]),
        "Caught in top 20% (newest year)": caught_at(yt_test, p),
    })
temporal = pd.DataFrame(temporal).set_index("Model")

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(temporal))
ax.bar(x - 0.18, temporal["AUC (random split)"], 0.36, color=GREY, label="Random split")
ax.bar(x + 0.18, temporal["AUC (train past, test newest year)"], 0.36, color=BLUE, label="Train on past, test newest year")
ax.set_xticks(x); ax.set_xticklabels(temporal.index)
ax.set_ylim(0.5, 1); ax.set_ylabel("AUC"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Random split vs. realistic time-based test")
plt.tight_layout(); plt.show()
temporal.round(3)

b = results.loc["Baseline (majority)"]
best = results.loc[best_name]
rb = reg_results.loc["Baseline (average)"]
rbest = reg_results.loc[best_reg]
best_t = temporal["AUC (train past, test newest year)"].idxmax()
print("RESULTS SUMMARY")
print("-" * 70)
print(f"Data: {review_raw.shape[0]:,} {'permit' if PERMITS_ONLY else 'review-task'} records rolled up to {len(df):,} permits "
      f"(applied 2018 to {cutoff.date()}), {len(numeric_features) + len(categorical_features)} predictors.")
print()
print("MODEL 1: Will the permit need repeat corrections? (classification)")
print(f"  {any_corr_rate:.1%} of permits needed at least one round of corrections; "
      f"{rate:.1%} needed {MIN_REVIEW_CYCLES} or more review cycles (the target).")
print(f"  Baseline accuracy (always guess '{'repeat' if rate >= 0.5 else 'not repeat'}'): {b['Accuracy']:.1%}.")
print(f"  Best model: {best_name}, AUC {best['AUC']:.2f}, accuracy {best['Accuracy']:.1%}, recall {best['Recall']:.1%}.")
print(f"  Screening the riskiest 20% of applications catches {caught_20:.0%} of repeat-correction cases.")
print(f"  Top drivers: {', '.join(imp_orig.index[:5])}.")
print()
print("CONTRACTOR HISTORY")
for name, r in ablation.iterrows():
    print(f"  {name}: AUC {r['Without contractor history']:.3f} without -> {r['With contractor history']:.3f} with "
          f"({r['AUC gain']:+.3f}).")
print()
print("MODEL 2: How many days will city review take? (regression)")
print(f"  Median review time: {y_days[reg_ok].median():.0f} days under city control.")
print(f"  Baseline (always predict the average): MAE {rb['MAE (days)']:.0f} days.")
print(f"  Best model: {best_reg}, MAE {rbest['MAE (days)']:.0f} days, R2 {rbest['R2']:.2f}, "
      f"{rbest['Within 30 days']:.0%} of predictions within 30 days of actual.")
print(f"  Top drivers: {', '.join(imp_r_orig.index[:5])}.")
print()
print("TEMPORAL VALIDATION (train on past, test on newest 12 months)")
for name, r in temporal.iterrows():
    print(f"  {name}: AUC {r['AUC (random split)']:.3f} random split -> "
          f"{r['AUC (train past, test newest year)']:.3f} on the newest year.")

import json
from datetime import date

IS_DEMO_DATA = False   # leave False when running on the real Seattle CSVs

WEB_CAT = {"permitclass": 25, "permittypedesc": 25, "housingcategory": 25,
           "zoning": 40, "dwellingunittype": 25, "originalzip": 45}
WEB_NUM = ["log_cost", "cost_missing", "housingunitsadded", "housingunitsremoved", "has_related_landuse",
           "has_contractor", "log_contractor_prior", "contractor_prior_corr_rate", "standard_dadu_plan"]

w = df.copy()
w["log_contractor_prior"] = np.log1p(w["contractor_prior_permits"])
w_tr, w_va = w.loc[X_train.index], w.loc[X_valid.index]

def cat_text(series):
    return series.astype("object").where(series.notna(), "").astype(str).str.strip()

keep_levels = {}
for c, k in WEB_CAT.items():
    vc = cat_text(w_tr[c]).loc[lambda s: s != ""].value_counts()
    keep_levels[c] = list(vc[vc >= 30].head(k).index)

def norm_cat(series, c):
    t = cat_text(series)
    return np.where(t == "", "Unknown", np.where(t.isin(keep_levels[c]), t, "Other"))

num_stats = {}
for c in WEB_NUM:
    med = float(w_tr[c].median()) if w_tr[c].notna().any() else 0.0
    filled = w_tr[c].fillna(med)
    sd = float(filled.std()) or 1.0
    num_stats[c] = {"median": med, "mean": float(filled.mean()), "std": sd}

def design(frame):
    cols, names = [], []
    for c in WEB_NUM:
        st = num_stats[c]
        cols.append(((frame[c].fillna(st["median"]) - st["mean"]) / st["std"]).values)
        names.append(c)
    for c in WEB_CAT:
        v = norm_cat(frame[c], c)
        for lvl in keep_levels[c] + ["Other", "Unknown"]:
            cols.append((v == lvl).astype(float))
            names.append(f"{c}={lvl}")
    return np.column_stack(cols), names

Xw_tr, web_names = design(w_tr)
Xw_va, _ = design(w_va)
web_lr = LogisticRegression(C=1.0, max_iter=5000).fit(Xw_tr, w_tr["needs_corrections"])
p_va = web_lr.predict_proba(Xw_va)[:, 1]
web_auc = roc_auc_score(w_va["needs_corrections"], p_va)
print(f"Web model (contractor-known fields only): validation AUC {web_auc:.3f} "
      f"vs. {results.loc['Logistic regression', 'AUC']:.3f} for the full logistic regression")

coef = dict(zip(web_names, web_lr.coef_[0]))
cat_export = {}
for c in WEB_CAT:
    lv = {lvl: float(coef[f"{c}={lvl}"]) for lvl in keep_levels[c] + ["Other", "Unknown"]}
    shares = pd.Series(norm_cat(w_tr[c], c)).value_counts(normalize=True)
    cat_export[c] = {"levels": lv, "baseline": float(sum(lv[k] * shares.get(k, 0) for k in lv))}
num_export = {c: {**num_stats[c], "coef": float(coef[c])} for c in WEB_NUM}

# ---- Reference data the web page uses to check each field ----
def rate_table(col, min_n=5, top=300):
    t = cat_text(df[col])
    g = df.assign(_v=t).loc[lambda d: d["_v"] != ""].groupby("_v")["needs_corrections"].agg(["mean", "size"])
    g = g[g["size"] >= min_n].sort_values("size", ascending=False).head(top)
    return {k: {"rate": round(float(r["mean"]), 4), "n": int(r["size"])} for k, r in g.iterrows()}

value_lists = {c: rate_table(c) for c in ["permitclass", "permittypedesc", "housingcategory", "zoning", "dwellingunittype"]}
value_lists["originalzip"] = rate_table("originalzip", min_n=10)

def pct(series):
    s = series.dropna()
    return {f"p{q}": round(float(s.quantile(q / 100)), 0) for q in (1, 5, 50, 95, 99)} | {"n": int(len(s))}

cost_ranges = {"_all": pct(df["estprojectcost"])}
for (pc, pt), g in df.groupby([cat_text(df["permitclass"]), cat_text(df["permittypedesc"])]):
    if g["estprojectcost"].notna().sum() >= 30:
        cost_ranges[f"{pc}|{pt}"] = pct(g["estprojectcost"])
for pc, g in df.groupby(cat_text(df["permitclass"])):
    if g["estprojectcost"].notna().sum() >= 30:
        cost_ranges[f"{pc}|"] = pct(g["estprojectcost"])
units_ranges = {pc: pct(g["housingunitsadded"]) for pc, g in df.groupby(cat_text(df["permitclass"]))
                if g["housingunitsadded"].notna().sum() >= 30}

# Which review teams send projects back most often, by permit class (cycle-1 review tasks)
c1x = c1.merge(df[["permitnum"]], on="permitnum").copy()
c1x["pclass"] = cat_text(c1x["permitclass"])
c1x["corr"] = (c1x["reviewresultdesc"].astype(str).str.strip().str.lower() == "corrections required").astype(int)
team_rates = {}
for pc, g in list(c1x.groupby("pclass")) + [("_all", c1x)]:
    t = g.groupby("reviewtype")["corr"].agg(["mean", "size"])
    t = t[t["size"] >= 30].sort_values("mean", ascending=False).head(6)
    if len(t):
        team_rates[pc] = [{"team": str(k), "rate": round(float(r["mean"]), 4), "n": int(r["size"])} for k, r in t.iterrows()]

if PERMITS_ONLY:
    team_rates = {}  # no per-team results without the Plan Review data

# Contractor history as of the end of the data (same smoothing as section 5c)
city_rate_end = float(hist["needs_corrections"].mean())
ch = hist.dropna(subset=["contractor"]).groupby("contractor")["needs_corrections"].agg(["sum", "size"])
ch = ch[ch["size"] >= 2]
contractors = {k: [int(r["size"]), int(r["sum"])] for k, r in ch.iterrows()}

# Format of related land use permit numbers, e.g. 3038227-LU
mup = review_raw["relatedmup"].dropna().astype(str).str.strip()
mup_regex = r"^\d{6,7}-LU$"
mup_match = float(mup.str.match(mup_regex, case=False).mean()) if len(mup) else 0.0

pv = pd.Series(p_va)
model_export = {
    "meta": {
        "generated": str(date.today()), "demo": IS_DEMO_DATA,
        "source": ("City of Seattle open data: Building Permits (76t5-zqzr)" if PERMITS_ONLY else
                   "City of Seattle open data: Plan Review (tqk8-y2z5) and Building Permits (76t5-zqzr)"),
        "min_review_cycles": MIN_REVIEW_CYCLES, "any_correction_rate": round(any_corr_rate, 4),
        "median_city_days_by_cycles": {k: float(v) for k, v in days.items()},
        "permits_trained": int(len(w_tr)), "permits_validated": int(len(w_va)),
        "applied_from": str(df["applieddate"].min().date()), "applied_to": str(df["applieddate"].max().date()),
        "base_rate": round(float(df["needs_corrections"].mean()), 4), "validation_auc": round(float(web_auc), 4),
        "score_percentiles": [round(float(pv.quantile(q / 100)), 4) for q in range(0, 101, 5)],
    },
    "model": {"intercept": float(web_lr.intercept_[0]), "numeric": num_export, "categorical": cat_export,
              "cost_cap": float(cap), "smooth_k": SMOOTH_K, "city_rate_end": city_rate_end},
    "reference": {"values": value_lists, "cost_ranges": cost_ranges, "units_ranges": units_ranges,
                  "review_teams": team_rates, "contractors": contractors,
                  "mup_regex": mup_regex if mup_match >= 0.8 else None},
}

# ---- Score a draft exactly the way the web page does, and check it against scikit-learn ----
def draft_features(d):
    m = model_export["model"]
    cost = pd.to_numeric(d.get("EstProjectCost"), errors="coerce")
    cost = np.nan if (pd.isna(cost) or cost <= 0) else min(cost, m["cost_cap"])
    name = str(d.get("ContractorCompanyName") or "").upper().strip()
    n, corr = model_export["reference"]["contractors"].get(name, [0, 0])
    row = {
        "log_cost": np.log10(cost + 1) if not pd.isna(cost) else np.nan,
        "cost_missing": int(pd.isna(cost)),
        "housingunitsadded": pd.to_numeric(d.get("HousingUnitsAdded"), errors="coerce"),
        "housingunitsremoved": pd.to_numeric(d.get("HousingUnitsRemoved"), errors="coerce"),
        "has_related_landuse": int(bool(str(d.get("RelatedMup") or "").strip())),
        "has_contractor": int(bool(name)),
        "log_contractor_prior": np.log1p(n),
        "contractor_prior_corr_rate": (corr + m["smooth_k"] * m["city_rate_end"]) / (n + m["smooth_k"]),
        "standard_dadu_plan": int(str(d.get("StandardPlan") or "").strip().lower() in ("yes", "true", "1", "y")),
    }
    for c, field in [("permitclass", "PermitClass"), ("permittypedesc", "PermitTypeDesc"),
                     ("housingcategory", "HousingCategory"), ("zoning", "Zoning"),
                     ("dwellingunittype", "DwellingUnitType"), ("originalzip", "OriginalZip")]:
        v = str(d.get(field) or "").strip()
        row[c] = v[:5] if c == "originalzip" else v
    return row

def score_draft(d):
    m = model_export["model"]
    f = draft_features(d)
    z = m["intercept"]
    for c, st in m["numeric"].items():
        x = st["median"] if pd.isna(f[c]) else f[c]
        z += st["coef"] * (x - st["mean"]) / st["std"]
    for c, info in m["categorical"].items():
        v = f[c]
        match = next((k for k in info["levels"] if k not in ("Other", "Unknown") and k.lower() == v.lower()), None)
        z += info["levels"][match if match else ("Unknown" if v == "" else "Other")]
    return 1 / (1 + np.exp(-z))

# Check: rows with no contractor, rebuilt as drafts, must score the same as scikit-learn
chk = w_va[w_va["has_contractor"] == 0].head(200)
drafts = [{"PermitClass": r.permitclass, "PermitTypeDesc": r.permittypedesc, "HousingCategory": r.housingcategory,
           "Zoning": r.zoning, "DwellingUnitType": r.dwellingunittype, "OriginalZip": r.originalzip,
           "EstProjectCost": r.estprojectcost, "HousingUnitsAdded": r.housingunitsadded,
           "HousingUnitsRemoved": r.housingunitsremoved, "RelatedMup": "1234567-LU" if r.has_related_landuse else "",
           "StandardPlan": "yes" if r.standard_dadu_plan else "no", "ContractorCompanyName": ""}
          for r in chk.itertuples()]
drafts = [{k: ("" if (not isinstance(v, str) and pd.isna(v)) else v) for k, v in d.items()} for d in drafts]
mine = np.array([score_draft(d) for d in drafts])
sk = web_lr.predict_proba(design(chk.assign(contractor_prior_corr_rate=city_rate_end, log_contractor_prior=0.0))[0])[:, 1]
print(f"Max difference between draft scoring and scikit-learn: {np.abs(mine - sk).max():.2e}")

# Test cases the web page re-checks on load, so a broken model file is caught
model_export["tests"] = [{"draft": d, "p": round(float(score_draft(d)), 6)} for d in drafts[:5]]

with open("permit_model.json", "w") as fh:
    json.dump(model_export, fh, separators=(",", ":"), default=str)
print(f"Wrote permit_model.json ({os.path.getsize('permit_model.json')/1e3:.0f} KB)")
try:
    from google.colab import files
    files.download("permit_model.json")
except ImportError:
    pass