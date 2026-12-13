"""Reproduce the Google Play Store audit, EDA charts and feature dataset."""
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT
RESULTS = ROOT
SOURCE = DATA / "googleplaystore.csv"


def audit(frame):
    return pd.DataFrame({
        "dtype": frame.dtypes.astype(str),
        "missing": frame.isna().sum(),
        "missing_pct": frame.isna().mean().mul(100).round(2),
        "distinct": frame.nunique(),
    })


def clean(raw):
    """Parse documented formats and retain records with valid core fields."""
    frame = raw.copy()
    frame.columns = frame.columns.str.lower().str.replace(" ", "_")
    for column in frame.select_dtypes(include="object"):
        frame[column] = frame[column].str.strip()
    frame = frame.replace("", pd.NA)
    duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().copy()

    date = pd.to_datetime(frame["last_updated"], format="%B %d, %Y", errors="coerce")
    reviews = pd.to_numeric(frame["reviews"].where(frame["reviews"].str.fullmatch(r"\d+", na=False)), errors="coerce")
    installs = frame["installs"].str.extract(r"^(\d[\d,]*)\+?$")[0]
    installs = pd.to_numeric(installs.str.replace(",", "", regex=False), errors="coerce")
    price = pd.to_numeric(frame["price"].str.lstrip("$"), errors="coerce")
    rating = pd.to_numeric(frame["rating"], errors="coerce")
    size = frame["size"].str.extract(r"^(\d+(?:\.\d+)?)([Mk])$")
    size_mb = pd.to_numeric(size[0], errors="coerce") * size[1].map({"M": 1, "k": .001})

    checks = pd.DataFrame({
        "missing_app": frame["app"].isna(),
        "malformed_category": ~frame["category"].str.fullmatch(r"[A-Z_]+", na=False),
        "bad_update_date": date.isna(),
        "bad_reviews": reviews.isna(),
        "bad_installs": installs.isna(),
        "bad_price": price.isna() | price.lt(0),
        "invalid_rating": frame["rating"].notna() & ~rating.between(1, 5),
        "bad_type": frame["type"].notna() & ~frame["type"].isin(["Free", "Paid"]),
        "price_type_mismatch": (frame["type"].eq("Free") & price.gt(0)) | (frame["type"].eq("Paid") & price.eq(0)),
    })
    print("Invalid-field counts after deduplication (flags can overlap):")
    print(checks.sum().to_string())
    print("Flagged rows:\n", frame.loc[checks.any(axis=1),
          ["app", "category", "rating", "reviews", "installs", "price", "type", "last_updated"]].to_string())
    keep = ~checks.any(axis=1)
    frame = frame.loc[keep].copy()
    frame["last_updated"] = date[keep]
    frame["reviews"] = reviews[keep].astype("int64")
    frame["installs"] = installs[keep].astype("int64")
    frame["price"] = price[keep].astype(float)
    frame["rating"] = rating[keep]
    frame["size"] = size_mb[keep]
    inferred = int(frame["type"].isna().sum())
    frame["type"] = frame["type"].fillna(frame["price"].gt(0).map({True: "Paid", False: "Free"}))
    print(f"Removed {duplicates} exact/whitespace-equivalent duplicates and {(~keep).sum()} invalid rows.")
    print(f"Inferred {inferred} missing type values from price.")
    print(f"Retained {frame['app'].duplicated().sum()} additional rows sharing an app title.")
    assert frame["rating"].dropna().between(1, 5).all()
    assert frame[["reviews", "installs", "price"]].ge(0).all().all()
    assert frame["size"].dropna().gt(0).all()
    return frame


def engineer(cleaned):
    """Compute row-level features and a fixed-date historical recency measure."""
    frame = cleaned.copy()
    reference = pd.Timestamp("2018-09-01")
    frame["update_age_days"] = (reference - frame["last_updated"]).dt.days
    frame["update_month"] = frame["last_updated"].dt.month
    frame["updated_on_weekend"] = frame["last_updated"].dt.dayofweek.ge(5)
    frame["log_installs_floor"] = np.log1p(frame["installs"])
    frame["log_review_count"] = np.log1p(frame["reviews"])
    frame["reviews_per_1000_reported_installs"] = 1000 * frame["reviews"].div(
        frame["installs"].where(frame["installs"].gt(0))
    )
    frame["price_band"] = pd.cut(
        frame["price"], [-np.inf, 0, 1, 5, np.inf],
        labels=["Free", "Up to $1", "Over $1 to $5", "Over $5"],
    )
    frame["size_band"] = pd.cut(
        frame["size"], [0, 10, 30, np.inf], labels=["Up to 10 MB", "Over 10 to 30 MB", "Over 30 MB"]
    )
    frame["genre_count"] = frame["genres"].str.split(";").str.len().astype("Int64")
    # Convert only explicit minimum-version records to the Android major version.
    frame["android_min_major"] = frame["android_ver"].str.extract(
        r"^(\d+)(?:\.\d+)*(?:\s+and up)$"
    )[0].astype("Int64")

    features = frame.columns.difference(cleaned.columns, sort=False)
    assert len(features) == 10 and len(frame) == len(cleaned)
    assert frame["update_age_days"].ge(0).all()
    assert frame["update_month"].between(1, 12).all()
    assert frame["updated_on_weekend"].dtype == bool
    assert frame["log_installs_floor"].ge(0).all() and frame["log_review_count"].ge(0).all()
    assert frame["price_band"].eq("Free").equals(frame["price"].eq(0))
    assert frame["size_band"].isna().equals(frame["size"].isna())
    assert frame["genre_count"].dropna().gt(0).all()
    assert frame["genre_count"].isna().equals(frame["genres"].isna())
    assert frame["android_min_major"].dropna().gt(0).all()
    explicit_minimum = frame["android_ver"].str.fullmatch(r"\d+(?:\.\d+)*\s+and up", na=False)
    assert frame["android_min_major"].notna().equals(explicit_minimum)
    ratio = frame["reviews_per_1000_reported_installs"]
    assert ratio.isna().equals(frame["installs"].eq(0))
    assert np.isfinite(ratio.dropna()).all() and ratio.dropna().ge(0).all()
    audit(frame[features]).to_csv(RESULTS / "feature_validation.csv")
    return frame


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=145, bbox_inches="tight")
    plt.close(fig)


def explore(frame):
    numeric = ["rating", "reviews", "installs", "price", "size"]
    frame[numeric].describe(percentiles=[.25, .5, .75, .95, .99]).T.to_csv(RESULTS / "numeric_summary.csv")
    frame[["category", "type", "content_rating", "genres", "android_ver"]].describe().T.to_csv(
        RESULTS / "categorical_summary.csv"
    )
    stats = frame.groupby("type").agg(
        listings=("app", "size"), ratings=("rating", "count"),
        median_rating=("rating", "median"), median_installs=("installs", "median"),
    )
    stats["rating_coverage_pct"] = 100 * stats["ratings"] / stats["listings"]
    stats.to_csv(RESULTS / "type_summary.csv")
    categories = frame.groupby("category").agg(
        listings=("app", "size"), median_installs=("installs", "median"),
        median_rating=("rating", "median"),
    ).sort_values("listings", ascending=False)
    categories.to_csv(RESULTS / "category_summary.csv")

    fences = []
    for name in numeric + ["update_age_days", "log_review_count"]:
        values = frame[name].dropna()
        q1, q3 = values.quantile([.25, .75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        fences.append((name, len(values), low, high, int(((values < low) | (values > high)).sum())))
    pd.DataFrame(fences, columns=["column", "observed", "lower_fence", "upper_fence", "flagged"]).to_csv(
        RESULTS / "outlier_audit.csv", index=False
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, field, label, color in zip(
        axes.ravel(), ["rating", "log_review_count", "size", "update_age_days"],
        ["User rating (1–5)", "ln(1 + review count)", "App size (MB)", "Days since last update"],
        ["#1B6C85", "#785391", "#387E66", "#AE573B"],
    ):
        ax.hist(frame[field].dropna(), bins=26, color=color, edgecolor="white")
        ax.set(xlabel=label, ylabel="Listings")
    save_figure(fig, "01_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    categories.head(10)["listings"].sort_values().plot.barh(ax=axes[0], color="#1B6C85")
    axes[0].set(xlabel="Listings", ylabel="", title="Ten most represented categories")
    groups = [frame.loc[frame["type"].eq(kind), "rating"].dropna() for kind in stats.index]
    axes[1].boxplot(groups)
    axes[1].set_xticks(range(1, len(groups) + 1), stats.index)
    axes[1].set(ylabel="User rating (1–5)", title="Observed ratings by pricing type")
    save_figure(fig, "02_categories_and_ratings.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for kind, group in frame.groupby("type"):
        ax.scatter(group["log_installs_floor"], group["log_review_count"], s=12, alpha=.23, label=kind)
    ax.set(xlabel="ln(1 + reported install floor)", ylabel="ln(1 + review count)",
           title="Review counts across reported install tiers")
    ax.legend()
    save_figure(fig, "03_installs_reviews.png")

    corr = frame[numeric + ["update_age_days"]].corr(method="spearman")
    corr.to_csv(RESULTS / "spearman.csv")
    fig, ax = plt.subplots(figsize=(8, 6))
    matrix = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    display_names = ["Rating", "Reviews", "Installs", "Price", "Size", "Update age"]
    ax.set_xticks(range(len(corr)), display_names, rotation=30, ha="right")
    ax.set_yticks(range(len(corr)), display_names)
    for row in range(len(corr)):
        for col in range(len(corr)):
            value = corr.iat[row, col]
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > .6 else "#20252B")
    ax.set_title("Spearman rank correlations")
    fig.colorbar(matrix, ax=ax, label="Spearman ρ")
    save_figure(fig, "04_correlations.png")

    # Use a minimum group size to keep subgroup summaries interpretable.
    groups = frame.groupby(["category", "type"]).agg(
        listings=("app", "size"), median_installs=("installs", "median"))
    groups = groups.loc[groups["listings"].ge(20)]
    groups.to_csv(RESULTS / "category_type_summary.csv")
    matrix = groups["median_installs"].unstack().reindex(categories.index[:8])
    fig, ax = plt.subplots(figsize=(10, 6))
    np.log10(matrix + 1).plot.barh(ax=ax, color=["#1B6C85", "#AE573B"])
    ax.invert_yaxis()
    ax.set(xlabel="log₁₀(1 + median reported installs)", ylabel="",
           title="Installs by category and pricing type (groups of 20 or more)")
    save_figure(fig, "05_category_type_installs.png")

    monthly = frame.groupby(frame["last_updated"].dt.to_period("M")).size()
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"), fill_value=0)
    monthly.rename("listings").to_csv(RESULTS / "update_month_summary.csv", index_label="month")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly.index.to_timestamp(), monthly, color="#1B6C85")
    ax.set(xlabel="Month of last recorded update", ylabel="Listings",
           title="Last-update dates in the historical dataset")
    save_figure(fig, "06_last_update.png")

    sensitive = frame.drop_duplicates("app")
    print("Title-level sensitivity (first row per title):")
    print(sensitive.groupby("type")["installs"].median().to_string())


def main():
    RESULTS.mkdir(exist_ok=True)
    raw = pd.read_csv(SOURCE)
    print(f"SHA-256: {hashlib.sha256(SOURCE.read_bytes()).hexdigest()}")
    print(f"Original shape {raw.shape}, deep memory {raw.memory_usage(deep=True).sum():,} bytes.")
    print(f"Raw exact duplicates: {raw.duplicated().sum()}.")
    print(f"Raw size recorded as varies by device: {raw['Size'].eq('Varies with device').sum()}.")
    print(raw.head(5).to_string(index=False))
    raw_audit = audit(raw)
    raw_audit.to_csv(RESULTS / "raw_audit.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    raw_audit["missing_pct"].loc[lambda s: s.gt(0)].sort_values().plot.barh(ax=ax, color="#AE573B")
    ax.set(xlabel="Missing records (%)", title="Missing values in the original CSV")
    save_figure(fig, "00_missingness.png")
    cleaned = clean(raw)
    audit(cleaned).to_csv(RESULTS / "cleaned_audit.csv")
    result = engineer(cleaned)
    explore(result)
    result.to_csv(DATA / "googleplaystore_processed.csv", index=False)
    print(f"Cleaned shape {cleaned.shape}. Final shape {result.shape}.")
    print(audit(result).to_string())


if __name__ == "__main__":
    main()
