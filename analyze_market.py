#!/usr/bin/env python3
"""Clean the scraped listings and create portfolio-ready analysis outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOMS = {"ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5, "SIX": 6}
CITY_LABELS = {"bucuresti": "Bucharest", "cluj": "Cluj", "timisoara": "Timișoara"}
COLORS = {"Bucharest": "#2563eb", "Cluj": "#16a34a", "Timișoara": "#ea580c"}


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    df = pd.read_csv(path)
    raw_count = len(df)

    for column in ["title", "city", "neighborhood", "agency", "description", "tags"]:
        df[column] = df[column].fillna("").astype(str).str.strip()
    for column in ["price", "price_per_sqm", "area_sqm"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["city_name"] = df["city"].map(CITY_LABELS).fillna(df["city"].str.title())
    df["transaction_label"] = df["transaction"].map({"SELL": "Sale", "RENT": "Rent"}).fillna(df["transaction"])
    df["rooms_number"] = df["rooms"].map(ROOMS)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df["published_date"] = df["published_at"].dt.date.astype("string")
    df["price_eur"] = df["price"]
    df["price_per_sqm_eur"] = df["price_per_sqm"]
    df["monthly_rent_eur"] = df["price"].where(df["transaction"].eq("RENT"))
    df["sale_price_eur"] = df["price"].where(df["transaction"].eq("SELL"))

    # Conservative validity rules remove obvious parser/source errors while
    # keeping legitimate high-end listings for median-based analysis.
    sale_ok = (
        df["transaction"].eq("SELL")
        & df["price"].between(20_000, 5_000_000)
        & df["price_per_sqm"].between(300, 15_000)
    )
    rent_ok = (
        df["transaction"].eq("RENT")
        & df["price"].between(100, 10_000)
        & df["price_per_sqm"].between(2, 100)
    )
    df["valid_for_analysis"] = (
        (sale_ok | rent_ok)
        & df["area_sqm"].between(15, 300)
        & df["currency"].eq("EUR")
        & df["listing_id"].notna()
    )

    # Flag statistical outliers rather than deleting them. This is useful for
    # transparent portfolio work and protects medians from luxury listings.
    df["statistical_outlier"] = False
    for _, index in df[df["valid_for_analysis"]].groupby(["city_name", "transaction"], observed=True).groups.items():
        values = df.loc[index, "price_per_sqm_eur"]
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            df.loc[index, "statistical_outlier"] = values.lt(q1 - 1.5 * iqr) | values.gt(q3 + 1.5 * iqr)

    clean = df[df["valid_for_analysis"]].copy()
    return clean, {"raw_rows": raw_count, "clean_rows": len(clean), "removed_rows": raw_count - len(clean)}


def build_summaries(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    city_rows: list[dict[str, object]] = []
    for city, group in df.groupby("city_name", observed=True):
        sales = group[group["transaction"].eq("SELL")]
        rents = group[group["transaction"].eq("RENT")]
        sale_price = sales["price_eur"].median()
        rent_price = rents["price_eur"].median()
        city_rows.append(
            {
                "city": city,
                "sale_listings": len(sales),
                "rent_listings": len(rents),
                "median_sale_price_eur": round(sale_price, 2) if pd.notna(sale_price) else None,
                "median_sale_price_per_sqm_eur": round(sales["price_per_sqm_eur"].median(), 2),
                "median_monthly_rent_eur": round(rent_price, 2) if pd.notna(rent_price) else None,
                "median_rent_per_sqm_eur": round(rents["price_per_sqm_eur"].median(), 2),
                "estimated_gross_yield_pct": round((rent_price * 12 / sale_price) * 100, 2)
                if pd.notna(sale_price) and sale_price
                else None,
            }
        )
    city_summary = pd.DataFrame(city_rows).sort_values("city")

    grouped = (
        df[df["neighborhood"].ne("")]
        .groupby(["city_name", "neighborhood", "transaction_label"], observed=True)
        .agg(
            listings=("listing_id", "nunique"),
            median_price_eur=("price_eur", "median"),
            median_price_per_sqm_eur=("price_per_sqm_eur", "median"),
            median_area_sqm=("area_sqm", "median"),
        )
        .reset_index()
    )
    grouped["median_price_eur"] = grouped["median_price_eur"].round(2)
    grouped["median_price_per_sqm_eur"] = grouped["median_price_per_sqm_eur"].round(2)
    grouped["median_area_sqm"] = grouped["median_area_sqm"].round(2)

    output_dir.mkdir(parents=True, exist_ok=True)
    city_summary.to_csv(output_dir / "city_summary.csv", index=False)
    grouped.sort_values(["city_name", "transaction_label", "listings"], ascending=[True, True, False]).to_csv(
        output_dir / "neighborhood_summary.csv", index=False
    )
    return city_summary, grouped


def save_charts(df: pd.DataFrame, city_summary: pd.DataFrame, neighborhood_summary: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    ordered = [city for city in ["Bucharest", "Cluj", "Timișoara"] if city in set(city_summary["city"])]

    def bar_chart(column: str, title: str, ylabel: str, filename: str) -> None:
        values = city_summary.set_index("city").reindex(ordered)[column]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(values.index, values.values, color=[COLORS[c] for c in values.index])
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        for i, value in enumerate(values.values):
            ax.text(i, value, f"€{value:,.0f}", ha="center", va="bottom", fontsize=10)
        fig.tight_layout()
        fig.savefig(figures_dir / filename, dpi=180)
        plt.close(fig)

    bar_chart(
        "median_sale_price_per_sqm_eur",
        "Median sale price per square meter",
        "EUR / m²",
        "01_median_sale_price_per_sqm.png",
    )
    bar_chart("median_monthly_rent_eur", "Median monthly apartment rent", "EUR / month", "02_median_monthly_rent.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, transaction, title, ylabel in [
        (axes[0], "SELL", "Sale price per m²", "EUR / m²"),
        (axes[1], "RENT", "Monthly rent", "EUR / month"),
    ]:
        plot_data = [df[(df["city_name"].eq(city)) & df["transaction"].eq(transaction)]["price_per_sqm_eur" if transaction == "SELL" else "price_eur"] for city in ordered]
        ax.boxplot(plot_data, tick_labels=ordered, patch_artist=True, boxprops={"facecolor": "#dbeafe"})
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Market distributions after quality filtering", x=0.05, ha="left", weight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(figures_dir / "03_market_distributions.png", dpi=180)
    plt.close(fig)

    sale = neighborhood_summary[neighborhood_summary["transaction_label"].eq("Sale")].copy()
    sale = sale[sale["listings"] >= 3].sort_values("median_price_per_sqm_eur", ascending=False).head(12)
    if not sale.empty:
        sale["label"] = sale["city_name"] + " — " + sale["neighborhood"]
        fig, ax = plt.subplots(figsize=(9, 6))
        sale = sale.sort_values("median_price_per_sqm_eur")
        ax.barh(sale["label"], sale["median_price_per_sqm_eur"], color=[COLORS[c] for c in sale["city_name"]])
        ax.set_title("Most expensive neighborhoods by sale price/m²", loc="left", weight="bold")
        ax.set_xlabel("Median EUR / m²; minimum 3 listings")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures_dir / "04_top_sale_neighborhoods.png", dpi=180)
        plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/listings.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    clean, counts = load_and_clean(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output_dir / "listings_clean.csv", index=False)
    city_summary, neighborhood_summary = build_summaries(clean, args.output_dir)
    save_charts(clean, city_summary, neighborhood_summary, args.figures_dir)

    print(f"Raw rows: {counts['raw_rows']:,}")
    print(f"Analysis-ready rows: {counts['clean_rows']:,}")
    print(f"Removed invalid rows: {counts['removed_rows']:,}")
    print("\nCity summary:")
    print(city_summary.to_string(index=False))


if __name__ == "__main__":
    main()
