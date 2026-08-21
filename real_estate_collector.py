#!/usr/bin/env python3
"""Collect apartment listing metadata from Storia.ro for Romanian cities.

The collector reads the JSON data already present in Storia's public search
result pages. It does not open individual ads or collect phone numbers,
names, or other contact details.

Example:
    python real_estate_collector.py --cities bucuresti cluj timisoara \
        --transactions sale rent --max-pages 3 --output listings.csv

Use the data for analysis in accordance with the source site's terms and
robots.txt. A small delay is used between requests by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


BASE_URL = "https://www.storia.ro"
USER_AGENT = "RomanianRealEstateResearch/1.0 (+non-commercial data analysis)"

CITY_SLUGS = {
    "bucuresti": "bucuresti",
    "bucharest": "bucuresti",
    "cluj": "cluj",
    "cluj-napoca": "cluj",
    # Storia nests Timișoara below the Timiș county path.
    "timisoara": "timis/timisoara",
    "timișoara": "timis/timisoara",
}

TRANSACTION_CONFIG = {
    "sale": ("vanzare", "SELL"),
    "rent": ("inchiriere", "RENT"),
}

CSV_FIELDS = [
    "collected_at_utc",
    "source",
    "listing_id",
    "title",
    "transaction",
    "city",
    "neighborhood",
    "county",
    "price",
    "currency",
    "price_per_sqm",
    "area_sqm",
    "rooms",
    "floor",
    "seller_type",
    "agency",
    "published_at",
    "url",
    "description",
    "tags",
    "image_count",
    "promoted",
    "private_owner",
]


@dataclass
class Listing:
    collected_at_utc: str
    source: str
    listing_id: str
    title: str
    transaction: str
    city: str
    neighborhood: str
    county: str
    price: float | None
    currency: str
    price_per_sqm: float | None
    area_sqm: float | None
    rooms: str
    floor: str
    seller_type: str
    agency: str
    published_at: str
    url: str
    description: str
    tags: str
    image_count: int | None
    promoted: bool
    private_owner: bool


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def money_value(value: Any) -> tuple[float | None, str]:
    if not isinstance(value, dict):
        return None, ""
    raw = value.get("value")
    try:
        return (float(raw) if raw is not None else None), clean_text(value.get("currency"))
    except (TypeError, ValueError):
        return None, clean_text(value.get("currency"))


def first_location(item: dict[str, Any], city: str) -> tuple[str, str, str]:
    location = item.get("location") or {}
    address = location.get("address") or {}
    reverse = location.get("reverseGeocoding") or {}
    locations = reverse.get("locations") or []

    neighborhood = ""
    county = clean_text((address.get("province") or {}).get("name"))
    for place in locations:
        level = clean_text(place.get("locationLevel")).lower()
        name = clean_text(place.get("name"))
        if level in {"district", "neighborhood", "quarter", "city_district"} and not neighborhood:
            neighborhood = name
        if level in {"county", "province", "region"} and not county:
            county = name
    return city, neighborhood, county


def listing_from_item(item: dict[str, Any], city: str, transaction: str) -> Listing:
    price, currency = money_value(item.get("totalPrice"))
    if price is None:
        price, currency = money_value(item.get("rentPrice"))
    price_per_sqm, _ = money_value(item.get("pricePerSquareMeter"))
    city_name, neighborhood, county = first_location(item, city)

    agency = clean_text((item.get("agency") or {}).get("name"))
    seller_type = "private_owner" if item.get("isPrivateOwner") else clean_text(
        item.get("extendedAdvertiserType") or (item.get("agency") or {}).get("type")
    )
    href = clean_text(item.get("href"))
    if href.startswith("[lang]/"):
        href = href.replace("[lang]/", "ro/", 1)
    url = urllib.parse.urljoin(BASE_URL + "/", href)

    tags = item.get("tags") or []
    tag_values = [clean_text(tag.get("value")) for tag in tags if isinstance(tag, dict)]
    collected = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return Listing(
        collected_at_utc=collected,
        source="storia.ro",
        listing_id=clean_text(item.get("id")),
        title=clean_text(item.get("title")),
        transaction=transaction,
        city=city_name,
        neighborhood=neighborhood,
        county=county,
        price=price,
        currency=currency,
        price_per_sqm=price_per_sqm,
        area_sqm=float(item["areaInSquareMeters"]) if item.get("areaInSquareMeters") is not None else None,
        rooms=clean_text(item.get("roomsNumber")),
        floor=clean_text(item.get("floorNumber")),
        seller_type=seller_type,
        agency=agency,
        published_at=clean_text(item.get("createdAtFirst") or item.get("dateCreated")),
        url=url,
        description=clean_text(item.get("shortDescription")),
        tags="|".join(tag_values),
        image_count=int(item["totalPossibleImages"]) if item.get("totalPossibleImages") is not None else None,
        promoted=bool(item.get("isPromoted")),
        private_owner=bool(item.get("isPrivateOwner")),
    )


def fetch_json_page(url: str, timeout: int) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        html = response.read().decode("utf-8", errors="replace")

    match = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, flags=re.DOTALL)
    if not match:
        raise RuntimeError("The page did not contain Storia's embedded listing data")
    return json.loads(match.group(1))


def robots_allowed(url: str, timeout: int) -> bool:
    robots_url = urllib.parse.urljoin(BASE_URL, "/robots.txt")
    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(robots_url)
    try:
        request = urllib.request.Request(robots_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            parser.parse(response.read().decode("utf-8", errors="replace").splitlines())
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not read robots.txt; refusing to scrape: {exc}") from exc
    return parser.can_fetch(USER_AGENT, url)


def collect(
    cities: Iterable[str],
    transactions: Iterable[str],
    max_pages: int,
    delay: float,
    timeout: int,
) -> list[Listing]:
    rows: list[Listing] = []
    seen: set[tuple[str, str]] = set()

    for city_input in cities:
        city_key = city_input.lower().strip()
        city_slug = CITY_SLUGS.get(city_key)
        if not city_slug:
            raise ValueError(f"Unsupported city '{city_input}'. Choose Bucharest, Cluj, or Timisoara.")
        city_label = "timisoara" if city_slug == "timis/timisoara" else city_slug

        for transaction_input in transactions:
            if transaction_input not in TRANSACTION_CONFIG:
                raise ValueError(f"Unsupported transaction '{transaction_input}'. Choose sale or rent.")
            transaction_slug, transaction_code = TRANSACTION_CONFIG[transaction_input]
            page = 1
            total_pages = 1

            while page <= min(max_pages, total_pages):
                url = f"{BASE_URL}/ro/rezultate/{transaction_slug}/apartament/{city_slug}?page={page}"
                if not robots_allowed(url, timeout):
                    raise PermissionError(f"robots.txt does not allow fetching {url}")
                print(f"Fetching {city_slug} / {transaction_input}, page {page} ...", file=sys.stderr)
                try:
                    payload = fetch_json_page(url, timeout)
                except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, RuntimeError) as exc:
                    print(f"Skipping page after error: {exc}", file=sys.stderr)
                    break

                try:
                    search_ads = payload["props"]["pageProps"]["data"]["searchAds"]
                    items = search_ads.get("items") or []
                    pagination = search_ads.get("pagination") or {}
                    total_pages = int(pagination.get("totalPages") or 1)
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(f"Unexpected Storia page structure: {exc}") from exc

                for item in items:
                    if not isinstance(item, dict):
                        continue
                    key = (clean_text(item.get("id")), transaction_code)
                    if key in seen or not key[0]:
                        continue
                    seen.add(key)
                    rows.append(listing_from_item(item, city_label, transaction_code))

                if page < min(max_pages, total_pages):
                    time.sleep(delay)
                page += 1
    return rows


def write_output(rows: list[Listing], path: Path, append: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    mode = "a" if append and path.exists() else "w"
    if suffix == ".json":
        existing: list[dict[str, Any]] = []
        if mode == "a":
            existing = json.loads(path.read_text(encoding="utf-8"))
        existing.extend(asdict(row) for row in rows)
        path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if suffix != ".csv":
        raise ValueError("Output must end in .csv or .json")
    with path.open(mode, newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if mode == "w":
            writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cities", nargs="+", default=["bucuresti", "cluj", "timisoara"], help="Cities to collect")
    parser.add_argument("--transactions", nargs="+", choices=sorted(TRANSACTION_CONFIG), default=["sale", "rent"])
    parser.add_argument("--max-pages", type=int, default=2, help="Maximum pages per city/transaction (default: 2)")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay between page requests in seconds (default: 2)")
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout in seconds (default: 30)")
    parser.add_argument("--output", type=Path, default=Path("data/listings.csv"), help=".csv or .json output path")
    parser.add_argument("--append", action="store_true", help="Append to an existing output file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_pages < 1 or args.delay < 0 or args.timeout < 1:
        print("--max-pages must be >= 1; --delay must be >= 0; --timeout must be >= 1", file=sys.stderr)
        return 2
    try:
        rows = collect(args.cities, args.transactions, args.max_pages, args.delay, args.timeout)
        write_output(rows, args.output, args.append)
    except (PermissionError, RuntimeError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Collected {len(rows)} unique listings into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
