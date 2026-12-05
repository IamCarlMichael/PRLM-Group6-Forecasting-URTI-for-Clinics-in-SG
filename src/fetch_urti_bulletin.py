"""Automate weekly URTI attendance from CDA infectious-disease bulletin PDFs.

Scrapes the public CDA year index pages, downloads new bulletin PDFs, extracts
the Acute Upper Respiratory Infections average daily polyclinic attendance, and
appends/updates `data/raw/urti-attendance/urti_weekly.csv`.

No API key required. Safe to run on a schedule with weather collection.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

from urti_weekly_store import DEFAULT_FILE, load_weekly_urti, upsert_week

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "raw" / "urti-attendance" / "bulletins"
INDEX_TMPL = "https://www.cda.gov.sg/resources/weekly-infectious-diseases-bulletin-{year}/"
PDF_HREF_RE = re.compile(
    r'href="(https://isomer-user-content\.by\.gov\.sg/[^"]+\.pdf)"',
    re.I,
)
WEEK_LABEL_RE = re.compile(r"(?P<year>20\d{2})_week_(?P<week>\d+)", re.I)
EW_IN_URL_RE = re.compile(r"EW[_\s-]*(?P<week>\d+)", re.I)

# Same-month: "EPIDEMIOLOGICAL WEEK 47   22 - 28 Nov 2026"
EPI_SAME_MONTH_RE = re.compile(
    r"EPIDEMIOLOGICAL\s+WEEK\s*(?P<week>\d+)\s+"
    r"(?P<d1>\d{1,2})\s*[-–]\s*(?P<d2>\d{1,2})\s+"
    r"(?P<mon>[A-Za-z]{3})\s+(?P<year>20\d{2})",
    re.I,
)
# Cross-month: "27 Apr - 3 May 2025" or "30 Nov 2025 - 6 Dec 2025"
# Also tolerates a wrong/old year on the start side: "30 Mar 2024 - 5 Apr 2025"
EPI_CROSS_MONTH_RE = re.compile(
    r"EPIDEMIOLOGICAL\s+WEEK\s*(?P<week>\d+)\s+"
    r"(?P<d1>\d{1,2})\s+(?P<mon1>[A-Za-z]{3})(?:\s+(?P<y1>20\d{2}))?\s*[-–]\s*"
    r"(?P<d2>\d{1,2})\s+(?P<mon2>[A-Za-z]{3})\s+(?P<y2>20\d{2})",
    re.I,
)
URTI_TABLE_RE = re.compile(
    r"Acute\s+Upper\s+Respiratory\s+(?:Tract\s+)?Infections\s+"
    r"(?P<current>[\d,]+)",
    re.I,
)
URTI_SENTENCE_RE = re.compile(
    r"average daily number of patients seeking treatment in the polyclinics "
    r"for ARI was\s+(?P<current>[\d,]+)",
    re.I,
)
MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def encode_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            urllib.parse.quote(parts.path, safe="/"),
            parts.query,
            parts.fragment,
        )
    )


_COOKIE_JAR = urllib.request.HTTPCookieProcessor(
    __import__("http.cookiejar", fromlist=["CookieJar"]).CookieJar()
)
_OPENER = urllib.request.build_opener(_COOKIE_JAR)


def http_get(
    url: str,
    *,
    referer: str | None = None,
    timeout: int = 60,
    retries: int = 5,
) -> bytes:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "application/pdf,text/html,application/xhtml+xml,*/*;q=0.8",
        "Accept-Language": "en-SG,en;q=0.9",
    }
    if referer:
        headers["Referer"] = referer
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            # CloudFront occasionally 403s; backoff + retry helps for some assets.
            if exc.code in (403, 429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def list_bulletin_pdfs(year: int) -> list[tuple[int, int, str]]:
    """Return [(year, epi_week, pdf_url), ...] for one CDA index year page."""
    index_url = INDEX_TMPL.format(year=year)
    try:
        html = http_get(index_url, referer="https://www.cda.gov.sg/resources/").decode(
            "utf-8", "ignore"
        )
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise
    found: dict[tuple[int, int], str] = {}
    for match in PDF_HREF_RE.finditer(html):
        url = match.group(1)
        window = html[match.end() : match.end() + 400]
        label = WEEK_LABEL_RE.search(window)
        if label:
            y, w = int(label.group("year")), int(label.group("week"))
        else:
            ew = EW_IN_URL_RE.search(urllib.parse.unquote(url))
            if not ew:
                continue
            y, w = year, int(ew.group("week"))
        found[(y, w)] = url
    return [(y, w, url) for (y, w), url in sorted(found.items())]


def extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SystemExit(
            "pypdf is required for URTI bulletin parsing. "
            "Install with: pip install pypdf"
        ) from exc
    import io

    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _month(token: str) -> int:
    mon = MONTHS.get(token.lower()[:3])
    if not mon:
        raise ValueError(f"Unrecognised month: {token}")
    return mon


def _sunday_week_start(candidate: date, week_end: date | None = None) -> date:
    """Prefer a Sunday start; if end is Saturday, derive start as end-6."""
    if week_end is not None and week_end.weekday() == 5:
        derived = week_end - timedelta(days=6)
        if derived.weekday() == 6:
            return derived
    if candidate.weekday() == 6:
        return candidate
    # Snap back to the preceding Sunday (bulletin ranges should already be Sun–Sat).
    return candidate - timedelta(days=(candidate.weekday() + 1) % 7)


def parse_bulletin(text: str, *, index_year: int | None = None, index_week: int | None = None) -> dict:
    week = index_week
    week_start: date | None = None

    same = EPI_SAME_MONTH_RE.search(text)
    cross = EPI_CROSS_MONTH_RE.search(text)
    if same and (not cross or same.start() <= cross.start()):
        week = int(same.group("week"))
        year = int(same.group("year"))
        start = date(year, _month(same.group("mon")), int(same.group("d1")))
        end = date(year, _month(same.group("mon")), int(same.group("d2")))
        week_start = _sunday_week_start(start, end)
    elif cross:
        week = int(cross.group("week"))
        y2 = int(cross.group("y2"))
        y1 = int(cross.group("y1")) if cross.group("y1") else y2
        # If the printed start year is a year behind the end year for Mar/Apr
        # wrap mistakes, prefer the end year for both when index_year matches y2.
        if y1 == y2 - 1 and index_year == y2:
            y1 = y2
        start = date(y1, _month(cross.group("mon1")), int(cross.group("d1")))
        end = date(y2, _month(cross.group("mon2")), int(cross.group("d2")))
        week_start = _sunday_week_start(start, end)
    else:
        raise ValueError("Could not find epidemiological week header in PDF text")

    if week is None:
        raise ValueError("Missing epidemiological week number")
    if week_start is None:
        raise ValueError("Could not derive week_start from bulletin header")
    if week_start.weekday() != 6:
        raise ValueError(f"Parsed week_start {week_start} is not a Sunday (week {week})")

    # Prefer catalog year when header year is clearly from the end-date calendar.
    year = week_start.year
    if index_year is not None and index_week is not None and week == index_week:
        # Keep index year if week_start falls in Dec/Jan boundary of that index year.
        if abs(year - index_year) <= 1:
            year = index_year if week_start.year == index_year else week_start.year

    urti = URTI_TABLE_RE.search(text) or URTI_SENTENCE_RE.search(text)
    if not urti:
        raise ValueError("Could not find Acute Upper Respiratory Infections attendance")
    attendance = float(urti.group("current").replace(",", ""))
    if attendance <= 0:
        raise ValueError(f"Non-positive URTI attendance parsed: {attendance}")
    return {
        "year": year,
        "epi_week": week,
        "week_start": week_start,
        "attendance": attendance,
    }


def sync_urti(
    years: list[int],
    urti_path: Path = DEFAULT_FILE,
    pdf_dir: Path = PDF_DIR,
    only_missing: bool = True,
    max_weeks: int | None = None,
) -> dict:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    existing = load_weekly_urti(urti_path, allow_empty=True)
    existing_keys = {(v["year"], v["week"]) for v in existing.values()}
    catalog: list[tuple[int, int, str]] = []
    for year in years:
        catalog.extend(list_bulletin_pdfs(year))

    catalog = sorted(catalog, key=lambda item: (item[0], item[1]), reverse=True)
    if max_weeks is not None and max_weeks > 0:
        catalog = catalog[:max_weeks]

    inserted = updated = skipped = failed = 0
    details: list[str] = []
    for year, week, pdf_url in catalog:
        key = (year, week)
        if only_missing and key in existing_keys:
            skipped += 1
            continue
        referer = INDEX_TMPL.format(year=year)
        try:
            raw = http_get(encode_url(pdf_url), referer=referer)
            text = extract_pdf_text(raw)
            parsed = parse_bulletin(text, index_year=year, index_week=week)
            local_name = f"{parsed['year']}_week_{parsed['epi_week']:02d}.pdf"
            (pdf_dir / local_name).write_bytes(raw)
            status = upsert_week(
                urti_path,
                parsed["year"],
                parsed["epi_week"],
                parsed["week_start"],
                parsed["attendance"],
            )
            if status == "inserted":
                inserted += 1
                existing_keys.add((parsed["year"], parsed["epi_week"]))
            elif status == "updated":
                updated += 1
            else:
                skipped += 1
            details.append(
                f"{status}: {parsed['year']}-W{parsed['epi_week']:02d} "
                f"{parsed['week_start']} avg={parsed['attendance']:.0f}"
            )
            time.sleep(0.35)  # be polite to CloudFront / isomer CDN
        except Exception as exc:  # keep syncing other weeks
            failed += 1
            details.append(f"failed: {year}-W{week:02d}: {exc}")
            time.sleep(0.5)
    return {
        "inserted": inserted,
        "updated": updated,
        "skipped": skipped,
        "failed": failed,
        "details": details,
    }


def main() -> None:
    today = datetime.now().date()
    env_max = os.environ.get("URTI_MAX_WEEKS")
    default_max: int | None
    if env_max is None:
        default_max = 8
    elif env_max.strip().lower() in ("0", "", "all"):
        default_max = None
    else:
        default_max = int(env_max)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[today.year, today.year - 1],
        help="CDA index years to scrape (default: current and previous)",
    )
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download known weeks and update CSV if attendance changed",
    )
    parser.add_argument(
        "--max-weeks",
        type=int,
        default=default_max,
        help="Only process N most recent weeks (default 8; 0 or env URTI_MAX_WEEKS=0 = all)",
    )
    args = parser.parse_args()
    max_weeks = None if args.max_weeks == 0 else args.max_weeks
    if os.environ.get("URTI_REFRESH", "").lower() in ("1", "true", "yes"):
        args.refresh = True

    summary = sync_urti(
        years=args.years,
        urti_path=args.file,
        pdf_dir=args.pdf_dir,
        only_missing=not args.refresh,
        max_weeks=max_weeks,
    )
    print(
        "URTI bulletin sync complete: "
        f"inserted={summary['inserted']} updated={summary['updated']} "
        f"skipped={summary['skipped']} failed={summary['failed']}"
    )
    for line in summary["details"][-30:]:
        print(f"  {line}")
    if summary["failed"] and summary["inserted"] == 0 and summary["updated"] == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"URTI bulletin sync stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
