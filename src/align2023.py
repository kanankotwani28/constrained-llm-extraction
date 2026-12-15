"""MAVE labels re-aligned to Amazon Reviews 2023 product text (public; no access form).

MAVE ships labels only, with character offsets into the cleaned Amazon *2018* metadata. This module
rebuilds the text from the public Amazon Reviews 2023 metadata (McAuley Lab, hf: McAuley-Lab/Amazon-Reviews-2023)
and re-locates every evidence value in it. The output rows have exactly the format of MAVE's Beam
cleaner output (`id, category, paragraphs[{text, source}], attributes[{key, evidences[{value, pid, begin, end}]}]`),
so `src.preprocessing build` and everything after it run unchanged.

Steps (each resumable):
  python -m src.align2023 locate-categories   # stream asin2category.json (1.25 GB): candidate id -> 2023 category file
  python -m src.align2023 fetch-meta          # stream only the needed meta_<Category>.jsonl files, keep candidate rows
  python -m src.align2023 align               # clean paragraphs (MAVE rules), re-locate evidence, filter, write

Join key: MAVE `id` == 2023 `parent_asin`. Measured on 238,740 MAVE positive ids: 45.5% present.

Alignment policy (configs/data.yaml -> amazon2023):
  * a positive value counts as located if it occurs in some paragraph (exact, else case-insensitive), on
    word boundaries; the evidence value becomes the surface form found, so text[begin:end] == value holds;
  * an attribute survives if >= 1 of its values is located; unlocated values are dropped (counted);
  * a product is dropped if ANY positive attribute has no located value - this also removes reused
    ASINs (an id labelled as a violin that is now a USB hub);
  * a confirmed-negative attribute is dropped when any value seen for that (category, attribute) in MAVE's
    positive labels appears in the 2023 text (the listing may have gained the attribute since 2018);
  * optionally, a product is dropped if its MAVE category is not on its 2023 category path.
Every drop is counted in data/raw/reproduce/align_stats.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Iterator

from src.normalize import normalize_key, normalize_value
from src.utils import REPO_ROOT, get_logger, load_config

log = get_logger("align2023")
HF_BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
SOURCES = ("title", "description", "feature", "price", "brand")   # MAVE cleaner's _SOURCES order


# ------------------------------------------------------------------ MAVE paragraph cleaning (mirrored)
class _TextExtractor(HTMLParser):
    """stdlib stand-in for MAVE's bs4 `remove_tags`: drop <style>/<script>, join stripped text nodes."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("style", "script"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("style", "script") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def remove_tags(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    p.close()
    return " ".join(p.parts)


def is_html(text: str) -> bool:  # verbatim rules from MAVE's cleaner
    return any(s in text for s in ("<a href", "javascript:", "background-color:", "background-image:", " li:", ".aloha"))


def is_css(text: str) -> bool:
    toks = text.split()
    css = sum(1 for t in toks if t.startswith((".", "#", "div")) or "px" in t or t.count("-") > 1)
    return bool(toks) and css / len(toks) > 0.3 and css > 20


def source_texts(meta: dict) -> Iterator[tuple[str, str]]:
    """Map 2023 fields onto MAVE's sources: features->feature, store->brand, numeric price->'$x.xx'."""
    fields = {"title": meta.get("title"), "description": meta.get("description"),
              "feature": meta.get("features"), "brand": meta.get("store")}
    price = meta.get("price")
    fields["price"] = f"${price:.2f}" if isinstance(price, (int, float)) else price
    for src in SOURCES:
        data = fields[src]
        texts = [data] if isinstance(data, str) else data if isinstance(data, list) else []
        for t in texts:
            if isinstance(t, str) and t.strip():
                yield src, t.strip()


def clean_paragraphs(meta: dict) -> list[dict] | None:
    out = []
    for src, text in source_texts(meta):
        if src == "title" and "getTime" in text:
            continue
        text = text.encode("utf-8", "ignore").decode("utf-8")
        text = " ".join(remove_tags(text).split())
        if not text or is_html(text) or is_css(text):
            continue
        out.append({"text": text, "source": src})
    return out if any(p["source"] == "title" for p in out) else None   # MAVE drops documents without a title


# ------------------------------------------------------------------ evidence location
def _value_pattern(value: str, flags=0) -> re.Pattern:
    left = r"(?<![0-9A-Za-z])" if value[:1].isalnum() else ""
    right = r"(?![0-9A-Za-z])" if value[-1:].isalnum() else ""
    return re.compile(left + re.escape(value) + right, flags)


def locate(paragraphs: list[dict], value: str) -> list[dict]:
    """All word-bounded occurrences of `value`; exact case first, case-insensitive as fallback."""
    value = value.strip()
    if not value:
        return []
    for flags in (0, re.IGNORECASE):
        pat = _value_pattern(value, flags)
        hits = [{"value": m.group(0), "pid": pid, "begin": m.start(), "end": m.end()}
                for pid, p in enumerate(paragraphs) for m in pat.finditer(p["text"])]
        if hits:
            return hits
    return []


def category_on_path(mave_category: str, meta: dict) -> bool:
    path = [normalize_value(c) for c in (meta.get("categories") or [])] + [normalize_value(meta.get("main_category") or "")]
    return normalize_value(mave_category) in path


def realign_positive(row: dict, paragraphs: list[dict], stats: Counter) -> dict | None:
    attrs = []
    for a in row["attributes"]:
        values = list(dict.fromkeys(e["value"] for e in a["evidences"]))
        evid = []
        for v in values:
            hits = locate(paragraphs, v)
            stats["values_total"] += 1
            if hits:
                stats["values_located"] += 1
                evid.extend(hits)
        if not evid:
            stats["positive_attr_unlocated"] += 1
            return None                                   # product-level drop (incl. reused ASINs)
        uniq = {(e["pid"], e["begin"], e["end"]): e for e in evid}
        attrs.append({"key": a["key"], "evidences": sorted(uniq.values(), key=lambda e: (e["pid"], e["begin"]))})
    return {"id": row["id"], "category": row["category"], "paragraphs": paragraphs, "attributes": attrs}


def realign_negative(row: dict, paragraphs: list[dict], vocab: dict, stats: Counter) -> dict | None:
    text = "\n".join(p["text"] for p in paragraphs)
    keep = []
    for a in row["attributes"]:
        seen = vocab.get((normalize_value(row["category"]), normalize_key(a["key"])), ())
        if any(_value_pattern(v, re.IGNORECASE).search(text) for v in seen):
            stats["negative_attr_possibly_present_dropped"] += 1
            continue
        keep.append(a)
    stats["negative_attrs_kept"] += len(keep)
    if not keep:
        stats["negative_product_no_attrs_left"] += 1
        return None
    return {"id": row["id"], "category": row["category"], "paragraphs": paragraphs, "attributes": keep}


def build_negative_vocab(pos_rows: Iterable[dict], max_per_key: int = 200) -> dict:
    """(category, attribute) -> most frequent surface values in MAVE positive labels (labels only, no text)."""
    counts: dict = defaultdict(Counter)
    for r in pos_rows:
        cat = normalize_value(r["category"])
        for a in r["attributes"]:
            for e in a["evidences"]:
                v = e["value"].strip()
                if len(v) >= 2:
                    counts[(cat, normalize_key(a["key"]))][v.lower()] += 1
    return {k: [v for v, _ in c.most_common(max_per_key)] for k, c in counts.items()}


def align(pos_rows: list[dict], neg_rows: list[dict], metas: dict[str, dict], vocab: dict,
          require_category_match: bool = False) -> tuple[list[dict], list[dict], Counter]:
    stats: Counter = Counter()
    out = {"positives": [], "negatives": []}
    for kind, rows in (("positives", pos_rows), ("negatives", neg_rows)):
        for row in rows:
            stats[f"{kind}_label_rows"] += 1
            meta = metas.get(row["id"])
            if meta is None:
                stats[f"{kind}_id_not_in_2023"] += 1
                continue
            if require_category_match and not category_on_path(row["category"], meta):
                stats[f"{kind}_category_mismatch_dropped"] += 1
                continue
            stats[f"{kind}_category_on_path"] += category_on_path(row["category"], meta)
            paras = clean_paragraphs(meta)
            if paras is None:
                stats[f"{kind}_no_title_after_cleaning"] += 1
                continue
            new = realign_positive(row, paras, stats) if kind == "positives" else realign_negative(row, paras, vocab, stats)
            if new is not None:
                out[kind].append(new)
                stats[f"{kind}_kept"] += 1
    return out["positives"], out["negatives"], stats


# ------------------------------------------------------------------ streaming the 2023 files
def _open_stream(name: str, local_dir: Path | None):
    if local_dir and (local_dir / Path(name).name).exists():
        return (local_dir / Path(name).name).open("rb")
    return urllib.request.urlopen(f"{HF_BASE}/{name}", timeout=120)


def _retry(fn, what: str, tries: int = 4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors: restart that file from scratch
            if i == tries - 1:
                raise
            log.warning("%s failed (%s); retry %d", what, e, i + 1)
            time.sleep(10 * (i + 1))


_PAIR = re.compile(rb'"([0-9A-Za-z]{10})": "([^"]*)"')


def locate_categories(ids: set[str], out: Path, local_dir: Path | None) -> dict:
    """Stream the 1.25 GB id->category map; keep only candidate ids."""
    if out.exists():
        return json.loads(out.read_text())

    def run():
        found, buf = {}, b""
        with _open_stream("asin2category.json", local_dir) as f:
            while chunk := f.read(1 << 22):
                buf += chunk
                cut = buf.rfind(b", ")
                for a, c in _PAIR.findall(buf[:cut]):
                    if a.decode() in ids:
                        found[a.decode()] = c.decode()
                buf = buf[cut:]
            for a, c in _PAIR.findall(buf):
                if a.decode() in ids:
                    found[a.decode()] = c.decode()
        return found

    found = _retry(run, "asin2category.json")
    out.write_text(json.dumps(found))
    log.info("candidate ids in 2023: %d / %d", len(found), len(ids))
    return found


def fetch_meta(id2cat: dict, out_dir: Path, local_dir: Path | None, skip: list[str] = ()) -> Counter:
    """Stream each needed meta_<Category>.jsonl once, keeping candidate rows (resumable per file)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    need: Counter = Counter(id2cat.values())
    ids = set(id2cat)
    kept: Counter = Counter()
    for cat, n in need.most_common():
        fname = cat.replace(" ", "_")
        if fname in skip:
            log.info("skip %s (%d candidates) by config", fname, n)
            continue
        done = out_dir / f"{fname}.jsonl"
        if done.exists():
            kept[fname] = sum(1 for _ in done.open(encoding="utf-8"))
            continue

        def run():
            part, c = done.with_suffix(".part"), 0
            with _open_stream(f"raw/meta_categories/meta_{fname}.jsonl", local_dir) as f, part.open("w", encoding="utf-8") as w:
                for line in f:
                    m = re.search(rb'"parent_asin": "([0-9A-Za-z]+)"', line)
                    if m and m.group(1).decode() in ids:
                        w.write(line.decode("utf-8"))
                        c += 1
            part.replace(done)
            return c

        t0 = time.time()
        kept[fname] = _retry(run, fname)
        log.info("%s: kept %d (expected <= %d) in %.0fs", fname, kept[fname], n, time.time() - t0)
    return kept


def load_metas(meta_dir: Path) -> dict[str, dict]:
    metas: dict[str, dict] = {}
    for f in sorted(meta_dir.glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            m = json.loads(line)
            metas.setdefault(m["parent_asin"], m)   # first file wins if an id repeats across files
    return metas


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["locate-categories", "fetch-meta", "align"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--local-dir", help="directory with already-downloaded 2023 files (else streamed from the Hub)")
    a = ap.parse_args()
    cfg = load_config(REPO_ROOT / a.config)
    acfg = cfg["amazon2023"]
    raw = REPO_ROOT / cfg["paths"]["raw_dir"]
    cand = raw / "candidates"
    work = raw / "amazon2023"
    work.mkdir(parents=True, exist_ok=True)
    local = Path(a.local_dir) if a.local_dir else None
    if a.command == "locate-categories":
        ids = set((cand / "candidate_ids.txt").read_text().split())
        found = locate_categories(ids, work / "candidate_id2category.json", local)
        print(json.dumps({"candidates": len(ids), "in_2023": len(found), "by_category": Counter(found.values()).most_common()}, indent=1))
    elif a.command == "fetch-meta":
        id2cat = json.loads((work / "candidate_id2category.json").read_text())
        print(dict(fetch_meta(id2cat, work / "meta", local, acfg.get("skip_category_files") or [])))
    else:
        pos, neg = _read(cand / "candidate_positives_labels.jsonl"), _read(cand / "candidate_negatives_labels.jsonl")
        vocab = build_negative_vocab(pos)
        metas = load_metas(work / "meta")
        p, n, stats = align(pos, neg, metas, vocab, acfg["require_category_match"])
        out = raw / "reproduce"
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("mave_positives.jsonl", p), ("mave_negatives.jsonl", n)):
            with (out / name).open("w", encoding="utf-8") as w:
                for r in rows:
                    w.write(json.dumps(r, ensure_ascii=False) + "\n")
        derived = {}
        if stats["values_total"]:
            derived["value_located_frac"] = stats["values_located"] / stats["values_total"]
        for k in ("positives", "negatives"):
            found = stats[f"{k}_label_rows"] - stats[f"{k}_id_not_in_2023"]
            if found:
                derived[f"{k}_kept_frac_of_found"] = stats[f"{k}_kept"] / found
        report = {"source": "amazon_reviews_2023", "policy": acfg, "stats": dict(stats), "derived": derived}
        (out / "align_stats.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
