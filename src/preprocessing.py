"""MAVE preprocessing pipeline.

MAVE releases labels only. Product text comes from one of two sources (configs/data.yaml `source`):
  * amazon2023 (default): public Amazon Reviews 2023 metadata, evidence re-located by src/align2023.py
  * amazon2018 (canonical): Amazon Review Data 2018 (access form) joined with MAVE's Apache Beam cleaner
Both produce data/raw/reproduce/mave_{positives,negatives}.jsonl in the cleaner's format. The pipeline is:

  1. select-candidates  deterministic hash sample of product ids from the full label files
                        (keeps memory and the join small; ~38k products are needed in the end)
  2. amazon2023: python -m src.align2023 locate-categories | fetch-meta | align
     amazon2018: filter-meta (stream All_Amazon_Meta.json(.gz)), then scripts/reproduce_mave.sh
  4. build              merge positives/negatives, normalise, dedupe, near-dup cluster,
                        split 30k/3k/5k, write JSONL + immutable manifests

Usage:
  python -m src.preprocessing select-candidates --config configs/data.yaml
  python -m src.preprocessing filter-meta --config configs/data.yaml
  python -m src.preprocessing build --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from src.normalize import dedupe_values, normalize_key, normalize_value
from src.utils import (REPO_ROOT, get_logger, load_config, read_jsonl, sha256_file, sha256_json,
                       write_jsonl)

log = get_logger("preprocessing")


# --------------------------------------------------------------------------- step 1: candidates
def hash_fraction(product_id: str, seed: int) -> float:
    """Deterministic pseudo-uniform value in [0, 1) per product id (independent of file order)."""
    h = hashlib.sha256(f"{seed}:{product_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def select_candidates(pos_path: Path, neg_path: Path, out_dir: Path, rate: float, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids: set[str] = set()
    counts = {}
    for name, path in [("positives", pos_path), ("negatives", neg_path)]:
        kept = 0
        out_path = out_dir / f"candidate_{name}_labels.jsonl"
        with path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
            for line in fin:
                rec = json.loads(line)
                if hash_fraction(rec["id"], seed) < rate:
                    fout.write(line if line.endswith("\n") else line + "\n")
                    ids.add(rec["id"])
                    kept += 1
        counts[name] = kept
        log.info("%s: kept %d products (rate=%.4f)", name, kept, rate)
    (out_dir / "candidate_ids.txt").write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
    counts["unique_ids"] = len(ids)
    return counts


# --------------------------------------------------------------------------- step 2: filter meta
_ASIN_RE = re.compile(r"""["']asin["']\s*:\s*["']([A-Za-z0-9]+)["']""")


def open_maybe_gz(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def parse_meta_line(line: str) -> dict:
    """The 2018 dump is JSON lines; some older dumps are python-literal lines. Accept both."""
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return ast.literal_eval(line)


def filter_meta(meta_path: Path, ids: set[str], out_path: Path) -> int:
    kept = 0
    seen: set[str] = set()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open_maybe_gz(meta_path) as fin, out_path.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            m = _ASIN_RE.search(line)
            if not m or m.group(1) not in ids:
                continue
            rec = parse_meta_line(line)
            if rec.get("asin") in seen:  # the 2018 dump contains duplicate ASIN lines
                continue
            seen.add(rec["asin"])
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            if i and i % 1_000_000 == 0:
                log.info("scanned %d lines, kept %d", i, kept)
    log.info("filtered meta: %d / %d candidate ASINs found", kept, len(ids))
    return kept


# --------------------------------------------------------------------------- step 4: build
def merge_full_records(pos_rows: Iterable[dict], neg_rows: Iterable[dict]) -> tuple[list[dict], Counter]:
    """Merge MAVE full-version positive and negative rows into one record per product.

    Output record:
      id, category, paragraphs[{text, source}],
      positives: {key: [distinct values ordered by (pid, begin)]},
      evidence:  {key: [{value, pid, begin, end}]},
      negatives: [keys confirmed absent]
    """
    stats: Counter = Counter()
    by_id: dict[str, dict] = {}

    def base(row: dict) -> dict:
        rec = by_id.get(row["id"])
        if rec is None:
            rec = {"id": row["id"], "category": row["category"].strip(), "paragraphs": row["paragraphs"],
                   "positives": {}, "evidence": {}, "negatives": []}
            by_id[row["id"]] = rec
        elif rec["paragraphs"] != row["paragraphs"]:
            stats["paragraph_mismatch_pos_neg"] += 1
        return rec

    for row in pos_rows:
        rec = base(row)
        for attr in row["attributes"]:
            key = normalize_key(attr["key"])
            ev = sorted(attr["evidences"], key=lambda e: (e["pid"], e["begin"]))
            valid = []
            for e in ev:
                para = row["paragraphs"][e["pid"]]["text"] if e["pid"] < len(row["paragraphs"]) else ""
                if para[e["begin"]:e["end"]] == e["value"]:
                    valid.append(e)
                else:
                    stats["evidence_offset_mismatch"] += 1
            if not valid:
                stats["attribute_without_valid_evidence"] += 1
                continue
            rec["evidence"].setdefault(key, []).extend(valid)
            rec["positives"][key] = dedupe_values(
                rec["positives"].get(key, []) + [e["value"] for e in valid])
            stats["positive_pairs"] += 1
    for row in neg_rows:
        rec = base(row)
        for attr in row["attributes"]:
            key = normalize_key(attr["key"])
            if key in rec["positives"]:
                stats["pos_neg_conflict_positive_wins"] += 1
                continue
            if key not in rec["negatives"]:
                rec["negatives"].append(key)
                stats["negative_pairs"] += 1
    records = []
    for rec in by_id.values():
        rec["negatives"].sort()
        if not rec["paragraphs"] or not (rec["positives"] or rec["negatives"]):
            stats["dropped_empty"] += 1
            continue
        if not any(p.get("source") == "title" for p in rec["paragraphs"]):
            stats["no_title"] += 1
        records.append(rec)
    records.sort(key=lambda r: r["id"])
    stats["products"] = len(records)
    return records, stats


def record_title(rec: dict) -> str:
    for p in rec["paragraphs"]:
        if p.get("source") == "title":
            return p["text"]
    return rec["paragraphs"][0]["text"]


def text_fingerprint(rec: dict) -> str:
    joined = "\n".join(normalize_value(p["text"]) for p in rec["paragraphs"])
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def exact_dedupe(records: list[dict]) -> tuple[list[dict], int]:
    """Drop products whose full normalised text duplicates an earlier (lower id) product."""
    seen: set[str] = set()
    kept, dropped = [], 0
    for rec in records:
        fp = text_fingerprint(rec)
        if fp in seen:
            dropped += 1
            continue
        seen.add(fp)
        kept.append(rec)
    return kept, dropped


def _shingles(text: str, n: int) -> set[str]:
    words = normalize_value(text).split()
    if len(words) >= n:
        return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
    t = " ".join(words)
    return {t[i:i + 5] for i in range(max(1, len(t) - 4))}


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_clusters(records: list[dict], threshold: float, num_perm: int, shingle: int,
                            seed: int) -> list[int]:
    """MinHash-LSH over title word shingles; returns a cluster id per record (union-find roots)."""
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    uf = UnionFind(len(records))
    for i, rec in enumerate(records):
        mh = MinHash(num_perm=num_perm, seed=seed)
        for s in _shingles(record_title(rec), shingle):
            mh.update(s.encode("utf-8"))
        for j in lsh.query(mh):
            uf.union(i, int(j))
        lsh.insert(str(i), mh)
    return [uf.find(i) for i in range(len(records))]


def grouped_split(records: list[dict], clusters: list[int], sizes: dict[str, int], seed: int
                  ) -> dict[str, list[dict]]:
    """Assign whole near-duplicate clusters to splits, filling test, then validation, then train.

    Clusters are visited in a seeded random order; a cluster that would overshoot a split's exact
    target size is skipped for that split and stays available for the next one.
    """
    groups: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    remaining = list(order)
    out: dict[str, list[dict]] = {}
    for split in ["test", "validation", "train"]:
        target, chosen, rest = sizes[split], [], []
        for pos, c in enumerate(remaining):
            if len(chosen) + len(groups[c]) <= target:
                chosen.extend(groups[c])
            else:
                rest.append(c)
            if len(chosen) == target:
                rest.extend(remaining[pos + 1:])
                break
        if len(chosen) < target:
            raise RuntimeError(f"not enough products for {split}: {len(chosen)} < {target}")
        out[split] = [records[i] for i in sorted(chosen, key=lambda i: records[i]["id"])]
        remaining = rest
    out["unused"] = [records[i] for c in remaining for i in groups[c]]
    return out


def write_manifest(path: Path, split: str, rows: list[dict], data_file: Path, cfg_hash: str,
                   force: bool) -> dict:
    ids = [r["id"] for r in rows]
    manifest = {"split": split, "n": len(ids), "seed": 42, "ids_sha256": sha256_json(ids),
                "data_file": data_file.name, "data_sha256": sha256_file(data_file),
                "config_sha256": cfg_hash, "ids": ids}
    if path.exists() and not force:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["ids_sha256"] != manifest["ids_sha256"] or old["data_sha256"] != manifest["data_sha256"]:
            raise RuntimeError(f"{path} exists and differs: split manifests are immutable (use --force "
                               "only if you intend to invalidate every downstream result)")
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def build(cfg: dict, force: bool = False) -> dict:
    paths = cfg["paths"]
    raw = REPO_ROOT / paths["raw_dir"]
    proc = REPO_ROOT / paths["processed_dir"]
    man = REPO_ROOT / paths["manifest_dir"]
    proc.mkdir(parents=True, exist_ok=True)
    man.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    pos = read_jsonl(raw / "reproduce" / "mave_positives.jsonl")
    neg_path = raw / "reproduce" / "mave_negatives.jsonl"
    neg = read_jsonl(neg_path) if neg_path.exists() else iter(())
    records, stats = merge_full_records(pos, neg)
    log.info("merged %d products", len(records))

    records, n_exact = exact_dedupe(records)
    stats["exact_duplicates_dropped"] = n_exact
    nd = cfg["dedup"]["near_dup"]
    clusters = near_duplicate_clusters(records, nd["threshold"], nd["num_perm"], nd["shingle"], seed)
    sizes = Counter(Counter(clusters).values())
    stats["near_dup_clusters_multi"] = sum(v for k, v in sizes.items() if k > 1)
    stats["products_in_multi_clusters"] = sum(k * v for k, v in sizes.items() if k > 1)

    split_sizes = {k: cfg["splits"][k] for k in ["train", "validation", "test"]}
    splits = grouped_split(records, clusters, split_sizes, seed)
    cfg_hash = sha256_json(cfg)
    manifests = {}
    for split, rows in splits.items():
        f = proc / f"{split}.jsonl"
        write_jsonl(f, rows)
        if split != "unused":
            manifests[split] = write_manifest(man / f"split_{split}.json", split, rows, f, cfg_hash, force)
    # leakage audit: no id or cluster shared across splits
    cluster_of = {r["id"]: c for r, c in zip(records, clusters)}
    seen: dict[int, str] = {}
    for split in ["train", "validation", "test"]:
        for r in splits[split]:
            c = cluster_of[r["id"]]
            if seen.setdefault(c, split) != split:
                raise AssertionError(f"near-duplicate cluster {c} crosses {seen[c]} and {split}")
    summary = {"text_source": cfg.get("source", "amazon2018"), "stats": dict(stats), "splits": {k: len(v) for k, v in splits.items()},
               "manifests": {k: {kk: vv for kk, vv in m.items() if kk != "ids"} for k, m in manifests.items()}}
    (man / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("splits: %s", summary["splits"])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["select-candidates", "filter-meta", "build"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(REPO_ROOT / args.config)
    raw = REPO_ROOT / cfg["paths"]["raw_dir"]
    if args.command == "select-candidates":
        c = cfg["candidates"]
        print(select_candidates(raw / "mave_positives_labels.jsonl", raw / "mave_negatives_labels.jsonl",
                                raw / "candidates", c["sample_rate"], cfg["seed"]))
    elif args.command == "filter-meta":
        ids = set((raw / "candidates" / "candidate_ids.txt").read_text().split())
        meta = REPO_ROOT / cfg["mave"]["amazon_meta_path"]
        if not meta.exists() and Path(str(meta) + ".gz").exists():
            meta = Path(str(meta) + ".gz")
        filter_meta(meta, ids, raw / "candidates" / "candidate_meta.json")
    else:
        print(json.dumps(build(cfg, force=args.force)["splits"]))


if __name__ == "__main__":
    main()
