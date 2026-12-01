# ARE 1.5 (CPU): tight extra (tsh only), 1.3-wide missing neighbours. InternVL merge is the other notebook.
# Does not load a VLM. Does not write a tick from correlation.
# Upload pages+boxes and Untitled9 OMR / assume.json / pico-ae2.zip.

from __future__ import annotations

import json, re, urllib.request, zipfile
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from google.colab import files
from PIL import Image

LINK = "class"
CUTOFF = None
INK = 0.18
ALPHA = 1.0
AND_P = 0.4
XOR_BOTH_MAX = 2
XOR_COND = 0.05
XOR_MASS = 5
FREQUENT_OMR_EXTRAS = frozenset({"tsh"})
FORM_CLIQUES = (
    frozenset({"cbc", "ferritin", "tibc", "profile_anemia", "folate", "vitamin_b12", "hb_pattern"}),
    frozenset({"tsh", "ft3", "ft4", "t3", "t4", "profile_thyroid"}),
    frozenset({"creatinine", "urea", "egfr", "profile_renal_function", "uric_acid"}),
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SKIP_STEMS = {"geometry_overlay", "github_canvas", "canvas", "img_7435"}
CSV_SKIP = {"file_id", "input_path", "output_path", "score"}
QUERY_EXTRA = (
    "OMR marked this checkbox ticked. Is the box actually ticked or empty? "
    "Reply with only ticked or empty."
)
QUERY_MISSING = (
    "OMR skipped this checkbox. Is it ticked or empty? "
    "Reply with only ticked or empty."
)
QUERY_UNMAPPED = "Is the checkbox ticked? Reply with only ticked or empty."
AE_RELEASE = "https://github.com/RwaRwa599/pico-layout/releases/download/ae-v1"
AE_FILES = ("pico_to_loinc.json", "train.json")
FIELDS_URL = "https://raw.githubusercontent.com/RwaRwa599/pico-layout/main/ae/loinc-fields.json"
ROOT = Path("/content/are")
OUT = Path("/content/are_out")
ZIP_PATH = Path("/content/pico-are.zip")


def canon(stem: str) -> str:
    return re.sub(r"\s+\(\d+\)$", "", Path(stem).stem)


@dataclass(frozen=True)
class Assumption:
    extra: tuple[str, ...]
    missing: tuple[str, ...]
    correlation: float | None
    skipped: bool


def unpack_zips(*dirs: Path) -> None:
    dest = dirs[0]
    dest.mkdir(parents=True, exist_ok=True)
    zips, seen = [], set()
    for d in dirs:
        for zpath in d.glob("*.zip"):
            key = zpath.resolve()
            if key in seen:
                continue
            seen.add(key)
            zips.append(zpath)
    zips.sort(key=lambda p: p.stat().st_mtime)
    for zpath in zips:
        n = 0
        try:
            with zipfile.ZipFile(zpath) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    inner = Path(info.filename).name
                    if not inner or inner.startswith(".") or inner.startswith("__"):
                        continue
                    (dest / inner).write_bytes(zf.read(info.filename))
                    n += 1
        except zipfile.BadZipFile as err:
            print("bad zip", zpath.name, err)
            continue
        print("unpack", zpath.name, n, "files")


def find_one(dest: Path, name: str) -> Path:
    hits = [p for p in dest.rglob(name) if p.is_file() and p.name == name]
    if not hits:
        raise SystemExit(f"need {name}")
    hits.sort(key=lambda p: p.stat().st_mtime)
    return hits[-1]


def load_stem_lists(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise SystemExit(f"{path.name} must be stem -> slug list")
    out = {}
    for raw, slugs in data.items():
        stem = canon(raw)
        if stem.lower() in SKIP_STEMS:
            continue
        if not isinstance(slugs, list):
            raise SystemExit(f"{path.name} {raw} is not a list")
        got = out.setdefault(stem, [])
        for s in slugs:
            s = str(s)
            if s not in got:
                got.append(s)
    return out


def loinc_set(mapping, slug):
    raw = mapping[slug]
    return frozenset((raw,)) if isinstance(raw, str) else frozenset(raw)


def pair_key(a, b):
    return (a, b) if a < b else (b, a)


def pair_counts_from_orders(orders):
    counts = Counter()
    for tests in orders:
        uniq = sorted(set(tests))
        for a, b in combinations(uniq, 2):
            counts[(a, b)] += 1
    return dict(counts)


def train_count(counts, a, b):
    if a == b:
        return 0
    return int(counts.get(pair_key(a, b), 0))


def _field_sets(mapping, fields, a, b):
    sa = {fields[c] for c in loinc_set(mapping, a) if c in fields}
    sb = {fields[c] for c in loinc_set(mapping, b) if c in fields}
    return sa, sb


def shared_class(mapping, class_of):
    def link(a, b):
        if a == b:
            return 0
        sa, sb = _field_sets(mapping, class_of, a, b)
        return 1 if sa and sb and sa & sb else 0

    return link


def shared_mapped_loinc(mapping):
    def link(a, b):
        if a == b:
            return 0
        return 1 if loinc_set(mapping, a) & loinc_set(mapping, b) else 0

    return link


def shared_component(mapping, component_of):
    def link(a, b):
        if a == b:
            return 0
        sa, sb = _field_sets(mapping, component_of, a, b)
        return 1 if sa and sb and sa & sb else 0

    return link


def _member_of(mapping, panel, slug):
    if panel == slug:
        return False
    parent, child = loinc_set(mapping, panel), loinc_set(mapping, slug)
    return bool(child) and child < parent


def _covered_by_ticked_panel(slug, ticks, mapping):
    return any(_member_of(mapping, t, slug) for t in ticks)


def pair_score(a, b, counts, link):
    return train_count(counts, a, b) * (1 if link(a, b) else 0)


def assume(ticks, *, mapping, catalogue, pair_counts, link, cutoff=None):
    seen = []
    for slug in ticks:
        if slug not in mapping:
            continue
        if slug not in seen:
            seen.append(slug)
    n = len(seen)
    if n < 2:
        return Assumption(extra=(), missing=(), correlation=None, skipped=True)
    scores = [pair_score(a, b, pair_counts, link) for a, b in combinations(seen, 2)]
    correlation = sum(scores) / len(scores)
    skipped = cutoff is not None and correlation < cutoff
    if skipped:
        return Assumption(extra=(), missing=(), correlation=correlation, skipped=True)
    ticked = set(seen)
    extra = [
        slug
        for slug in seen
        if not any(pair_score(slug, other, pair_counts, link) > 0 for other in seen if other != slug)
        and not _covered_by_ticked_panel(slug, ticked, mapping)
    ]
    missing = [
        slug
        for slug in catalogue
        if slug in mapping
        and slug not in ticked
        and any(pair_score(t, slug, pair_counts, link) > 0 for t in seen)
        and not _covered_by_ticked_panel(slug, ticked, mapping)
        and not any(_member_of(mapping, slug, t) for t in ticked)
    ]
    return Assumption(
        extra=tuple(extra),
        missing=tuple(missing),
        correlation=correlation,
        skipped=False,
    )


def clique_vocab(a, b, n_vocab: int) -> int:
    for clique in FORM_CLIQUES:
        if a in clique and b in clique:
            return len(clique)
    return n_vocab


def smoothed_cond(a, b, counts, slug_counts, n_vocab: int) -> float:
    na = slug_counts.get(a, 0)
    k = train_count(counts, a, b)
    v = clique_vocab(a, b, n_vocab)
    return (k + ALPHA) / (na + ALPHA * v)


def classify_gate(a, b, counts, slug_counts, n_vocab: int) -> str:
    na, nb = slug_counts.get(a, 0), slug_counts.get(b, 0)
    k = train_count(counts, a, b)
    p_b_a = smoothed_cond(a, b, counts, slug_counts, n_vocab)
    p_a_b = smoothed_cond(b, a, counts, slug_counts, n_vocab)
    mass = max(na, nb)
    if (
        mass >= XOR_MASS
        and k <= XOR_BOTH_MAX
        and p_b_a < XOR_COND
        and p_a_b < XOR_COND
    ):
        return "xor_or_off"
    if p_b_a >= AND_P and p_a_b >= AND_P:
        return "and"
    if p_b_a >= AND_P or p_a_b >= AND_P:
        return "implies"
    return "loose"


def xor_omr_extras(mapped, counts, slug_counts, n_vocab: int):
    out = []
    for a, b in combinations(mapped, 2):
        if classify_gate(a, b, counts, slug_counts, n_vocab) != "xor_or_off":
            continue
        if a not in FREQUENT_OMR_EXTRAS and b not in FREQUENT_OMR_EXTRAS:
            continue
        for s in (a, b):
            if s in FREQUENT_OMR_EXTRAS and s not in out:
                out.append(s)
    return out


def panel_family(slug, mapping, catalogue):
    out = set()
    for other in catalogue:
        if other == slug:
            continue
        if _member_of(mapping, slug, other) or _member_of(mapping, other, slug):
            out.add(other)
    for panel in catalogue:
        if not _member_of(mapping, panel, slug):
            continue
        out.add(panel)
        for other in catalogue:
            if other != slug and _member_of(mapping, panel, other):
                out.add(other)
    for clique in FORM_CLIQUES:
        if slug in clique:
            out |= clique - {slug}
    return out


def graph_neighbours(slug, mapping, catalogue, link, pair_counts):
    fam = panel_family(slug, mapping, catalogue)
    klass = {
        c
        for c in catalogue
        if c != slug and c in mapping and link(slug, c) and train_count(pair_counts, slug, c) > 0
    }
    return sorted(fam | klass)


def tight_extra(mapped, ae_extra, xor_x):
    flagged = set(xor_x) | (set(ae_extra) & FREQUENT_OMR_EXTRAS)
    return [s for s in mapped if s in flagged and s in FREQUENT_OMR_EXTRAS]


def surprise(assumption: Assumption) -> dict:
    trigger = (not assumption.skipped) and bool(assumption.extra or assumption.missing)
    return {
        "correlation": assumption.correlation,
        "skipped": assumption.skipped,
        "trigger_reinspect": trigger,
    }


def load_pico_map(path: Path) -> dict:
    data = json.loads(path.read_text("utf-8"))
    out = {}
    for row in data["maps"]:
        if row["loinc"] is None:
            raise SystemExit(f"{row['slug']} has no LOINC")
        out[row["slug"]] = row["loinc"]
    return out


def load_train_pair_counts(path: Path, holdout_bags=None, source=None):
    data = json.loads(path.read_text("utf-8"))
    holdout_bags = holdout_bags or set()
    n_mendeley = n_holdout = 0
    orders = []
    for row in data["orders"]:
        if row.get("source") == "mendeley":
            n_mendeley += 1
        if source is not None and row.get("source") != source:
            continue
        bag = frozenset(row["tests"])
        if bag in holdout_bags:
            n_holdout += 1
            continue
        orders.append(row["tests"])
    counts = pair_counts_from_orders(orders)
    slug_counts = Counter()
    for tests in orders:
        for s in set(tests):
            slug_counts[s] += 1
    return counts, dict(slug_counts), len(orders), n_mendeley, n_holdout


def loinc_node_fields(graph_path: Path) -> dict:
    graph = json.loads(graph_path.read_text("utf-8"))
    return {n["loinc"]: n for n in graph["nodes"] if n.get("kind") == "loinc_code"}


def field_index(nodes, field: str) -> dict:
    return {code: node[field] for code, node in nodes.items() if node.get(field)}


def fetch_ae_tables(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in AE_FILES:
        if (dest / name).is_file():
            continue
        url = f"{AE_RELEASE}/{name}"
        print("github", url)
        with urllib.request.urlopen(url) as r:
            (dest / name).write_bytes(r.read())
        print("saved", name, (dest / name).stat().st_size)
    if not (dest / "loinc-fields.json").exists() and not (dest / "loinc-graph.json").exists():
        print("github", FIELDS_URL)
        with urllib.request.urlopen(FIELDS_URL) as r:
            blob = r.read()
        (dest / "loinc-fields.json").write_bytes(blob)
        print("saved loinc-fields.json", len(blob))


def make_link(mapping, dest: Path):
    if LINK == "mapped":
        return shared_mapped_loinc(mapping)
    graph = dest / "loinc-fields.json"
    if not graph.exists():
        graph = dest / "loinc-graph.json"
    if not graph.exists():
        raise SystemExit("loinc-fields.json required for --link class/component")
    nodes = loinc_node_fields(graph)
    idx = field_index(nodes, "class" if LINK == "class" else "component")
    if LINK == "class":
        return shared_class(mapping, idx)
    if LINK == "component":
        return shared_component(mapping, idx)
    raise SystemExit(f"LINK must be mapped, class, or component, got {LINK!r}")


def pred_from_csv(path: Path) -> dict:
    df = pd.read_csv(path)
    id_col = df.columns[0]
    skip = CSV_SKIP | {id_col}
    pred = {}
    for _, row in df.iterrows():
        stem = canon(Path(str(row[id_col])).stem)
        if stem.lower() in SKIP_STEMS:
            continue
        ticks = [
            c
            for c in df.columns
            if c not in skip and str(row[c]).strip() in {"1", "1.0"}
        ]
        pred[stem] = ticks
    return pred


def pred_from_json(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise SystemExit(f"{path.name} is not a stem -> slugs object")
    out = {}
    for stem, ticks in data.items():
        stem = canon(str(stem))
        if stem.lower() in SKIP_STEMS:
            continue
        if not isinstance(ticks, list):
            raise SystemExit(f"{path.name} {stem} is not a list")
        out[stem] = [str(s) for s in ticks]
    return out


def load_omr(dest: Path) -> dict:
    assume_path = dest / "assume.json"
    if assume_path.exists():
        data = json.loads(assume_path.read_text())
        pages = data.get("pages")
        if isinstance(pages, dict) and pages:
            pred = {}
            for stem, p in pages.items():
                stem = canon(stem)
                if stem.lower() in SKIP_STEMS:
                    continue
                pred[stem] = list(p.get("omr") or [])
            if pred:
                print("omr from assume.json pages", len(pred))
                return pred
    for name in ("omr.json", "pred.json"):
        p = dest / name
        if p.exists():
            pred = pred_from_json(p)
            print("omr json", name, "pages", len(pred))
            return pred
    csvs = sorted(dest.glob("Results_*.csv")) or sorted(dest.glob("*.csv"))
    if csvs:
        pred = pred_from_csv(csvs[0])
        print("omr csv", csvs[0].name, "pages", len(pred))
        return pred
    raise SystemExit(
        "need Untitled9 Results_*.csv, omr.json, or assume.json (pages.*.omr). "
        "Dummy ticks.json is not OMR."
    )


def load_gray(path: Path):
    return np.array(Image.open(path).convert("L"))


def crop_ink(gray, box):
    x, y, w, h = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
    cut = gray[max(0, y) : y + h, max(0, x) : x + w]
    if cut.size == 0:
        return 0.0
    return round(1.0 - float(cut.mean()) / 255.0, 4)


def score_merged(merged, gold):
    tp = fp = fn = 0
    extras, misses = [], []
    for stem, truth in gold.items():
        said, gset = set(merged.get(stem, [])), set(truth)
        tp += len(said & gset)
        fp += len(said - gset)
        fn += len(gset - said)
        extras.extend(sorted(said - gset))
        misses.extend(sorted(gset - said))
    den = tp + fp + fn
    return {
        "jaccard": tp / den if den else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "extras": extras,
        "misses": misses,
    }


def _pr(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return round(p, 4), round(r, 4)


def score_flags_vs_omr(omr, gold, flag_rows):
    omr_extra, omr_miss = set(), set()
    for stem, truth in gold.items():
        said, gset = set(omr.get(stem, [])), set(truth)
        omr_extra |= {(stem, s) for s in said - gset}
        omr_miss |= {(stem, s) for s in gset - said}
    extra_pred = {(r["page"], r["slug"]) for r in flag_rows if r["reason"] == "extra"}
    miss_pred = {(r["page"], r["slug"]) for r in flag_rows if r["reason"] == "missing"}
    etp = len(extra_pred & omr_extra)
    efp = len(extra_pred - omr_extra)
    efn = len(omr_extra - extra_pred)
    mtp = len(miss_pred & omr_miss)
    mfp = len(miss_pred - omr_miss)
    mfn = len(omr_miss - miss_pred)
    ep, er = _pr(etp, efp, efn)
    mp, mr = _pr(mtp, mfp, mfn)
    return {
        "omr_extras": len(omr_extra),
        "omr_misses": len(omr_miss),
        "extra_tp": etp,
        "extra_fp": efp,
        "extra_fn": efn,
        "extra_p": ep,
        "extra_r": er,
        "missing_tp": mtp,
        "missing_fp": mfp,
        "missing_fn": mfn,
        "missing_p": mp,
        "missing_r": mr,
    }


ROOT.mkdir(parents=True, exist_ok=True)
print("ARE 1.5 CPU: extra=tsh only, missing=1.3 neighbours. No GPU.")
print("zips in /content", [p.name for p in Path("/content").glob("*.zip")])
unpack_zips(ROOT, Path("/content"))
if not (ROOT / "boxes.json").is_file():
    print("Upload pages+boxes (geometry or dummy-30) and OMR (Untitled9 Results or pico-ae2.zip)")
    uploaded = files.upload()
    for name, blob in uploaded.items():
        path = ROOT / Path(name).name
        path.write_bytes(blob)
        print("saved", path.name, len(blob))
    unpack_zips(ROOT, Path("/content"))

fetch_ae_tables(ROOT)
boxes = json.loads(find_one(ROOT, "boxes.json").read_text())
by_slug = {b["slug"]: b for b in boxes}
mapping = load_pico_map(find_one(ROOT, "pico_to_loinc.json"))
link = make_link(mapping, ROOT)
catalogue = list(mapping)
n_vocab = len(catalogue)
omr = load_omr(ROOT)

pages = {}
for path in sorted(ROOT.rglob("*")):
    if path.suffix.lower() not in IMAGE_EXTS:
        continue
    stem = canon(path.stem)
    if stem.lower() in SKIP_STEMS:
        continue
    pages[stem] = path

gold = {}
gp = ROOT / "gold.json"
if gp.is_file() and gp.stat().st_size > 8:
    try:
        gold = load_stem_lists(gp)
    except SystemExit as err:
        print("gold skip", err)

holdout_bags = {frozenset(v) for v in gold.values()}
train_path = find_one(ROOT, "train.json")
gate_counts, gate_slugs, n_gate, n_mendeley, n_holdout = load_train_pair_counts(
    train_path, holdout_bags, source="mendeley"
)
pair_counts, slug_counts, n_train, _, n_holdout_all = load_train_pair_counts(train_path, holdout_bags)
print(
    "mendeley train",
    n_gate,
    "all train",
    n_train,
    "mendeley rows",
    n_mendeley,
    "holdout mendeley",
    n_holdout,
    "holdout all",
    n_holdout_all,
    "vocab",
    n_vocab,
)
gate_hist = Counter()
for a, b in combinations(catalogue, 2):
    if not link(a, b):
        continue
    gate_hist[classify_gate(a, b, gate_counts, gate_slugs, n_vocab)] += 1
print("class-linked gates (mendeley)", dict(gate_hist))

print("pages", len(pages), "omr stems", len(omr), "gold stems", len(gold))

ink = {}
for stem, page in pages.items():
    gray = load_gray(page)
    ink[stem] = {slug: crop_ink(gray, box) for slug, box in by_slug.items()}

ticks_out = {}
flags_out = {}
flag_rows = []
assume_pages = {}
n_skip_empty = 0
n_flags = 0
for stem, omr_ticks in omr.items():
    unmapped = [s for s in omr_ticks if s not in mapping]
    mapped_ticks = [s for s in omr_ticks if s in mapping]
    got = assume(
        mapped_ticks,
        mapping=mapping,
        catalogue=catalogue,
        pair_counts=pair_counts,
        link=link,
        cutoff=CUTOFF,
    )
    spr = surprise(got)
    extra = list(got.extra)
    missing = list(got.missing)
    xor_x = xor_omr_extras(mapped_ticks, gate_counts, gate_slugs, n_vocab)
    n_lt_2 = got.skipped and got.correlation is None
    if n_lt_2:
        kept = list(mapped_ticks)
        neigh = []
        for s in mapped_ticks:
            for n in graph_neighbours(s, mapping, catalogue, link, pair_counts):
                if n not in mapped_ticks and n not in neigh:
                    neigh.append(n)
        vlm_extra = [s for s in mapped_ticks if s in FREQUENT_OMR_EXTRAS]
        vlm_missing = neigh
        vlm_unmapped = list(unmapped)
        spr = {**spr, "trigger_reinspect": bool(vlm_extra or vlm_missing or vlm_unmapped), "n_lt_2": True}
    elif got.skipped:
        kept = list(mapped_ticks)
        vlm_extra, vlm_missing = xor_x, []
        vlm_unmapped = list(unmapped)
    else:
        extra = tight_extra(mapped_ticks, extra, xor_x)
        kept = [s for s in mapped_ticks if s not in extra]
        vlm_extra, vlm_missing = extra, missing
        vlm_unmapped = list(unmapped)
        spr["trigger_reinspect"] = bool(vlm_extra or vlm_missing or vlm_unmapped)

    fill = ink.get(stem, {})
    kept_missing = []
    page_skip_empty = 0
    skip_ink = not n_lt_2
    for slug in vlm_missing:
        if skip_ink and fill.get(slug, 1.0) < INK:
            n_skip_empty += 1
            page_skip_empty += 1
            continue
        kept_missing.append(slug)
    vlm_missing = kept_missing

    vlm = []
    for slug in vlm_extra:
        vlm.append(slug)
        flag_rows.append({"page": stem, "slug": slug, "reason": "extra", "query": QUERY_EXTRA})
    for slug in vlm_missing:
        vlm.append(slug)
        flag_rows.append({"page": stem, "slug": slug, "reason": "missing", "query": QUERY_MISSING})
    for slug in vlm_unmapped:
        vlm.append(slug)
        flag_rows.append({"page": stem, "slug": slug, "reason": "unmapped", "query": QUERY_UNMAPPED})

    ticks_out[stem] = kept
    flags_out[stem] = vlm
    n_flags += len(vlm)
    assume_pages[stem] = {
        "omr": omr_ticks,
        "ticks": kept,
        "vlm": vlm,
        "extra": extra,
        "missing": missing,
        "unmapped": unmapped,
        "correlation": got.correlation,
        "skipped": got.skipped,
        "surprise": spr,
        "n_skip_empty": page_skip_empty,
    }
    print(
        stem,
        "omr",
        len(omr_ticks),
        "keep",
        len(kept),
        "flags",
        len(vlm),
        "corr",
        got.correlation,
        "skip",
        got.skipped,
    )

conf_pages = {}
for stem, fills in ink.items():
    flagged = set(flags_out.get(stem, []))
    per = {}
    for slug, val in fills.items():
        dist = abs(val - INK)
        omr_conf = min(1.0, dist / 0.25)
        if slug in flagged:
            omr_conf *= 0.5
        per[slug] = round(omr_conf, 4)
    ticked_conf = [per[s] for s in ticks_out.get(stem, []) if s in per] or [0.0]
    conf_pages[stem] = {
        "order_mean_ticked": round(float(np.mean(ticked_conf)), 4),
        "n_flagged": len(flagged),
    }

scored = score_merged(ticks_out, gold) if gold else {}
flag_scored = score_flags_vs_omr(omr, gold, flag_rows) if gold else {}
print(
    "ARE pre-VLM (OMR ticks after assume, extras held for InternVL) j=",
    scored.get("jaccard"),
    "tp",
    scored.get("tp"),
    "fp",
    scored.get("fp"),
    "fn",
    scored.get("fn"),
    "n_flags",
    n_flags,
    "empty-skip",
    n_skip_empty,
)
print(
    "flag vs OMR extra P/R",
    flag_scored.get("extra_p"),
    flag_scored.get("extra_r"),
    "tp/fp/fn",
    flag_scored.get("extra_tp"),
    flag_scored.get("extra_fp"),
    flag_scored.get("extra_fn"),
    "missing P/R",
    flag_scored.get("missing_p"),
    flag_scored.get("missing_r"),
    "tp/fp/fn",
    flag_scored.get("missing_tp"),
    flag_scored.get("missing_fp"),
    flag_scored.get("missing_fn"),
)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "ticks.json").write_text(json.dumps(ticks_out, indent=2))
(OUT / "flags.json").write_text(json.dumps(flags_out, indent=2))
(OUT / "flag_reasons.json").write_text(json.dumps(flag_rows, indent=2))
(OUT / "assume.json").write_text(json.dumps({"link": LINK, "cutoff": CUTOFF, "pages": assume_pages}, indent=2))
(OUT / "confidence.json").write_text(json.dumps(conf_pages, indent=2))
(OUT / "are_score.json").write_text(
    json.dumps(
        {
            "id": "are-1.5",
            "train": "all-holdout-neighbours, mendeley-holdout-xor",
            "alpha": ALPHA,
            "and_p": AND_P,
            "n_train": n_train,
            "n_gate": n_gate,
            "n_mendeley": n_mendeley,
            "n_holdout": n_holdout,
            "gates": dict(gate_hist),
            "n_flags": n_flags,
            "n_skip_empty": n_skip_empty,
            **scored,
            **flag_scored,
        },
        indent=2,
    )
)
for name in ("boxes.json", "gold.json"):
    src = ROOT / name
    if src.exists():
        (OUT / name).write_bytes(src.read_bytes())
for stem, page in pages.items():
    (OUT / page.name).write_bytes(page.read_bytes())

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)
        print("zip", p.name)
print("wrote", ZIP_PATH, "feed this zip to the InternVL notebook")
files.download(str(ZIP_PATH))
