# InternVL 2.0 — ARE 1.5 flags, OMR fill-ratio as override lock.
# Raw OMR confidence is not halved by ARE flags. ARE never writes a tick.
# Add (missing): InternVL may add only if conf_empty < ADD_CONF and last word is
# ticked/checked/tick and inner mean in [HEADER_MEAN, ADD_WHITE).
# Remove (extra/unmapped): drop if dark, or InternVL is not strictly ticked
# (ARE already put extras in the queue). High conf_ticked + no extra flag is
# not a 2.0 job (those ticks are not sent).
# transformers 4.51.3, 4-bit NF4. Upload pico-are-5.zip. InternVL 1.3/1.4 unchanged.

import gc, hashlib, json, os, re, time, zipfile
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import numpy as np
from google.colab import files
from PIL import Image

CROP_SCALE = 2
PAD = 10
INSET = 0.30
HEADER_MEAN = 160.0
ADD_WHITE = 235.0
INK = 0.18
BAND = 0.25
ADD_CONF = 0.50
STRICT_TICKED = frozenset({"ticked", "checked", "checkmark", "tick"})
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SKIP_STEMS = {"geometry_overlay", "github_canvas", "canvas", "img_7435"}
TICK_MARKS = frozenset(
    "\u221a\u2713\u2714\u2705\u2611\u2612\u2717\u2718\u2715\u2716"
    "\u00d7\u2613\u2573\u2a09\u25a0\u25a3\u22a0"
    "\U0001f5f8\U0001f5f9"
)
EMPTY_GLYPHS = frozenset("\u2610\u25a1\u25a2")
TICK_QUERY = "Is the checkbox ticked? Reply with only ticked or empty."
ONLY_STEM = None
MAX_NEW_TOKENS = 32
GOLD_SLUGS = ("ca125", "profile_tumour")
ROOT = Path("/content/vlm20")
OUT = Path("/content/vlm20_out")
HF = "OpenGVLab/InternVL3-1B"


def canon(stem: str) -> str:
    return re.sub(r"\s+\(\d+\)$", "", Path(stem).stem)


def crop_ink(gray, b) -> float:
    x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
    cut = gray[max(0, y) : y + h, max(0, x) : x + w]
    if cut.size == 0:
        return 0.0
    return round(1.0 - float(cut.mean()) / 255.0, 4)


def omr_conf_empty(fill: float) -> float:
    return float(min(1.0, max(0.0, (INK - fill) / BAND)))


def omr_conf_ticked(fill: float) -> float:
    return float(min(1.0, max(0.0, (fill - INK) / BAND)))


def inner_mean(gray, b) -> float:
    pad = max(1, int(round(INSET * min(int(b["w"]), int(b["h"])))))
    x0, y0 = int(b["x"]) + pad, int(b["y"]) + pad
    x1, y1 = int(b["x"]) + int(b["w"]) - pad, int(b["y"]) + int(b["h"]) - pad
    cut = gray[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    if cut.size == 0:
        return 255.0
    return float(cut.mean())


def ready_crop(crop):
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(gray, None, fx=CROP_SCALE, fy=CROP_SCALE, interpolation=cv2.INTER_CUBIC)
    lo, hi = float(big.min()), float(big.max())
    if hi - lo < 1:
        return big
    stretched = (big.astype(np.float32) - lo) / (hi - lo) * 255.0
    return np.clip(stretched, 0, 255).astype(np.uint8)


def parse_last_word(text, query=None) -> str:
    t = str(text).strip().replace("$", "").replace("\\", "")
    t = t.replace("\ufe0f", "").replace("\ufe0e", "")
    low = re.sub(r"[^a-z]+", " ", t.lower()).strip()
    q = re.sub(r"[^a-z]+", " ", str(query or TICK_QUERY).lower()).strip()
    if low.startswith(q):
        low = low[len(q) :].strip()
    return low.split()[-1] if low else ""


def parse_tick_empty(text, query=None):
    t = str(text).strip().replace("$", "").replace("\\", "")
    t = t.replace("\ufe0f", "").replace("\ufe0e", "")
    if not t or set(t) <= EMPTY_GLYPHS | set("[] "):
        return "empty"
    last = parse_last_word(text, query)
    if last in {"empty", "unchecked", "unticked", "blank", "none", "no"}:
        return "empty"
    if last in {"ticked", "checked", "checkmark", "tick", "yes", "filled"}:
        return "ticked"
    if set(t) & TICK_MARKS:
        return "ticked"
    return "empty"


def parse_strict_ticked(text, query=None) -> bool:
    return parse_last_word(text, query) in STRICT_TICKED


def unpack_zips(*dirs: Path) -> None:
    dest = dirs[0] if dirs else Path(".")
    dest.mkdir(parents=True, exist_ok=True)
    zips = []
    seen = set()
    for d in dirs:
        for zpath in d.glob("*.zip"):
            key = zpath.resolve()
            if key in seen:
                continue
            seen.add(key)
            zips.append(zpath)
    def zip_rank(p):
        name = p.name.lower()
        if "are-5" in name or "are_1.5" in name or "are-1.5" in name:
            return (4, p.stat().st_mtime)
        if name.startswith("pico-are"):
            return (3, p.stat().st_mtime)
        if name == "pico-dummy-vlm-30.zip":
            return (2, p.stat().st_mtime)
        if name.startswith("pico-dummy-vlm-30"):
            return (1, p.stat().st_mtime)
        return (0, p.stat().st_mtime)

    zips.sort(key=zip_rank)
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


def find_one(dest: Path, name: str) -> Path:
    hits = [p for p in dest.rglob(name) if p.is_file() and p.name == name]
    if not hits:
        raise SystemExit(f"need {name}")
    hits.sort(key=lambda p: p.stat().st_mtime)
    return hits[-1]


def bgr_to_pil(image):
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def cuda_dtype():
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def quant_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def hf_kwargs(quant, extra=None):
    kw = {
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
        "torch_dtype": cuda_dtype(),
    }
    if quant:
        kw["quantization_config"] = quant_config()
    if extra:
        kw.update(extra)
    return kw


def patch_transformers_compat():
    try:
        import transformers.utils.import_utils as iu
        import transformers.utils as tu

        if not hasattr(iu, "is_torch_fx_available"):
            iu.is_torch_fx_available = lambda: False
        if not hasattr(tu, "is_torch_fx_available"):
            tu.is_torch_fx_available = iu.is_torch_fx_available
    except Exception as err:
        print("fx patch", type(err).__name__, err)
    try:
        from transformers.modeling_utils import PreTrainedModel

        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            PreTrainedModel.all_tied_weights_keys = {}
    except Exception as err:
        print("tied patch", type(err).__name__, err)


def patch_remote_tied_keys():
    import sys
    from transformers.modeling_utils import PreTrainedModel

    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        name = getattr(mod, "__name__", "") or ""
        if "internvl" not in name.lower():
            continue
        for attr in dir(mod):
            obj = getattr(mod, attr, None)
            if isinstance(obj, type) and issubclass(obj, PreTrainedModel):
                if not hasattr(obj, "all_tied_weights_keys"):
                    obj.all_tied_weights_keys = {}


def load_pretrained(cls, hf, quant, extra=None):
    try:
        return cls.from_pretrained(hf, **hf_kwargs(quant, extra))
    except Exception as err:
        if quant:
            print("4bit failed, retry fp16 device_map", type(err).__name__, err)
            return cls.from_pretrained(hf, **hf_kwargs(False, extra))
        raise


def load_internvl():
    import torch
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    extra = {"trust_remote_code": True, "use_flash_attn": False}
    AutoConfig.from_pretrained(HF, trust_remote_code=True)
    patch_remote_tied_keys()
    model = load_pretrained(AutoModel, HF, True, extra).eval()
    tokenizer = AutoTokenizer.from_pretrained(HF, trust_remote_code=True, use_fast=False)
    dtype = cuda_dtype()
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    transform = T.Compose(
        [
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )
    device = next(model.parameters()).device

    def predict(bgr, pil, query=TICK_QUERY):
        pixel_values = transform(pil.convert("RGB")).unsqueeze(0).to(device=device, dtype=dtype)
        gen = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return str(model.chat(tokenizer, pixel_values, query, gen)).strip()

    return predict, (model, tokenizer)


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


ROOT.mkdir(parents=True, exist_ok=True)
print("InternVL 2.0 ARE 1.5: OMR fill lock ADD_CONF", ADD_CONF, "INK", INK)
print("zips in /content", [p.name for p in Path("/content").glob("*.zip")])
print("zips in", ROOT, [p.name for p in ROOT.glob("*.zip")])
unpack_zips(ROOT, Path("/content"))
if not (ROOT / "boxes.json").is_file():
    print("Upload zip files (any name); dummy-vlm-30 and 1-01 both include boxes.json")
    uploaded = files.upload()
    for name, blob in uploaded.items():
        path = ROOT / Path(name).name
        path.write_bytes(blob)
        print("saved", path.name, len(blob))
        cwd = Path("/content") / Path(name).name
        if not cwd.is_file():
            cwd.write_bytes(blob)
    unpack_zips(ROOT, Path("/content"))
print("boxes.json", (ROOT / "boxes.json").is_file(), "flags.json", (ROOT / "flags.json").is_file())

boxes = json.loads(find_one(ROOT, "boxes.json").read_text())
by_slug = {b["slug"]: b for b in boxes}
flags = load_stem_lists(find_one(ROOT, "flags.json"))
ticks = load_stem_lists(find_one(ROOT, "ticks.json"))
reason_by = {}
rp = ROOT / "flag_reasons.json"
if rp.is_file():
    for row in json.loads(rp.read_text()):
        reason_by[(row["page"], row["slug"])] = row
gold = {}
gp = ROOT / "gold.json"
if gp.is_file() and gp.stat().st_size > 8:
    gold = load_stem_lists(gp)

pages = {}
for path in sorted(ROOT.rglob("*")):
    if path.suffix.lower() not in IMAGE_EXTS:
        continue
    stem = canon(path.stem)
    if stem.lower() in SKIP_STEMS:
        continue
    pages[stem] = path

if ONLY_STEM:
    pages = {k: v for k, v in pages.items() if k == ONLY_STEM}
    flags = {k: v for k, v in flags.items() if k == ONLY_STEM}
    ticks = {k: v for k, v in ticks.items() if k == ONLY_STEM}
    gold = {k: v for k, v in gold.items() if k == ONLY_STEM}
print(
    "pages",
    len(pages),
    "flagged",
    sum(len(v) for v in flags.values()),
    "gold ticks",
    sum(len(v) for v in gold.values()),
)
are_scored = score_merged(ticks, gold) if gold else {}
print(
    "ARE 1.5 ticks (pre-InternVL) j=",
    are_scored.get("jaccard"),
    "tp",
    are_scored.get("tp"),
    "fp",
    are_scored.get("fp"),
    "fn",
    are_scored.get("fn"),
)

if not reason_by:
    raise SystemExit("need flag_reasons.json from ARE 1.5 (pico-are-5.zip)")

jobs = []
n_drop_dark_extra = 0
n_skip_dark_missing = 0
n_skip_sure_empty = 0
grays = {}
for stem, page in pages.items():
    gray = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"could not read {page}")
    digest = hashlib.sha256(page.read_bytes()).hexdigest()[:16]
    print("page", page.name, "bytes", page.stat().st_size, "sha256", digest, "shape", gray.shape, "flags", len(flags.get(stem, [])))
    grays[stem] = gray
    for slug in flags.get(stem, []):
        if slug not in by_slug:
            continue
        meta = reason_by.get((stem, slug), {})
        reason = meta.get("reason") or "flag"
        box = by_slug[slug]
        mean = inner_mean(gray, box)
        fill = crop_ink(gray, box)
        c_empty = omr_conf_empty(fill)
        c_ticked = omr_conf_ticked(fill)
        if reason in {"extra", "unmapped"}:
            if mean < HEADER_MEAN:
                kept = ticks.setdefault(stem, [])
                if slug in kept:
                    kept.remove(slug)
                    n_drop_dark_extra += 1
                continue
            jobs.append(
                {
                    "stem": stem,
                    "slug": slug,
                    "reason": reason,
                    "query": meta.get("query") or TICK_QUERY,
                    "inner_mean": round(mean, 1),
                    "fill": fill,
                    "conf_empty": round(c_empty, 4),
                    "conf_ticked": round(c_ticked, 4),
                }
            )
            continue
        if reason != "missing":
            continue
        if mean < HEADER_MEAN:
            n_skip_dark_missing += 1
            continue
        if c_empty >= ADD_CONF:
            n_skip_sure_empty += 1
            continue
        jobs.append(
            {
                "stem": stem,
                "slug": slug,
                "reason": "missing",
                "query": meta.get("query") or TICK_QUERY,
                "inner_mean": round(mean, 1),
                "fill": fill,
                "conf_empty": round(c_empty, 4),
                "conf_ticked": round(c_ticked, 4),
            }
        )
print(
    "crops",
    len(jobs),
    "drop_dark_extra",
    n_drop_dark_extra,
    "skip_dark_missing",
    n_skip_dark_missing,
    "skip_sure_empty",
    n_skip_sure_empty,
)
are_after_dark = score_merged(ticks, gold) if gold else {}
print(
    "ticks after dark extra drop j=",
    are_after_dark.get("jaccard"),
    "tp",
    are_after_dark.get("tp"),
    "fp",
    are_after_dark.get("fp"),
    "fn",
    are_after_dark.get("fn"),
)


def crop_pair(job):
    b = by_slug[job["slug"]]
    gray = grays[job["stem"]]
    x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
    cut = gray[max(0, y - PAD) : y + h + PAD, max(0, x - PAD) : x + w + PAD]
    if cut.size == 0:
        bgr = np.zeros((32, 32, 3), np.uint8)
    else:
        bgr = cv2.cvtColor(ready_crop(cut), cv2.COLOR_GRAY2BGR)
    return bgr, bgr_to_pil(bgr)


import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    gc.collect()
    torch.cuda.empty_cache()
    print("gpu allocated", round(torch.cuda.memory_allocated() / 1e9, 2))

patch_transformers_compat()
t0 = time.time()
predict, held = load_internvl()
print("loaded internvl3-1b", round(time.time() - t0, 1), "s")

merged = {stem: list(ticks.get(stem, [])) for stem in pages}
rows = []
n_err = 0
n_add_missing = 0
n_drop_extra = 0
for i, job in enumerate(jobs, 1):
    try:
        bgr, pil = crop_pair(job)
        raw = predict(bgr, pil, job.get("query") or TICK_QUERY)
        del bgr, pil
    except Exception as err:
        raw = f"ERR {type(err).__name__}: {err}"
        n_err += 1
    q = job.get("query") or TICK_QUERY
    reading = parse_tick_empty(raw, q)
    strict = parse_strict_ticked(raw, q)
    kept = merged.setdefault(job["stem"], [])
    mean = job.get("inner_mean")
    reason = job["reason"]
    c_empty = job.get("conf_empty")
    if reason == "missing":
        ink_ok = mean is not None and HEADER_MEAN <= mean < ADD_WHITE
        lock_ok = c_empty is not None and c_empty < ADD_CONF
        if strict and ink_ok and lock_ok and job["slug"] not in kept:
            kept.append(job["slug"])
            n_add_missing += 1
    else:
        if not strict and job["slug"] in kept:
            kept.remove(job["slug"])
            n_drop_extra += 1
    rows.append(
        {
            "page": job["stem"],
            "slug": job["slug"],
            "reason": reason,
            "reading": reading,
            "strict_ticked": strict,
            "inner_mean": mean,
            "fill": job.get("fill"),
            "conf_empty": c_empty,
            "conf_ticked": job.get("conf_ticked"),
            "raw": str(raw)[:200],
        }
    )
    if i == 1 or i % 100 == 0 or i == len(jobs):
        print(f"  {i}/{len(jobs)} {job['stem']} {job['slug']} {reason} {reading} strict={strict} {str(raw)[:80]!r}")

scored = score_merged(merged, gold) if gold else {}
sec = round(time.time() - t0, 1)
print(
    "internvl3-1b j=",
    scored.get("jaccard"),
    "tp",
    scored.get("tp"),
    "fp",
    scored.get("fp"),
    "fn",
    scored.get("fn"),
    "sec",
    sec,
    "errors",
    n_err,
)
print("extras n", len(scored.get("extras") or []), "misses n", len(scored.get("misses") or []))
print("extras", (scored.get("extras") or [])[:30])
print("misses", (scored.get("misses") or [])[:30])
print(
    "add_missing",
    n_add_missing,
    "drop_extra",
    n_drop_extra,
    "drop_dark_extra",
    n_drop_dark_extra,
    "skip_dark_missing",
    n_skip_dark_missing,
    "skip_sure_empty",
    n_skip_sure_empty,
)

OUT.mkdir(parents=True, exist_ok=True)
payload = {
    "id": "internvl3-1b-are15-lock",
    "hf": HF,
    "status": "ok" if n_err == 0 else f"ok_with_{n_err}_errors",
    **scored,
    "n_ticked": sum(len(v) for v in merged.values()),
    "sec": sec,
    "n_crops": len(jobs),
    "n_add_missing": n_add_missing,
    "n_drop_extra": n_drop_extra,
    "n_drop_dark_extra": n_drop_dark_extra,
    "n_skip_dark_missing": n_skip_dark_missing,
    "n_skip_sure_empty": n_skip_sure_empty,
    "header_mean": HEADER_MEAN,
    "add_white": ADD_WHITE,
    "ink": INK,
    "band": BAND,
    "add_conf": ADD_CONF,
    "are15_ticks": are_scored,
    "are15_after_dark_extra_drop": are_after_dark,
}
(OUT / "rows_internvl3-1b.json").write_text(json.dumps(rows, indent=2))
(OUT / "ticks_internvl3-1b.json").write_text(json.dumps(merged, indent=2))
(OUT / "rotor_results.json").write_text(json.dumps([payload], indent=2))
print("wrote", OUT)
files.download(str(OUT / "rotor_results.json"))
predict = None
del held
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
