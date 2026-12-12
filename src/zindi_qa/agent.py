"""Program-of-thought agent: the small model writes Python against deterministic helpers, we run it,
then the model writes the cited answer from the printed results.

Per question (all counted by BudgetGuard; limit 15 calls / 12k generated tokens):
  1 call  : write code           (up to 1 + MAX_FIXES calls if the code errors / prints nothing)
  1 call  : write final answer + evidence
"""
from __future__ import annotations

import functools
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import tools
from .data_io import Question
from .llm import LLM, BudgetExceeded, BudgetGuard
from .pipeline import Answer, Corpus, parse_reply
from .retrieval import Retriever, tokenize

MAX_FIXES = 2
CODE_TOKENS = 1200  # fast mode; 900 cut long code off mid-line. select 60 + 3 x 1200 + answer 600 stays far under 12k
CODE_TOKENS_THINK = 3500  # thinking + code; 3 attempts + select + answer stay under 12k
CARD_CHARS = 14_000
EXEC_TIMEOUT = 180
SRC_DIR = Path(__file__).resolve().parents[1]

SHEET_EXT = (".xlsx", ".xls", ".xlsm", ".ods")
GEO_EXT = (".geojson", ".gpkg", ".gml")
TABLE_EXT = (".csv",)
TEXT_EXT = (".pdf", ".txt", ".md", ".html", ".htm", ".xml", ".docx", ".json")


# ---------------------------------------------------------------- source cards
def _short(v, n=40) -> str:
    if isinstance(v, float) and not pd.isna(v) and v != int(v):
        return f"{v:.6g}"
    s = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def rank_sheets(q: Question, sheet_files: list[tuple[str, str]], top: int = 3) -> set[tuple[str, str]]:
    """BM25 over (sheet name + first 12 rows) across ALL spreadsheet files of the question."""
    from rank_bm25 import BM25Okapi

    keys, docs = [], []
    for sid, name in sheet_files:
        for sn in tools.sheet_names(sid):
            g = tools.sheet(sid, sn)
            if g.shape[0] < 5 or re.search(r"cover|content|notes?$|readme|metadata", sn, re.I):
                continue
            head = g.head(15)
            header_row = max(head.index, key=lambda r: sum(bool(_short(v)) for v in head.loc[r].values)) if len(head) else None
            title = " ".join(_short(v, 300) for v in head.iloc[:2, 0].values)
            hdr = " ".join(_short(v, 60) for v in head.loc[header_row].values) if header_row else ""
            labels = " ".join(_short(v, 60) for v in g.iloc[:, :2].values.ravel()[:200])  # row labels
            keys.append((sid, sn))
            docs.append(tokenize(f"{name} {sn} {title} {title} {hdr} {labels}"))
    if not docs:
        return set()
    scores = BM25Okapi(docs).get_scores(tokenize(q.question + " " + q.context))
    named = {k for k in keys if k[1].lower() in (q.question + q.context).lower()}  # sheet named in the question
    ranked = [k for _, k in sorted(zip(scores, keys), key=lambda x: -x[0])]
    return named | set(ranked[:top])


def _grid_preview(g: pd.DataFrame, rows, max_cells=14) -> list[str]:
    out = []
    for r in rows:
        vals = [f"{c}{r}={_short(g.loc[r, c])}" for c in g.columns if _short(g.loc[r, c])][:max_cells]
        if vals:
            out.append("  " + "; ".join(vals))
    return out


def _is_header_value(v) -> bool:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v).is_integer() and 1900 <= v <= 2100  # year columns
    s = str(v).strip()
    return bool(s) and tools.num(s) is None or bool(re.fullmatch(r"(19|20)\d\d", s))


_STOP = {"the", "and", "of", "in", "to", "a", "an", "for", "is", "on", "by", "at", "from", "with", "or", "what", "which"}


_MARKER = re.compile(r"^\[\w+\]$")  # [z], [x], [c]: not-applicable / suppressed markers


def focus_columns(g: pd.DataFrame, header_rows: list[int], q_tokens: set[str], data_cols: set[str] | None = None,
                  max_cols: int = 6) -> dict[str, str]:
    """Data columns whose header matches the question (a year, a place, a measure): letter -> header text.
    At least a third of a header's words (without '[note 3]' tags) must occur in the question; best matches first.
    A repeated header text keeps its leftmost column."""
    found, seen = {}, set()
    for hr in header_rows:
        for c in g.columns[1:]:
            if data_cols is not None and c not in data_cols:
                continue
            text = _short(g.loc[hr, c], 60)
            toks = [t for t in tokenize(re.sub(r"\[.*?\]", " ", text)) if t not in _STOP]
            if not toks or c in found or text.lower() in seen:
                continue
            if not all(t in q_tokens for t in toks if t.isdigit()):  # every year in the header must be asked about
                continue
            hit = sum(t in q_tokens for t in toks) / len(toks)
            if hit >= 1 / 3 - 1e-9:
                found[c] = (hit, text)
                seen.add(text.lower())
    best = sorted(found.items(), key=lambda x: (-x[1][0], tools.col_index(x[0])))[:max_cols]
    return {c: t for c, (_, t) in sorted(best, key=lambda x: tools.col_index(x[0]))}


def sheet_index(g: pd.DataFrame, q_tokens: set[str], max_rows: int = 70, gd: pd.DataFrame | None = None) -> list[str]:
    """Compact map of a sheet: header rows with column letters, and each row's label with its values under the
    columns the question names (e.g. 'row 22: A22=Yhteensä | Z22(2023)=13248.7; AA22(2024)=14673.1').
    Rows with no such value show their first/last values. gd: the display grid, when the question wants
    visibly formatted numbers. Lets a small model address cells by reading instead of guessing."""
    gd = g if gd is None else gd
    rows, header_rows, seen_headers = [], [], {}
    for r in g.index:
        cells = [(c, g.loc[r, c]) for c in g.columns if _short(g.loc[r, c])]
        if not cells:
            continue
        rest = cells[1:]
        if len(cells) >= 3 and sum(_is_header_value(v) for _, v in rest) >= 0.7 * len(rest):
            header_rows.append(r)
        rows.append((r, cells))
    data_cols = set()  # columns that mostly hold numbers (or [z] markers) outside header rows: not label columns
    for c in g.columns[1:]:
        vals = [g.loc[r, c] for r, _ in rows if r not in header_rows and _short(g.loc[r, c])]
        if vals and sum(tools.num(v) is not None or bool(_MARKER.match(str(v).strip())) for v in vals) >= 0.5 * len(vals):
            data_cols.add(c)
    focus = focus_columns(g, header_rows, q_tokens, data_cols)
    row_lines = []  # (row, is_header, line, label text used to keep rows that mention the question)
    for r, cells in rows:
        if r in header_rows:
            key = tuple((c, _short(v, 28)) for c, v in cells[1:])
            if key in seen_headers:
                line = f"  row {r} HEADER: {cells[0][0]}{r}={_short(cells[0][1], 40)} (same columns as row {seen_headers[key]})"
            else:
                seen_headers[key] = r
                line = f"  row {r} HEADER: " + ", ".join(f"{c}={_short(v, 28)}" for c, v in cells)
            row_lines.append((r, True, line, ""))
            continue
        labels = [f"{c}{r}={_short(v, 60)}" for c, v in cells[:3]
                  if tools.num(v) is None and not _MARKER.match(str(v).strip()) and c not in focus]
        if cells[0][0] == g.columns[0] and tools.num(cells[0][1]) is not None:  # rows labelled by a year in column A
            labels.insert(0, f"{cells[0][0]}{r}={_short(cells[0][1], 20)}")
        shown = [(c, gd.loc[r, c] if r in gd.index and c in gd.columns else g.loc[r, c]) for c in focus]
        shown = [(c, v) for c, v in shown if _short(v)]
        nums = [(c, v) for c, v in cells if tools.num(v) is not None and f"{c}{r}" not in " ".join(labels)]
        vals = ""
        if shown:
            vals = " | " + "; ".join(f"{c}{r}({_short(focus[c], 26)})={_short(v, 18)}" for c, v in shown)
        elif nums:
            vals = f" | values {nums[0][0]}{r}={_short(nums[0][1])}" + (f" … {nums[-1][0]}{r}={_short(nums[-1][1])}" if len(nums) > 1 else "")
        row_lines.append((r, False, f"  row {r}: " + ("; ".join(labels) or "(no label)") + vals, " ".join(labels)))
    if len(row_lines) > max_rows:  # keep header rows, rows whose labels mention question words, and the top of the sheet
        keep = [x for x in row_lines if x[1] or q_tokens & set(tokenize(x[3]))]
        keep = list({x[0]: x for x in row_lines[:15] + keep}.values())[:max_rows]
        row_lines = sorted(keep, key=lambda x: x[0]) + [(0, False, f"  … {len(g)} rows in total", "")]
    out = []
    if focus:
        out.append("  question columns: " + ", ".join(f"{c}={t}" for c, t in focus.items()))
    return out + [x[2] for x in row_lines]


DISPLAY_RX = re.compile(r"visibl[ey]|as (?:they are )?(?:displayed|shown)|displayed (?:values|numbers|figures)|as formatted", re.I)


def sheet_card(sid: str, q_tokens: set[str], detailed: set[tuple[str, str]], display: bool = False) -> str:
    lines, others = [], []
    for sn in tools.sheet_names(sid):
        g = tools.sheet(sid, sn)
        if (sid, sn) not in detailed:
            others.append(sn)
            continue
        title = _short(g.iloc[0, 0] if g.shape[1] and len(g) else "", 160)
        gd = None
        if display:
            try:
                gd = tools.sheet(sid, sn, display=True)
            except Exception:
                gd = None
        lines.append(f"- sheet '{sn}' ({g.shape[0]} rows x {g.shape[1]} cols): {title}"
                     + (" [values shown as displayed]" if gd is not None else ""))
        lines += sheet_index(g, q_tokens, gd=gd)
    if others:
        lines.append(f"- other sheets: {others}")
    return "\n".join(lines)


_WKT_RX = re.compile(r"^\s*((?:multi)?(?:point|linestring|polygon))\b", re.I)


@functools.lru_cache(maxsize=64)
def csv_card(name: str) -> str:
    df = tools.table(name)
    lines = [f"- {len(df)} rows; columns: {list(df.columns)[:40]}"]
    for c in df.columns:  # 'point CSV' vs 'polygon CSV' questions need the geometry type of WKT columns
        if re.search(r"wkt|geom", str(c), re.I):
            kinds = df[c].head(200).astype(str).str.extract(_WKT_RX, expand=False).dropna().str.upper()
            if len(kinds):
                lines.append(f"  geometry column {c!r}: {kinds.value_counts().index[0]} (WKT text)")
    for i in range(min(3, len(df))):
        lines.append("  e.g. " + "; ".join(f"{c}={_short(v, 30)}" for c, v in df.iloc[i].items() if _short(v))[:400])
    return "\n".join(lines)


@functools.lru_cache(maxsize=16)
def sqlite_card(name: str) -> str:
    """Tables of a plain SQLite database, with exact counts of label lists and short-text columns, and the property
    keys per label for graph-style tables (labels_json list + properties_json dict)."""
    nm = _orig(name)
    from collections import Counter

    lines = []
    for t in tools.sqlite_tables(name)[:12]:
        q = f'"{t}"'
        n = int(tools.sql(name, f"SELECT count(*) AS n FROM {q}").n[0])
        df = tools._decode_json_columns(tools.sql(name, f"SELECT * FROM {q} LIMIT 3000"))
        lines.append(f"- table '{t}': {n} rows; columns {list(df.columns)}")
        list_col = dict_col = None
        for c in df.columns:
            vals = df[c].dropna()
            if not len(vals):
                continue
            v0 = vals.iloc[0]
            if isinstance(v0, list):
                list_col = list_col or c
                top = tools.sql(name, f"SELECT j.value AS v, count(*) AS n FROM {q}, json_each({q}.\"{c}\") j "
                                      f"GROUP BY 1 ORDER BY 2 DESC LIMIT 25")
                lines.append(f"  {c} values (rows containing each, exact): " + ", ".join(f"{v}={k}" for v, k in zip(top.v, top.n)))
            elif isinstance(v0, dict):
                dict_col = dict_col or c
            elif isinstance(v0, str) and vals.nunique() <= 40 and vals.str.len().max() <= 60:
                top = tools.sql(name, f'SELECT "{c}" AS v, count(*) AS n FROM {q} GROUP BY 1 ORDER BY 2 DESC LIMIT 25')
                lines.append(f"  {c} values (exact counts): " + ", ".join(f"{v}={k}" for v, k in zip(top.v, top.n)))
        if dict_col and list_col:  # property keys per label
            labels = Counter(x for v in df[list_col].dropna() for x in v)
            for lab, _ in labels.most_common(8):
                sub = df[df[list_col].apply(lambda v: isinstance(v, list) and lab in v)][dict_col].head(300)
                keys = Counter(k for d in sub if isinstance(d, dict) for k in d)
                lines.append(f"  {dict_col} keys of '{lab}' rows: {[k for k, _ in keys.most_common(30)]}")
        elif dict_col:
            keys = Counter(k for d in df[dict_col].dropna() if isinstance(d, dict) for k in d)
            lines.append(f"  {dict_col} keys: {[k for k, _ in keys.most_common(30)]}")
        if len(df):
            lines.append("  e.g. " + "; ".join(f"{c}={_short(v, 60)}" for c, v in df.iloc[0].items())[:500])
        if dict_col and list_col:
            lines.append(f"  use: d = table('{nm}', '{t}')  # {list_col} -> list, {dict_col} -> dict\n"
                         f"       sub = d[d['{list_col}'].apply(lambda l: {labels.most_common(1)[0][0]!r} in l)]; "
                         f"wide = flatten(sub, '{dict_col}')")
    lines.append(f"  SQL also works: sql('{nm}', 'SELECT ... FROM table'), with json_extract()/json_each() for JSON columns.")
    return "\n".join(lines)


@functools.lru_cache(maxsize=16)
def zip_card(name: str) -> str:
    nm = _orig(name)
    members = tools.zip_members(name)
    lines = [f"- ZIP archive, {len(members)} files: " + ", ".join(f"{n} ({max(1, s // 1024)} KB)" for n, s in members[:40])]
    for n, _ in members[:12]:
        if n.lower().endswith((".txt", ".csv")):
            try:
                df = tools.table(f"{nm}/{n}")
            except Exception:
                continue
            lines.append(f"  {nm}/{n}: {len(df)} rows; columns {list(df.columns)[:25]}")
            if len(df):
                lines.append("    e.g. " + "; ".join(f"{c}={_short(v, 30)}" for c, v in df.iloc[0].items() if _short(v))[:300])
    tab = next((n for n, _ in members if n.lower().endswith((".txt", ".csv"))), None)
    if tab:
        lines.append(f"  read a member with table('{nm}/{tab}')")
    return "\n".join(lines)


def _orig(name: str) -> str:
    """Original file name of a registered source id (cards are built from ids; code must use the real names)."""
    return tools._SOURCES[name][1] if name in tools._SOURCES else name


@functools.lru_cache(maxsize=32)
def laz_card(name: str) -> str:
    """Header facts plus exact record counts per classification code, return number and flag (chunked read)."""
    nm = _orig(name)
    import laspy
    import numpy as np

    h = tools.las_header(name)
    lines = [f"- LiDAR point cloud: {h['point_count']} point records, LAS {h['version']} point format {h['point_format']}",
             f"  header mins (x, y, z) {h['mins']}; maxs {h['maxs']}; scales {h['scales']}; offsets {h['offsets']}",
             f"  CRS embedded in header: {h['crs'] or 'NONE (no CRS record in the file)'}",
             f"  header points by return: " + ", ".join(f"{i}={n}" for i, n in enumerate(h['points_by_return'], 1) if n),
             f"  software {h['generating_software']!r}, system {h['system_identifier']!r}, file creation date {h['creation_date']}"]
    cls, ret, flags = np.zeros(256, np.int64), np.zeros(16, np.int64), {}
    with laspy.open(tools.resolve(name)) as f:
        for ch in f.chunk_iterator(4_000_000):
            cls += np.bincount(np.asarray(ch.classification), minlength=256)
            ret += np.bincount(np.asarray(ch.return_number), minlength=16)[:16]
            for fl in ("withheld", "synthetic", "key_point", "overlap"):
                if fl in ch.point_format.dimension_names:
                    flags[fl] = flags.get(fl, 0) + int(np.asarray(getattr(ch, fl)).astype(bool).sum())
    lines.append("  records per classification code (exact): " + ", ".join(f"{c}={n}" for c, n in enumerate(cls) if n))
    lines.append("  records per return_number (exact): " + ", ".join(f"{r}={n}" for r, n in enumerate(ret) if n))
    if flags:
        lines.append("  flagged records (exact): " + ", ".join(f"{k}={v}" for k, v in flags.items()))
    lines.append(f"  read with: p = points('{nm}')  (columns x, y, z in file units, classification, return_number, "
                 "number_of_returns, withheld, synthetic, key_point, overlap); points in a polygon: inside(sel, p.x, p.y)")
    return "\n".join(lines)


@functools.lru_cache(maxsize=32)
def raster_card(name: str) -> str:
    nm = _orig(name)
    import numpy as np

    info = tools.raster_info(name)
    a = tools.raster(name)
    lines = [f"- raster {info['width']} x {info['height']} cells, {info['bands']} band(s), dtype {info['dtype']}, "
             f"cell size {info['cell_size']} ({info['units']})",
             f"  CRS {info['crs']}; bounds {tuple(round(b, 6) for b in info['bounds'])}; nodata {info['nodata']}"]
    tags = {**info["tags"], **info["band_tags"]}
    if tags:
        lines.append("  tags: " + _short("; ".join(f"{k}={v}" for k, v in tags.items()), 600))
    if np.issubdtype(a.dtype, np.integer):
        if np.issubdtype(a.dtype, np.unsignedinteger) and a.dtype.itemsize <= 2:  # 100M-cell class grids: bincount, not sort
            counts = np.bincount(a.ravel())
            vals = np.nonzero(counts)[0]
            counts = counts[vals]
        else:
            vals, counts = np.unique(a, return_counts=True)
        lines.append("  cell values (whole window, exact counts): " + ", ".join(f"{v}={c}" for v, c in zip(vals[:40], counts[:40])))
        lines.append(f"  read with: a = raster('{nm}')  (class codes; valid cells are a != {info['nodata']}); cells in a polygon: "
                     f"raster_mask('{nm}', sel); m2 per cell: cell_areas('{nm}')")
    else:
        ok = np.isfinite(a)
        if ok.any():
            lines.append(f"  valid cells {int(ok.sum())} of {a.size}; min {np.nanmin(a):.4f}, max {np.nanmax(a):.4f}, mean {np.nanmean(a):.4f}")
        lines.append(f"  read with: a = raster('{nm}')  (float64, nodata -> NaN); cells in a polygon: raster_mask('{nm}', sel); "
                     f"m2 per cell: cell_areas('{nm}')")
    return "\n".join(lines)


@functools.lru_cache(maxsize=8)
def ifc_card(name: str) -> str:
    nm = _orig(name)
    from collections import Counter

    m = tools.ifc(name)
    proj = (m.by_type("IfcProject") or [None])[0]
    counts = Counter(e.is_a() for e in m.by_type("IfcProduct"))
    lines = [f"- IFC building model, schema {m.schema}; project {getattr(proj, 'Name', None)!r}, "
             f"phase {getattr(proj, 'Phase', None)!r}; length unit = {tools.ifc_unit_scale(name)} m",
             "  entity counts: " + ", ".join(f"{k}={v}" for k, v in counts.most_common(14))]
    st = tools.ifc_storeys(name)
    lines.append("  storeys (Elevation as stored -> metres): " + "; ".join(
        f"{r.Name}: {r.Elevation_raw} -> {r.elevation_m:g} m" if r.elevation_m is not None else f"{r.Name}: none"
        for r in st.itertuples()))
    sp = tools.ifc_entities(name, "IfcSpace")
    if len(sp):
        lines.append(f"  IfcSpace: {len(sp)} rows; columns: {list(sp.columns)[:60]}")
        lines.append("  e.g. " + "; ".join(f"{c}={_short(v, 30)}" for c, v in sp.iloc[0].items() if _short(v))[:700])
    ex = sp["Name"].dropna().iloc[0] if len(sp) and sp["Name"].notna().any() else "NAME"
    lines.append(f"  use: s = ifc_entities('{nm}', 'IfcSpace'); fp = ifc_footprint('{nm}', '{ex}')  # shapely, m², world XY\n"
                 f"       sh = ifc_shape('{nm}', '{ex}')  # zmin, zmax, bbox_xy in metres; ifc_storeys('{nm}')")
    return "\n".join(lines)


GUIDE_RX = re.compile(r"guide|analysis|readme|notes|method|definition|convention|derivation|attribution", re.I)
RULES_RX = re.compile(r"guide|analysis|readme|method|definition|convention", re.I)  # these come first: they fix how to count


@functools.lru_cache(maxsize=64)  # cards do not depend on the question: build each once per run
def geo_card(name: str) -> str:
    try:
        lyr = tools.layers(name)
    except Exception:
        lyr = [None]
    lines = []
    for l in lyr[:4]:
        g = tools.geo(name, l) if l else tools.geo(name)
        gt = g.geometry.geom_type.value_counts().to_dict() if "geometry" in g else {}
        lines.append(f"- layer {l!r}: {len(g)} features, CRS={g.crs.to_string() if g.crs else None}, geometry={gt}")
        cols = [c for c in g.columns if c != "geometry"]
        lines.append(f"  columns: {cols[:40]}")
        if len(g):
            lines.append("  e.g. " + "; ".join(f"{c}={_short(g.iloc[0][c], 30)}" for c in cols[:15]))
        for c in cols[:30]:  # exact names to select features by ('Zone A study', not 'Zone A')
            vals = g[c].dropna().astype(str)
            if len(vals) and vals.str.len().max() <= 60 and (vals.nunique() <= 12 or (len(g) <= 40 and vals.nunique() == len(vals))):
                lines.append(f"  {c} values: {sorted(vals.unique().tolist())[:40]}")
    return "\n".join(lines)


SELECT_SYSTEM = """You pick which spreadsheet tables are needed to answer a question.
Reply with JSON only: {"tables": [numbers]} listing 1-4 table numbers from the catalogue, most important first."""


def sheet_catalogue(sheet_files: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    cat = []
    for sid, name in sheet_files:
        for sn in tools.sheet_names(sid):
            if re.search(r"cover|contents|^notes?$|readme", sn, re.I):  # notes are auto-added for chosen workbooks
                continue
            g = tools.sheet(sid, sn)
            title = _short(g.iloc[0, 0] if g.shape[1] and len(g) else "", 170)
            cat.append((sid, sn, f"{name} | sheet {sn} | {title} ({g.shape[0]}x{g.shape[1]})"))
    return cat


def _terms(text: str) -> list[str]:
    """Words (no stop words or '[note 3]' tags) plus word pairs: 'passenger kilometre' is a far better match
    than 'passenger' and 'kilometre' apart, which nearly every bus table has."""
    u = [t for t in tokenize(re.sub(r"\[.*?\]", " ", text)) if t not in _STOP and len(t) > 1]
    return u + [a + "_" + b for a, b in zip(u, u[1:])]


def _sheet_terms(sid: str, sn: str) -> list[str]:
    """Keyword text of a sheet: the measure its title starts with (x3), the title, and the header row."""
    g = tools.sheet(sid, sn)
    if not len(g) or not g.shape[1]:
        return [sn.lower()]
    title = _short(g.iloc[0, 0], 300)
    measure = re.split(r"\s+(?:on|by|in|for|at|from)\s+|\[|:|\(", title)[0]  # 'Passenger kilometres [note 1] on ...'
    head = g.head(15)
    hr = max(head.index, key=lambda r: sum(bool(_short(v)) for v in head.loc[r].values))
    hdr = " ".join(_short(v, 60) for v in head.loc[hr].values)
    return _terms(f"{sn} {measure} {measure} {measure} {title} {hdr}")


def select_sheets(q: Question, sheet_files, llm: LLM | None, guard: BudgetGuard | None) -> set[tuple[str, str]]:
    cat = sheet_catalogue(sheet_files)
    if llm is None or len(cat) <= 3:
        return {(s, sn) for s, sn, _ in cat} if len(cat) <= 3 else rank_sheets(q, sheet_files)
    listing = "\n".join(f"{i}. {d}" for i, (_, _, d) in enumerate(cat, 1))
    reply = _strip_think(llm.chat([{"role": "system", "content": SELECT_SYSTEM},
                                   {"role": "user", "content": f"QUESTION: {q.question}\nCONTEXT: {q.context}\n\nCATALOGUE:\n{listing}"}],
                                  guard, max_new_tokens=60, purpose="select", think=False))
    nums = [int(n) for n in re.findall(r"\d+", reply)]
    chosen = {(cat[n - 1][0], cat[n - 1][1]) for n in nums[:3] if 1 <= n <= len(cat)}
    # hybrid: also add the 2 best keyword matches (guards against a bad pick)
    from rank_bm25 import BM25Okapi

    data_rows = [c for c in cat if not re.search(r"cover|content|notes?$|readme", c[1], re.I)]
    if data_rows:
        bm = BM25Okapi([_sheet_terms(sid, sn) for sid, sn, _ in data_rows]).get_scores(_terms(q.question))
        for score, c in sorted(zip(bm, data_rows), key=lambda x: -x[0])[:2]:
            if score > 0:
                chosen.add((c[0], c[1]))
    # always add the notes sheet of chosen workbooks: notes often hold the caveat being tested
    for sid in {s for s, _ in chosen}:
        for sn2 in tools.sheet_names(sid):
            if re.search(r"^notes?$", sn2, re.I):
                chosen.add((sid, sn2))
    return chosen or rank_sheets(q, sheet_files)


def json_kind(path: Path) -> str | None:
    """'geo' for a GeoJSON FeatureCollection, 'records' for a list of records ([{...}, ...]), else None (a document).
    A bare '"features"' test is not enough: catalogue metadata files have a "features" key too."""
    if path.suffix.lower() != ".json" or path.stat().st_size > 50e6:
        return None
    head = path.read_text(encoding="utf-8", errors="ignore")[:5000]
    if re.search(r'"type"\s*:\s*"FeatureCollection"', head) or (re.search(r'"features"\s*:\s*\[\s*\{', head) and '"geometry"' in head):
        return "geo"
    if re.match(r"\s*\[\s*\{", head):
        return "records"
    return None


def build_cards(q: Question, corpus: Corpus, llm: LLM | None = None, guard: BudgetGuard | None = None) -> tuple[str, str]:
    """Returns (cards text, retrieved passages text)."""
    q_tokens = set(tokenize(q.question)) - _STOP  # the Context is boilerplate: its words would match every header
    cards, text_chunks = [], []
    mentioned = {n.lower() for n in re.findall(r"[\w\-.]+\.\w{2,5}", q.question + " " + q.context)}
    entries = []
    sheet_files = [(sid, corpus.paths[sid][1]) for sid in q.source_ids
                   if sid in corpus.paths and corpus.paths[sid][0].suffix.lower() in SHEET_EXT]
    try:
        detailed = select_sheets(q, sheet_files, llm, guard) if sheet_files else set()
    except BudgetExceeded:
        raise
    except Exception:
        detailed = set()
    for sid in q.source_ids:
        if sid not in corpus.paths:
            continue
        path, name = corpus.paths[sid]
        ext = Path(name).suffix.lower() or path.suffix.lower()  # Kaggle stores unpacked .zip sources as folders
        head = f"### {name}  [{sid}, {ext}]"
        guide = False
        try:
            if "sourceguide" in name.lower() or (GUIDE_RX.search(name) and ext in (".md", ".txt", ".json")
                                                 and path.stat().st_size < 8000 and json_kind(path) is None):
                body, guide = "GUIDE (full text):\n" + tools.text(sid)[:3000], True  # method rules decide the numbers
            elif ext in SHEET_EXT:
                body = sheet_card(sid, q_tokens, detailed, display=bool(DISPLAY_RX.search(q.context)))
            elif ext in GEO_EXT or json_kind(path) == "geo":
                body = geo_card(sid)
            elif ext in TABLE_EXT or json_kind(path) == "records":
                body = csv_card(sid) + f"\n  (JSON records: read with table('{name}'))" * (ext == ".json")
            elif ext == ".txt" and _csv_like(path):  # GTFS stops.txt and similar: a table, not a document
                body = csv_card(sid) + f"\n  (comma-separated table: read with table('{name}'))"
            elif ext == ".sqlite" and not tools._is_gpkg(path):
                body = sqlite_card(sid)
            elif ext == ".zip":
                body = zip_card(sid)
            elif ext in (".tif", ".tiff"):
                body = raster_card(sid)
            elif ext in (".laz", ".las"):
                body = laz_card(sid)
            elif ext == ".ifc":
                body = ifc_card(sid)
            elif ext in (".jpg", ".jpeg", ".png"):
                body = (f"- image file ({path.stat().st_size // 1024} KB): its pictures and printed text CANNOT be read here. "
                        "If the answer depends on it, say the image could not be read; use the other sources.")
            else:
                ps = corpus.get(sid)
                text_chunks += ps.chunks if ps else []
                body = f"- text document ({ext}); relevant passages are listed below"
        except Exception as e:
            body = f"- could not preview: {type(e).__name__}: {e}"
        priority = 0 if (guide and RULES_RX.search(name)) or name.lower() in mentioned or any(d[0] == sid for d in detailed) else 1
        entries.append((priority, head + "\n" + body))
    entries.sort(key=lambda x: x[0])
    if detailed:
        cards.append("Most relevant tables: " + "; ".join(f"{corpus.paths[s][1]} sheet {sn}" for s, sn in sorted(detailed)))
    total = 0
    for _, e in entries:
        if total + len(e) > CARD_CHARS:
            e = e[: max(400, CARD_CHARS - total)] + "\n  …(truncated)"
        cards.append(e)
        total += len(e)
        if total >= CARD_CHARS:
            break
    passages = ""
    if text_chunks:
        hits = Retriever(text_chunks).search(q.question + " " + q.context, k=5)
        passages = "\n\n".join(f"[{c.source_id} | {c.locator}] {c.text[:1200]}" for c, _ in hits)
    return "\n\n".join(cards), passages


# ---------------------------------------------------------------- code execution
PRELUDE = """import sys, json, math, re, datetime
sys.path.insert(0, {src!r})
import pandas as pd, numpy as np
from zindi_qa.tools import *
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
try:
    np.set_printoptions(legacy='1.25')  # numpy 2: print 249.59, not np.float64(249.59), inside lists and dicts
except (TypeError, ValueError):
    pass
_zqa_getitem = pd.DataFrame.__getitem__
def _zqa_cols(self, key):  # a missing column names the real ones, so the retry can fix it
    try:
        return _zqa_getitem(self, key)
    except KeyError as e:
        import difflib
        cols = [str(c) for c in self.columns]
        miss = key if isinstance(key, str) else (e.args[0] if e.args else key)
        close = difflib.get_close_matches(str(miss), cols, n=3, cutoff=0.5)
        raise KeyError(f"column {{miss!r}} does not exist" + (f" (did you mean {{close}}?)" if close else "") +
                       f"; the columns are {{cols[:60]}}") from None
pd.DataFrame.__getitem__ = _zqa_cols
"""


def _link_sources(sources: dict[str, tuple[Path, str]], workdir: Path):
    """Expose each source in the work dir under both its stored and original name (hard link, no copy),
    so plain pd.read_csv('tpo-trees.csv') / gpd.read_file(...) in model code also works."""
    for sid, (p, name) in sources.items():
        for alias in {p.name, name}:
            dst = workdir / alias
            if dst.exists():
                continue
            if p.is_dir():  # a .zip source that Kaggle unpacked into a folder on upload
                try:
                    os.symlink(p, dst, target_is_directory=True)
                except OSError:
                    pass
                continue
            try:
                os.link(p, dst)
                continue
            except OSError:  # another drive or filesystem (Kaggle's read-only /kaggle/input)
                pass
            try:
                os.symlink(p, dst)
            except OSError:  # Windows without symlink rights
                if p.stat().st_size < 20_000_000:
                    import shutil

                    shutil.copyfile(p, dst)


def run_code(code: str, sources: dict[str, tuple[Path, str]], workdir: Path) -> tuple[str, str]:
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    _link_sources(sources, workdir)
    sources = {k: (Path(p).resolve(), n) for k, (p, n) in sources.items()}
    script = workdir / "snippet.py"
    script.write_text(PRELUDE.format(src=str(SRC_DIR)) + "\n" + strip_helper_imports(code), encoding="utf-8")
    env = dict(os.environ, ZQA_SOURCES=json.dumps({k: [str(p), n] for k, (p, n) in sources.items()}), PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(script)], capture_output=True, text=True, timeout=EXEC_TIMEOUT,
                           cwd=workdir, env=env, encoding="utf-8", errors="replace")
        if r.returncode:
            return r.stdout[-4000:], r.stderr[-1500:]
        warns = "\n".join(l for l in r.stderr.splitlines() if l.startswith("WARNING: cell"))
        return r.stdout[-4000:], warns[-1500:]
    except subprocess.TimeoutExpired:
        return "", f"TimeoutExpired: code ran longer than {EXEC_TIMEOUT}s"


_HELPER_IMPORT = re.compile(
    r"^([ \t]*)(?:import[ \t]+(?:%s)\b[^\n]*|from[ \t]+(?:%s|zindi_qa(?:\.tools)?|tools|helpers?)[ \t]+import\b[^\n]*)$"
    % ("|".join(tools.__all__), "|".join(tools.__all__)), re.M)


def strip_helper_imports(code: str) -> str:
    """'import geo' / 'from cell import cell' break code that only needs the predefined helpers: drop those lines."""
    return _HELPER_IMPORT.sub(r"\1pass  # helper import removed: the helpers are predefined", code)


def extract_code(reply: str) -> str:
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S)
    if m:
        return max(m, key=len)
    code = reply.split("```")[-1] if "```" in reply else reply
    code = re.sub(r"^\s*(?:python|py)[ \t]*\n", "", code)  # an unclosed ```python fence leaves its tag behind
    return salvage_code(code)


def salvage_code(code: str, max_drop: int = 25) -> str:
    """Code cut off by the token limit ends mid-statement. Drop trailing lines until it compiles, so the lines
    that are complete still run, and say so in the output."""
    try:
        compile(code, "snippet", "exec")
        return code
    except SyntaxError:
        pass
    lines = code.rstrip().splitlines()
    for k in range(len(lines) - 1, max(0, len(lines) - max_drop) - 1, -1):
        part = "\n".join(lines[:k])
        if not part.strip():
            break
        try:
            compile(part, "snippet", "exec")
        except SyntaxError:
            continue
        return part + "\nprint('NOTE: the code was cut off here; the lines after this did not run')"
    return code


# ---------------------------------------------------------------- prompts
# The code prompt is assembled per question from the file types it has. The first Test smoke run showed why: with
# spreadsheet helpers and examples in every prompt, the model called cell()/sheet() on LiDAR, SQLite, CSV and PDF files
# (46 of 99 failures) and copied example file names (39). Examples now use the question's real file names.
CODE_HEAD = """You write short Python 3 code that answers a question from the data files described in the source cards.
The helper functions below are ALREADY DEFINED: call them directly and never import them.
The files of this question are: {files}. Use exactly these names; no other file exists.
Helpers:
  table(file) -> DataFrame for CSV files, comma-separated TXT files, JSON records and GeoPackage attributes. Numeric
      columns are numbers (blanks are NaN); ID/code columns and mixed columns stay text: num(v) or pd.to_numeric(..., errors='coerce').
  geo(file) -> GeoDataFrame for GeoJSON / GeoPackage / GML;  layers(file) -> layer names
  text(file) -> full text of PDF, DOCX, HTML, XML, TXT and MD files (PDF pages are marked '=== page N ===')
  num(x) -> float or None (None for '[z]', '[x]', blanks)"""

WB_HELP = """  Spreadsheets (.xlsx / .ods only):
  cell(file, sheet_name, 'H23', display=False) -> one cell value by address. Numbers come back as floats;
      display=True gives the number AS VISIBLY FORMATTED (e.g. 2,198 -> 2198.0, not the stored 2198.31).
  cell(file, sheet_name, row_label, col_label, below=None, display=False) -> the value where a row label meets a
      column header, e.g. cell(F, 'TAB1', 'Leeds', 2019) or cell(F, 'Data', 'Total', 2024, below='Helsinki').
  lookup(file, sheet_name, row_label, col_label, below=None, display=False) -> ('H23', value): same, with the address.
      below='Block name' picks the row under that block label (stacked tables that repeat row labels).
  sheet(file, sheet_name, display=False) -> grid DataFrame; g.loc[23,'H'] is cell H23 (rows 1-based, columns letters)
  find(file, regex, sheet_name=None) -> [(sheet, 'H23', value), ...] to locate labels/years
Reading the sheet index: 'question columns: Z=2023, AA=2024' are the columns the question names, and each row shows its
label and its cells there, e.g. 'row 22: A22=Total | Z22(2023)=13248.7; AA22(2024)=14673.1'. Use exactly those
addresses (Z22, AA22), or cell/lookup with those labels. Never invent an address."""

TYPE_HELP = {
    "db": """  SQLite databases: table(file, 'tablename') -> DataFrame (JSON text columns become lists/dicts);
      flatten(df, 'properties_json') -> one column per key; sql(file, 'SELECT ...') for counts and joins
      (json_extract(col, '$.key') and json_each(col) work); sqlite_tables(file) -> table names.""",
    "zip": """  ZIP archives: name a member as 'archive.zip/member.txt', e.g. table('feed.zip/stops.txt');
      zip_members(file) -> [(member, bytes), ...].""",
    "laz": """  LiDAR (.laz/.las): las_header(file) -> dict (point_count, points_by_return, mins, maxs, scales, crs, creation_date);
      points(file) -> DataFrame, one row per point RECORD: x, y, z (file units), classification, return_number,
      number_of_returns, withheld, synthetic, key_point, overlap (flags are True/False).
  inside(selection, x, y) -> True for points inside OR on the boundary of the polygon(s), holes excluded;
      selection is a GeoDataFrame subset such as a[a['name'] == 'X'].""",
    "tif": """  Rasters (.tif): raster_info(file) -> dict (crs, units, cell_size, bounds, nodata, tags);
      raster(file) -> NumPy array (float rasters: float64 with nodata as NaN; class rasters: integer codes, nodata kept);
      raster_mask(file, selection) -> True for cells whose CENTRE is in the polygon(s) (reprojected to the raster CRS;
      several features are unioned, so overlaps count once); cell_areas(file) -> m2 of every cell (geodesic for
      degree rasters). Rasters on the same grid subtract directly. Percentiles: np.percentile(values, 95).""",
    "ifc": """  IFC models (.ifc): ifc_entities(file, 'IfcSpace') -> DataFrame: Name, LongName, storey and every property as a
      'PsetName.Property' column (values exactly as stored); ifc_storeys(file) -> Name, Elevation_raw, elevation_m;
      ifc_shape(file, name) -> {'zmin', 'zmax', 'bbox_xy', 'verts', 'faces'} in world metres;
      ifc_footprint(file, name) -> shapely polygon of the XY-projected body (.area, .distance(other), .touches(other));
      ifc(file) -> the ifcopenshell model.""",
    "img": "  Images (.jpg/.png) cannot be read here: do not open them; work with the other files.",
}

RULES = """Rules:
- Keep code SHORT: at most 25 lines, no if/elif chains. To pick a winner use a dict: best = max(d, key=d.get).
- Use only the column names, sheet names, table names and values that the source cards show.
- Keep intermediate values unrounded; round only when printing final results as the question asks.
- PRINT every input value with where it comes from (file plus sheet and cell, column and row, feature, or page) and
  every result, e.g. print('stops.csv rows with zone = 2:', n).
- 1 hectare = 10,000 m2; 1 km2 = 100 hectares."""
WB_RULES = """- Follow the Context: if it says use visibly formatted numbers, use display=True; if it says stored values, display=False.
- Markers like [z], [x], [c] mean not applicable / not available - they are NOT zero. Print them as they are."""
GEO_RULE = "- Measure areas and lengths in metres: reproject degree data (EPSG:4326) to the CRS the Context names first."

EXAMPLES = {
    "wb": ["""Example (stacked blocks: the sheet index shows 'row 30 HEADER: A=Leeds, B=2010, C=2011' and 'row 37: A37=Total | B37(2010)=…'):
```python
F = '{XLSX}'
d = {{}}
for city in ['Leeds', 'York']:
    a1, t1 = lookup(F, 'Data', 'Total', 2010, below=city)
    a2, t2 = lookup(F, 'Data', 'Total', 2011, below=city)
    print(F, 'Data', a1, f'({{city}} total 2010) =', t1, ';', a2, f'({{city}} total 2011) =', t2)
    d[city] = 100 * (t2 - t1) / t1
    print(city, 'change =', round(t2 - t1, 2), 'GWh;', round(d[city], 2), '%')
print('fastest growth:', max(d, key=d.get))
```""", """Example (spreadsheet, visibly formatted values; the index shows 'row 19: A19=2015 | D19(Leeds)=1,234'):
```python
F = '{XLSX}'
v15 = cell(F, 'TAB1', 'D19', display=True); v21 = cell(F, 'TAB1', 2021, 'Leeds', display=True)
print(F, 'TAB1 D19 (Leeds 2015) =', v15, '; Leeds 2021 =', v21)
print('2021 as % of 2015 =', round(100 * v21 / v15, 2))
```"""],
    "csv": ["""Example (table rows):
```python
df = table('{CSV}')
print('{CSV}:', len(df), 'rows; columns', list(df.columns))
col = '{CSVCOL}'  # a column named in the source card
print(df[col].value_counts().head(10).to_string())
r = df[df[col] == df[col].iloc[0]]
print('rows where', col, '=', df[col].iloc[0], ':', len(r)); print(r.head(3).to_string())
```"""],
    "geo": ["""Example (features and polygon area in metres):
```python
z = geo('{GEO}')
print('{GEO}:', len(z), 'features; CRS', z.crs, '; columns', list(z.columns))
row = {GEOSEL}
m = row.to_crs(z.estimate_utm_crs()) if z.crs is not None and z.crs.is_geographic else row
print('{GEO} feature', {GEODESC!r}, ': area m2 =', m.geometry.area.iloc[0])
```"""],
    "doc": ["""Example (facts in a document: search its text for the question's key words):
```python
t = text('{DOC}')
for s in re.findall(r'[^.\\n]*(?:{KEYS})[^.\\n]*', t, flags=re.I)[:10]:
    print('{DOC}:', ' '.join(s.split())[:300])
```"""],
    "db": ["""Example (SQLite tables):
```python
F = '{DB}'
t = table(F, '{DBTABLE}')  # a table named in the source card
print(F, 'table {DBTABLE}:', len(t), 'rows; columns', list(t.columns))
print(sql(F, 'SELECT count(*) AS n FROM "{DBTABLE}"'))
```"""],
    "zip": ["""Example (a file inside a ZIP archive):
```python
s = table('{ZIP}/{ZIPM}')
print('{ZIP}/{ZIPM}:', len(s), 'rows; columns', list(s.columns))
print(s.head(3).to_string())
```"""],
    "laz": ["""Example (point records{POLYNOTE}):
```python
p = points('{LAZ}')
print('{LAZ}:', len(p), 'point records; class 2:', int((p.classification == 2).sum()), '; withheld:', int(p.withheld.sum()))
{LAZPOLY}print('first returns:', int((p.return_number == 1).sum()))
```"""],
    "tif": ["""Example (raster values{POLYNOTE}):
```python
d = {TIFEXPR}  # float64, NaN where nodata
ok = np.isfinite(d)
area = cell_areas('{TIF}')  # m2 per cell
{TIFPOLY}print('valid cells', int(ok.sum()), '; area m2 =', area[ok].sum(), '; >= 6:', int((ok & (d >= 6)).sum()))
print('mean =', np.mean(d[ok]), '; p95 =', np.percentile(d[ok], 95))
```"""],
    "tifclass": ["""Example (land-cover classes{POLYNOTE}):
```python
F = '{TIF}'
c = raster(F); nodata = raster_info(F)['nodata']
ok = c != nodata
{TIFPOLY}area = cell_areas(F)
print(F, 'valid cells', int(ok.sum()), '; km2 =', area[ok].sum() / 1e6, '; class {TIFCODE} km2 =', area[ok & (c == {TIFCODE})].sum() / 1e6)
```"""],
    "ifc": ["""Example (IFC spaces):
```python
F = '{IFC}'
s = ifc_entities(F, 'IfcSpace')
print(F, 'IfcSpace count =', len(s), '; columns', list(s.columns)[:12])
fp = ifc_footprint(F, {IFCSPACE!r}); sh = ifc_shape(F, {IFCSPACE!r})
x0, y0, x1, y1 = sh['bbox_xy']
print('space', {IFCSPACE!r}, 'footprint m2 =', fp.area, '; bbox m2 =', (x1 - x0) * (y1 - y0), '; z', sh['zmin'], 'to', sh['zmax'])
```"""],
}
EXAMPLE_ORDER = ["laz", "tif", "tifclass", "ifc", "db", "zip", "wb", "csv", "geo", "doc"]
MAX_EXAMPLES = 3

ANSWER_SYSTEM = """You are a careful municipal analyst. Write the final answer using ONLY the code output and source passages.
- Write 1-3 complete sentences that answer every part of the question; restate what is measured, with units, place and period.
- Write plain English, not a copy of the printed lines (no 'name=value' or file names in the answer). Write dates like 20 April 2018.
- Use the computed numbers exactly as printed (rounded as the question asks). Never invent or estimate a number.
- If the data cannot support an answer (missing, not applicable, wrong scope), say so plainly and explain why.
- Evidence: one item per input fact, 'SRC_id | location | claim'. Take the SRC id from the FILES list for that exact file.
  The location must be where the value really is, as printed in the OUTPUT: for spreadsheets 'file, sheet NAME, cell XN';
  for CSV 'file, column = value row'; for GeoJSON/GeoPackage 'file, feature with property = value'; for PDF 'file, page N'.
Reply as JSON only, in this shape:
{"answer": "<1-3 sentences>", "evidence": ["<SRC id> | <file, location> | <fact used>"]}"""

FAILED_NOTE = """

NOTE: the computation FAILED, so there are no computed results. Do not calculate, estimate or guess any number.
Answer only what a source card or text passage below states directly, quoting its numbers exactly; for every other part
say plainly that it could not be computed from the files, and name the data or step that is needed.
SOURCE CARDS:
{cards}"""


def _csv_like(path: Path) -> bool:
    """A .txt file that is really a table (GTFS stops.txt and similar): a comma header and matching second line."""
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            lines = [f.readline() for _ in range(6)]
    except OSError:
        return False
    head, rest = lines[0], [l for l in lines[1:] if l.strip()]
    fields = head.strip().split(",")
    return (len(fields) >= 2 and len(head) < 2000 and bool(rest)
            and all(0 < len(x.strip().strip('"')) <= 40 and ". " not in x for x in fields)  # names, not prose
            and all(l.count(",") >= head.count(",") for l in rest))


def file_kinds(sources: dict[str, tuple[Path, str]]) -> dict[str, list[tuple[str, str]]]:
    """kind -> [(source id, original name)], kinds as in EXAMPLE_ORDER plus 'img'."""
    out: dict[str, list[tuple[str, str]]] = {}
    for sid, (path, name) in sources.items():
        ext = Path(name).suffix.lower() or path.suffix.lower()
        if ext in SHEET_EXT:
            k = "wb"
        elif ext in (".laz", ".las"):
            k = "laz"
        elif ext in (".tif", ".tiff"):
            k = "tif"
        elif ext == ".ifc":
            k = "ifc"
        elif ext == ".zip":
            k = "zip"
        elif ext in (".jpg", ".jpeg", ".png"):
            k = "img"
        elif ext == ".sqlite":
            k = "geo" if path.is_file() and tools._is_gpkg(path) else "db"
        elif ext in GEO_EXT or (ext == ".json" and json_kind(path) == "geo"):
            k = "geo"
        elif ext == ".csv" or (ext == ".json" and json_kind(path) == "records") or (ext == ".txt" and _csv_like(path)):
            k = "csv"
        else:
            k = "doc"
        out.setdefault(k, []).append((sid, name))
    return out


@functools.lru_cache(maxsize=64)
def _label_values(sid: str) -> tuple[str, tuple[str, ...]] | None:
    """(column, values) of a name-like text column of a geo file, to select a feature in examples."""
    try:
        g = tools.geo(sid)
    except Exception:  # noqa: BLE001
        return None
    cols = [c for c in g.columns if c != "geometry" and (g[c].dtype == object or pd.api.types.is_string_dtype(g[c]))]
    cols.sort(key=lambda c: (not re.search(r"name|nimi|title|label", str(c), re.I), not re.search(r"id|ref|code", str(c), re.I)))
    for c in cols:
        v = g[c].dropna().astype(str)
        if len(v) and v.str.len().max() <= 80:
            return str(c), tuple(v.unique()[:500])
    return None


def _first_label(sid: str, q: Question | None = None) -> tuple[str, str] | None:
    """(column, value): the value that shares most words with the question, else the first one."""
    lv = _label_values(sid)
    if not lv:
        return None
    col, vals = lv
    if q is None:
        return col, vals[0]
    qt = set(tokenize(q.question))
    best = max(vals, key=lambda x: len(qt & set(tokenize(x))))
    return col, best


def _polygon_file(kinds, q: Question | None = None) -> tuple[str, str, str, str] | None:
    """(sid, name, column, value) of the first polygon file, for point/raster selections."""
    for sid, name in kinds.get("geo", []):
        try:
            gt = set(tools.geo(sid).geometry.geom_type.unique())
        except Exception:  # noqa: BLE001
            continue
        if gt & {"Polygon", "MultiPolygon"}:
            lab = _first_label(sid, q)
            if lab:
                return sid, name, lab[0], lab[1]
    return None


@functools.lru_cache(maxsize=64)
def _first_column(sid: str) -> str:
    try:
        cols = list(tools.table(sid).columns)
    except Exception:  # noqa: BLE001
        return "COLUMN"
    named = [c for c in cols if re.search(r"name|type|class|categ|status|kind|zone|mode", str(c), re.I)]
    return str((named or cols or ["COLUMN"])[0])


@functools.lru_cache(maxsize=16)
def _raster_facts(sid: str) -> tuple[bool, int]:
    """(is a class raster, most common valid class code)."""
    import numpy as np

    info = tools.raster_info(sid)
    if not np.issubdtype(np.dtype(info["dtype"]), np.integer):
        return False, 0
    a = tools.raster(sid)
    counts = np.bincount(a.ravel()) if a.dtype.itemsize <= 2 and a.min() >= 0 else None
    if counts is None:
        return True, int(a.flat[0])
    nd = info["nodata"]
    if nd is not None and not math.isnan(nd) and 0 <= int(nd) < len(counts):
        counts[int(nd)] = 0
    return True, int(counts.argmax())


def _key_words(q: Question) -> str:
    words = sorted({w for w in re.findall(r"[A-Za-z][\w-]{4,}", q.question) if w.lower() not in _STOP | _QWORDS},
                   key=len, reverse=True)[:3]
    return "|".join(re.escape(w) for w in words) or "total"


_QWORDS = {"which", "there", "their", "about", "would", "could", "should", "these", "those", "where", "using", "give",
           "please", "number", "between", "within", "after", "before", "whether", "explain"}


def _fill(template: str, v: dict) -> str:
    return template.format(**v)


def _best_first(items: list[tuple[str, str]], q: Question) -> list[tuple[str, str]]:
    """Files whose name shares words with the question first ('levels.txt' for a question about level indices)."""
    qt = set(tokenize(q.question))
    return sorted(items, key=lambda it: -len(qt & set(tokenize(re.sub(r"[_\-.]", " ", Path(it[1]).stem)))))


def _example_values(q: Question, kinds) -> dict:
    v: dict = {"KEYS": _key_words(q), "POLYNOTE": "", "LAZPOLY": "", "TIFPOLY": ""}
    kinds = {k: (items if k == "tif" else _best_first(items, q)) for k, items in kinds.items()}  # DSM before DTM stays
    first = {k: kinds[k][0] for k in kinds}
    if "wb" in first:
        v["XLSX"] = first["wb"][1]
    if "csv" in first:
        v["CSV"], v["CSVCOL"] = first["csv"][1], _first_column(first["csv"][0])
    if "geo" in first:
        lab = _first_label(first["geo"][0], q)
        v["GEO"] = first["geo"][1]
        v["GEOSEL"] = f"z[z[{lab[0]!r}] == {lab[1]!r}]" if lab else "z.iloc[[0]]"
        v["GEODESC"] = f"{lab[0]} = {lab[1]}" if lab else "0"
    if "doc" in first:
        docs = [n for _, n in kinds["doc"] if not GUIDE_RX.search(n)] or [n for _, n in kinds["doc"]]
        v["DOC"] = docs[0]
    if "db" in first:
        v["DB"] = first["db"][1]
        try:
            v["DBTABLE"] = tools.sqlite_tables(first["db"][0])[0]
        except Exception:  # noqa: BLE001
            v["DBTABLE"] = "TABLE"
    if "zip" in first:
        v["ZIP"] = first["zip"][1]
        try:
            mem = [n for n, _ in tools.zip_members(first["zip"][0])]
            tab = [n for n in mem if n.lower().endswith((".txt", ".csv"))]
            tab = [n for n, _ in _best_first([(n, n.rsplit("/", 1)[-1]) for n in tab], q)]  # 'stops.txt' for a stops question
            v["ZIPM"] = next(iter(tab), mem[0] if mem else "member.txt")
        except Exception:  # noqa: BLE001
            v["ZIPM"] = "member.txt"
    poly = _polygon_file(kinds, q) if ("laz" in kinds or "tif" in kinds) else None
    if poly:
        _, pname, pcol, pval = poly
        v["POLYNOTE"] = f" inside a polygon of {pname}"
        sel = f"a = geo('{pname}'); sel = a[a['{pcol}'] == {pval!r}]  # the feature the question names\n"
        v["LAZPOLY"] = sel + "m = inside(sel, p.x, p.y)\nprint('records in', " + repr(pval) + ", ':', int(m.sum()), '; class 9:', int((m & (p.classification == 9)).sum()))\n"
    if "laz" in first:
        v["LAZ"] = first["laz"][1]
    if "tif" in first:
        tifs = kinds["tif"]
        is_class, code = _raster_facts(tifs[0][0])
        if is_class:  # land-cover editions: the one the question names (2021 vs 2020)
            tifs = _best_first(tifs, q)
            is_class, code = _raster_facts(tifs[0][0])
        v["TIF"] = tifs[0][1]
        v["TIFCODE"] = code
        v["TIFEXPR"] = f"raster('{tifs[0][1]}') - raster('{tifs[1][1]}')" if len(tifs) > 1 and not is_class else f"raster('{tifs[0][1]}')"
        v["_tifclass"] = is_class
        if poly:
            v["TIFPOLY"] = sel + f"ok = ok & raster_mask('{tifs[0][1]}', sel)  # cells whose centre is in the polygon\n"
    if "ifc" in first:
        v["IFC"] = first["ifc"][1]
        try:
            s = tools.ifc_entities(first["ifc"][0], "IfcSpace")
            v["IFCSPACE"] = str(s["Name"].dropna().iloc[0])
        except Exception:  # noqa: BLE001
            v["IFCSPACE"] = "NAME"
    return v


def code_system(q: Question, sources: dict[str, tuple[Path, str]]) -> str:
    """The code prompt for this question: only the helpers, rules and examples its file types need, with real names."""
    kinds = file_kinds(sources)
    v = _example_values(q, kinds)
    files = ", ".join(repr(n) for _, n in sources.values())
    parts = [CODE_HEAD.format(files=files)]
    if "wb" in kinds:
        parts.append(WB_HELP)
    for k in ("db", "zip", "laz", "tif", "ifc", "img"):
        if k in kinds:
            parts.append(TYPE_HELP[k])
    parts.append("Also available: pandas as pd, numpy as np, math, re, json, datetime.")
    parts.append(RULES + ("\n" + WB_RULES if "wb" in kinds else "") +
                 ("\n" + GEO_RULE if "geo" in kinds else ""))
    examples = []
    for k in EXAMPLE_ORDER:
        if k == "tifclass":
            want = "tif" in kinds and v.get("_tifclass")
        elif k == "tif":
            want = "tif" in kinds and not v.get("_tifclass")
        else:
            want = k in kinds
        if want:
            examples += [_fill(t, v) for t in EXAMPLES[k]]
    parts += examples[:MAX_EXAMPLES]
    parts.append("Reply with ONE ```python``` code block and nothing else.")
    return "\n\n".join(parts)


_TOOL_FOR = {"wb": "cell()/lookup() with the addresses or labels in the sheet index", "csv": "table(file)",
             "geo": "geo(file)", "doc": "text(file)", "db": "table(file, 'tablename')", "zip": "table('archive.zip/member')",
             "laz": "points(file)", "tif": "raster(file), raster_mask(), cell_areas()", "ifc": "ifc_entities(file, 'IfcSpace')"}


def retry_message(sources: dict[str, tuple[Path, str]], out: str, err: str) -> str:
    kinds = file_kinds(sources)
    tools_line = "; ".join(f"{_TOOL_FOR[k]} for {', '.join(repr(n) for _, n in kinds[k][:3])}" for k in _TOOL_FOR if k in kinds)
    return ("The code failed or printed nothing.\n"
            f"OUTPUT:\n{out[-1000:]}\nERROR (the last line says what to fix):\n{err[-1000:]}\n"
            "Write DIFFERENT, SHORTER code. The helpers are already defined: do not import them. "
            f"Use: {tools_line}. Use only the files, columns, names and codes that the source cards show. "
            "Reply with ONE ```python``` block.")


def _code_user(q: Question, cards: str, passages: str) -> str:
    s = f"QUESTION: {q.question}\nCONTEXT: {q.context}\n\nSOURCE CARDS:\n{cards}"
    if passages:
        s += f"\n\nTEXT PASSAGES:\n{passages[:5000]}"
    return s


def _answer_user(q: Question, code: str, out: str, err: str, passages: str, name_map: str) -> str:
    s = f"QUESTION: {q.question}\nCONTEXT: {q.context}\n\nFILES (name -> SRC id): {name_map}\n\nCODE:\n```python\n{code}\n```\n\nOUTPUT:\n{out or '(no output)'}"
    if err:
        s += f"\n\nERROR:\n{err[-800:]}"
    if passages:
        s += f"\n\nTEXT PASSAGES:\n{passages[:5000]}"
    return s


def _strip_think(t: str) -> str:
    """Drop Qwen3 reasoning. An unfinished <think> block (budget ran out) yields an empty reply, never code."""
    if "</think>" in t:
        return t.rsplit("</think>", 1)[1].strip()
    if "<think>" in t:
        return ""
    return t.strip()


@dataclass
class Trace:
    qid: str
    cards: str = ""
    attempts: list[dict] = field(default_factory=list)
    final_raw: str = ""


def answer_question(q: Question, corpus: Corpus, llm: LLM, workdir: Path) -> tuple[Answer, BudgetGuard, Trace]:
    guard, trace = BudgetGuard(q.id), Trace(q.id)
    sources = {sid: corpus.paths[sid] for sid in q.source_ids if sid in corpus.paths}
    tools.register(sources)
    name_map = ", ".join(f"{n} -> {sid}" for sid, (_, n) in sources.items())
    try:
        cards, passages = build_cards(q, corpus, llm, guard)
        trace.cards = cards
        system = code_system(q, sources)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": _code_user(q, cards, passages)}]
        code = out = err = ""
        ok, seen = False, set()
        for attempt in range(1 + MAX_FIXES):
            reply = _strip_think(llm.chat(msgs, guard, max_new_tokens=CODE_TOKENS_THINK if llm.thinking else CODE_TOKENS,
                                          purpose=f"code{attempt}", sample=attempt > 0))  # greedy retries repeat the failed code
            code = extract_code(reply)
            if code.strip() in seen:  # greedy decoding repeated itself: stop wasting calls
                break
            seen.add(code.strip())
            out, err = run_code(code, sources, workdir / q.id)
            trace.attempts.append({"code": code, "out": out, "err": err})
            if not err and out.strip():
                ok = True
                break
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": retry_message(sources, out, err)}]
        if not ok and trace.attempts:  # keep the most informative attempt
            best = max(trace.attempts, key=lambda a: len(a["out"].strip()))
            code, out, err = best["code"], best["out"], best["err"]
        user = _answer_user(q, code, out, err, passages, name_map)
        if not ok:
            user += FAILED_NOTE.format(cards=cards[:6000])
        final = _strip_think(llm.chat([{"role": "system", "content": ANSWER_SYSTEM},
                                       {"role": "user", "content": user}],
                                      guard, max_new_tokens=600, purpose="answer", think=False))
        trace.final_raw = final
        ans, ev = parse_reply(final)
        ev = [_fix_evidence(e, sources) for e in ev]
        return Answer(q.id, ans, ev), guard, trace
    except BudgetExceeded as e:
        return Answer(q.id, "", [], str(e)), guard, trace
    except Exception as e:  # never lose a question to a crash
        return Answer(q.id, "", [], f"{type(e).__name__}: {e}"), guard, trace


def _fix_evidence(e: str, sources: dict[str, tuple[Path, str]]) -> str:
    """Make each evidence line start with the SRC id of the file it names (small models mix ids up)."""
    e = " ".join(str(e).split())
    body = re.sub(r"^SRC_[0-9a-f]+\s*\|\s*", "", e)
    named = [(sid, n) for sid, (_, n) in sources.items() if n.lower() in body.lower()]
    if named:
        sid = max(named, key=lambda x: len(x[1]))[0]  # longest matching file name wins
        return f"{sid} | {body}"
    return e
