"""Deterministic helpers that model-written code calls (non-generative tools; allowed by the rules).

The model refers to files by their ORIGINAL name (as shown in the source cards) or by SRC id.

    sheet(file, name, display=False) -> DataFrame grid; index = spreadsheet row numbers (1-based),
                                        columns = letters ('A','B',...). g.loc[23, 'H'] is cell H23.
                                        display=True gives the text as visibly formatted (ODS / XLSX).
    cell(file, sheet_name, 'H23', display=False) -> value (numeric text such as '1,234' comes back as a float)
    cell(file, sheet_name, row_label, col_label, below=None, display=False) -> value found by labels (= lookup)
    find(file, pattern, sheet_name=None) -> list of (sheet, 'H23', value) whose text matches regex (case-insensitive)
    table(file, layer=None) -> DataFrame (CSV / JSON records / GeoPackage attributes / Excel first sheet with header)
    geo(file, layer=None) -> GeoDataFrame (GeoJSON / GeoPackage / GML)
    text(file) -> str (PDF pages are marked '=== page N ===')
    num(x) -> float parsed from display text like '1,234.5' / '12%' (None if not numeric, e.g. '[z]')
"""
from __future__ import annotations

import difflib
import functools
import json
import math
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

_SOURCES: dict[str, tuple[Path, str]] = {}


def register(sources: dict[str, tuple[Path, str]]):
    _SOURCES.clear()
    _SOURCES.update({k: (Path(p), n) for k, (p, n) in sources.items()})


def _load_env():
    raw = os.environ.get("ZQA_SOURCES")
    if raw and not _SOURCES:
        register({k: tuple(v) for k, v in json.loads(raw).items()})


def resolve(file: str) -> Path:
    """Source path from an original file name or SRC id. 'archive.zip/member.txt' extracts that ZIP member."""
    _load_env()
    if not isinstance(file, (str, os.PathLike)):  # raster_mask(a, sel) with the array instead of the file name
        names = [n for _, n in _SOURCES.values()]
        raise TypeError(f"expected a file name such as {names[0]!r} but got a {type(file).__name__}: pass the file "
                        f"name (a string), not data you already read. The files are: {names}")
    f = str(file).strip()
    m = re.match(r"(.+?\.zip)[/:\\](.+)$", f, re.I)
    if m and f not in _SOURCES:
        return _zip_member(resolve(m.group(1)), m.group(2))
    if f in _SOURCES:
        return _SOURCES[f][0]
    low = f.lower()
    for sid, (p, name) in _SOURCES.items():
        if name.lower() == low or p.name.lower() == low:
            return p
    for sid, (p, name) in _SOURCES.items():
        if low in name.lower():
            return p
    return _resolve_fallback(f)


def _resolve_fallback(f: str) -> Path:
    """Names the model gets slightly wrong: a path prefix, a file inside a ZIP, a SQLite table, or an invented name
    when only one file of that type exists. Anything else gets an error that lists the real files."""
    names = [n for _, n in _SOURCES.values()]
    base = re.split(r"[/\\]", f)[-1]
    if base != f and base:
        try:
            return resolve(base)
        except (FileNotFoundError, LookupError):
            pass
    for _, (p, name) in _SOURCES.items():  # 'stops.txt' that lives inside 'feed.zip'
        if name.lower().endswith(".zip"):
            try:
                members = [m for m, _ in zip_members(name)]
            except Exception:  # noqa: BLE001
                continue
            if any(m.lower() == base.lower() or m.rsplit("/", 1)[-1].lower() == base.lower() for m in members):
                return _zip_member(p, base)
    owner = _table_owner(base)
    if owner:
        raise LookupError(f"{base!r} is a table inside {owner!r}, not a file: use table({owner!r}, {base!r})")
    ext = Path(base).suffix.lower()
    same = [n for n in names if Path(n).suffix.lower() == ext] if ext else []
    if len(same) == 1:
        print(f"NOTE: there is no file {f!r}; used {same[0]!r}, the only {ext} file.")
        return resolve(same[0])
    close = difflib.get_close_matches(base, names, n=3, cutoff=0.4)
    raise FileNotFoundError(f"there is no file {f!r}" + (f" (did you mean {close[0]!r}?)" if close else "") +
                            f". The files are: {names}")


def _table_owner(name: str) -> str | None:
    """Original name of the registered SQLite/GeoPackage file that has a table called `name`, if any."""
    for _, (p, n) in _SOURCES.items():
        if Path(n).suffix.lower() in (".sqlite", ".gpkg") and p.is_file():
            try:
                tabs = sqlite_tables(n)
            except Exception:  # noqa: BLE001
                continue
            if any(t.lower() == name.lower() for t in tabs):
                return n
    return None


def col_letter(j: int) -> str:
    s, j = "", j + 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


def col_index(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + ord(ch) - 64
    return n - 1


def _letters_grid(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [col_letter(j) for j in range(df.shape[1])]
    df.index = range(1, len(df) + 1)
    return df


# ---------- ODS display text (content.xml) ----------
_NS = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
}
_T = "{%s}" % _NS["table"]
_MAX_REPEAT = 500


@functools.lru_cache(maxsize=32)
def _ods_display(path: str) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("content.xml"))
    out = {}
    for tbl in root.iter(_T + "table"):
        rows = []
        for row in tbl.iter(_T + "table-row"):
            cells = []
            for c in row:
                if c.tag not in (_T + "table-cell", _T + "covered-table-cell"):
                    continue
                txt = "\n".join("".join(p.itertext()) for p in c.findall("{%s}p" % _NS["text"]))
                rep = int(c.get(_T + "number-columns-repeated", "1"))
                cells += [txt] * (min(rep, _MAX_REPEAT) if txt else min(rep, _MAX_REPEAT))
            while cells and cells[-1] == "":
                cells.pop()
            rrep = int(row.get(_T + "number-rows-repeated", "1"))
            rows += [cells] * (1 if not any(cells) and rrep > _MAX_REPEAT else min(rrep, _MAX_REPEAT))
        while rows and not any(rows[-1]):
            rows.pop()
        width = max((len(r) for r in rows), default=0)
        out[tbl.get(_T + "name")] = pd.DataFrame([r + [""] * (width - len(r)) for r in rows])
    return out


def _xlsx_display(path: str, sheet_name: str) -> pd.DataFrame:
    import openpyxl

    ws = openpyxl.load_workbook(path, data_only=True)[sheet_name]
    rows = []
    for r in ws.iter_rows():
        line = []
        for c in r:
            v, fmt = c.value, c.number_format or "General"
            if isinstance(v, (int, float)) and not isinstance(v, bool) and fmt != "General":
                m = re.search(r"0\.(0+)", fmt)
                dec = len(m.group(1)) if m else 0
                s = f"{v * (100 if '%' in fmt else 1):,.{dec}f}" if "," in fmt else f"{v * (100 if '%' in fmt else 1):.{dec}f}"
                line.append(s + ("%" if "%" in fmt else ""))
            else:
                line.append("" if v is None else str(v))
        rows.append(line)
    return pd.DataFrame(rows)


WORKBOOK_EXT = (".xlsx", ".xlsm", ".xls", ".ods")


class LabelNotFound(KeyError):
    """KeyError whose message prints as plain text (a KeyError would print it as a quoted repr)."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


_USE = {  # what to call instead when a spreadsheet helper is used on another file type
    ".csv": "df = table('{n}') and its columns", ".txt": "table('{n}') if it is comma-separated, else text('{n}')",
    ".json": "table('{n}') for records, geo('{n}') for GeoJSON, else json.load(open('{n}'))",
    ".geojson": "g = geo('{n}') and its columns", ".gpkg": "g = geo('{n}') (layers('{n}') lists layers)",
    ".gml": "g = geo('{n}')", ".sqlite": "table('{n}', 'TABLE') with a table from sqlite_tables('{n}'), or sql('{n}', 'SELECT ...')",
    ".zip": "table('{n}/MEMBER') with a member from zip_members('{n}')",
    ".laz": "p = points('{n}') (one row per point record) or las_header('{n}')", ".las": "p = points('{n}')",
    ".tif": "a = raster('{n}') with raster_mask() / cell_areas(), or raster_info('{n}')",
    ".ifc": "ifc_entities('{n}', 'IfcSpace'), ifc_storeys('{n}'), ifc_footprint('{n}', NAME)",
    ".jpg": "nothing: images cannot be read here", ".png": "nothing: images cannot be read here",
}


def _not_a_workbook(path: str) -> TypeError:
    name = Path(path).name.split("__", 1)[-1]
    ext = Path(name).suffix.lower()
    use = _USE.get(ext, "text('{n}')").format(n=name)
    return TypeError(f"{name} is not a spreadsheet (.xlsx/.ods), so cell()/sheet()/lookup()/find() cannot read it. Use {use}.")


def _need_workbook(file) -> str:
    p = str(resolve(file))
    if not p.lower().endswith(WORKBOOK_EXT):
        raise _not_a_workbook(p)
    return p


@functools.lru_cache(maxsize=64)
def _sheets(path: str) -> dict[str, pd.DataFrame]:
    if not path.lower().endswith(WORKBOOK_EXT):
        raise _not_a_workbook(path)
    engine = "odf" if path.lower().endswith(".ods") else None
    return pd.read_excel(path, sheet_name=None, header=None, dtype=object, engine=engine)


def sheet_names(file: str) -> list[str]:
    return list(_sheets(str(resolve(file))).keys())


def sheet(file: str, name: str | None = None, display: bool = False) -> pd.DataFrame:
    p = str(resolve(file))
    names = list(_sheets(p).keys())
    if name is None:
        name = names[0]
    if name not in names:
        match = [n for n in names if n.lower() == str(name).lower()]
        if not match:
            raise KeyError(f"sheet {name!r} not in {names}")
        name = match[0]
    if display:
        df = _ods_display(p)[name] if p.lower().endswith(".ods") else _xlsx_display(p, name)
    else:
        df = _sheets(p)[name]
    return _letters_grid(df)


_ADDR = re.compile(r"([A-Za-z]{1,3})(\d+)")


def _clean(v):
    """None for blank cells; a float for numeric text ('1,234', '12.5%'); otherwise the value unchanged."""
    if v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, str):
        n = num(v)
        return v if n is None else n
    return v


def _row_text(g: pd.DataFrame, row: int, n: int = 4) -> str:
    if row not in g.index:
        return f"the sheet only has rows 1-{len(g)}"
    vals = [f"{c}{row}={_brief(g.loc[row, c])}" for c in g.columns if _clean(g.loc[row, c]) is not None][:n]
    return f"row {row} holds " + (", ".join(vals) if vals else "nothing")


def _brief(v, n: int = 30) -> str:
    s = " ".join(str(v).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def cell(file: str, sheet_name: str | None = None, addr=None, col_label=None, display: bool = False, below=None):
    """cell(file, sheet, 'H23') by address, or cell(file, sheet, row_label, col_label, below=...) by labels."""
    if isinstance(col_label, bool):  # cell(f, s, 'H23', True): old positional display flag
        display, col_label = col_label, None
    _need_workbook(file)  # before the address check: on a LAZ or CSV file, 'use points()' helps, 'bad address' does not
    if addr is None:
        raise TypeError(f"cell() needs a sheet name and an address: cell(file, sheet, 'H23'). "
                        f"The sheets are {sheet_names(file)}")
    m = _ADDR.fullmatch(str(addr).strip())
    if col_label is not None or (not m and below is not None):
        return lookup(file, sheet_name, addr, col_label, below=below, display=display)[1]
    if not m:
        raise ValueError(f"{addr!r} is not a cell address like 'H23' (column letters + row number). To get a value by "
                         f"its labels use cell(file, sheet, row_label, col_label) or lookup(file, sheet, row_label, "
                         f"col_label, below=block_label), e.g. lookup('{file}', '{sheet_name}', 'Total', 2024).")
    g = sheet(file, sheet_name, display)
    col, row = m.group(1).upper(), int(m.group(2))
    v = _clean(g.loc[row, col]) if row in g.index and col in g.columns else None
    if v is None:
        raise ValueError(f"cell {col}{row} in sheet {sheet_name} of {file} is EMPTY ({_row_text(g, row)}). Wrong address? "
                         f"Use the addresses in the sheet index, or lookup(file, sheet, row_label, col_label).")
    return _text(v, f"{col}{row}", sheet_name)


class Text(str):
    """Text cell value. Behaves as a str, but doing arithmetic with it raises a TypeError that says what went wrong
    (usually the model read a row LABEL cell such as A22='Total' instead of a value cell of that row)."""

    hint = "this cell holds text, not a number"

    def _bad(self, *_):
        raise TypeError(self.hint)

    __truediv__ = __rtruediv__ = __sub__ = __rsub__ = __floordiv__ = __rfloordiv__ = __pow__ = __rpow__ = _bad
    __float__ = __round__ = __lt__ = __le__ = __gt__ = __ge__ = __neg__ = _bad

    def __add__(self, other):
        return str.__add__(self, other) if isinstance(other, str) else self._bad()

    def __radd__(self, other):
        return other + str(self) if isinstance(other, str) else self._bad()

    def __mul__(self, other):
        return str.__mul__(self, other) if isinstance(other, int) and not isinstance(other, bool) else self._bad()

    __rmul__ = __mul__

    def __format__(self, spec):
        if spec and spec[-1] in "eEfFgGn%d":
            self._bad()
        return str.__format__(str(self), spec)

    __hash__ = str.__hash__

    def __eq__(self, other):
        return str.__eq__(self, other)


def _text(v, addr: str, sheet_name: str):
    if not isinstance(v, str):
        return v
    t = Text(v)
    if re.fullmatch(r"\[\w+\]", v.strip()):
        t.hint = (f"{addr} in {sheet_name} holds the marker {v!r} (not applicable / not available): it is not a number "
                  f"and NOT zero. Report the marker and what it means instead of computing with it.")
    else:
        t.hint = (f"{addr} in {sheet_name} holds the text {_brief(v)!r}, not a number - probably a row label. Its numbers "
                  f"are in other columns of the same row: use the address shown after '|' in the sheet index, or "
                  f"cell(file, sheet, {_brief(v)!r}, col_label, below=block_label).")
    return t


def _label_eq(v, label) -> bool:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return False
    a, b = str(v).strip(), str(label).strip()
    if a.lower() == b.lower():
        return True
    try:  # 2024 vs 2024.0
        return float(a) == float(b)
    except ValueError:
        return re.sub(r"\s*\[.*?\]", "", a).strip().lower() == b.lower()  # 'London [note 3]' == 'London'


def _hint(label, candidates: list[str]) -> str:
    close = difflib.get_close_matches(str(label), candidates, n=3, cutoff=0.5)
    return f" Did you mean {close}?" if close else ""


def _row_labels(g: pd.DataFrame, label_cols: int) -> list[str]:
    """Text labels of the first columns, plus whole numbers (years) in the first column; not the data values."""
    out = []
    for r in g.index:
        for j, c in enumerate(g.columns[:label_cols]):
            v = _clean(g.loc[r, c])
            if v is None or len(str(v)) > 40:
                continue
            if isinstance(v, (int, float)):
                if j or not float(v).is_integer():
                    continue
                v = int(v)
            s = _brief(v)
            if s not in out:
                out.append(s)
    return out


def _header_labels(g: pd.DataFrame, upto: int) -> list[str]:
    rows = [r for r in g.index if r < upto] or list(g.index[:15])
    best = max(rows, key=lambda r: sum(_clean(g.loc[r, c]) is not None for c in g.columns))
    return [f"{c}={_brief(g.loc[best, c], 24)}" for c in g.columns if _clean(g.loc[best, c]) is not None]


def _locate(g: pd.DataFrame, sheet_name: str, row_label, col_label, below, label_cols: int) -> tuple[int, str]:
    lo = 0
    if below is not None:
        hits = [r for r in g.index if any(_label_eq(g.loc[r, c], below) for c in g.columns[:label_cols])]
        if not hits:
            labels = _row_labels(g, label_cols)
            raise LabelNotFound(f"below={below!r} must be a block label in the first {label_cols} columns of "
                                f"{sheet_name}.{_hint(below, labels)} Labels there: {labels[:30]}")
        lo = hits[0]
    rows = [r for r in g.index if r > lo and any(_label_eq(g.loc[r, c], row_label) for c in g.columns[:label_cols])]
    if not rows:
        labels = _row_labels(g, label_cols)
        raise LabelNotFound(f"row label {row_label!r} not found in the first {label_cols} columns of {sheet_name}"
                            f"{' below ' + repr(below) if below is not None else ''}.{_hint(row_label, labels)} "
                            f"Row labels there: {labels[:30]}")
    r = rows[0]
    for hr in range(r - 1, 0, -1):  # header: nearest row above r that contains col_label
        cols = [c for c in g.columns if _label_eq(g.loc[hr, c], col_label)]
        if cols:
            return r, cols[0]
    heads = _header_labels(g, r)
    raise LabelNotFound(f"column header {col_label!r} not found above row {r} in {sheet_name}."
                        f"{_hint(col_label, [h.split('=', 1)[1] for h in heads])} Headers: {heads[:30]}")


def lookup(file: str, sheet_name: str, row_label, col_label, below=None, display: bool = False, label_cols: int = 3):
    """Find the cell where a row label (in the first `label_cols` columns) meets a column header.

    below: optional label that must appear ABOVE the row (for stacked blocks, e.g. below='Helsinki').
    The two labels may be given in either order. Returns (address, value); numeric text comes back as a float.
    Raises LabelNotFound (a KeyError) with the available labels if a label is not found.
    """
    g = sheet(file, sheet_name)
    try:
        r, c = _locate(g, sheet_name, row_label, col_label, below, label_cols)
    except LabelNotFound as first:
        try:  # small models often swap the two labels: lookup(f, s, 'London', 2019)
            r, c = _locate(g, sheet_name, col_label, row_label, below, label_cols)
        except LabelNotFound:
            addr = [x for x in (row_label, col_label) if isinstance(x, str) and _ADDR.fullmatch(x.strip())]
            if addr:  # cell(f, s, 'Helsinki', 'Z23'): a block label mixed with a guessed address
                other = col_label if addr[0] == row_label else row_label
                raise LabelNotFound(f"{addr[0]!r} is a cell address, not a label. Give EITHER the address alone: "
                                    f"cell(file, sheet, {addr[0]!r}), OR two labels from the sheet index, e.g. "
                                    f"cell(file, sheet, 'Total', 2024, below={other!r}). ({first})") from None
            raise first from None
    gd = sheet(file, sheet_name, True) if display else g
    v = _clean(gd.loc[r, c]) if r in gd.index and c in gd.columns else None
    if v is None:
        raise ValueError(f"{c}{r} ({row_label!r} x {col_label!r}) in {sheet_name} of {file} is EMPTY: no value published there.")
    return f"{c}{r}", _text(v, f"{c}{r}", sheet_name)


def find(file: str, pattern: str, sheet_name: str | None = None, limit: int = 30) -> list[tuple[str, str, object]]:
    rx = re.compile(pattern, re.I)
    names = [sheet_name] if sheet_name else sheet_names(file)
    hits = []
    for n in names:
        g = sheet(file, n)
        for r in g.index:
            for c in g.columns:
                v = g.loc[r, c]
                if v is not None and not (isinstance(v, float) and pd.isna(v)) and rx.search(str(v)):
                    hits.append((n, f"{c}{r}", v))
                    if len(hits) >= limit:
                        return hits
    return hits


_KEY_COL = re.compile(r"(^|[_\s.-])(id|code|ref|no|index|key|station|zip|postcode|postal_code|fips|uprn|toid|usrn)$", re.I)
_NA_TEXT = {"", "na", "n/a", "nan", "-nan", "null", "none", "#n/a", "<na>"}  # read as blank, like pandas' defaults


def _blank(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, str) and x.strip().lower() in _NA_TEXT)


def _numbers(s: pd.Series, decimal_comma: bool = False, all_text: bool = False) -> pd.Series | None:
    """The column as int64/float64 if every non-blank value is a plain number without a leading zero, else None.
    decimal_comma: '158,0063' means 158.0063 (semicolon-separated files). all_text: values are known to be str."""
    if s.dtype == object:
        if not all_text and not s.map(lambda x: x is None or (isinstance(x, (str, int, float)) and not isinstance(x, bool))).all():
            return None  # lists, dicts, booleans: leave alone
    elif not pd.api.types.is_string_dtype(s):
        return None
    o = s.astype(object)
    if decimal_comma:
        o = o.str.replace(",", ".", regex=False) if all_text else o.map(lambda x: x.replace(",", ".") if isinstance(x, str) else x)
    v = pd.to_numeric(o, errors="coerce")  # surrounding spaces are fine
    gaps = v.isna()
    if gaps.all() or not o[gaps].map(_blank).all():
        return None
    if o[~gaps].iloc[:5000].astype(str).str.match(r"\s*[+-]?0\d").any():  # '007', '0123': codes, not quantities
        return None
    return v.astype("float64") if gaps.any() else v


def _typed(df: pd.DataFrame, decimal_comma: bool = False, all_text: bool = False) -> pd.DataFrame:
    """Text columns whose every non-blank value is a plain number become numbers (blanks -> NaN), as pandas reads a CSV,
    so .sum()/.mean()/comparisons work. Key columns (..._id, code, ref, ..._no) and values with leading zeros ('007') stay
    text, so the same key matches across files. Works with pandas 2 (object) and pandas 3 (str dtype) columns."""
    for c in df.columns:
        if _KEY_COL.search(str(c)) or _numbers(df[c].iloc[:500], decimal_comma, all_text) is None:  # cheap test first
            continue
        v = _numbers(df[c], decimal_comma, all_text)
        if v is not None:
            df[c] = v
    return df


def _read_csv(p: Path) -> pd.DataFrame:
    """CSV with the separator taken from the header line (',' ';' tab '|'); semicolon files use decimal commas."""
    head = p.open(encoding="utf-8-sig", errors="replace").readline().lstrip("﻿")
    counts = {s: head.count(s) for s in (",", ";", "\t", "|")}
    sep = max(counts, key=counts.get) if max(counts.values()) else ","
    kw = dict(dtype=str, keep_default_na=False, encoding="utf-8-sig", encoding_errors="replace")
    try:
        df = pd.read_csv(p, sep=sep, **kw)
    except pd.errors.ParserError:
        df = pd.read_csv(p, sep=None, engine="python", **kw)
    df.columns = [str(c).lstrip("﻿").strip() for c in df.columns]
    return _typed(df, decimal_comma=sep == ";", all_text=True)


def table(file: str, layer: str | None = None) -> pd.DataFrame:
    """CSV/TXT/JSON tables come back with numeric columns as numbers (see _typed); key columns stay text."""
    try:
        p = resolve(file)
    except LookupError:  # table('nodes'): a table of the question's SQLite file
        owner = _table_owner(re.split(r"[/\\]", str(file))[-1])
        if owner and layer is None:
            return table(owner, re.split(r"[/\\]", str(file))[-1])
        raise
    ext = p.suffix.lower()
    if ext == ".txt" and "," in p.open(encoding="utf-8", errors="replace").readline():
        ext = ".csv"  # GTFS feeds and similar exports are CSV files named .txt
    if ext == ".csv":
        return _read_csv(p)
    if ext in (".json", ".geojson"):
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        feats = data.get("features") if isinstance(data, dict) else None
        if isinstance(feats, list) and feats and all(isinstance(f, dict) for f in feats):  # GeoJSON, not a list of names
            return _typed(pd.json_normalize([f.get("properties", {}) for f in data["features"]]))
        if isinstance(data, dict):
            for v in data.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    return _typed(pd.json_normalize(v))
        return _typed(pd.json_normalize(data))
    if ext == ".sqlite" and not _is_gpkg(p):
        layer = layer or sqlite_tables(file)[0]
        return _decode_json_columns(sql(file, f'SELECT * FROM "{layer}"'))
    if ext in (".gpkg", ".sqlite"):
        g = geo(file, layer)
        return pd.DataFrame(g.drop(columns="geometry", errors="ignore"))
    if ext in (".xlsx", ".xls", ".ods"):
        return pd.read_excel(p, sheet_name=layer or 0, engine="odf" if ext == ".ods" else None)
    raise ValueError(f"table() does not support {ext}; use text()/geo()")


def _gdal_path(p: Path) -> Path:
    """GDAL's GML reader fetches remote XSD schemas named in the file (minutes on a slow or blocked network) and writes a
    .gfs side file next to it. Schema download is switched off, and GML is read from a temp copy so sources stay untouched."""
    import pyogrio
    import shutil
    import tempfile

    pyogrio.set_gdal_config_options({"GML_DOWNLOAD_SCHEMA": "NO", "GDAL_HTTP_TIMEOUT": "10"})
    if p.suffix.lower() != ".gml":
        return p
    target = Path(tempfile.gettempdir()) / "zqa_gml" / p.name
    if not target.exists() or target.stat().st_size != p.stat().st_size:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    return target


def geo(file: str, layer: str | None = None):
    import geopandas as gpd

    p = _gdal_path(resolve(file))
    return gpd.read_file(p, layer=layer) if layer else gpd.read_file(p)


def layers(file: str) -> list[str]:
    import pyogrio

    return [l[0] for l in pyogrio.list_layers(_gdal_path(resolve(file)))]


def text(file: str) -> str:
    p = resolve(file)
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(f"=== page {i} ===\n{pg.extract_text() or ''}" for i, pg in enumerate(PdfReader(str(p)).pages, 1))
    if p.suffix.lower() == ".docx":
        import docx

        return "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
    raw = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix.lower() in (".html", ".htm"):
        return html_text(raw)
    if p.suffix.lower() in (".xml", ".xsd", ".gml"):
        return xml_text(raw)
    return raw


def html_text(raw: str) -> str:
    """Readable text of an HTML page: drops scripts, styles, comments and tags; keeps line breaks of blocks."""
    import html as _html

    raw = re.sub(r"(?is)<(script|style|noscript|svg|template)\b.*?</\1\s*>", " ", raw)
    raw = re.sub(r"(?s)<!--.*?-->", " ", raw)
    raw = re.sub(r"(?i)<(br|/p|/div|/li|/tr|/h[1-6]|/table|/section|/article)\b[^>]*>", "\n", raw)
    raw = re.sub(r"(?i)</t[dh]\s*>", " | ", raw)
    raw = _html.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = [" ".join(l.split()) for l in raw.splitlines()]
    return "\n".join(l for l in lines if l)


def xml_text(raw: str) -> str:
    """Text of XML/GML that keeps attribute values (WFS answers such as numberOfFeatures="5" live in attributes)."""
    def tag(m):
        name, attrs = m.group(2).split(":")[-1], m.group(3)
        kv = [(k.split(":")[-1], v) for k, v in re.findall(r'([\w:.-]+)\s*=\s*"([^"]*)"', attrs)
              if not k.startswith("xmlns") and not k.endswith("schemaLocation")]
        return f" [{name} " + ", ".join(f"{k}={v}" for k, v in kv) + "] " if kv and not m.group(1) else " "
    raw = re.sub(r"<(/?)([\w:.-]+)([^>]*)>", tag, raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return "\n".join(" ".join(l.split()) for l in raw.splitlines() if l.strip())


# ---------- SQLite databases that are not GeoPackages ----------
def _connect(p: Path):
    import sqlite3

    return sqlite3.connect(f"file:{Path(p).resolve().as_posix()}?mode=ro", uri=True)


@functools.lru_cache(maxsize=16)
def _is_gpkg(p: Path) -> bool:
    con = _connect(p)
    try:
        return con.execute("SELECT 1 FROM sqlite_master WHERE name='gpkg_contents'").fetchone() is not None
    finally:
        con.close()


def sqlite_tables(file: str) -> list[str]:
    con = _connect(resolve(file))
    try:
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                                          "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    finally:
        con.close()


def sql(file: str, query: str, params: tuple = ()) -> pd.DataFrame:
    """Run a read-only SQL query on a SQLite file; JSON1 functions (json_extract, json_each) are available."""
    con = _connect(resolve(file))
    try:
        return pd.read_sql_query(query, con, params=params)
    finally:
        con.close()


def _decode_json_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Columns holding JSON text ('labels_json', 'properties_json') become Python lists / dicts."""
    for c in df.columns:
        first = df[c].dropna().head(1)
        if len(first) and isinstance(first.iloc[0], str) and first.iloc[0][:1] in "[{":
            try:
                df[c] = df[c].map(lambda v: json.loads(v) if isinstance(v, str) and v[:1] in "[{" else v)
            except ValueError:
                pass
    return df


def flatten(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Expand a column of dicts (e.g. decoded properties_json) into one column per key, next to the other columns."""
    rest = df.drop(columns=[col]).reset_index(drop=True)
    wide = pd.json_normalize([v if isinstance(v, dict) else {} for v in df[col]])
    wide.columns = [c if c not in rest.columns else f"{col}.{c}" for c in wide.columns]
    return pd.concat([rest, wide], axis=1)


# ---------- ZIP archives ----------
def zip_members(file: str) -> list[tuple[str, int]]:
    p = resolve(file)
    if p.is_dir():  # Kaggle unpacks .zip files inside an uploaded dataset into folders
        return [(f.relative_to(p).as_posix(), f.stat().st_size) for f in sorted(p.rglob("*")) if f.is_file()]
    with zipfile.ZipFile(p) as z:
        return [(i.filename, i.file_size) for i in z.infolist() if not i.is_dir()]


def _pick_member(names: list[str], member: str, zp: Path) -> str:
    hit = [n for n in names if n == member] or [n for n in names if n.lower() == member.lower()] or \
          [n for n in names if n.rsplit("/", 1)[-1].lower() == member.lower()]
    if not hit:
        raise FileNotFoundError(f"{member!r} is not in {zp.name.split('__', 1)[-1]}; members: {names[:40]}")
    return hit[0]


def _zip_member(zp: Path, member: str) -> Path:
    import tempfile

    if zp.is_dir():
        return zp / _pick_member(sorted(f.relative_to(zp).as_posix() for f in zp.rglob("*") if f.is_file()), member, zp)
    with zipfile.ZipFile(zp) as z:
        name = _pick_member([n for n in z.namelist() if not n.endswith("/")], member, zp)
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"unsafe member name {name!r}")
        target = Path(tempfile.gettempdir()) / "zqa_zip" / zp.stem / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(z.read(name))
            tmp.replace(target)
        return target


# ---------- geometry selection shared by points and rasters ----------
def _one_geometry(geom, crs=None):
    """A single shapely geometry from a GeoDataFrame / GeoSeries / row / geometry; several features are unioned.
    When crs is given and geom carries its own CRS, geom is reprojected to crs first."""
    import shapely

    gs = None
    if hasattr(geom, "geometry") and hasattr(geom, "crs"):  # GeoDataFrame or GeoSeries
        gs = geom.geometry
    elif isinstance(geom, pd.Series) and "geometry" in geom.index:  # one row of a GeoDataFrame
        return geom["geometry"]
    if gs is not None:
        if crs is not None and gs.crs is not None and str(gs.crs) != str(crs):
            gs = gs.to_crs(crs)
        if len(gs) == 0:
            raise ValueError("the selection is empty: no feature matched (check the name column and spelling)")
        return shapely.union_all(list(gs.values))
    return geom


def inside(geom, x, y) -> "np.ndarray":
    """Boolean array: True where point (x, y) is inside OR on the boundary of geom; hole interiors are excluded."""
    import numpy as np
    import shapely

    g = _one_geometry(geom)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    minx, miny, maxx, maxy = g.bounds
    out = np.zeros(x.shape, dtype=bool)
    box = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
    shapely.prepare(g)
    out[box] = shapely.intersects_xy(g, x[box], y[box])
    return out


# ---------- LiDAR point clouds (.laz / .las) ----------
@functools.lru_cache(maxsize=2)
def _read_las(path: str):
    import laspy

    return laspy.read(path)


def las_header(file: str) -> dict:
    """Header facts of a LAS/LAZ file, without reading the points."""
    import laspy

    with laspy.open(resolve(file)) as f:
        h = f.header
        try:
            crs = h.parse_crs()
        except Exception:  # noqa: BLE001 - a broken CRS record should not hide the other header facts
            crs = None
        return {
            "point_count": int(h.point_count),
            "points_by_return": [int(n) for n in h.number_of_points_by_return],
            "version": str(h.version), "point_format": h.point_format.id,
            "scales": [float(v) for v in h.scales], "offsets": [float(v) for v in h.offsets],
            "mins": [float(v) for v in h.mins], "maxs": [float(v) for v in h.maxs],
            "crs": _crs_label(crs),
            "system_identifier": h.system_identifier, "generating_software": h.generating_software,
            "creation_date": str(h.creation_date),
            "vlrs": [f"{v.user_id}/{v.record_id}: {v.description}" for v in h.vlrs],
            "dimensions": list(h.point_format.dimension_names),
        }


_POINT_COLS = ("x", "y", "z", "classification", "return_number", "number_of_returns",
               "withheld", "synthetic", "key_point", "overlap")


def points(file: str, cols=None) -> pd.DataFrame:
    """All point records of a LAS/LAZ file as a DataFrame, one row per record.
    x, y, z are scaled coordinates in the file's own units; flags are booleans.
    Other dimensions on request, e.g. cols=['x', 'y', 'intensity', 'gps_time', 'X'] (capital X/Y/Z = raw integers)."""
    import numpy as np

    las = _read_las(str(resolve(file)))
    have = set(las.point_format.dimension_names) | {"x", "y", "z"}
    cols = [c for c in (cols or _POINT_COLS) if c in have]
    out = {}
    for c in cols:
        v = np.asarray(getattr(las, c))
        if c in ("withheld", "synthetic", "key_point", "overlap"):
            v = v.astype(bool)
        elif c in ("x", "y", "z"):
            v = v.astype("float64")
        out[c] = v
    return pd.DataFrame(out)


# ---------- rasters (.tif) ----------
def _crs_label(crs) -> str | None:
    """'Name (EPSG:n)', with horizontal and vertical parts kept apart for a compound CRS; crs may be a pyproj or
    rasterio CRS. A long WKT string would bury the facts a question asks about."""
    if crs is None:
        return None
    try:
        from pyproj import CRS

        c = CRS.from_wkt(crs.to_wkt())
        parts = []
        for sub in (c.sub_crs_list or [c]):
            code = sub.to_epsg(min_confidence=50)
            parts.append(f"{sub.name} (EPSG:{code})" if code else sub.name)
        return " + ".join(parts)
    except Exception:  # noqa: BLE001
        return str(crs)[:200]


def raster_info(file: str) -> dict:
    """CRS, size, cell size, bounds, nodata and tags of a GeoTIFF."""
    import rasterio

    with rasterio.open(resolve(file)) as r:
        crs = r.crs
        unit = None
        if crs is not None:
            try:
                unit = crs.linear_units if not crs.is_geographic else "degree"
            except Exception:  # noqa: BLE001
                unit = None
        return {
            "crs": _crs_label(crs),
            "units": unit, "width": r.width, "height": r.height, "bands": r.count, "dtype": r.dtypes[0],
            "cell_size": (abs(r.transform.a), abs(r.transform.e)), "bounds": tuple(r.bounds), "nodata": r.nodata,
            "transform": tuple(r.transform)[:6], "tags": r.tags(), "band_tags": r.tags(1),
            "band_description": r.descriptions[0] if r.descriptions else None,
        }


def raster(file: str, band: int = 1):
    """The band as a NumPy array. Float rasters come back as float64 with nodata set to NaN;
    integer (class) rasters keep their integer codes, so exclude the nodata value yourself (see raster_info)."""
    import numpy as np
    import rasterio

    with rasterio.open(resolve(file)) as r:
        a = r.read(band)
        nodata = r.nodata
    if np.issubdtype(a.dtype, np.floating):
        a = a.astype("float64")
        if nodata is not None:
            a[(a == nodata) if not math.isnan(nodata) else np.isnan(a)] = np.nan
    return a


def raster_mask(file: str, geom):
    """Boolean array shaped like the raster: True for cells whose CENTRE falls in geom (holes excluded),
    as rasterio/GDAL all_touched=False selects them. geom may be a GeoDataFrame selection (several features are
    unioned, so overlaps are not double counted) or a shapely geometry; it is reprojected to the raster CRS."""
    import rasterio
    from rasterio.features import geometry_mask

    with rasterio.open(resolve(file)) as r:
        g = _one_geometry(geom, r.crs)
        return geometry_mask([g], out_shape=(r.height, r.width), transform=r.transform, all_touched=False, invert=True)


def cell_areas(file: str):
    """Area of every cell in square metres, shaped like the raster. Geographic (degree) rasters use the
    WGS84 geodesic area of each cell; projected rasters use cell width x height converted from the CRS unit."""
    import numpy as np
    import rasterio

    with rasterio.open(resolve(file)) as r:
        t, h, w, crs = r.transform, r.height, r.width, r.crs
    if crs is not None and crs.is_geographic:
        from pyproj import Geod

        geod = Geod(ellps="WGS84")
        x0, x1 = t.c, t.c + t.a
        rows = np.empty(h)
        for i in range(h):
            y0, y1 = t.f + i * t.e, t.f + (i + 1) * t.e
            rows[i] = abs(geod.polygon_area_perimeter([x0, x1, x1, x0], [y0, y0, y1, y1])[0])
        return np.broadcast_to(rows[:, None], (h, w))
    factor = 1.0
    if crs is not None:
        try:
            factor = crs.linear_units_factor[1]
        except Exception:  # noqa: BLE001 - unknown unit: leave the CRS units
            factor = 1.0
    return np.broadcast_to(np.float64(abs(t.a * t.e - t.b * t.d) * factor ** 2), (h, w))


# ---------- IFC building models ----------
@functools.lru_cache(maxsize=2)
def _ifc_open(path: str):
    import ifcopenshell

    return ifcopenshell.open(path)


def ifc(file: str):
    """The ifcopenshell model, for anything the helpers below do not cover (model.by_type('IfcWall'), ...)."""
    return _ifc_open(str(resolve(file)))


def ifc_unit_scale(file: str) -> float:
    """Metres per model length unit (0.001 when lengths such as storey elevations are stored in millimetres)."""
    import ifcopenshell.util.unit

    return float(ifcopenshell.util.unit.calculate_unit_scale(ifc(file)))


def _ifc_value(v):
    return getattr(v, "wrappedValue", v)


def ifc_entities(file: str, ifc_type: str = "IfcSpace") -> pd.DataFrame:
    """One row per entity of ifc_type: GlobalId, Name, LongName, ObjectType, storey, then every property-set and
    quantity value as a 'PsetName.Property' column (values exactly as stored, e.g. area labels stay text)."""
    import ifcopenshell.util.element as ue

    rows = []
    for el in ifc(file).by_type(ifc_type):
        parent = ue.get_container(el) or ue.get_aggregate(el)
        r = {"step_id": el.id(), "GlobalId": el.GlobalId, "Name": getattr(el, "Name", None),
             "LongName": getattr(el, "LongName", None), "ObjectType": getattr(el, "ObjectType", None),
             "storey": getattr(parent, "Name", None) if parent is not None else None}
        for pset, props in ue.get_psets(el).items():
            for k, v in props.items():
                if k != "id":
                    r[f"{pset}.{k}"] = _ifc_value(v)
        rows.append(r)
    return pd.DataFrame(rows)


def ifc_storeys(file: str) -> pd.DataFrame:
    """Building storeys with their declared Elevation as stored (model length unit) and converted to metres."""
    scale = ifc_unit_scale(file)
    rows = [{"Name": s.Name, "Elevation_raw": s.Elevation, "elevation_m": None if s.Elevation is None else s.Elevation * scale,
             "GlobalId": s.GlobalId} for s in ifc(file).by_type("IfcBuildingStorey")]
    return pd.DataFrame(rows).sort_values("elevation_m", na_position="last").reset_index(drop=True)


def _ifc_find(file: str, name: str, ifc_type: str):
    els = [e for e in ifc(file).by_type(ifc_type) if getattr(e, "Name", None) == name or e.GlobalId == name]
    if not els:
        names = [str(e.Name) for e in ifc(file).by_type(ifc_type) if getattr(e, "Name", None)]
        raise LabelNotFound(f"no {ifc_type} named {name!r}{_hint(name, names)}")
    if len(els) > 1:
        raise ValueError(f"{len(els)} {ifc_type} entities are named {name!r}; pass a GlobalId: {[e.GlobalId for e in els]}")
    return els[0]


def ifc_shape(file: str, name: str, ifc_type: str = "IfcSpace") -> dict:
    """Body geometry of one entity (by Name or GlobalId) in model-world coordinates, metres:
    {'verts': (n, 3) array, 'faces': (m, 3) array, 'zmin', 'zmax', 'bbox_xy': (minx, miny, maxx, maxy)}."""
    import ifcopenshell.geom
    import numpy as np

    el = _ifc_find(file, name, ifc_type)
    s = ifcopenshell.geom.settings()
    try:
        s.set("use-world-coords", True)  # ifcopenshell 0.8
    except Exception:  # noqa: BLE001
        s.set(s.USE_WORLD_COORDS, True)  # 0.7
    shp = ifcopenshell.geom.create_shape(s, el)
    v = np.asarray(shp.geometry.verts, dtype=float).reshape(-1, 3)
    f = np.asarray(shp.geometry.faces, dtype=int).reshape(-1, 3)
    return {"verts": v, "faces": f, "zmin": float(v[:, 2].min()), "zmax": float(v[:, 2].max()),
            "bbox_xy": (float(v[:, 0].min()), float(v[:, 1].min()), float(v[:, 0].max()), float(v[:, 1].max()))}


def ifc_footprint(file: str, name: str, ifc_type: str = "IfcSpace"):
    """Horizontal footprint (shapely geometry, m²-units) = union of the XY-projected Body triangles; holes stay holes."""
    import shapely
    from shapely.geometry import Polygon

    sh = ifc_shape(file, name, ifc_type)
    tris = [Polygon(sh["verts"][t, :2]) for t in sh["faces"]]
    tris = [t for t in tris if t.area > 1e-9]
    return shapely.union_all(tris, grid_size=1e-6)


def num(x):
    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x) if math.isfinite(x) else None
    s = str(x).strip().replace(",", "").replace("%", "").replace("−", "-")
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


__all__ = ["sheet", "sheet_names", "cell", "lookup", "find", "table", "geo", "layers", "text", "num", "col_letter", "col_index",
           "sql", "sqlite_tables", "flatten", "zip_members", "inside", "las_header", "points",
           "raster_info", "raster", "raster_mask", "cell_areas",
           "ifc", "ifc_unit_scale", "ifc_entities", "ifc_storeys", "ifc_shape", "ifc_footprint"]
