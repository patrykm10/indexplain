"""Read real documents from CSV/TSV/JSON files, not just generated ones.

Synthetic profiles approximate the *shape* of data; real files are the
shape. The friction is that the lab's collections rely on Solr's
`_default` dynamic fields, which key off name suffixes — a column called
`price` isn't a field Solr knows what to do with, but `price_f` is. So
this module works out a type per column and renames columns onto the
matching suffix, leaving names that already carry a valid suffix untouched.

A column gets the narrowest type that keeps every value as the file has it,
so the whole file is read before anything is sent. One "N/A" among a
thousand prices, or one ZIP code with a leading zero, makes the column text:
less handy to query, but no value is dropped or changed to make it fit.

Everything is reported rather than assumed: `describe()` returns the
mapping so `index --dry-run` can show exactly what will happen before a
single document is sent.
"""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Iterator

# Suffix -> Solr dynamic field type, per the _default managed schema.
SUFFIXES = {
    "_i": "int", "_l": "long", "_f": "float", "_d": "double",
    "_b": "boolean", "_dt": "date", "_s": "string", "_t": "text",
    "_ss": "string (multi)", "_is": "int (multi)", "_txt": "text",
}
_TYPE_SUFFIX = {
    "int": "_i", "long": "_l", "float": "_f", "double": "_d",
    "boolean": "_b", "date": "_dt", "string": "_s", "text": "_t",
}

_BOOLS = {"true": True, "false": False, "yes": True, "no": False,
          "t": True, "f": False}

# Digits are not always an amount. 007, 02139 and +48123456789 are codes, and
# would come back changed if they were stored as numbers, so a leading zero or
# a plus sign doesn't count as a number here.
_WHOLE = re.compile(r"-?(0|[1-9][0-9]{0,18})")
_DECIMAL = re.compile(r"-?((0|[1-9][0-9]{0,18})(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})"
                       r"(?:[T ]([0-9]{1,2}):([0-9]{1,2}):([0-9]{1,2})Z?)?")
_SLASH_DATE = re.compile(r"([0-9]{1,2})/([0-9]{1,2})/([0-9]{4})")

# What a column can be besides text, narrowest first. Dates come in two
# readings, because 03/04/2024 doesn't say which number is the month: a column
# is read one way throughout, whichever suits all of its dates.
_DATES = ("day/month/year", "month/day/year")
_KINDS = ("boolean", "int", "long", "float", "double", *_DATES)

# The same for a column whose name already fixes its type. A decimal field
# takes any number, and a boolean one also takes 1 and 0. The suffixes that
# aren't listed hold text.
_KINDS_BY_SUFFIX = {
    "_i": ("int",), "_is": ("int",), "_l": ("long",), "_f": ("double",),
    "_d": ("double",), "_b": ("boolean", "int"), "_dt": _DATES,
}
_SAMPLE_VALUES = 200        # values kept per column, to tell words from prose
_TEXT_WORDS = 4             # above this median word count, treat as analyzed text


def sniff_format(path: Path) -> str:
    """One of jsonl | json | csv | tsv, from the extension then the content."""
    ext = path.suffix.lower()
    if ext in (".jsonl", ".ndjson"):
        return "jsonl"
    if ext == ".json":
        return "json"
    if ext == ".tsv":
        return "tsv"
    if ext == ".csv":
        return "csv"
    with open(path, encoding="utf-8", errors="replace") as f:
        head = f.readline()
    stripped = head.lstrip()
    if stripped.startswith("["):
        return "json"
    if stripped.startswith("{"):
        return "jsonl"
    return "tsv" if head.count("\t") > head.count(",") else "csv"


@lru_cache(maxsize=50_000)           # files repeat their dates, flags and small numbers
def _date(text: str, reading: str) -> str:
    """The date the way Solr's date fields want it. ValueError if it isn't one."""
    if found := _ISO_DATE.fullmatch(text):
        parts = found.groups(default="0")
    elif found := _SLASH_DATE.fullmatch(text):
        first, second, year = found.groups()
        parts = (year, second, first) if reading == "day/month/year" else (year, first, second)
    else:
        raise ValueError(f"not a date: {text}")
    return datetime(*map(int, parts)).isoformat() + "Z"


@lru_cache(maxsize=50_000)
def _fits(text: str) -> frozenset[str]:
    """Every type that would keep this value as it is written."""
    if text.lower() in _BOOLS:
        return frozenset({"boolean"})
    if _DECIMAL.fullmatch(text):
        return frozenset(_number_types(text))
    readings = set()
    for reading in _DATES:
        try:
            _date(text, reading)
        except ValueError:
            continue
        readings.add(reading)
    return frozenset(readings)


def _number_types(text: str) -> set[str]:
    number = float(text)
    if not math.isfinite(number):              # 1e999
        return set()
    types = {"double"}
    # Solr's float has 32 bits, enough for 6 digits: 1234567.89 would come
    # back as 1234567.9
    if float(f"{number:.6g}") == number and (number == 0 or 1e-37 < abs(number) < 1e38):
        types.add("float")
    if _WHOLE.fullmatch(text):
        whole = int(text)
        if abs(whole) > 2**53:                 # more digits than even a double keeps
            types.clear()
        if abs(whole) < 2**63:
            types.add("long")
        if abs(whole) < 2**31:
            types.add("int")
    return types


def _convert(value, kind: str):
    """A value as its column's type.

    One that doesn't fit is returned as it is. That only happens under a name
    that fixes the type, such as price_f, and there the engine decides: it
    refuses what it can't store, and the indexer reports that.
    """
    if kind == "text":
        return value
    text = str(value)
    if kind == "boolean":
        return _BOOLS.get(text.lower(), value)
    if kind in ("int", "long") and _WHOLE.fullmatch(text):
        return int(text)
    if kind in ("int", "long", "float", "double") and _DECIMAL.fullmatch(text):
        return float(text)
    if kind in _DATES:
        try:
            return _date(text, kind)
        except ValueError:
            pass
    return value


class _Column:
    """One column of the file, and the types that suit every value so far."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.suffix = next((s for s in SUFFIXES if name.endswith(s)), "")
        if name == "id":
            self.kinds: set[str] = set()       # 007 and 7 are different documents
        elif self.suffix:
            self.kinds = set(_KINDS_BY_SUFFIX.get(self.suffix, ()))
        else:
            self.kinds = set(_KINDS)
        self.values: list[str] = []            # the first few, to show and to judge by
        self.misfit = ""                       # the value that left no type but text

    def add(self, row: int, value) -> None:
        text = "" if value is None else str(value).strip()
        if not text:
            return
        if len(self.values) < _SAMPLE_VALUES:
            self.values.append(text)
        if self.kinds:
            left = self.kinds & _fits(text)
            if left or not self.suffix:
                self.kinds = left
            if not left and not self.misfit:
                self.misfit = f'row {row} has "{text[:40]}"'

    @property
    def kind(self) -> str:
        """The narrowest type that suits every value, or "text"."""
        if not self.values:                    # an empty column
            return "text"
        return next((k for k in _KINDS if k in self.kinds), "text")

    @property
    def type(self) -> str:
        """The Solr type of the field this column goes into."""
        if self.suffix:
            return SUFFIXES[self.suffix]
        if self.kind in _DATES:
            return "date"
        if self.kind != "text":
            return self.kind
        words = sorted(len(v.split()) for v in self.values)
        return "text" if words and words[len(words) // 2] > _TEXT_WORDS else "string"

    @property
    def note(self) -> str:
        """What the type alone doesn't explain."""
        if self.kind in _DATES and any(_SLASH_DATE.fullmatch(v) for v in self.values):
            return f"read as {self.kind}"
        if self.misfit and not self.suffix and _fits(self.values[0]):
            return f"kept as text: {self.misfit}"
        return ""


def _target_names(columns: list[_Column]) -> dict[str, str]:
    """Column -> field: renamed onto a dynamic-field suffix, except `id` and
    names that already have one."""
    fields = {c.name: c.name for c in columns if c.suffix or c.name == "id"}
    for c in columns:
        if c.name in fields:
            continue
        safe = re.sub(r"\W+", "_", c.name.strip()).strip("_") or "field"
        suffix = _TYPE_SUFFIX[c.type]
        field, n = safe + suffix, 2
        while field in fields.values():        # "price ($)" next to "price (€)"
            field, n = f"{safe}_{n}{suffix}", n + 1
        fields[c.name] = field
    return fields


def _rows_from_file(path: Path) -> Iterator[dict]:
    fmt = sniff_format(path)
    if fmt == "json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):          # {"docs": [...]} or a single doc
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        yield from data
        return
    if fmt == "jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    delimiter = "\t" if fmt == "tsv" else ","
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        names = [name for name in reader.fieldnames or [] if name]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f'more than one column is called "{name}"')
        for row in reader:
            extra = [cell for cell in row.pop(None, []) if cell.strip()]
            if extra:
                raise ValueError(f'line {reader.line_num} has more cells than the header, and '
                                 f'"{extra[0][:40]}" belongs to no column. Text that contains '
                                 "the separator needs quotes around it.")
            yield {k: v for k, v in row.items() if k}


def _read_columns(path: Path) -> tuple[list[_Column], int]:
    """Read the whole file, and return its columns and its number of rows."""
    columns: dict[str, _Column] = {}
    header = 0 if sniff_format(path) in ("json", "jsonl") else 1     # which is row 1
    rows = 0
    for rows, row in enumerate(_rows_from_file(path), start=1):
        for name, value in row.items():
            if name not in columns:
                columns[name] = _Column(name)
            columns[name].add(header + rows, value)
    return list(columns.values()), rows


def describe(path: Path) -> dict:
    """Inferred column mapping, without indexing anything.

    {"format", "rows", "columns": [{"column", "type", "field", "sample", "note"}],
     "generated_id": bool}
    """
    fmt = sniff_format(path)
    columns, rows = _read_columns(path)
    fields = _target_names(columns)
    as_is = fmt == "jsonl"                     # sent line by line, nothing renamed
    return {"format": fmt, "rows": rows,
            "columns": [{
                "column": c.name,
                "type": c.type,
                "field": c.name if as_is else fields[c.name],
                "sample": c.values[0][:60] if c.values else "",
                "note": "" if as_is else c.note,
            } for c in columns],
            "generated_id": "id" not in fields}


def read_documents(path: Path) -> Iterator[dict]:
    """Documents ready to index: columns renamed onto dynamic fields, values
    converted to the column's type, and an `id` synthesized when absent."""
    columns, _ = _read_columns(path)
    for c in columns:
        if c.suffix == "_b" and c.misfit:      # Solr would store it as false
            raise ValueError(f"{c.name} should hold true or false, but {c.misfit}")
    fields = _target_names(columns)
    mapping = {c.name: (fields[c.name], c.kind) for c in columns}
    stem = path.stem
    for n, row in enumerate(_rows_from_file(path)):
        doc: dict = {}
        for column, value in row.items():
            field, kind = mapping[column]
            if kind != "text" and isinstance(value, str):
                value = value.strip()
            if value is not None and value != "":
                doc[field] = _convert(value, kind)
        if "id" not in fields:
            doc["id"] = f"{stem}-{n}"
        if doc:
            yield doc
