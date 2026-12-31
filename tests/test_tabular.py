"""Reading real documents: format sniffing, type inference, field mapping."""

from __future__ import annotations

import csv
import json
import struct
import threading
from decimal import Decimal

import httpx
import pytest
from click.testing import CliRunner

from indexplain import indexer
from indexplain.cli import main
from indexplain.indexer import _read_batches
from indexplain.tabular import describe, read_documents, sniff_format

CATALOG = (
    "sku,product name,description,price,stock,in_stock,released\n"
    "A-1001,Wireless Mouse,A compact wireless mouse with silent clicks and long life,29.99,412,true,2024-03-15\n"
    "A-1002,Mechanical Keyboard,Tactile keyboard with hot swappable switches and backlight,119.00,87,true,2023-11-02\n"
    "A-1003,4K Monitor,Twenty seven inch IPS display with USB-C power delivery,399.50,0,false,2024-01-20\n"
)


@pytest.fixture
def catalog(tmp_path):
    p = tmp_path / "catalog.csv"
    p.write_text(CATALOG)
    return p


def _fields(plan):
    return {c["column"]: (c["field"], c["type"]) for c in plan["columns"]}


def test_sniff_formats(tmp_path):
    csvp = tmp_path / "a.csv"; csvp.write_text("a,b\n1,2\n")
    tsvp = tmp_path / "a.tsv"; tsvp.write_text("a\tb\n1\t2\n")
    jsonl = tmp_path / "a.jsonl"; jsonl.write_text('{"a":1}\n')
    jsn = tmp_path / "a.json"; jsn.write_text('[{"a":1}]')
    assert sniff_format(csvp) == "csv"
    assert sniff_format(tsvp) == "tsv"
    assert sniff_format(jsonl) == "jsonl"
    assert sniff_format(jsn) == "json"
    # extensionless files fall back to content
    plain = tmp_path / "data"; plain.write_text("a\tb\tc\n1\t2\t3\n")
    assert sniff_format(plain) == "tsv"


def test_infers_types_and_maps_to_dynamic_fields(catalog):
    f = _fields(describe(catalog))
    assert f["price"] == ("price_f", "float")
    assert f["stock"] == ("stock_i", "int")
    assert f["in_stock"] == ("in_stock_b", "boolean")
    assert f["released"] == ("released_dt", "date")
    assert f["sku"] == ("sku_s", "string")            # short -> exact-match string
    assert f["description"][1] == "text"              # long -> analyzed text
    assert f["description"][0] == "description_t"
    assert f["product name"][0] == "product_name_s"   # spaces sanitized


def test_values_are_coerced_not_left_as_strings(catalog):
    doc = next(iter(read_documents(catalog)))
    assert doc["price_f"] == 29.99 and isinstance(doc["price_f"], float)
    assert doc["stock_i"] == 412 and isinstance(doc["stock_i"], int)
    assert doc["in_stock_b"] is True
    assert doc["released_dt"] == "2024-03-15T00:00:00Z"   # Solr's Zulu format


def test_generates_ids_when_absent(catalog):
    docs = list(read_documents(catalog))
    assert [d["id"] for d in docs] == ["catalog-0", "catalog-1", "catalog-2"]


def test_existing_id_and_suffixed_columns_left_alone(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,title_t,price_f\nx1,already suffixed,3.5\n")
    plan = describe(p)
    assert plan["generated_id"] is False
    f = _fields(plan)
    assert f["id"][0] == "id"
    assert f["title_t"][0] == "title_t"     # not re-suffixed to title_t_s
    assert f["price_f"][0] == "price_f"
    doc = next(iter(read_documents(p)))
    assert doc["id"] == "x1"


def test_blank_cells_are_omitted_not_indexed_as_empty(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,note,qty\n1,,5\n2,hello there friend indeed,\n")
    docs = list(read_documents(p))
    assert "note" not in docs[0] and "note_s" not in docs[0]
    assert "qty_i" not in docs[1]


def test_tsv_and_json_array_round_trip(tmp_path):
    tsv = tmp_path / "d.tsv"
    tsv.write_text("id\tqty\nx\t7\n")
    assert next(iter(read_documents(tsv)))["qty_i"] == 7

    jsn = tmp_path / "d.json"
    jsn.write_text(json.dumps([{"id": "a", "n": 2}, {"id": "b", "n": 3}]))
    assert [d["id"] for d in read_documents(jsn)] == ["a", "b"]


def test_indexer_batches_csv_and_passes_jsonl_through(tmp_path, catalog):
    batches = list(_read_batches(catalog, batch_size=2))
    assert [len(b) for b in batches] == [2, 1]
    assert batches[0][0]["price_f"] == 29.99      # went through the mapper

    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"id":"a","untouched":1}\n{"id":"b","untouched":2}\n')
    jl = list(_read_batches(raw, batch_size=10))
    assert jl[0][0] == {"id": "a", "untouched": 1}   # JSONL unchanged


def test_large_integers_become_long(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,big\n1,9999999999\n")
    assert _fields(describe(p))["big"] == ("big_l", "long")


# ------------------------------------------------------- nothing gets lost ---

def _import(tmp_path, column, *cells):
    """Import a file with an id and one more column; its field and its values."""
    p = tmp_path / "d.csv"
    with open(p, "w", newline="") as f:
        csv.writer(f).writerows([("id", column), *enumerate(cells)])
    field = _fields(describe(p))[column][0]
    return field, [doc.get(field) for doc in read_documents(p)]


@pytest.mark.parametrize("usual, late, field", [
    ("10", "19.99", "x_f"),           # still a number, only a wider one
    ("10", "N/A", "x_s"),
    ("yes", "maybe", "x_s"),
    ("2024-01-31", "unknown", "x_s"),
])
def test_a_value_far_down_the_file_still_counts(tmp_path, usual, late, field):
    """Types used to come from the first 200 rows, and a later value that
    didn't fit was dropped without a word."""
    got, values = _import(tmp_path, "x", *[usual] * 200, late)
    assert got == field
    assert values[-1] == (19.99 if late == "19.99" else late)
    assert None not in values


@pytest.mark.parametrize("cells", [
    ("02139", "10001"),                                   # ZIP codes
    ("+48123456789", "+48987654321"),                     # phone numbers
    ("12345678901234567890", "1"),                        # too long for any number
    ("43827041384781168", "0.5"),                         # too long next to a decimal
    ("1.5", "NaN"),
])
def test_digits_that_are_not_an_amount_stay_text(tmp_path, cells):
    assert _import(tmp_path, "x", *cells) == ("x_s", list(cells))


def test_ids_that_differ_only_in_zeros_stay_two_documents(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,name\n007,Bond\n7,Seven\n")
    assert [d["id"] for d in read_documents(p)] == ["007", "7"]


def test_a_number_solrs_float_would_round_goes_into_a_double(tmp_path):
    """Solr's float keeps about six digits: 1234567.89 comes back as 1234567.9."""
    assert _import(tmp_path, "x", "1234567.89", "1.5") == ("x_d", [1234567.89, 1.5])
    assert _import(tmp_path, "x", "29.99", "119.00") == ("x_f", [29.99, 119.0])


def test_the_dates_in_a_column_are_all_read_the_same_way(tmp_path):
    march_4 = "2024-03-04T00:00:00Z"
    assert _import(tmp_path, "x", "03/04/2024", "12/25/2024")[1][0] == march_4
    assert _import(tmp_path, "x", "04/03/2024", "25/12/2024")[1][0] == march_4
    # no single reading suits both, so neither is guessed at
    assert _import(tmp_path, "x", "25/12/2024", "12/25/2024")[0] == "x_s"


AWKWARD = ["0", "7", "007", "-3", "+5", "2147483648", "16777217", "43827041384781168",
           "99999999999999999999", "0.5", ".5", "1.10", "1234567.89", "1e-50", "1e999",
           "1_000", "NaN", "yes", "F", "N/A", "2024-02-30", "2024-01-31", "31/01/2024",
           "01/31/2024", "two words"]


@pytest.mark.parametrize("cell", AWKWARD)
def test_no_neighbour_makes_a_value_change(tmp_path, cell):
    """Whatever else is in the column, a value goes in saying what it said."""
    for other in AWKWARD:
        for cells in ((cell, other), (other, cell)):
            field, values = _import(tmp_path, "x", *cells)
            value = values[cells.index(cell)]
            if field == "x_b":
                assert value is (cell == "yes")
            elif field == "x_dt":
                assert value == "2024-01-31T00:00:00Z"
            elif field == "x_s":
                assert value == cell
            else:
                assert cell not in ("007", "+5", "1_000")      # codes, not amounts
                if field == "x_f":             # as Solr stores it, to six digits
                    stored = struct.unpack("f", struct.pack("f", value))[0]
                    value = float(f"{stored:.6g}")
                assert Decimal(str(value)) == Decimal(cell), (cells, field)


# ------------------------------------------- names that already say a type ---

def test_a_suffix_decides_the_type_and_odd_values_are_sent_as_they_are(tmp_path):
    """Solr knows its own field types best. It takes dates with milliseconds,
    and it refuses "N/A" in a number field out loud."""
    assert _import(tmp_path, "price_f", "3", "N/A") == ("price_f", [3.0, "N/A"])
    assert _import(tmp_path, "stock_i", "3.0", "4")[1] == [3.0, 4]
    assert _import(tmp_path, "version_s", "1.10", "1.9")[1] == ["1.10", "1.9"]
    assert _import(tmp_path, "at_dt", "2024-01-31T10:00:00.123Z", "2024-01-31")[1] == \
        ["2024-01-31T10:00:00.123Z", "2024-01-31T00:00:00Z"]


def test_a_boolean_field_is_the_exception(tmp_path):
    """Solr stores anything it doesn't know there as false, and says nothing."""
    assert _import(tmp_path, "sold_b", "yes", "no")[1] == [True, False]
    assert _import(tmp_path, "sold_b", "1", "0")[1] == [1, 0]
    with pytest.raises(ValueError, match='sold_b should hold true or false, but row 3 has "NULL"'):
        _import(tmp_path, "sold_b", "yes", "NULL")


# --------------------------------------------------------- awkward headers ---

def test_columns_never_share_a_field(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,price ($),price (€),price_f\n1,1.5,2.5,3.5\n")
    assert next(read_documents(p)) == {"id": "1", "price_2_f": 1.5, "price_3_f": 2.5,
                                       "price_f": 3.5}


@pytest.mark.parametrize("text, problem", [
    ("id,name,id\n1,a,2\n", 'more than one column is called "id"'),
    ("id,name,price\n1,mouse,5\n2,big, red,7\n", 'line 3 has more cells than the header'),
])
def test_a_file_whose_cells_have_no_place_is_refused(tmp_path, text, problem):
    p = tmp_path / "d.csv"
    p.write_text(text)
    with pytest.raises(ValueError, match=problem):
        list(read_documents(p))


def test_a_separator_at_the_end_of_each_line_is_harmless(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,qty\n1,5,\n2,6,\n")
    assert [d["qty_i"] for d in read_documents(p)] == [5, 6]


# ------------------------------------------------------------- the preview ---

def test_the_preview_says_why_a_column_is_text(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("sku,price,day\n" + "A1,10,01/02/2024\n" * 300 + "A2,N/A,02/03/2024\n")
    plan = describe(p)
    assert plan["rows"] == 301
    notes = {c["column"]: c["note"] for c in plan["columns"]}
    assert notes == {"sku": "",                             # never looked like a number
                     "price": 'kept as text: row 302 has "N/A"',
                     "day": "read as day/month/year"}


def test_the_dry_run_shows_what_will_be_sent(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,price\n1,10\n2,N/A\n")
    out = CliRunner().invoke(main, ["index", "--collection", "c", "--file", str(p), "--dry-run"])
    assert out.exit_code == 0
    assert 'kept as text: row 3 has "N/A"' in out.output
    assert '{"id": "1", "price_s": "10"}' in out.output

    # JSONL is sent line by line, so no field is renamed
    p = tmp_path / "d.jsonl"
    p.write_text('{"id": "1", "price": 10}\n')
    out = CliRunner().invoke(main, ["index", "--collection", "c", "--file", str(p), "--dry-run"])
    assert '{"id": "1", "price": 10}' in out.output
    assert "price_i" not in out.output


def test_the_command_line_names_the_problem_in_a_file(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,name\n1,big, red\n")
    out = CliRunner().invoke(main, ["index", "--collection", "c", "--file", str(p), "--dry-run"])
    assert out.exit_code != 0
    assert str(out.exception).startswith("indexplain: d.csv: line 2 has more cells")


async def test_reading_a_file_leaves_the_event_loop_free(tmp_path, monkeypatch, catalog):
    """The panel's load test runs on the same loop, and a file read there would
    show up in its latencies."""
    readers = []

    def batches(path, size):
        readers.append(threading.current_thread())
        yield [{"id": "1"}]
        readers.append(threading.current_thread())

    async def answer(self, **kwargs):
        return httpx.Response(200, json={})

    async def commit(self, *args, **kwargs):
        return httpx.Response(200)

    monkeypatch.setattr(indexer, "_read_batches", batches)
    monkeypatch.setattr(httpx.AsyncClient, "request", answer)
    monkeypatch.setattr(httpx.AsyncClient, "get", commit)
    stats = await indexer.index_file("http://localhost:1/solr", "c", catalog)
    assert stats.docs == 1
    assert threading.current_thread() not in readers and len(readers) == 2
