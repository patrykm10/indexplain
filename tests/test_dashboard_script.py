"""The control panel's own script, run in Node with a stand-in for the browser.

The other page tests read the template as text. These need the code to run,
because what they check depends on the order things happen in, or on what a
browser makes of the result. They are skipped where Node isn't installed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

PAGE = (Path(__file__).parent.parent / "indexplain" / "templates"
        / "dashboard.html").read_text()

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node isn't installed")

# Just enough of a page: elements made on demand, a selected collection, and a
# list of what would have been sent to the server.
BROWSER = """
const elements = {};
const element = () => ({
  style: {}, dataset: {}, value: "", textContent: "", innerHTML: "",
  classList: { add() {}, remove() {} },
  querySelectorAll: () => [],
  click() {},
  addEventListener(_, f) { this.click = f; },
});
const $ = id => elements[id] ??= element();
let selected = "old";
const coll = () => selected;
const sent = [];
let post = async (path, body) => { sent.push([path, body.collection]); return { ok: true }; };
const showStrip = () => {}, poll = () => {};
const timers = [];
const setTimeout = f => timers.push(f), clearTimeout = () => {};
"""


def function(name: str) -> str:
    """One top-level function, exactly as the page has it."""
    found = re.search(rf"^(?:async )?function {name}\([^\n]*\}}$"
                      rf"|^(?:async )?function {name}\(.*?^\}}", PAGE, re.M | re.S)
    assert found, f"{name}() is no longer a top-level function of the page"
    return found.group(0)


def run(script: str):
    """Run a script in Node; it reports back by calling done(value)."""
    out = subprocess.run(
        ["node", "-e", "const done = v => console.log(JSON.stringify(v));\n"
         "(async () => {" + script + "\n})();"],
        capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def attributes(tag: str) -> dict:
    """A tag's attributes, taken apart and decoded the way a browser does it."""
    seen: dict = {}
    parser = HTMLParser()
    parser.handle_starttag = lambda _, attrs: seen.update(attrs)
    parser.feed(tag)
    return seen


# ---------------------------------------------------- text inside the page ---

@needs_node
@pytest.mark.parametrize("text", [
    'x" onmouseover="alert(1)',
    'title_t:"running shoes"',
    "it's 15\" wide",
    "<script>alert(1)</script> & more",
    "already &quot;escaped&quot;",
])
def test_text_cannot_leave_the_attribute_it_is_put_in(text):
    escaped = run(function("esc") + f"done(esc({json.dumps(text)}));")
    assert attributes(f'<td title="{escaped}">') == {"title": text}
    assert attributes(f"<td title='{escaped}'>") == {"title": text}


@needs_node
def test_a_logged_query_stays_inside_its_tooltip():
    line = 'indexplain-solr1 | INFO params={q=x" onmouseover="alert(1)} hits=0'
    html = run(BROWSER + function("esc") + function("condense") + function("renderLog") + f"""
        const LOG_ROWS = 4, logLines = [[1, {json.dumps(line)}, null]];
        let logAnchor = null;
        renderLog();
        done($("log").innerHTML);""")
    assert attributes(html[:html.index("<span")]) == {"class": "lline", "title": line}


def test_the_page_has_one_way_to_escape_text():
    """The log had its own copy, which missed what esc() missed and would have
    missed the fix as well."""
    assert PAGE.count(".replace(/&/g") == 1


@needs_node
def test_filtering_by_a_facet_value_with_a_quote_gives_a_valid_query():
    clause = run(BROWSER + function("esc") + function("panel") + function("renderQueryResult") + """
        const bucket = element();
        bucket.dataset = { field: "size_s", value: '15" \\\\ wide' };
        $("q-facets").querySelectorAll = () => [bucket];
        renderQueryResult({ num_found: 1, qtime: 1, url: "", docs: [] });
        bucket.click();
        done($("q-fq").value);""")
    assert clause == r'size_s:"15\" \\ wide"'


@needs_node
def test_a_file_that_is_refused_says_why_beside_its_path():
    """The list of actions has the reason too, but it is further down the page,
    out of view. Without this, "Check file" seems to do nothing."""
    start = PAGE.index('$("btn-preview").addEventListener')
    check_file = PAGE[start:PAGE.index('$("btn-indexfile").addEventListener', start)]
    shown = run(BROWSER + function("esc") + check_file + """
        post = async () => ({ ok: false, error: "row 3 has more cells than the header" });
        await $("btn-preview").click();
        done($("file-preview").textContent);""")
    assert shown == "row 3 has more cells than the header"


# ------------------------------------------------------ destructive buttons ---

def delete_buttons() -> str:
    """The two-click helper and the two buttons that use it."""
    start = PAGE.index("/* Destructive buttons take two clicks")
    return PAGE[start:PAGE.index('$("btn-commit").addEventListener', start)]


TWO_CLICK = pytest.mark.parametrize("button, path", [
    ("btn-delcoll", "/api/collection/delete"),
    ("btn-purge", "/api/purge"),
])


@needs_node
@TWO_CLICK
def test_a_second_click_never_acts_on_another_collection(button, path):
    """A collection that was just created selects itself, so the selection can
    move between the two clicks without the user touching it."""
    out = run(BROWSER + delete_buttons() + f"""
        const button = $("{button}");
        await button.click();
        const armed = button.textContent;
        selected = "new";
        await button.click();
        const moved = {{ label: button.textContent, sent: [...sent] }};
        await button.click();
        done({{ armed, moved, sent }});""")
    assert "“old”" in out["armed"]
    assert out["moved"]["sent"] == []            # nothing was deleted...
    assert "“new”" in out["moved"]["label"]      # ...and the button asks again
    assert out["sent"] == [[path, "new"]]


@needs_node
@TWO_CLICK
def test_two_clicks_in_time_act_and_a_late_one_asks_again(button, path):
    out = run(BROWSER + delete_buttons() + f"""
        const button = $("{button}");
        await button.click();
        const armed = button.textContent;
        timers.forEach(lapse => lapse());        // four seconds pass
        const lapsed = button.textContent;
        await button.click();
        const late = [...sent];
        await button.click();
        done({{ armed, lapsed, late, sent }});""")
    assert "“old”" in out["armed"] and "old" not in out["lapsed"]
    assert out["late"] == []
    assert out["sent"] == [[path, "old"]]


@needs_node
def test_removing_a_replica_uses_the_collection_on_screen():
    """The replica table is redrawn every few seconds, so just after the
    selection moves it still lists the old collection's replicas. Their names
    (shard1, core_node3) are often the same in the new one."""
    sent = run(BROWSER + function("esc") + function("pollTopology") + """
        const demo = false, maintBusy = false, openCore = null, coreDocs = () => 0;
        const fetch = async () => ({ json: async () => ({ ok: true, shards: { shard1: {
          state: "active", replicas: { core_node3: {
            core: "c", node: "solr1", type: "NRT", state: "active", leader: true } } } } }) });
        const remove = element();
        remove.dataset = { shard: "shard1", replica: "core_node3" };
        $("topo").querySelectorAll = wanted => wanted === ".xbtn" ? [remove] : [];
        await pollTopology();
        selected = "new";
        await remove.click();
        done(sent);""")
    assert sent == [["/api/replica/remove", "old"]]
