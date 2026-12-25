"""The plan and status documents against the code: the places, names and settings that they state exist today.

``research/synthesis/working-assumptions.md`` is what an owner reads before changing a value, and the deck and the build plan
name tools to try. Values are held by ``tests/studies/test_working_values.py`` and ``tests/geometry/test_gate.py``; the guide by
``test_mcp_session.py`` and the references by ``test_docs_reference.py``. A dated count or timing is not checked here.
"""

import re
from pathlib import Path

from fea.engine.registry import load_commands

ROOT = Path(__file__).resolve().parents[2]
SYNTHESIS = ROOT / "research" / "synthesis"
SOURCES = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in (ROOT / "src" / "fea").rglob("*.py")}
VALUES = (SYNTHESIS / "working-assumptions.md").read_text(encoding="utf-8")
JOB_TOOLS = {"job_get", "job_list", "job_cancel", "job_wait"}


def tools() -> set[str]:
    return JOB_TOOLS | {name.replace(".", "_") for name in load_commands()}


def test_every_working_value_names_a_place_that_exists():
    """The "Set in" line of a row: ``file: name, name; file: name (row `key`)``."""
    rows = re.findall(r"^- Set in: (.*) \(row `([^`]+)`\)$", VALUES, re.M)
    assert len(rows) == VALUES.count("\n- Set in: ") > 100
    missing = []
    for places, key in rows:
        if places.startswith("none"):
            continue
        for place in places.split("; "):
            file, _, names = place.partition(": ")
            assert names, f"{key}: {place}"
            missing += [f"{key}: {name} in {file}" for name in names.split(", ") if name not in SOURCES.get(file, "")]
    assert missing == []


def test_the_counts_at_the_top_of_the_working_values_are_those_of_the_rows():
    total = int(re.search(r"The app has (\d+) adjustable values", VALUES)[1])
    shown, hidden = map(int, re.search(r"- (\d+) of the values show themselves .* (\d+) do not;", VALUES).groups())
    guesses = int(re.search(r"- (\d+) values have no measurement behind them", VALUES)[1])
    assert (shown, hidden) == (VALUES.count("- Shows by trying: yes."), VALUES.count("- Shows by trying: no."))
    assert total == shown + hidden and guesses == VALUES.count("Behind it: none: a guess")
    assert total == sum(int(n) for n in re.findall(r"^### .* \((\d+)\)$", VALUES, re.M))


def test_every_check_and_setting_that_the_working_values_name_exists():
    """What part 2 says the app says, by the name of the check in brackets, and every FEA_ variable."""
    silent = VALUES.split("## 2. ")[1].split("## 3. ")[0]
    checks = set(re.findall(r"\(([a-z]+(?:_[a-z]+)+)\b", silent))
    assert {"small_strain_range", "stress_above_yield", "touching_bodies"} <= checks
    assert [name for name in sorted(checks) if not any(f'"{name}"' in text or f"{name}:" in text for text in SOURCES.values())] == []
    settings = (ROOT / "docs" / "settings.md").read_text(encoding="utf-8")
    assert [name for name in sorted(set(re.findall(r"\bFEA_[A-Z_]+\b", VALUES))) if name not in settings] == []


def test_the_deck_and_the_plan_name_tools_that_exist():
    slide = (ROOT / "deck" / "project" / "slides" / "mcp.html").read_text(encoding="utf-8")
    listed = [name for block in re.findall(r'<p class="tool"[^>]*>(.*?)</p>', slide) for name in block.split("<br>")]
    assert len(listed) > 15 and set(listed) <= tools()
    plan = (SYNTHESIS / "build-plan.md").read_text(encoding="utf-8")
    (tasks,), (pictures,) = (re.findall(rf"^{step}\. .*$", plan, re.M) for step in (20, 21))
    named = set(re.findall(r"`((?:system|render|job)_[a-z]+)`", tasks + pictures))
    assert {"system_sleep", "render_field", "render_views"} <= named <= tools()


def test_pictures_are_drawn_as_the_plan_says():
    """VTK's own modules draw, PyVista only converts a mesh, and no browser takes part: item 12 of the plan and the note in review 06."""
    imports = {word: {file for file, text in SOURCES.items() if re.search(rf"^\s*(?:import|from) {word}\b", text, re.M)}
               for word in ("pyvista", "playwright", "vtkmodules")}
    assert imports["pyvista"] == {"src/fea/viz/grid.py"} and imports["playwright"] == set()
    assert {"src/fea/viz/render.py", "src/fea/viz/faces.py"} <= imports["vtkmodules"]
    for file in (SYNTHESIS / "build-plan.md", ROOT / "research" / "review" / "review-06-visualization-ui.md"):
        text = file.read_text(encoding="utf-8")
        assert "VTK's own modules" in text and "viz/grid.py" in text and "Playwright is" in text


def test_the_status_says_that_the_volume_rule_is_built_and_names_files_that_exist():
    status = (SYNTHESIS / "build-status.md").read_text(encoding="utf-8")
    named = re.findall(r"`((?:src|tests)/[\w/.]+\.py)`", status)
    assert "tests/geometry/test_healing_volume.py" in named and [file for file in named if not (ROOT / file).is_file()] == []
    from fea.geometry.heal import VOLUME_CHANGE_NEEDS_APPROVAL_REL

    (rule,) = re.findall(r"- The gate cannot tell a valid but different solid\.(.*?)\n- ", status, re.S)
    assert VOLUME_CHANGE_NEEDS_APPROVAL_REL == 0.01 and "`VOLUME_CHANGE_NEEDS_APPROVAL_REL`" in rule and "always waits for an OK" in " ".join(rule.split())
    assert "Not done" not in rule
