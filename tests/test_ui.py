from retiresim.scenario import Plan
from retiresim.statistics import compute_extended
from retiresim.scenario import run_plan
from retiresim import ui


def test_grid_counts_failures():
    html, failed = ui.futures_grid(0.83)
    assert failed == 17 and html.count("class='x'") == 17 and html.count("<i") == 100


def test_grid_never_perfect_when_not_perfect():
    _, failed = ui.futures_grid(0.999)
    assert failed == 1
    assert ui.futures_grid(1.0)[1] == 0


def test_no_blank_lines_or_indent_in_html():
    for s in (ui.hero(0.8, 30, 5000), ui.stat_strip([("a", "b", "c")]), ui.brand(),
              ui.note("x"), ui.heading("t", "s")):
        assert "\n" not in s


def test_html_is_escaped():
    assert "<script>" not in ui.note("<script>alert(1)</script>")


def test_hero_labels():
    assert "Strong" in ui.hero(0.95, 30, 1000) and "At risk" in ui.hero(0.4, 30, 1000)


def test_key_numbers(history):
    plan = Plan(n_paths=300)
    stats = compute_extended(run_plan(plan, history))
    assert len(ui.key_numbers(stats, plan)) == 4


def test_css_has_selectors():
    assert "stSidebar" in ui.css() and "rs-hero" in ui.css()
