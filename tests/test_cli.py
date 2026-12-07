from retiresim.cli import main
from retiresim.presets import PRESETS, plan_to_json


def test_cli_preset(capsys):
    assert main(["--preset", "Just retired", "--paths", "300"]) == 0
    out = capsys.readouterr().out
    assert "Chance the money lasts" in out


def test_cli_scenario_file_and_csv(tmp_path, capsys):
    f = tmp_path / "p.json"
    f.write_text(plan_to_json(PRESETS["Pension and savings"]))
    csv = tmp_path / "y.csv"
    assert main([str(f), "--paths", "300", "--csv", str(csv)]) == 0
    assert csv.read_text().startswith("year,")


def test_cli_bad_file(tmp_path, capsys):
    f = tmp_path / "bad.json"
    f.write_text("nope")
    assert main([str(f)]) == 2
    assert "Error" in capsys.readouterr().err
