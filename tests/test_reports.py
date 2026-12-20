from pathlib import Path

from openpyxl import load_workbook

from rl_controlbench.evaluation.outputs import regenerate_outputs


def test_all_report_artifacts_exist(tiny_run_dir):
    expected = [
        "report.pdf", "report.xlsx", "report.tex", "report.html",
        "plots/comparison_nominal.png", "plots/comparison_nominal.pdf",
        "plots/pareto_nominal.png", "plots/trajectories_nominal.png",
    ]
    for relative in expected:
        path = tiny_run_dir / relative
        assert path.exists(), relative
        assert path.stat().st_size > 200, relative
    assert (tiny_run_dir / "report.pdf").read_bytes()[:4] == b"%PDF"
    png = tiny_run_dir / "plots" / "comparison_nominal.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_report_contents(tiny_run_dir):
    tex = (tiny_run_dir / "report.tex").read_text(encoding="utf-8")
    assert r"\begin{document}" in tex
    assert r"\begin{table}" in tex
    assert r"double\_integrator" in tex
    assert r"\includegraphics" in tex
    assert "tiny-test" in tex

    html = (tiny_run_dir / "report.html").read_text(encoding="utf-8")
    assert "RL-ControlBench Evaluation Report" in html
    assert "data:image/png;base64," in html
    assert "tiny-test" in html

    workbook = load_workbook(tiny_run_dir / "report.xlsx", read_only=True)
    assert {"Nominal summary", "Summary", "Episodes", "Conditions", "Manifest"}.issubset(
        workbook.sheetnames
    )
    nominal = workbook["Nominal summary"]
    headers = [cell.value for cell in next(nominal.iter_rows(min_row=1, max_row=1))]
    assert "Success" in headers and "RMSE" in headers
    workbook.close()


def test_regenerate_outputs_is_idempotent(tiny_run_dir):
    manifest = regenerate_outputs(tiny_run_dir)
    assert manifest["outputs"]["report_pdf"] == "report.pdf"
    assert manifest["outputs"]["report_xlsx"] == "report.xlsx"
    assert manifest["outputs"]["report_tex"] == "report.tex"
    assert manifest["outputs"]["report_html"] == "report.html"
    assert (tiny_run_dir / "report.pdf").read_bytes()[:4] == b"%PDF"
