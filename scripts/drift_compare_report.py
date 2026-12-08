"""Render a Behavioral Drift comparison report from saved runs — no replaying.

Each `--run LABEL SUMMARY_CSV REPORT_HTML` names a drift run's tidy panel and the
single-run report whose provenance header is reused. Human reference columns come
from whichever run carries them. See `tichu_eval.drift_report.render_comparison`.

  py -3.15 -m scripts.drift_compare_report `
    --run "v7 champion iter-15360" <dir>/summary.csv <dir>/report_v7.html `
    --run "v8 champion iter-12160" <dir>/v8_summary.csv <run dir>/report.html `
    --title "..." --out <dir>/report.html
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import pandas as pd

from tichu_eval.drift_report import DriftRun, render_comparison


def _provenance(report: Path) -> dict:
    if not report.is_file():
        return {}
    head = report.read_text(encoding="utf-8").split("</dl>")[0]
    return {html.unescape(k): html.unescape(v)
            for k, v in re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", head)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", required=True,
                    metavar=("LABEL", "SUMMARY_CSV", "REPORT_HTML"))
    ap.add_argument("--title", default="Behavioral Drift")
    ap.add_argument("--note", default="", help="HTML inserted under the title")
    ap.add_argument("--note-file", help="read --note from this file")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    note = Path(args.note_file).read_text(encoding="utf-8") if args.note_file else args.note
    runs = [DriftRun(label, pd.read_csv(csv), _provenance(Path(report)))
            for label, csv, report in args.run]
    Path(args.out).write_text(render_comparison(runs, title=args.title, note=note), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
