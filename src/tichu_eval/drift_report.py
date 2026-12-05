"""Behavioral Drift Benchmark — the HTML report.

Rendered purely from the tidy panel (`drift_metrics.summarise`), so the CSV stays
the source of truth and a report can be rebuilt from it at any time. Layout:

* a provenance header (Checkpoints, Pool, deal count, git SHA) and the standing
  caveats — descriptive not causal, Synthetic Games valid only for score-blind nets;
* the **Drift Summary**: every Δ that survives Benjamini–Hochberg, largest
  |Δ| / SE first — where the Subject moved furthest from its BC;
* one section per Decision family, one table per metric, one row per cell:
  Exposure (conditional metrics only) and the Conditional Rate for BC and
  Subject, the paired Δ with its 95% CI, and a paired bar for eyeballing.

`render_comparison` puts several Subject-vs-BC runs side by side (say the v7 and
v8 champions, each against its own BC): one provenance block and one Drift
Summary per run, and per-metric tables with a column group per run. The runs
share no pairing and no BH family — each Δ is read within its own run.

Self-contained (inline CSS, no scripts) so it opens from disk anywhere.
"""

from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field

import pandas as pd

from tichu_eval.drift_metrics import METRICS

# Cells whose value is a mean (points, rounds, bombs), not a proportion.
_MEAN_METRICS = {"round_points", "call_bonus", "bombs_per_round"}
_MEAN_GAME_CELLS = {"rounds_per_game", "margin"}
_GAME_DESCRIPTION = ("Synthetic Games (Round results chained to 1000): rounds per Game, "
                     "Subject win rate, final margin.")


_AGENT_ARMS = ("bc", "subject", "delta")


def render_report(panel: pd.DataFrame, provenance: dict, title: str = "Behavioral Drift") -> str:
    catalogue = {m.name: m for m in METRICS}
    refs = [a for a in dict.fromkeys(panel.arm) if a not in _AGENT_ARMS]
    sections = []
    for family, fam in panel.groupby("family", sort=True):
        blocks = [_metric_block(name, fam[fam.metric == name], catalogue.get(name), refs)
                  for name in dict.fromkeys(fam[fam.arm.isin(_AGENT_ARMS)].metric)]
        sections.append(f'<section class="family"><h2>{_e(family)}</h2>{"".join(blocks)}</section>')
    return _PAGE.format(
        title=_e(title),
        css=_CSS,
        provenance="".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in provenance.items()),
        summary=_summary(panel, refs),
        sections="".join(sections),
        reference_note=_REFERENCE_NOTE if refs else "",
    )


# --- Drift Summary -------------------------------------------------------------

def _summary(panel: pd.DataFrame, refs: list[str]) -> str:
    d = panel[(panel.arm == "delta") & panel.bh_survives.astype(bool)].copy()
    if d.empty:
        body = '<p class="muted">No Δ survives Benjamini–Hochberg at 5%.</p>'
    else:
        se = (d.rate_hi - d.rate_lo) / 3.92
        d["z"] = (d.rate.abs() / se.where(se > 0)).fillna(math.inf)
        d = d.sort_values("z", ascending=False)
        rows = []
        for r in d.itertuples():
            bc, subj = (_arm_value(panel, r.metric, r.cell, a) for a in ("bc", "subject"))
            mean = _is_mean(r.metric, r.cell)
            ref_tds = "".join(f"<td class=num>{_fmt(_arm_value(panel, r.metric, r.cell, a), mean)}</td>"
                              for a in refs)
            rows.append(
                f"<tr><td><a href=\"#m-{_e(r.metric)}\">{_e(r.metric)}</a></td><td>{_e(r.cell)}</td>"
                f"{ref_tds}<td class=num>{_fmt(bc, mean)}</td><td class=num>{_fmt(subj, mean)}</td>"
                f"<td class=num>{_delta(r.rate, r.rate_lo, r.rate_hi, mean)}</td>"
                f"<td class=num>{_z(r.z)}</td></tr>")
        body = ("<table><thead><tr><th>Metric</th><th>Cell</th>"
                + "".join(f"<th class=num>{_e(a)}</th>" for a in refs)
                + "<th class=num>BC</th><th class=num>Subject</th>"
                "<th class=num>Δ [95% CI]</th><th class=num>|Δ|/SE</th></tr></thead><tbody>"
                + "".join(rows) + "</tbody></table>")
    return f'<section id="drift-summary"><h2>Drift Summary</h2>{body}</section>'


# --- Per-metric tables ---------------------------------------------------------

def _metric_block(name: str, rows: pd.DataFrame, m, refs: list[str]) -> str:
    description = m.description if m is not None else _GAME_DESCRIPTION
    agent = rows[rows.arm.isin(_AGENT_ARMS)]
    conditional = bool(agent.conditional.iloc[0])
    head = ["Cell"]
    if conditional:
        head += ["Exposure BC", "Exposure Subject", "Δ Exposure"]
    head += [*refs, "BC", "Subject", "Δ [95% CI]", ""]
    body = []
    for cell in dict.fromkeys(agent.cell):
        c = rows[rows.cell == cell].set_index("arm")
        bc, subj, d = c.loc["bc"], c.loc["subject"], c.loc["delta"]
        mean = _is_mean(name, cell)
        tds = [f"<td>{_e(cell)}{' <span class=star title=\"survives BH\">★</span>' if d.bh_survives else ''}</td>"]
        if conditional:
            tds += [f"<td class=num>{_num(bc.exposure)}</td>", f"<td class=num>{_num(subj.exposure)}</td>",
                    f"<td class=num>{_delta(d.exposure, d.exposure_lo, d.exposure_hi, True)}</td>"]
        tds += [_ref_td(c.loc[a] if a in c.index else None, mean) for a in refs]
        if bool(d.suppressed):
            tds += ['<td class="muted" colspan=4>n too small</td>']
        else:
            tds += [f"<td class=num>{_fmt(bc.rate, mean)}</td>", f"<td class=num>{_fmt(subj.rate, mean)}</td>",
                    f"<td class=num>{_delta(d.rate, d.rate_lo, d.rate_hi, mean)}</td>",
                    f"<td>{'' if mean else _bars(bc.rate, subj.rate)}</td>"]
        body.append("<tr>" + "".join(tds) + "</tr>")
    # Label column left; every value column right-aligned like its numbers (the
    # trailing bar column carries no header and no numbers).
    ths = "".join(f"<th{' class=num' if i and h else ''}>{_e(h)}</th>" for i, h in enumerate(head))
    table = ("<table><thead><tr>" + ths + "</tr></thead><tbody>"
             + "".join(body) + "</tbody></table>")
    return (f'<article class="metric" id="m-{_e(name)}"><h3>{_e(name)}</h3>'
            f'<p class="muted">{_e(description)}</p>{table}</article>')


# --- Comparison report ---------------------------------------------------------

@dataclass(frozen=True)
class DriftRun:
    """One Subject-vs-BC run of a comparison report: its tidy panel (human
    reference arms, if any, ride along) and its provenance."""
    label: str
    panel: pd.DataFrame
    provenance: dict = field(default_factory=dict)


def render_comparison(runs: list[DriftRun], title: str = "Behavioral Drift",
                      note: str = "") -> str:
    """Several runs side by side. Human columns come from whichever run carries
    them (first wins); a cell a run lacks reads "–" in that run's columns."""
    catalogue = {m.name: m for m in METRICS}
    refs, ref_rows = [], []
    for run in runs:
        for a in dict.fromkeys(run.panel.arm):
            if a not in _AGENT_ARMS and a not in refs:
                refs.append(a)
                ref_rows.append(run.panel[run.panel.arm == a])
    agent = [r.panel[r.panel.arm.isin(_AGENT_ARMS)] for r in runs]
    every = pd.concat(agent, ignore_index=True)
    refs_panel = pd.concat(ref_rows, ignore_index=True) if ref_rows else every.iloc[:0]
    sections = []
    for family in sorted(set(every.family)):
        fam = every[every.family == family]
        blocks = [_comparison_block(name, runs, agent, refs_panel, refs, catalogue.get(name))
                  for name in dict.fromkeys(fam.metric)]
        sections.append(f'<section class="family"><h2>{_e(family)}</h2>{"".join(blocks)}</section>')
    provenance = "".join(
        f'<h3>{_e(r.label)}</h3><dl>'
        + "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in r.provenance.items()) + "</dl>"
        for r in runs)
    summaries = "".join(_comparison_summary(i, runs, agent, refs_panel, refs) for i in range(len(runs)))
    return _COMPARE_PAGE.format(
        title=_e(title), css=_CSS + _COMPARE_CSS, provenance=provenance, note=note,
        reference_note=_REFERENCE_NOTE if refs else "", summary=summaries, sections="".join(sections))


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def _cell_rows(panel: pd.DataFrame, metric: str, cell: str) -> pd.DataFrame:
    return panel[(panel.metric == metric) & (panel.cell == cell)].set_index("arm")


def _comparison_summary(i, runs, agent, refs_panel, refs) -> str:
    run, panel = runs[i], agent[i]
    d = panel[(panel.arm == "delta") & panel.bh_survives.astype(bool)].copy()
    others = [j for j in range(len(runs)) if j != i]
    if d.empty:
        body = '<p class="muted">No Δ survives Benjamini–Hochberg at 5%.</p>'
    else:
        se = (d.rate_hi - d.rate_lo) / 3.92
        d["z"] = (d.rate.abs() / se.where(se > 0)).fillna(math.inf)
        d = d.sort_values("z", ascending=False)
        rows = []
        for r in d.itertuples():
            mean = _is_mean(r.metric, r.cell)
            ref_tds = "".join(f"<td class=num>{_fmt(_arm_value(refs_panel, r.metric, r.cell, a), mean)}</td>"
                              for a in refs)
            bc, subj = (_arm_value(panel, r.metric, r.cell, a) for a in ("bc", "subject"))
            other_tds = "".join(f"<td class=num>{_other_delta(agent[j], r.metric, r.cell, mean)}</td>"
                                for j in others)
            rows.append(
                f"<tr><td><a href=\"#m-{_e(r.metric)}\">{_e(r.metric)}</a></td><td>{_e(r.cell)}</td>"
                f"{ref_tds}<td class=num>{_fmt(bc, mean)}</td><td class=num>{_fmt(subj, mean)}</td>"
                f"<td class=num>{_delta(r.rate, r.rate_lo, r.rate_hi, mean)}</td>"
                f"<td class=num>{_z(r.z)}</td>{other_tds}</tr>")
        body = ("<table><thead><tr><th>Metric</th><th>Cell</th>"
                + "".join(f"<th class=num>{_e(a)}</th>" for a in refs)
                + "<th class=num>BC</th><th class=num>Subject</th>"
                "<th class=num>Δ [95% CI]</th><th class=num>|Δ|/SE</th>"
                + "".join(f"<th class=num>Δ {_e(runs[j].label)}</th>" for j in others)
                + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    return (f'<section id="drift-summary-{_slug(run.label)}"><h2>Drift Summary — {_e(run.label)}</h2>'
            f'<div class="scroll">{body}</div></section>')


def _other_delta(panel, metric, cell, mean) -> str:
    c = _cell_rows(panel, metric, cell)
    if "delta" not in c.index or bool(c.loc["delta"].suppressed):
        return "–"
    d = c.loc["delta"]
    star = " <span class=star title=\"survives BH in its own run\">★</span>" if d.bh_survives else ""
    return _delta(d.rate, d.rate_lo, d.rate_hi, mean) + star


def _comparison_block(name, runs, agent, refs_panel, refs, m) -> str:
    description = m.description if m is not None else _GAME_DESCRIPTION
    per_run = [p[p.metric == name] for p in agent]
    present = next(p for p in per_run if len(p))
    conditional = bool(present.conditional.iloc[0])
    run_cols = (["Exposure BC", "Exposure Subject", "Δ Exposure"] if conditional else []) \
        + ["BC", "Subject", "Δ [95% CI]", ""]
    group = ('<tr><th></th>' + (f'<th class="grp" colspan={len(refs)}>humans (BSW reference)</th>' if refs else "")
             + "".join(f'<th class="grp" colspan={len(run_cols)}>{_e(r.label)}</th>' for r in runs)
             + "</tr>")
    labels = ["Cell", *refs] + run_cols * len(runs)
    ths = "".join(f"<th{' class=num' if i and h else ''}>{_e(h)}</th>" for i, h in enumerate(labels))
    cells = dict.fromkeys(c for p in per_run for c in p.cell)
    body = []
    for cell in cells:
        mean = _is_mean(name, cell)
        tds = [f"<td>{_e(cell)}</td>"]
        rc = _cell_rows(refs_panel[refs_panel.metric == name], name, cell)
        tds += [_ref_td(rc.loc[a] if a in rc.index else None, mean) for a in refs]
        for p in per_run:
            c = _cell_rows(p, name, cell)
            tds += _run_tds(c, conditional, mean, len(run_cols))
        body.append("<tr>" + "".join(tds) + "</tr>")
    table = ("<table><thead>" + group + "<tr>" + ths + "</tr></thead><tbody>"
             + "".join(body) + "</tbody></table>")
    return (f'<article class="metric" id="m-{_e(name)}"><h3>{_e(name)}</h3>'
            f'<p class="muted">{_e(description)}</p>{table}</article>')


def _run_tds(c, conditional, mean, width) -> list[str]:
    if "delta" not in c.index:
        return ['<td class="num ref grp-start">–</td>'] + ['<td class="num ref">–</td>'] * (width - 2) + ["<td></td>"]
    bc, subj, d = c.loc["bc"], c.loc["subject"], c.loc["delta"]
    star = ' <span class=star title="survives BH">★</span>' if d.bh_survives else ""
    tds = []
    if conditional:
        tds += [f"<td class=num>{_num(bc.exposure)}</td>", f"<td class=num>{_num(subj.exposure)}</td>",
                f"<td class=num>{_delta(d.exposure, d.exposure_lo, d.exposure_hi, True)}</td>"]
    if bool(d.suppressed):
        tds += ['<td class="muted" colspan=4>n too small</td>']
    else:
        tds += [f"<td class=num>{_fmt(bc.rate, mean)}</td>", f"<td class=num>{_fmt(subj.rate, mean)}</td>",
                f"<td class=num>{_delta(d.rate, d.rate_lo, d.rate_hi, mean)}{star}</td>",
                f"<td>{'' if mean else _bars(bc.rate, subj.rate)}</td>"]
    tds[0] = tds[0].replace("<td", '<td data-g="1"', 1)
    return tds


_COMPARE_CSS = """
main{max-width:1880px}.scroll{overflow-x:auto}th,td{padding:4px 6px}.ci{font-size:11px}
th.grp{text-align:center;border-left:2px solid var(--line)}td[data-g],td.grp-start{border-left:2px solid var(--line)}
.metric tr>:first-child{position:sticky;left:0;background:var(--bg)}.metric thead tr>:first-child{background:var(--head)}
"""

_COMPARE_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style></head>
<body><main><h1>{title}</h1>{note}{provenance}
<p class="caveats">Fixed-Opponent design: in each run the Subject team and the BC team each face the same BC opponents
on the same deals; only Subject seats are measured. Rates are ratios of sums; CIs are deal-cluster bootstrap 95%; Δ is
paired within a run. ★ = the Δ survives Benjamini–Hochberg at 5% across its own run's panel. Runs are NOT paired with
each other: each Subject plays against its own BC. Descriptive, not causal. Synthetic Games are exact only for
score-blind Checkpoints.</p>{reference_note}
{summary}{sections}</main></body></html>"""


# --- Formatting ----------------------------------------------------------------

def _ref_td(row, mean: bool) -> str:
    """A reference (human) rate, its CI on hover; a dash when absent or suppressed."""
    if row is None or bool(row.suppressed) or math.isnan(row.rate):
        return '<td class="num ref">–</td>'
    ci = f"95% CI [{_fmt(row.rate_lo, mean)}, {_fmt(row.rate_hi, mean)}]"
    return f'<td class="num ref" title="{_e(ci)}">{_fmt(row.rate, mean)}</td>'


def _is_mean(metric: str, cell: str) -> bool:
    return metric in _MEAN_METRICS or (metric == "game" and cell in _MEAN_GAME_CELLS)


def _arm_value(panel, metric, cell, arm):
    r = panel[(panel.metric == metric) & (panel.cell == cell) & (panel.arm == arm)]
    return r.rate.iloc[0] if len(r) else math.nan


def _fmt(v, mean: bool) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:.2f}" if mean else f"{100 * v:.1f}%"


def _num(v) -> str:
    return "–" if v is None or math.isnan(v) else f"{v:.1f}"


def _delta(v, lo, hi, mean: bool) -> str:
    if v is None or math.isnan(v):
        return "–"
    if mean:
        return f"{v:+.2f} <span class=ci>[{lo:+.2f}, {hi:+.2f}]</span>"
    return f"{100 * v:+.1f}pt <span class=ci>[{100 * lo:+.1f}, {100 * hi:+.1f}]</span>"


def _z(z: float) -> str:
    return "∞" if math.isinf(z) else f"{z:.1f}"


def _bars(bc: float, subj: float) -> str:
    w = lambda v: 0 if math.isnan(v) else max(0.0, min(100.0, 100 * v))
    return (f'<div class=bars><span class="bar bc" style="width:{w(bc):.1f}%"></span>'
            f'<span class="bar subj" style="width:{w(subj):.1f}%"></span></div>')


def _e(v) -> str:
    return html.escape(str(v))


_CSS = """
:root{--bg:#fbfaf8;--fg:#1d1c1a;--muted:#6b6862;--line:#e4e1db;--bc:#9c978d;--subj:#c2643c;--head:#f2f0ec;--link:#9a4a26}
@media (prefers-color-scheme:dark){:root{--bg:#1c1b19;--fg:#ecebe7;--muted:#a19d95;--line:#35332f;--bc:#77736b;--subj:#e08a62;--head:#252420;--link:#eba27f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
main{max-width:1320px;margin:0 auto;padding:24px 16px 64px}h1{font-size:24px;margin:0 0 4px}
h2{font-size:18px;margin:36px 0 8px;padding-bottom:4px;border-bottom:1px solid var(--line)}h3{font-size:15px;margin:22px 0 2px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin:12px 0}dt{color:var(--muted)}dd{margin:0}
.caveats{color:var(--muted);font-size:13px}.muted{color:var(--muted);margin:2px 0 6px}
.metric{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{background:var(--head);font-weight:600;font-size:12px}td.num,th.num{text-align:right}
a{color:var(--link)}.ci{color:var(--muted);font-size:12px}
.star{color:var(--subj)}td.ref{color:var(--muted)}.bars{width:90px}.bar{display:block;height:5px;margin:2px 0;border-radius:2px}
.bar.bc{background:var(--bc)}.bar.subj{background:var(--subj)}
"""

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style></head>
<body><main><h1>{title}</h1><dl>{provenance}</dl>
<p class="caveats">Fixed-Opponent design: the Subject team and the BC team each face the same BC opponents on the same
deals; only Subject seats are measured. Rates are ratios of sums; CIs are deal-cluster bootstrap 95%; Δ is paired.
★ = the Δ survives Benjamini–Hochberg at 5% across the whole panel. Descriptive, not causal. Synthetic Games are exact
only for score-blind Checkpoints.</p>{reference_note}
{summary}{sections}</main></body></html>"""

_REFERENCE_NOTE = """<p class="caveats">Human columns are an unpaired reference from replayed BSW games (grey; 95% CI on
hover, bootstrapped by Game): different deals, human opponents, no Δ and no BH. Same Decision definitions as the agents,
except that out-of-turn Bomb interrupts are not logged, Trick share is unavailable, and humans see the game score.
Rounds per Game is the real Game length.</p>"""
