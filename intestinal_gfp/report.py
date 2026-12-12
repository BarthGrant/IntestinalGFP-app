"""One-page HTML report of a run: settings, warnings, a summary per condition and every
image's QC picture with its key numbers and flags.  It links to the QC PNGs in
images/, so keep it in the results folder."""

from __future__ import annotations

import datetime as _dt
import html
import os

import numpy as np

from . import __version__

CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1d1d1f;
     background:#fafafa}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #ddd;
   padding-bottom:4px}
.meta{color:#555}.flag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:12px;
      margin:2px 4px 2px 0;background:#eee}.warn{background:#fde8c8;color:#7a4300}
.bad{background:#f9d6d5;color:#8a1c17}.ok{background:#dcefe2;color:#1c5a33}
table{border-collapse:collapse;background:#fff}td,th{border:1px solid #ddd;padding:4px 9px;
      text-align:right}th{background:#f0f0f0}td:first-child,th:first-child{text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px}
.card img{width:100%;border-radius:4px}.card h3{font-size:14px;margin:0 0 6px}
.kv{font-size:12.5px;color:#333}.kv span{display:inline-block;margin-right:12px}
details{margin:6px 0}code{font-size:12px}
"""

KEY = [("gfp_mean_in", "signal mean in ROI", "{:.3g}"),
       ("n_puncta", "puncta", "{:d}"),
       ("puncta_per_100um2", "puncta / 100 µm²", "{:.3g}"),
       ("punctate_fraction_of_gfp", "punctate fraction", "{:.2f}"),
       ("roi_area_um2", "ROI µm²", "{:,.0f}"),
       ("residual_fraction_in_roi", "residual", "{:.3f}")]


def _fmt(v, f):
    try:
        if isinstance(v, float) and not np.isfinite(v):
            return "–"
        return f.format(int(v) if f.endswith("d}") else v)
    except Exception:
        return html.escape(str(v))


def _flags(r) -> list:
    out = []
    if r.get("residual_flag") == "HIGH":
        out.append(("high residual", "bad"))
    if r.get("unmix_mode") == "resampled":
        out.append((f"bands converted ({r.get('bands_used')} used)", "warn"))
    elif r.get("unmix_mode") == "shared":
        out.append((f"shared bands only ({r.get('bands_used')})", "warn"))
    if r.get("acquisition_mismatch"):
        out.append(("settings differ from reference", "warn"))
    if r.get("raw_saturated_px", 0) and r.get("raw_saturated_px", 0) > 0:
        out.append((f"{r['raw_saturated_px']} saturated px", "warn"))
    if r.get("threshold_mode") not in (None, "auto"):
        out.append((f"set {r.get('threshold_mode')}", ""))
    if r.get("puncta_method") == "classifier":
        out.append((f"classifier (cutoff {r.get('classifier_cutoff', 0):.2f})", ""))
    if r.get("outline_mode") == "drawn":
        out.append(("region drawn", ""))
    src = str(r.get("autofluor_source", ""))
    if src and not src.startswith("reference set"):
        out.append((f"AF from {src}", ""))
    return out


def write_report(outdir: str, rows: list, qc_paths: list, refset, params, skipped: list,
                 warnings: list) -> str:
    """Write ``report.html`` in ``outdir`` and return its path."""
    e = html.escape
    analysed = params.analysed_component or refset.signal_name
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>IntestinalGFP report"
             f"</title><style>{CSS}</style></head><body>",
             f"<h1>IntestinalGFP report</h1><div class='meta'>version {__version__} · "
             f"{_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} · {e(outdir)}</div>"]

    # settings
    parts.append("<h2>Settings</h2><table>")
    for k, v in [("reference set", f"{refset.name} ({', '.join(refset.component_names)})"),
                 ("analysed component", analysed),
                 ("autofluorescence from", params.af_source),
                 ("z-stacks", params.z_projection),
                 ("puncta threshold", f"median + {params.puncta_k_sigma} × robust SD"),
                 ("background subtraction", f"{params.background_radius_um:g} µm"
                  if params.background_radius_um else "off"),
                 ("reviewed by hand", "yes" if params.manual_thresholds else "no")]:
        parts.append(f"<tr><td>{e(k)}</td><td style='text-align:left'>{e(str(v))}</td></tr>")
    parts.append("</table><p class='meta'>Every setting is in run_settings.txt.</p>")

    # summary per condition
    conds = []
    for r in rows:
        c = r.get("condition") or "(ungrouped)"
        if c not in conds:
            conds.append(c)
    parts.append("<h2>Summary</h2><table><tr><th>condition</th><th>n</th>"
                 + "".join(f"<th>{e(lab)}<br><span class='meta'>median</span></th>"
                           for _, lab, _ in KEY) + "</tr>")
    for c in conds:
        rs = [r for r in rows if (r.get("condition") or "(ungrouped)") == c]
        cells = []
        for key, _, f in KEY:
            v = [float(r[key]) for r in rs if key in r and np.isfinite(float(r[key]))]
            cells.append(_fmt(float(np.median(v)) if v else float("nan"),
                              f.replace(":d}", ":.1f}")))
        parts.append(f"<tr><td>{e(c)}</td><td>{len(rs)}</td>"
                     + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    parts.append("</table><p class='meta'>Statistics: open the results in the Stats "
                 "window.</p>")

    # warnings and skipped
    if skipped:
        parts.append(f"<h2>Skipped ({len(skipped)})</h2><ul>")
        for f, why in skipped:
            parts.append(f"<li><b>{e(os.path.basename(str(f)))}</b>: {e(str(why))}</li>")
        parts.append("</ul>")
    if warnings:
        uniq = []
        for w in warnings:
            if w not in uniq:
                uniq.append(w)
        parts.append(f"<details><summary><b>Warnings ({len(uniq)})</b></summary><ul>"
                     + "".join(f"<li>{e(w)}</li>" for w in uniq[:400]) + "</ul></details>")

    # images
    parts.append(f"<h2>Images ({len(rows)})</h2><div class='grid'>")
    for r, qc in zip(rows, qc_paths):
        fl = "".join(f"<span class='flag {cls}'>{e(t)}</span>" for t, cls in _flags(r)) or \
            "<span class='flag ok'>no flags</span>"
        kv = "".join(f"<span>{e(lab)}: <b>{_fmt(r.get(key, float('nan')), f)}</b></span>"
                     for key, lab, f in KEY)
        img = (f"<a href='{e(os.path.relpath(qc, outdir))}'><img loading='lazy' "
               f"src='{e(os.path.relpath(qc, outdir))}'></a>" if qc and os.path.exists(qc)
               else "<p class='meta'>(no QC picture: switch on QC images to include one)</p>")
        parts.append(f"<div class='card'><h3>{e(str(r.get('file')))} "
                     f"<span class='meta'>{e(str(r.get('condition') or ''))}</span></h3>"
                     f"{img}<div>{fl}</div><div class='kv'>{kv}</div></div>")
    parts.append("</div></body></html>")
    p = os.path.join(outdir, "report.html")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return p
