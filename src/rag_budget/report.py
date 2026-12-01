"""Portable report; reads only measured outputs and never invents findings."""
import csv
import html
import json
from pathlib import Path


def build_report(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    esc = html.escape
    demo = manifest["dataset_kind"] == "synthetic_demo"
    heading = "Demonstration run — not research evidence" if demo else "Measured retrieval experiment"
    columns = [("model", "Embedding"), ("chunker", "Chunker"), ("policy", "Selection"),
               ("limit", "k / budget"), ("evidence_recall", "Evidence recall"),
               ("evidence_precision", "Evidence precision"), ("evidence_full", "Full evidence"),
               ("context_tokens", "Context tokens"), ("duplicate_fraction", "Duplicates"),
               ("query_embedding_ms", "Query encode ms"), ("search_ms", "Search ms")]
    table_rows = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row[key]
            if key in {"evidence_recall", "evidence_precision", "evidence_full", "duplicate_fraction"}:
                value = f"{float(value):.1%}"
            elif key in {"context_tokens", "query_embedding_ms", "search_ms"}:
                value = f"{float(value):.2f}"
            cells.append(f"<td>{esc(value)}</td>")
        table_rows.append(f'<tr data-policy="{esc(row["policy"])}">' + "".join(cells) + "</tr>")
    # Recall vs measured context use, with separate panels for each model.
    plots = []
    colors = ["#007f86", "#b54c1b", "#7352a5", "#b3265e", "#315eb0", "#628319", "#704f35"]
    chunkers = list(dict.fromkeys(r["chunker"] for r in rows))
    for model in dict.fromkeys(r["model"] for r in rows):
        subset = [r for r in rows if r["model"] == model]
        maximum = max(float(r["context_tokens"]) for r in subset) or 1
        dots = []
        for r in subset:
            x = 62 + 575 * float(r["context_tokens"]) / maximum
            y = 270 - 225 * float(r["evidence_recall"])
            color = colors[chunkers.index(r["chunker"]) % len(colors)]
            label = esc(f"{r['chunker']} · {r['policy']} {r['limit']}: recall {float(r['evidence_recall']):.3f}, context {float(r['context_tokens']):.1f}")
            shape = (f'<rect x="{x-5:.1f}" y="{y-5:.1f}" width="10" height="10" fill="{color}"><title>{label}</title></rect>'
                     if r["policy"] == "top_k" else
                     f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" fill-opacity="{1 if r["policy"] == "budget_prefix" else .35}"><title>{label}</title></circle>')
            dots.append(shape)
        grid = "".join(f'<line x1="62" y1="{270-225*t}" x2="650" y2="{270-225*t}" stroke="#e1e5e8"/><text x="25" y="{275-225*t}" font-size="12">{t:.1f}</text>' for t in (0, .25, .5, .75, 1))
        plots.append(f'<h3>{esc(model)}</h3><svg viewBox="0 0 700 330" role="img" aria-label="Evidence recall versus mean retrieved context tokens">{grid}<path d="M62 35 V270 H650" fill="none" stroke="#334155"/>{"".join(dots)}<text x="245" y="318" font-size="14">Mean context tokens (0 to {maximum:.0f})</text><text x="65" y="23" font-size="13">Evidence recall</text></svg>')
    legend = " ".join(f'<span style="color:{colors[i % len(colors)]}">● {esc(c)}</span>' for i, c in enumerate(chunkers))
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG Budget Lab — experiment report</title><style>
:root{{font-family:Segoe UI,Arial,sans-serif;color:#182b3b;background:#f6f7f8}}body{{max-width:1250px;margin:48px auto;padding:0 24px}}h1{{font-size:38px;letter-spacing:-1px}}h2{{margin-top:40px}}p{{line-height:1.65;max-width:950px}}.eyebrow{{color:#007f86;font-weight:700;letter-spacing:2px}}.notice{{border-left:4px solid #bc6a28;background:#fff1df;padding:14px 20px}}.scroll{{overflow:auto;background:white}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #e1e5e8;white-space:nowrap}}th{{background:#e7edef}}svg{{max-width:720px;background:white;width:100%}}select{{padding:8px;margin:12px}}a{{color:#007f86}}code{{background:#e7edef;padding:2px 5px}}.legend span{{margin-right:14px;display:inline-block}}footer{{margin:40px 0;color:#536674}}
</style><p class="eyebrow">PROMPT ENGINEERING / RAG BUDGET LAB</p>
<h1>Does the winner change when context is controlled?</h1>
<div class="notice"><strong>{heading}</strong><br>{esc(manifest['label_note'])}</div>
<p>{manifest['documents']} documents · {manifest['queries']} queries · Shared budget tokenizer: <code>{esc(manifest['budget_tokenizer'])}</code>.<br>
Compare chunking configurations within the same model and selection allowance. A change in relative performance between top-k and equal-budget retrieval is the question being tested.</p>
<h2>Evidence coverage and context use</h2><p>Squares: top-k. Solid circles: budget with prefix clipping. Faint circles: whole-chunk budget sensitivity. Hover over a point for its configuration. Color identifies the chunker.</p>
<div class="legend">{legend}</div>{''.join(plots)}
<h2>Measured results</h2><label>Selection protocol <select id="policy"><option value="all">All protocols</option><option>top_k</option><option>budget_prefix</option><option>budget_whole</option></select></label>
<div class="scroll"><table><thead><tr>{''.join('<th>'+label+'</th>' for _,label in columns)}</tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>
<h2>Interpretation boundaries</h2><p>Evidence metrics use unique source-token positions, so repeated overlapping text cannot increase recall. All repeated text still consumes the context budget. Alternative evidence annotations are evaluated as alternatives, not combined. Precision is relative to supplied annotations: unannotated valid evidence may be scored as irrelevant.</p>
<p>Budget-prefix preserves ranking and clips only the final chunk at a source-token boundary. Whole-chunk retrieval stops before the first non-fitting chunk and may underfill the allowance. Neither policy skips higher-ranked chunks to select lower-ranked ones. Token allowance is an upper bound; utilization can vary. Chunk sizes use shared lexical units; budget tokens use the tokenizer named above.</p>
<p>Latency excludes model downloads, generation and network calls. Index size is the saved JSON vector representation, not process RAM or an optimized vector-database footprint. Confidence intervals in the paired contrasts resample source-document clusters. Few documents limit the reliability of those intervals. This run does not establish causality for all RAG systems or evaluate generated answers.</p>
<h2>Reproducible outputs</h2><p><a href="summary.csv">Summary CSV</a> · <a href="per_query.csv">Per-query measurements</a> · <a href="paired_contrasts.csv">Paired contrasts and 95% bootstrap intervals</a> · <a href="protocol_effects.csv">Paired change in chunker differences across protocols</a> · <a href="manifest.json">Run configuration and provenance</a> · <a href="traces.json">Selected source offsets</a></p>
<footer>Dataset SHA-256: {esc(manifest['dataset_sha256'])}<br>Completed: {esc(manifest.get('finished_utc','unknown'))}</footer>
<script>document.getElementById('policy').addEventListener('change',function(){{document.querySelectorAll('tbody tr').forEach(r=>r.hidden=this.value!=='all'&&r.dataset.policy!==this.value)}})</script></html>'''
    (directory / "report.html").write_text(content, encoding="utf-8")
    return directory / "report.html"
