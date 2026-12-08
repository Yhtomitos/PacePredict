"""Serve an aggregate model report on localhost without modifying it."""

import argparse
import html
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "artifacts/gmm-tree-power/result.json"


def render_report(path: Path) -> str:
    """Read aggregate MAE values and render an accessible local bar chart."""
    report = json.loads(path.read_text(encoding="utf-8"))
    metrics = report.get("testing_metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Report must contain nonempty testing_metrics")
    rows = []
    for model, values in metrics.items():
        mae = values.get("mae_min_per_mile")
        if isinstance(mae, bool) or not isinstance(mae, (int, float)):
            raise ValueError("Each model must have a numeric MAE")
        if not math.isfinite(mae) or mae < 0:
            raise ValueError("MAE must be finite and nonnegative")
        rows.append((html.escape(str(model)), mae))
    maximum = max(value for _, value in rows) or 1
    height = 100 + len(rows) * 65
    bars, table = [], []
    for i, (name, value) in enumerate(rows):
        y = 35 + i * 65
        width = value / maximum * 380
        bars.append(
            f'<text x="225" y="{y + 21}" text-anchor="end">{name}</text>'
            f'<rect x="240" y="{y}" width="{width}" height="32" '
            f'rx="4" fill="#ff4800"/>'
            f'<text x="{250 + width}" y="{y + 21}">{value:.4f}</text>'
        )
        table.append(f"<tr><td>{name}</td><td>{value:.4f}</td></tr>")
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
                    <meta name="viewport" content="width=device-width, initial-scale=1">
                    <title>PacePredict — model report</title>
                    <style>
                        body
                        {{  
                            font:16px system-ui,sans-serif;
                            background:black;
                            color:#white;
                            margin:0;
                            padding:32px
                        }}
                        main
                        {{  
                            max-width:960px;
                            margin:auto
                        }}
                        section
                        {{
                            background:#4c4c4c;
                            padding:24px;
                            border-radius:12px;
                            margin:24px 0
                        }}
                        h1{{ margin-bottom:8px }}
                        p{{ line-height:1.6 }}
                            .chart{{ overflow-x:auto }}
                        svg
                        {{
                            width:100%;
                            min-width:720px
                        }}
                        text
                        {{
                            font:14px system-ui;
                            fill:#white
                        }}
                        table
                        {{
                            border-collapse:collapse;
                            width:100%
                        }} th,td {{
                            text-align:left;
                            padding:12px;
                            border-bottom:1px solid #dbe2ea
                        }} small {{ color:#475569 }}
                    </style>
                    <main>
                        <h1>Model comparison</h1>
                        <p>Allocated Testing Results · Lower MAE is Better.</p>
                        <small>Report: {html.escape(path.name)} · Local, Read-Only</small>
                        <section>
                            <h2>Mean Absolute Error</h2>
                            <div class="chart">
                                <svg viewBox="0 0 760 {height}" role="img" aria-labelledby="chart-title">
                                    <title id="chart-title">MAE (min/mile) by model</title>
                                    <text x="10" y="18">Model</text>{"".join(bars)}
                                    <line x1="240" y1="25" x2="240" y2="{height - 55}" stroke="white"/>
                                    <text x="430" y="{height-30}">MAE (min/mile)</text>
                                </svg>
                            </div>
                            <table>
                                <thead>
                                    <tr>
                                        <th>model</th>
                                        <th>MAE (min/mile)</th>
                                    </tr>
                                </thead>
                                <tbody>{"".join(table)}</tbody>
                            </table>
                        </section>
                        <p>Exploratory results on a previously inspected testing partition. 
                        Runners may overlap between training and testing. Differences alone do not
                        establish statistical significance.</p>
                    </main>
                </html>'''


def main() -> None:
    """Serve the report on loopback; Ctrl+C stops the viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    page = render_report(args.report).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in {"/", "/index.html"}:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Read-only report viewer: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
