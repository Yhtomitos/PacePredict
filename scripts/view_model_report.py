"""Serve model reports and training-only parameter searches on localhost."""

import argparse
import html
import json
import math
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_REPORT = ROOT / "artifacts/model-comparison-report/result.json"


def render_report(path: Path) -> str:
    """Read aggregate RMSE values and render an accessible local bar chart."""
    report = json.loads(path.read_text(encoding="utf-8"))
    metrics = report.get("validation", {}).get("selected") or report.get(
        "testing_metrics"
    )
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Report must contain nonempty testing_metrics")
    rows = []
    for model, values in metrics.items():
        rmse = values.get("rmse_min_per_mile")
        if isinstance(rmse, bool) or not isinstance(rmse, (int, float)):
            raise ValueError("Each model must have a numeric RMSE")
        if not math.isfinite(rmse) or rmse < 0:
            raise ValueError("RMSE must be finite and nonnegative")
        rows.append((html.escape(str(model)), rmse))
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
    return f'''<!doctype html><html lang="en">
                    <meta charset="utf-8">
                    <meta name="viewport"
                          content="width=device-width, initial-scale=1">
                    <title>PacePredict — Model Report</title>
                    <style>
                        body
                        {{  
                            font:16px system-ui,sans-serif;
                            background:black;
                            color:#d4d2cf;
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
                            fill:#d4d2cf
                        }}
                        table
                        {{
                            border-collapse:collapse;
                            width:100%
                        }} th,td {{
                            text-align:left;
                            padding:12px;
                            border-bottom:1px solid #dbe2ea
                        }} small {{ color:#d4d2cf }}
                    </style>
                    <main>
                        <h1>Model Comparison</h1>
                        <p>Selected candidates: validation results.<br>
                        Lower RMSE is better.</p>
                        <small>Report: {html.escape(path.name)} · Local,
                        Read-Only</small>
                        <section>
                            <h2>Selected Candidates by Lowest RSME</h2>
                            <div class="chart">
                                <svg viewBox="0 0 760 {height}" role="img"
                                     aria-labelledby="chart-title">
                                    <title id="chart-title">RMSE (min/mile) by
                                    model</title>
                                    <text x="10" y="18">Model</text>
                                    {"".join(bars)}
                                    <line x1="240" y1="25" x2="240"
                                          y2="{height - 55}" stroke="#d4d2cf"/>
                                    <text x="430" y="{height - 30}">
                                    RMSE (min/mile)</text>
                                </svg>
                            </div>
                            <table id="model-results">
                                <thead>
                                    <tr>
                                        <th>model</th>
                                        <th>Validation RMSE (min/mile)</th>
                                    </tr>
                                </thead>
                                <tbody>{"".join(table)}</tbody>
                            </table>
                        </section>
                        <p>Exploratory results on a previously inspected
                        testing partition. Runners (not workouts) may overlap
                        between training and testing. Differences alone do not
                        establish statistical significance.</p>
                    </main>
                </html>'''


def default_config():
    """Return independent model search grids for dashboard inputs."""
    return {
        "dummy_mean": {},
        "knn": {"neighbours": [15, 25, 50]},
        "gmm_context_tree": {"components": [2, 4], "tree_grid": [[10, 50]]},
    }


def report_config(report):
    """Seed editable grids from latest saved search or selected settings."""
    config = default_config()
    validation = report.get("validation", {})
    requested = validation.get("search_config") or {}
    selected = validation.get("selected") or {}
    for name in config:
        if name in requested:
            options = dict(requested[name])
            if name == "knn":
                key = (
                    "neighbours"
                    if "neighbours" in config[name]
                    else "neighbors"
                )
                values = options.pop("neighbors", options.get("neighbours"))
                if values is not None:
                    options[key] = values
            config[name] = options
        elif name == "dummy_mean":
            config[name] = {}
        elif name in selected:
            settings = selected[name]
            if name == "knn":
                key = next(iter(config[name]))
                value = settings.get("neighbors", settings.get("neighbours"))
                if value is not None:
                    config[name] = {key: [value]}
            else:
                config[name] = {
                    "tree_grid": [
                        [
                            settings.get("max_depth"),
                            settings["min_samples_leaf"],
                        ]
                    ]
                }
                if "components" in settings:
                    config[name]["components"] = [settings["components"]]
    return config


def validate_tree_grid(options):
    """Validate candidate depth and leaf-size pairs independently."""
    for pair in options.get("tree_grid", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Tree grids require [depth, leaf] pairs")
        depth, leaf = pair
        if depth is not None and (
            type(depth) is not int or not 1 <= depth <= 50
        ):
            raise ValueError("Depth must be null or 1 to 50")
        if type(leaf) is not int or not 1 <= leaf <= 10000:
            raise ValueError("Leaf size must be 1 to 10000")
    if "tree_grid" in options and not 1 <= len(options["tree_grid"]) <= 10:
        raise ValueError("Use 1 to 10 tree candidates")


def validate_config(config):
    """Reject invalid or excessively large dashboard parameter searches."""
    if set(config) - {"knn", "dummy_mean", "gmm_context_tree"}:
        raise ValueError("Unknown model name")
    for name, options in config.items():
        if name == "dummy_mean":
            if options != {}:
                raise ValueError("dummy_mean has no tunable parameters")
            continue
        allowed = (
            {"neighbours"} if name == "knn" else {"tree_grid", "components"}
        )
        if not isinstance(options, dict) or set(options) - allowed:
            raise ValueError("Unknown parameter")
        for key in ("neighbours", "components"):
            if key in options:
                values = options[key]
                if not isinstance(values, list) or not 1 <= len(values) <= 10:
                    raise ValueError("Use 1 to 10 candidates")
                if any(
                    type(v) is not int or not 1 <= v <= 100 for v in values
                ):
                    raise ValueError(
                        "Candidates must be integers from 1 to 100"
                    )
        validate_tree_grid(options)


def make_get_handler(page_content, args, state):
    """Build read-only report and status responses."""

    def do_GET(self):
        if self.path.split("?", 1)[0] in {
            "/pace-comparison.png",
            "/pace-comparison.html",
        }:
            filename = self.path.split("?", 1)[0].lstrip("/")
            plot_path = args.report.parent / filename
            if not plot_path.is_file():
                self.send_error(404, "Run the comparison to generate the plot")
                return
            payload = plot_path.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8"
                if filename.endswith(".html")
                else "image/png",
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/report.json":
            try:
                payload = args.report.read_bytes()
                json.loads(payload)
            except (OSError, ValueError):
                self.send_error(503, "Report unavailable")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/revision":
            payload = json.dumps(
                {
                    "running": state["running"],
                    "message": state["message"],
                    "revision": f"{args.report.stat().st_mtime_ns}:"
                    f"{state['running']}",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path not in {"/", "/index.html"}:
            self.send_error(404)
            return
        page = page_content()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    return do_GET


def create_handler(page_content, args, state, lock, run_search, token):
    """Build local report and tuning HTTP routes for the active dashboard."""

    class Handler(BaseHTTPRequestHandler):
        do_GET = make_get_handler(page_content, args, state)

        def do_POST(self):
            if self.path != "/tune":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                self.send_error(400)
                return
            form = parse_qs(self.rfile.read(size).decode("utf-8"))
            if form.get("token") != [token]:
                self.send_error(403)
                return
            try:
                config = {
                    name: (
                        {}
                        if name in {"dummy_mean", "dummy_model"}
                        else json.loads(form[name][0])
                    )
                    for name in default_config()
                }
                validate_config(config)
            except (ValueError, KeyError, TypeError) as error:
                self.send_error(400, str(error))
                return
            with lock:
                if state["running"]:
                    self.send_error(409, "A search is already running")
                    return
                state.update(
                    running=True, message="Search running; refresh for results"
                )
                threading.Thread(
                    target=run_search, args=(config,), daemon=True
                ).start()
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

    return Handler


def main() -> None:
    """Serve the report on loopback; Ctrl+C stops the viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    token = secrets.token_urlsafe(32)
    state = {"running": False, "message": "Ready"}
    lock = threading.Lock()

    def run_search(config):
        try:
            from scripts.compare_models import compare
            from scripts.models.knn_data_validation import DEFAULT_TRAINING

            compare(
                DEFAULT_TRAINING,
                ROOT
                / "training-data/model-training/testing"
                / "testing-workouts.json.gz",
                args.report.parent,
                config=config,
            )
            state["message"] = "Search completed; results updated"
        except Exception as error:
            state["message"] = f"Search failed: {error}"
        finally:
            state["running"] = False

    def page_content():
        page = render_report(args.report)
        report = json.loads(args.report.read_text(encoding="utf-8"))
        fields = []
        descriptions = {
            "knn": "neighbours: number of similar training workouts used to "
            "estimate pace. Number resulting in lowest validation RMSE "
            "is selected.",
            "gmm_context_tree": "components: candidate numbers of Gaussian "
            "context groups. tree_grid uses [maximum depth, minimum samples "
            "per leaf]; null depth is unlimited. The tree receives only GMM "
            "membership probabilities.",
        }
        for model, options in report_config(report).items():
            if model in {"dummy_mean", "dummy_model"}:
                continue
            fields.append(
                f'<p><label>{model}<br><textarea name="{model}" '
                f'rows="4" cols="65">'
                f"{html.escape(json.dumps(options))}</textarea></label>"
                f"<br><small>{html.escape(descriptions[model])}</small></p>"
            )
        details = html.escape(
            json.dumps(
                {
                    "requested_search": report.get("validation", {}).get(
                        "search_config"
                    ),
                    "selected": report.get("validation", {}).get("selected"),
                    "protocol": report.get("protocol"),
                },
                indent=2,
            )
        )
        disabled = "disabled" if state["running"] else ""
        controls = (
            "<section><h2>Tune Models Parameters</h2>"
            "<p>Lists contain candidate values to try. "
            "Lower validation RMSE selects the configuration. "
            "Testing errors are not used for selection. "
            "Refresh for progress.</p>"
            f'<p role="status">{html.escape(state["message"])}</p>'
            '<form method="post" action="/tune">'
            f'<input type="hidden" name="token" value="{token}">'
            + "".join(fields)
            + f"<button {disabled}>Run Models On Set Configurations</button>"
            + "</form></section>"
            + "<section><h2>Configuration Details</h2>"
            + "<pre id='configuration-details'>"
            + details
            + "</pre></section>"
        )
        polling = """<script>
document.querySelector('form').addEventListener('submit', () => {
  sessionStorage.setItem('awaiting-model-run', 'true');
});
let updateInProgress = false;
async function updateChart() {
  if (updateInProgress) return;
  updateInProgress = true;
  try {
    const response = await fetch('/report.json', {cache: 'no-store'});
    if (!response.ok) throw new Error('Report unavailable');
    const report = await response.json();
    const paceImage = document.getElementById('pace-comparison');

    const statusResponse = await fetch('/revision', {cache: 'no-store'});
    const runStatus = await statusResponse.json();
    document.querySelector('[role="status"]').textContent = runStatus.message;
    document.querySelector('button').disabled = runStatus.running;
    if (sessionStorage.getItem('awaiting-model-run') && !runStatus.running) {
      sessionStorage.removeItem('awaiting-model-run');
      window.location.reload();
      return;
    }
    const entries = Object.entries(
      report.validation?.selected ?? report.testing_metrics);
    const configuration = {
      requested_search: report.validation?.search_config ?? null,
      selection_metric: report.validation?.selection_metric ??
        "Not recorded (historical run)",
      selected: report.validation?.selected ?? null,
      protocol: report.protocol ?? null
    };
    if (!entries.every(([, values]) =>
        Number.isFinite(values.rmse_min_per_mile))) {
      throw new Error('Invalid report metrics');
    }
    const maximum = Math.max(
      ...entries.map(([, v]) => v.rmse_min_per_mile), 1);
    const svg = document.querySelector('svg');
    const ns = 'http://www.w3.org/2000/svg';
    const height = 100 + entries.length * 65;
    svg.replaceChildren();
    svg.setAttribute('viewBox', `0 0 760 ${height}`);
    svg.setAttribute('aria-label', 'RMSE (min/mile) by model');
    function element(tag, attributes, text) {
      const node = document.createElementNS(ns, tag);
      Object.entries(attributes).forEach(([k, v]) => node.setAttribute(k, v));
      if (text !== undefined) node.textContent = text;
      svg.appendChild(node);
    }
    element('text', {x: 10, y: 18}, 'model');
    const tbody = document.querySelector('table tbody');
    tbody.replaceChildren();
    entries.forEach(([name, values], i) => {
      const value = values.rmse_min_per_mile;
      const y = 35 + i * 65;
      const width = value / maximum * 380;
      element('text', {x: 225, y: y + 21, 'text-anchor': 'end'}, name);
      element('rect', {x: 240, y, width, height: 32, rx: 4, fill: '#ff4800'});
      element('text', {x: 250 + width, y: y + 21}, value.toFixed(4));
      const row = document.createElement('tr');
      [name, value.toFixed(4)].forEach(value => {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.appendChild(cell);
      });
      tbody.appendChild(row);
    });
    element('text', {x: 430, y: height - 8}, 'RMSE (min/mile)');
    document.getElementById('configuration-details').textContent =
      JSON.stringify(configuration, null, 2);
  } catch (error) {
    document.querySelector('[role="status"]').textContent =
      'Latest report unavailable; showing last successfully loaded results.';
  } finally {
    updateInProgress = false;
  }
}
updateChart();
setInterval(updateChart, 5000);
</script>"""
        graph = (
            (
                "<section><h2>Actual and predicted pace by distance</h2>"
                "<p>Testing workouts sorted by distance. Lines connect "
                "separate workouts; no smoothing is applied.</p>"
                '<iframe id="pace-comparison" src="/pace-comparison.html" '
                'style="width:100%;height:560px;border:0" '
                'title="Interactive actual and predicted pace"></iframe>'
                "</section>"
            )
            if (args.report.parent / "pace-comparison.png").is_file()
            else (
                "<section><h2>Pace comparison</h2><p>Run models to generate "
                "the four-line pace graph.</p></section>"
            )
        )
        return page.replace(
            "</main>", graph + controls + polling + "</main>"
        ).encode("utf-8")

    Handler = create_handler(
        page_content, args, state, lock, run_search, token
    )

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"Model Report Dashboard Viewer: http://127.0.0.1:{args.port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
