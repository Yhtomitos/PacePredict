"""Plot aligned testing predictions and actual pace against distance."""

import json
from pathlib import Path

import numpy as np


def plot_predictions(distance, actual, predictions, output: Path):
    """Save four lines sorted by distance, preserving workout alignment.

    Input: Raw testing miles, observed pace, three prediction arrays, PNG path.
    Output: Atomic PNG publication; no fitting or sampling of testing records.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    distance = np.asarray(distance)
    actual = np.asarray(actual)
    if set(predictions) != {"knn", "gmm_context_tree", "dummy_mean"}:
        raise ValueError("Expected KNN, GMM context tree and mean dummy")
    series = {"Actual pace": actual, **predictions}
    if not len(distance) or any(
        np.asarray(values).shape != distance.shape
        for values in series.values()
    ):
        raise ValueError("Plot arrays must be nonempty and aligned")
    order = np.argsort(distance, kind="stable")
    output.parent.mkdir(parents=True, exist_ok=True)
    interactive_plot(
        distance[order],
        {k: np.asarray(v)[order] for k, v in series.items()},
        output.with_suffix(".html"),
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, values in series.items():
        ax.plot(
            distance[order],
            np.asarray(values)[order],
            label=name,
            linewidth=1,
            alpha=0.8,
        )
    ax.set(
        xlabel="Distance (miles)",
        ylabel="Pace (min/mile)",
        title="Testing workouts: actual and predicted average pace",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    try:
        fig.savefig(temporary, format="png", dpi=150)
        temporary.replace(output)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)


def interactive_plot(distance, series, output):
    """Save a local canvas plot with hover, visibility, zoom and pan."""
    payload = json.dumps(
        {
            "x": distance.tolist(),
            "series": {k: np.asarray(v).tolist() for k, v in series.items()},
        }
    )
    page = """
        <!doctype html><html lang="en"><meta charset="utf-8">
            <title>Interactive pace comparison</title>
            <style>body{font:14px system-ui;margin:12px}
                canvas{width:100%;height:430px;touch-action:none}
                label{margin-right:15px}#hover{min-height:38px}
            </style>
            <button id="reset">Reset view</button>
            <br>
            <span>Wheel: zoom</span>
            <br>
            <span>Drag: pan</span>
            <div id="legend"></div>
            <canvas id="plot"></canvas>
            <div id="hover"></div>
            <script>
                const data=DATA, canvas=document.getElementById('plot');
                const ctx=canvas.getContext('2d');
                const colors=['#111827','#2563eb','#16a34a','#dc2626'];
                const names=Object.keys(data.series), visible=new Set(names);
                const full=[Math.min(...data.x),Math.max(...data.x)];
                let range=[...full], drag=null;
                names.forEach((name,i)=>{
                    const label=document.createElement('label');
                    const box=document.createElement('input');
                    box.type='checkbox';
                    box.checked=true;label.style.color=colors[i];
                    label.append(box,document.createTextNode(name));
                    box.onchange=()=>
                        {box.checked?visible.add(name):
                            visible.delete(name);draw()};
                    document.getElementById('legend').append(label);
                });
                function draw(){
                    canvas.width=canvas.clientWidth*devicePixelRatio;
                    canvas.height=430*devicePixelRatio;
                    ctx.scale(devicePixelRatio,devicePixelRatio);
                    const w=canvas.clientWidth,h=430;
                    ctx.clearRect(0,0,w,h);
                    const ys=names
                        .filter(n=>visible.has(n))
                        .flatMap(n=>data.series[n]);
                    const ymax=ys.reduce((a,b)=>Math.max(a,b),1);
                    const xmin=range[0], span=range[1]-xmin||1;
                    ctx.strokeStyle='#94a3b8';
                    ctx.strokeRect(55,20,w-80,h-75);
                    ctx.fillStyle='#111';
                    ctx.font='12px system-ui';
                    for(let i=0;i<=5;i++){
                        ctx.fillText((xmin+span*i/5)
                            .toFixed(1),55+(w-80)*i/5,h-36);
                        ctx.fillText((ymax*i/5)
                            .toFixed(1),5,h-55-(h-75)*i/5);
                    }
                    ctx.fillText('Distance (miles)',w/2,h-10);
                    ctx.fillText('Pace (min/mile)',55,13);
                    ctx.save();
                    ctx.beginPath();
                    ctx.rect(55,20,w-80,h-75);
                    ctx.clip();
                    names.forEach((name,i)=>
                        {if(!visible.has(name))return;
                    ctx.beginPath();
                    ctx.strokeStyle=colors[i];
                    data.x.forEach((x,j)=>
                        {const px=55+(x-xmin)/span*(w-80);
                    const py=h-55-data.series[name][j]/ymax*(h-75);
                    j?ctx.lineTo(px,py):ctx.moveTo(px,py)});ctx.stroke();
                    });ctx.restore();
                }
                canvas.onwheel=e=>
                    {e.preventDefault();
                    const f=e.deltaY>0?1.2:0.8;
                    const t=Math.max(0,
                        Math.min(1,(e.offsetX-55)
                            /(canvas.clientWidth-80)));
                    const center=range[0] 
                        + t*(range[1]-range[0]),
                        span=(range[1]-range[0])*f;
                    range=[center-t*span,center+(1-t)*span];draw()};
                canvas.onpointerdown=e=>
                    {drag={x:e.clientX,range:[...range]};
                    canvas.setPointerCapture(e.pointerId)};
                canvas.onpointerup=()=>drag=null;
                canvas.onpointermove=e=>{
                    if(drag){
                        const delta=(e.clientX-drag.x)
                            /(canvas.clientWidth-80)*
                        (drag.range[1]-drag.range[0]);
                        range=drag.range.map(v=>v-delta);draw()}
                    const x=range[0]+(e.offsetX-55)
                        /(canvas.clientWidth-80)*(range[1]-range[0]);
                    let j=0;data.x.forEach((v,i)=>
                        {if(Math.abs(v-x)<Math.abs(data.x[j]-x))j=i});
                    document.getElementById('hover').textContent=
                        'Distance: ' + data.x[j].toFixed(3) 
                            + ' miles | '+names.filter(n=>visible.has(n))
                        .map(n=>n + ': '
                            + data.series[n][j].toFixed(3)
                            + ' min/mile').join(' | ');
                };
                document.getElementById('reset').onclick=()=>
                    {range=[...full];draw()};
                window.onresize=draw;draw();
            </script>
        </html>""".replace("DATA", payload)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(page, encoding="utf-8")
    temporary.replace(output)
