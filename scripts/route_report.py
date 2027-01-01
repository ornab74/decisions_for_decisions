"""Build the self-contained city comparison after the independent audit."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "routes/v2"
with (DATA / "comparison.csv").open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    for key in row.keys() - {"city", "set", "path"}:
        row[key] = float(row[key])
evaluation = json.loads((DATA / "evaluation.json").read_text())
payload = json.dumps(
    [rows, evaluation], allow_nan=False, separators=(",", ":")
).replace("<", r"\u003c")
page = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Route lab | 48 cities</title>
<style>
*{box-sizing:border-box}body{background:#eff0e9;color:#132925;font:16px/1.55 system-ui,sans-serif;margin:0}
main{width:min(1100px,93%);margin:40px auto}header,footer,.line,.controls{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
header{border-block:1px solid #314a43;padding:12px 0;font:600 13px monospace;letter-spacing:.09em}
h1,h2{font-family:Georgia,serif;font-weight:400;letter-spacing:-.04em;margin:.45em 0 .2em;line-height:1.08}
h1{font-size:clamp(40px,6vw,78px)}h2{font-size:36px}p{max-width:76ch;margin:.5em 0 1.4em}
.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:18px;margin:25px 0}
section,aside{background:#fffefa;padding:24px;border:1px solid #c5cec7;border-radius:8px}
aside{background:#11362f;color:white}aside p{font-size:14px}small,summary{font-size:14px}
.metric{font:clamp(46px,6vw,76px) Georgia;color:#b0f5bb;margin:0}
.dot{width:11px;display:inline-block;height:11px;border-radius:50%;margin-right:6px;background:var(--color)}
.bar{height:8px;border-radius:2px;background:var(--color);margin-bottom:11px}
button,select,input{font:inherit;border:1px solid #8ca09b;background:#fffefa;padding:7px 10px;border-radius:5px;color:inherit;max-width:100%}
button,summary,select{cursor:pointer}input{width:190px}
#cities{margin:12px 0}details{border-top:1px solid #c1cbc4;padding:11px 0}details[open]{background:#fffefa}
summary{display:grid;grid-template-columns:1.2fr 1fr 1fr;align-items:center;gap:12px;padding:0 9px}
summary strong:before{content:"+ ";font:18px monospace}details[open] summary strong:before{content:"− "}
.rail{height:8px;background:#dce2db;display:block;border-radius:4px;overflow:hidden}
.rail span{display:block;height:100%;background:var(--color)}
table{width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
th,td{padding:7px 11px;border-bottom:1px solid #e0e5df}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto;margin:10px 0}footer{font-size:14px;border-top:1px solid;padding:16px 0}
b{font-variant-numeric:tabular-nums}a{color:inherit}
@media(max-width:720px){.grid{grid-template-columns:1fr}section,aside{padding:15px}summary{font-size:12px;padding:0 5px}main{margin:18px auto}summary strong:before{display:block}.controls{gap:6px}}
</style>
<main>
<header><span>ROUTE LAB &nbsp; / &nbsp; 02</span><span>SIMULATION ONLY &nbsp; • &nbsp; CPU</span></header>
<h1>One destination, three paths.</h1>
<p>How closely can 48 simulated futures approximate a much longer run? For each of 48 cities, the local Llama 2 pipeline scored three paths before an independent simulation ran 8,192 futures per path. Lower error is better.</p>
<div class="grid">
<section><b>Mean absolute error</b> · points out of 100<br><br><div id="bars"></div></section>
<aside><b>Change in error with the full pipeline</b><div id="gain" class="metric"></div><p id="ci"></p><b>What did Llama contribute?</b><p id="llm"></p></aside>
</div>
<h2>Explore each city</h2>
<p>Open a city to see its scores and reference values. Colored bars show average error over the three paths on a shared scale. London and Sydney are earlier examples, excluded from the main results.</p>
<div class="controls">
<input type="search" id="search" aria-label="Search cities" placeholder="Find a city">
<select id="group" aria-label="Panel"><option value="test">48 test cities</option><option value="previous">Earlier examples</option></select>
<select id="compare" aria-label="Comparison model"></select>
<select id="sort" aria-label="Sort direction"><option value="name">A to Z</option><option value="high">Largest gains</option><option value="low">Largest losses</option></select>
</div>
<div id="cities"></div>
<h2>Reading the experiment</h2>
<p>The score measures how often a three-section window reaches a simulated load of 0.75. It does not measure crash probability. Destinations set up fictional terrain and an assumed origin. No location sensor, traffic feed or physical quantum signal is used.</p>
<p>Equal weights keep the expanded simulation and average the six experts. The plain model also removes the 13-qubit features. The raw fraction counts threshold crossings. The smoother gives near misses partial weight. All methods use the same 48 draws, with different computing costs.</p>
<footer><span>01 JAN 2027 &nbsp; / &nbsp; 06:30 UTC &nbsp; / &nbsp; Seed 42</span><a href="https://github.com/ornab74/decisions_for_decisions/blob/main/docs/THRESHOLD.md">Methods and data ↗</a></footer>
</main>
<script>
const [rows,stats]=DATA_HERE;
const el=id=>document.getElementById(id);
const names={score:"Llama + experts",no_llama:"Equal weights",no_wave_uniform:"Plain model",smooth:"Smoother",mc48:"Raw 48"};
const colors={score:"#057663",no_llama:"#427698",no_wave_uniform:"#7b6098",smooth:"#968043",mc48:"#c95634"};
const n=(x,k=2)=>x.toFixed(k),keys=Object.keys(names);
const max=Math.max(...keys.map(k=>stats.metrics[k].mae));
for(const k of keys){
 const val=stats.metrics[k].mae;
 el("bars").innerHTML+='<div class="line"><span>'+names[k]+'</span><b>'+n(val)+'</b></div><div class="bar" style="--color:'+colors[k]+';width:'+100*val/max+'%"></div>';
 if(k!=="score") el("compare").add(new Option("vs "+names[k],k));
}
el("compare").value="mc48";
const gain=stats.improvement_vs_raw, llm=stats.selector_contribution;
el("gain").textContent=n(-100*gain.mean_mae_reduction/stats.metrics.mc48.mae,1)+"%";
el("ci").textContent="Compared with raw sampling, the full pipeline reduced error by "+n(gain.mean_mae_reduction)+" points and won in "+gain.cities_better+" of 48 cities. City bootstrap 95% interval for the reduction is "+gain.bootstrap95.map(v=>n(v)).join(" to ")+".";
el("llm").textContent="Compared with equal weights, the selector "+(llm.mean_mae_reduction>0?"reduced":"increased")+" error by "+n(Math.abs(llm.mean_mae_reduction),4)+" points. The 95% interval for the reduction is "+llm.bootstrap95.map(v=>n(v,4)).join(" to ")+".";
if(llm.bootstrap95[0]<=0&&llm.bootstrap95[1]>=0)el("llm").textContent+=" The interval includes zero, so the test cannot resolve a benefit from Llama alone.";
const cities=Array.from(new Set(rows.map(r=>r.city)),city=>{
 const data=rows.filter(r=>r.city===city);
 return {city,data,set:data[0].set,err:Object.fromEntries(keys.map(k=>[k,data.reduce((s,r)=>s+Math.abs(r[k]-r.reference),0)/3]))};
});
const scale=Math.max(...cities.flatMap(c=>Object.values(c.err)));
function render(){
 const comparison=el("compare").value,sorting=el("sort").value;
 const diff=c=>c.err[comparison]-c.err.score;
 const list=cities.filter(c=>c.set===el("group").value&&c.city.toLowerCase().includes(el("search").value.trim().toLowerCase()));
 list.sort((a,b)=>sorting==="name"?a.city.localeCompare(b.city):(diff(a)-diff(b))*(sorting==="high"?-1:1));
 el("cities").innerHTML=list.map((c,i)=>'<details '+(i===0?'open':'')+'><summary><strong>'+c.city+'</strong>'+["score",comparison].map(k=>'<span>'+names[k]+' <b>'+n(c.err[k],3)+'</b><span class="rail"><span style="--color:'+colors[k]+';width:'+100*c.err[k]/scale+'%"></span></span></span>').join("")+'</summary><div class="scroll"><table><thead><tr><th>Path</th>'+keys.map(k=>'<th>'+names[k]+'</th>').join("")+'<th>Reference</th></tr></thead><tbody>'+c.data.map(r=>'<tr><td>'+r.path+'</td>'+[...keys,"reference"].map(k=>'<td>'+n(r[k],3)+'</td>').join("")+'</tr>').join("")+'</tbody></table></div></details>').join("")||"No matches in this panel.";
}
for(const id of ["search","sort","group","compare"])el(id).addEventListener("input",render);
render();
</script></html>
"""
(ROOT / "docs/route-benchmark.html").write_text(
    page.replace("DATA_HERE", payload), encoding="utf-8"
)
