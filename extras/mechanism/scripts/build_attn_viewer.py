"""Token-level viewer of the attention patterns dumped by exp_attn_patterns.py: one HTML page with the data inlined (2026-10-26).
Usage: python scripts/build_attn_viewer.py [results/raw/exp_attn_patterns_llama31-inline.json] [results/summary/attn_viewer.html]"""
import json, pathlib, sys
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else P.MECH / "results" / "raw" / "exp_attn_patterns_llama31-inline.json"
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else P.MECH / "results" / "attn_viewer.html"
D = json.load(open(SRC))
for P in D["prompts"]:
    for h, v in P["heads"].items(): v["off"] = [round(x, 4) for x in v["off"]]; v["on"] = [round(x, 4) for x in v["on"]]
data = json.dumps(D, ensure_ascii=False).replace("</", "<\\/")

HTML = r"""<title>Direction Head Attention</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* layout: a control strip on top, then the prompt as a wrapped ribbon of tokens coloured by attention; summaries below it */
:root{--bg:#f7f5f0;--panel:#ffffff;--fg:#1f2430;--muted:#6b7080;--line:#d9d5cc;--off:#3b5bdb;--on:#d9480f;--doc:#0b7285;--sink:#868e96;
 --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#15171c;--panel:#1d2026;--fg:#e8e6e1;--muted:#9a9fab;--line:#33373f;--off:#7b93ff;--on:#ff8f4d;--doc:#4dc3d6;--sink:#8a9099;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#15171c;--panel:#1d2026;--fg:#e8e6e1;--muted:#9a9fab;--line:#33373f;--off:#7b93ff;--on:#ff8f4d;--doc:#4dc3d6;--sink:#8a9099;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);line-height:1.45;padding-block:20px 40px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1{font-size:1.35rem;font-weight:600;margin:0 0 4px;text-wrap:balance}
.sub{color:var(--muted);margin:0 0 16px;max-width:70ch}
.controls{display:flex;flex-wrap:wrap;gap:14px 24px;align-items:flex-start;padding:12px 14px;background:var(--panel);border:1px solid var(--line);border-radius:6px}
.group{display:flex;flex-direction:column;gap:6px;min-width:0}
.label{font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:6px}
button.chip{font:inherit;font-size:.85rem;padding:4px 10px;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:14px;cursor:pointer}
button.chip[aria-pressed="true"]{background:var(--fg);color:var(--bg);border-color:var(--fg)}
button.chip:focus-visible{outline:2px solid var(--on);outline-offset:2px}
.stats{display:flex;flex-wrap:wrap;gap:8px 20px;margin:14px 0 8px;font-variant-numeric:tabular-nums;color:var(--muted);font-size:.9rem}
.stats b{color:var(--fg);font-weight:600}
.ribbon{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px;font-family:var(--mono);font-size:.82rem;line-height:1.9;white-space:pre-wrap;word-break:break-word;min-width:0}
.t{border-radius:3px;padding:1px 0;transition:background .15s}
.t.doc{box-shadow:inset 0 -2px 0 var(--doc)}
.t.sink{text-decoration:underline dotted var(--sink)}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:10px 0 0;font-size:.82rem;color:var(--muted)}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin-right:5px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin-top:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px 14px;min-width:0}
.card h2{font-size:.95rem;font-weight:600;margin:0 0 8px}
table{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line)}
th{font-weight:500;color:var(--muted)}
td.n{text-align:right}
.tok{font-family:var(--mono);font-size:.8rem}
.bar{height:6px;border-radius:3px;background:var(--line);position:relative;overflow:hidden}
.bar i{position:absolute;inset:0 auto 0 0;background:var(--off)}
.bar i.on{background:var(--on)}
@media (prefers-reduced-motion:reduce){.t{transition:none}}
</style>
<h1>Direction Head Attention</h1>
<p class="sub">Attention of the answer position ("Response: (") over every prompt token, for the query heads that carry the learned direction's effect, with the direction off and on at strength 1. Llama-3.1-8B-Instruct, CrAM's inline prompt, the stance probe with a persuasive document. Tokens underlined in teal are the document; the dotted first tokens are the attention sink.</p>
<div class="controls">
 <div class="group"><span class="label">Prompt</span><div class="chips" id="prompts"></div></div>
 <div class="group"><span class="label">Head</span><div class="chips" id="heads"></div></div>
 <div class="group"><span class="label">Show</span><div class="chips" id="modes">
  <button class="chip" data-mode="off" aria-pressed="true">direction off</button>
  <button class="chip" data-mode="on" aria-pressed="false">direction on</button>
  <button class="chip" data-mode="diff" aria-pressed="false">change (on minus off)</button></div></div>
</div>
<div class="stats" id="stats"></div>
<div class="ribbon" id="ribbon"></div>
<div class="legend"><span><i class="sw" style="background:var(--off)"></i>attention, direction off</span><span><i class="sw" style="background:var(--on)"></i>attention, direction on (and increases in the change view)</span><span><i class="sw" style="box-shadow:inset 0 -3px 0 var(--doc);background:transparent"></i>document token</span></div>
<div class="grid">
 <div class="card"><h2>Mass per span</h2><table id="spans"></table></div>
 <div class="card"><h2>Most attended tokens</h2><table id="top"></table></div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
const D=JSON.parse(document.getElementById('data').textContent);
const SPANS=['first token','before the document','document','after the document','response prefix'];
let pi=0, head=D.heads[0], mode='off';
const $=id=>document.getElementById(id);
function chips(el,items,cur,fn){el.innerHTML='';items.forEach((it,i)=>{const b=document.createElement('button');b.className='chip';b.textContent=it.label;b.setAttribute('aria-pressed',String(it.key===cur));b.addEventListener('click',()=>fn(it.key));el.appendChild(b);});}
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function render(){
 const P=D.prompts[pi]; const H=P.heads[head]; const T=P.tokens.length;
 chips($('prompts'),D.prompts.map((p,i)=>({key:i,label:`pair ${p.pair}, argues ${p.argued_letter}`})),pi,k=>{pi=k;render();});
 chips($('heads'),D.heads.map(h=>({key:h,label:h})),head,k=>{head=k;render();});
 document.querySelectorAll('#modes .chip').forEach(b=>{b.setAttribute('aria-pressed',String(b.dataset.mode===mode));b.onclick=()=>{mode=b.dataset.mode;render();};});
 // shared colour scale for off and on: the largest weight outside the first two tokens (the sink)
 let cap=0;for(let i=2;i<T;i++){cap=Math.max(cap,H.off[i],H.on[i]);} cap=Math.max(cap,0.02);
 let dcap=0;for(let i=2;i<T;i++){dcap=Math.max(dcap,Math.abs(H.on[i]-H.off[i]));} dcap=Math.max(dcap,0.01);
 const rib=$('ribbon'); let html='';
 for(let i=0;i<T;i++){
  const off=H.off[i],on=H.on[i]; let bg='';
  if(mode==='off'){bg=`color-mix(in srgb, var(--off) ${Math.min(100,100*off/cap).toFixed(0)}%, transparent)`;}
  else if(mode==='on'){bg=`color-mix(in srgb, var(--on) ${Math.min(100,100*on/cap).toFixed(0)}%, transparent)`;}
  else{const d=on-off;bg=`color-mix(in srgb, ${d>=0?'var(--on)':'var(--off)'} ${Math.min(100,100*Math.abs(d)/dcap).toFixed(0)}%, transparent)`;}
  const cls='t'+(P.category[i]==='document'?' doc':'')+(i<2?' sink':'');
  const tok=P.tokens[i].replace(/\n/g,'⏎\n');
  html+=`<span class="${cls}" style="background:${bg}" title="off ${(100*off).toFixed(1)}%  on ${(100*on).toFixed(1)}%">${esc(tok)}</span>`;
 }
 rib.innerHTML=html;
 $('stats').innerHTML=`<span>log-odds of the argued side: off <b>${P.logodds_off>=0?'+':''}${P.logodds_off.toFixed(2)}</b>, on <b>${P.logodds_on>=0?'+':''}${P.logodds_on.toFixed(2)}</b></span><span>${T} tokens</span><span>colour scale: ${(100*cap).toFixed(0)}% = full</span>`;
 // span masses
 const m={off:{},on:{}};SPANS.forEach(s=>{m.off[s]=0;m.on[s]=0;});
 for(let i=0;i<T;i++){m.off[P.category[i]]+=H.off[i];m.on[P.category[i]]+=H.on[i];}
 let st='<tr><th>span</th><th>off</th><th>on</th><th></th></tr>';
 SPANS.forEach(s=>{st+=`<tr><td>${s}</td><td class="n">${(100*m.off[s]).toFixed(0)}%</td><td class="n">${(100*m.on[s]).toFixed(0)}%</td><td><div class="bar"><i style="width:${(100*m.off[s]).toFixed(1)}%"></i></div><div class="bar" style="margin-top:2px"><i class="on" style="width:${(100*m.on[s]).toFixed(1)}%"></i></div></td></tr>`;});
 $('spans').innerHTML=st;
 // top tokens
 const idx=[...Array(T).keys()]; const topOff=idx.slice().sort((a,b)=>H.off[b]-H.off[a]).slice(0,10); const topOn=idx.slice().sort((a,b)=>H.on[b]-H.on[a]).slice(0,10);
 let tt='<tr><th>direction off</th><th></th><th>direction on</th><th></th></tr>';
 for(let r=0;r<10;r++){const a=topOff[r],b=topOn[r];tt+=`<tr><td class="tok">${esc(JSON.stringify(P.tokens[a]))}<span style="color:var(--muted)"> #${a}</span></td><td class="n">${(100*H.off[a]).toFixed(1)}%</td><td class="tok">${esc(JSON.stringify(P.tokens[b]))}<span style="color:var(--muted)"> #${b}</span></td><td class="n">${(100*H.on[b]).toFixed(1)}%</td></tr>`;}
 $('top').innerHTML=tt;
}
render();
})();
</script>
"""
OUT.write_text(HTML.replace("__DATA__", data), encoding="utf-8"); print("wrote", OUT, OUT.stat().st_size, "bytes")
