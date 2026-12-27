"""python eval/demo_page.py <system>   Builds results/demo.html: every line, its status, the reason, and a play button."""
import sys, html; from common import *
S=sys.argv[1]; run=[r for p in("dev","test") for r in rd(f"results/run.{S}.{p}.json")["rows"]]; e=html.escape
NAME={"vi":"Vietnamese","fr":"French","de":"German","es":"Spanish"}
WHY={"placeholder":"a {placeholder} was lost or changed","number":"numbers do not match","name":"character name changed","blocked_word":"word not suitable for children",
"formal":"formal address; a child should get the informal form","too_long":"too long for the speech bubble","untranslated":"left in English","repetition":"repeated words",
"meaning":"meaning may differ from the English","safety_signoff":"safety line: a person always signs it off","asr_mismatch":"speech recognition heard something else",
"clipped":"distorted audio","speech_rate":"unusual speaking speed","long_silence":"long silence","silent":"no sound","empty":"empty"}
tr=[]
for r in run:
    why=r["issues"]+r.get("audio_issues",[])+r["policy"]
    tr.append(f'<tr data-l="{r["lang"]}" data-s="{r["status"]}"><td>{e(r["src"])}</td><td lang="{r["lang"]}">{e(r["tgt"])}</td>'
      f'<td><audio controls preload="none" src="audio/{e(S)}/{r["id"]}.{r["lang"]}.ogg" aria-label="{e(r["id"])} {NAME[r["lang"]]}"></audio></td>'
      f'<td class="{r["status"]}"><b>{"Pass" if r["status"]=="PASS" else "Review"}</b>{"".join("<br>"+e(WHY[w]) for w in why)}</td></tr>')
page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Kid voice localization</title>
<style>:root{{color-scheme:light dark}}body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;vertical-align:top;padding:.6rem .5rem;border-bottom:1px solid #8885}}
td:last-child{{width:15rem;font-size:.9rem}}.PASS b{{color:light-dark(#176b3a,#7fd6a0)}}.REVIEW b{{color:light-dark(#9a4a00,#ffb870)}}audio{{width:210px;height:34px}}
label{{margin-right:1.5rem}}select{{font:inherit}}.wrap{{overflow-x:auto}}</style>
<h1>Kid voice localization</h1><p>65 lines for an invented character, translated and spoken in four languages on one laptop. Each line either passes every check or goes to a person with the reason.</p>
<p><label>Language <select id="l"><option value="">All</option>{"".join(f'<option value="{k}">{v}</option>' for k,v in NAME.items())}</select></label>
<label>Status <select id="s"><option value="">All</option><option value="PASS">Pass</option><option value="REVIEW">Review</option></select></label><span id="n" aria-live="polite"></span></p>
<div class="wrap"><table><thead><tr><th>English<th>Translation<th>Audio<th>Decision</tr></thead><tbody>{"".join(tr)}</tbody></table></div>
<script>const q=i=>document.getElementById(i),f=()=>{{let n=0;for(const r of document.querySelectorAll("tbody tr")){{r.hidden=!((!q("l").value||r.dataset.l==q("l").value)&&(!q("s").value||r.dataset.s==q("s").value));n+=!r.hidden}}q("n").textContent=n+" lines"}};q("l").onchange=q("s").onchange=f;f()</script></html>'''
(ROOT/"results/demo.html").write_text(page,encoding="utf-8"); print(len(tr))
