"""Self-contained dashboard HTML (no external scripts, styles or fonts)."""

INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RL-ControlBench</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.55}
h1{margin-bottom:.2rem}.muted{color:#52606d}button{padding:.55rem 1rem;border:0;border-radius:6px;background:#0072b2;color:#fff;font-size:.95rem;cursor:pointer}
button:disabled{opacity:.6;cursor:default}ul{padding-left:1.2rem}li{margin:.55rem 0}.tag{display:inline-block;font-size:.78rem;background:#e6f0f8;color:#0b4f7a;border-radius:10px;padding:.1rem .5rem;margin-right:.35rem}
a{color:#0b5cad;margin-right:.6rem}.card{border:1px solid #d9e2ec;border-radius:8px;padding:1rem 1.2rem;margin:1.2rem 0}
</style></head><body>
<h1>RL-ControlBench</h1>
<p class="muted">Reproducible robustness evaluation and visualization for control policies.</p>
<div class="card">
  <button id="run-demo">Run quick demo (3 seeds)</button>
  <span id="status" class="muted" style="margin-left:.6rem"></span>
</div>
<h2>Runs</h2>
<ul id="runs"></ul>
<script>
(function(){
  const runsEl=document.getElementById('runs');
  const statusEl=document.getElementById('status');
  const button=document.getElementById('run-demo');
  function link(label, href){const a=document.createElement('a');a.textContent=label;a.href=href;a.target='_blank';a.rel='noopener';return a;}
  async function load(){
    const response=await fetch('/api/runs');
    const data=await response.json();
    runsEl.innerHTML='';
    if(!data.runs.length){const li=document.createElement('li');li.textContent='No runs yet. Start with the quick demo above or run rlcb demo.';runsEl.appendChild(li);return;}
    for(const run of data.runs){
      const li=document.createElement('li');
      const name=document.createElement('strong');name.textContent=run.id;li.appendChild(name);
      const info=document.createElement('div');info.className='muted';
      info.textContent=(run.experiment||'run')+' · '+run.n_episodes+' episodes · '+(run.created_utc||'');li.appendChild(info);
      if(run.has_report){const base='/api/runs/'+encodeURIComponent(run.id)+'/files/';li.appendChild(link('HTML report',base+'report.html'));}
      if(run.has_pdf){const base='/api/runs/'+encodeURIComponent(run.id)+'/files/';li.appendChild(link('PDF',base+'report.pdf'));li.appendChild(link('Excel',base+'report.xlsx'));}
      runsEl.appendChild(li);
    }
  }
  button.addEventListener('click',async()=>{
    button.disabled=true;statusEl.textContent='Running demo…';
    try{
      const response=await fetch('/api/run-demo',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seeds:3})});
      const data=await response.json();
      if(!response.ok){throw new Error(data.detail||('HTTP '+response.status));}
      statusEl.textContent='Completed '+data.run_id;await load();
    }catch(error){statusEl.textContent='Failed: '+error.message;}
    finally{button.disabled=false;}
  });
  load().catch(error=>{statusEl.textContent='Failed to load runs: '+error.message;});
})();
</script></body></html>
"""
