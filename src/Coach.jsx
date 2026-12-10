import React,{useEffect,useMemo,useState} from 'react';
import {mergeProviders,probeLocalBases} from './llmProviders';
import {buildEvidence} from './evidence';

const STATE_BADGE={ok:' · ready',quota_exhausted:' · quota cooldown',auth_error:' · key error',
  error:' · error',needs_key:' · key needed'};

function providerId(kind, base) {
  if(kind!=='custom')return kind;
  try { const host=new URL(base).host.replace(/[^a-z0-9.-]+/gi,'-'); return 'custom-'+host; }
  catch { return 'custom'; }
}

export default function Coach({data,segment,description,hidden,onSeek,available,frames,onRemoveFrame}) {
  const [registry,setRegistry]=useState([]);
  const [selectedKey,setSelectedKey]=useState('manual-local');
  const [base,setBase]=useState(''),[key,setKey]=useState('');
  const [model,setModel]=useState(''),[models,setModels]=useState([]),[prompt,setPrompt]=useState('');
  const [tactical,setTactical]=useState(false),[auto,setAuto]=useState(true);
  const [state,setState]=useState(''),[busy,setBusy]=useState(false),[report,setReport]=useState(null);
  const merged=useMemo(()=>mergeProviders(registry),[registry]);
  const chosen=merged.find(item=>item.key===selectedKey)??merged[0];
  const evidence=useMemo(()=>buildEvidence(data,segment),[data,segment]);
  const registryActive=merged.some(item=>item.fromRegistry&&item.enabled);

  function refreshRegistry() {
    fetch('/api/llm/providers').then(response=>response.ok?response.json():null)
      .then(data=>{if(data)setRegistry(data.providers??[]);})
      .catch(()=>{});
  }

  useEffect(()=>{refreshRegistry();},[available]);

  const tacticalPrompt=`Analyze the tactical patterns in this match sequence. Look for:
- Defensive holes and defensive block problems
- Attackers failing to create or convert chances
- Midfield and pivot failing to control the game
- Winger opportunities and wide-space exploitation
- Traps and pressing triggers
- Counter-attacks and ball recovery moments
- Empty spaces and positional disorganization
- Formation transitions and game development phases
- Player speed differentials and their tactical impact
- Referee positioning and decision-making

Cite specific evidence (events, formations, player tracks) for each finding.`;

  const effectiveBase=base.trim()||chosen.base;

  function selectProvider(item) {
    setSelectedKey(item.key);setBase('');setKey('');setModel(item.model||'');
    setModels([]);setReport(null);setState('');
  }

  async function loadModels(candidateBases) {
    for(const candidate of candidateBases) {
      const body=chosen.fromRegistry&&!key.trim()
        ?{provider_id:chosen.kind}
        :{base_url:candidate,api_key:key};
      try{
        const response=await fetch('/api/llm/models',{method:'POST',
          headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        const result=await response.json();
        if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:'Check the provider fields.');
        setModels(result.models);
        const first=result.models.find(m=>/^(loaded|running|ready|active)$/i.test(m.status??''));
        setModel(current=>current||(first?.id??(result.models.length===1?result.models[0].id:'')));
        setState(result.models.length+' models returned. Choose one to run the task.');
        return true;
      }catch(e){ if(candidate===candidateBases[candidateBases.length-1]){setState(e.message);return false;} }
    }
    return false;
  }

  async function send(resource) {
    setBusy(true);setState(resource==='models'?'Loading models…':'Generating report…');
    if(resource==='models')setModels([]);
    else setReport(null);
    try{
      if(resource==='models'){
        const candidates=chosen.kind==='local'&&!chosen.fromRegistry
          ?[effectiveBase,...probeLocalBases().filter(b=>b!==effectiveBase)]
          :[effectiveBase];
        await loadModels(candidates);
      } else {
        const useChain=auto&&registryActive;
        const payload={
          provider:{base_url:effectiveBase||'http://127.0.0.1:8081/v1',api_key:key},
          model:model.trim(),
          prompt:tactical?tacticalPrompt:prompt.trim(),
          description,evidence,frames:frames.map(({t,jpeg})=>({t,jpeg})),tactical,
          provider_id:useChain?'':(chosen.fromRegistry?chosen.kind:''),
        };
        const response=await fetch('/api/llm/report',{method:'POST',
          headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
        const result=await response.json();
        if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:'Check the provider and request fields.');
        setReport({result,segment});setState('Report generated.');
        refreshRegistry();
      }
    }catch(e){setState(e.message);}
    finally{setBusy(false);}
  }

  async function saveProvider() {
    setBusy(true);setState('Saving provider…');
    try{
      const id=chosen.fromRegistry?chosen.kind:providerId(chosen.kind,effectiveBase);
      const response=await fetch('/api/llm/providers/'+encodeURIComponent(id),{method:'PUT',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({label:chosen.title,
          base_url:effectiveBase,model:model.trim(),enabled:true,
          priority:chosen.priority??100,api_key:key})});
      const result=await response.json();
      if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:'Could not save the provider.');
      setState('Provider saved. The coach can now use it automatically.');
      refreshRegistry();
    }catch(e){setState(e.message);}
    finally{setBusy(false);}
  }

  const currentReport=report?.segment===segment?report?.result:null;

  // Configured providers expose their model catalogue automatically; a custom
  // provider loads as soon as a base URL is present (debounced for typing).
  // Key-requiring manual providers (NIM, OpenRouter, custom) wait for a key —
  // probing them keyless just burns a failed request on every panel open.
  const autoBase=effectiveBase;
  const probeAllowed=chosen.fromRegistry||chosen.kind==='local'||key.trim().length>0;
  useEffect(()=>{
    if(hidden||busy||!probeAllowed)return;
    if(!autoBase)return;
    const timer=setTimeout(()=>send('models'),450);
    return ()=>clearTimeout(timer);
  },[selectedKey,autoBase,available,hidden,probeAllowed]);
  return <section className="card analysis" hidden={hidden}>
    <div className="panel-title"><div><h2>Coach with an LLM</h2><p>{evidence.length?
      evidence.length+' evidence items from the selected sequence':'No timeline evidence yet. Ask for an analysis plan.'}</p></div></div>
    <div className="form">
      <label className="field">Provider<select value={chosen?.key??''} disabled={busy}
        onChange={e=>selectProvider(merged.find(item=>item.key===e.target.value)??merged[0])}>
        {merged.map(item=><option key={item.key} value={item.key}>
          {item.title+(item.fromRegistry?(STATE_BADGE[item.state]??''):'')}</option>)}
      </select></label>
      <label className="field">Provider base URL<input type="url" value={base} placeholder={chosen?.base||'http://host:8080/v1'}
        disabled={busy} onChange={e=>{setBase(e.target.value);setModels([]);setModel('');setReport(null);}}/></label>
      <label className="field">API key (if required)<input type="password" autoComplete="new-password" value={key}
        placeholder={chosen?.fromRegistry?'Stored — leave empty to reuse':'Not stored until you save the provider'}
        disabled={busy} onChange={e=>setKey(e.target.value)}/></label>
      <div className="actions">
        <button disabled={busy||!available||!effectiveBase} onClick={()=>send('models')}>Load models</button>
        <button disabled={busy||!available||!effectiveBase} onClick={()=>saveProvider()}>Save provider</button>
      </div>
      {models.length>0&&<label className="field">Available models<select aria-label="Available models" value={models.some(m=>m.id===model)?model:''}
        disabled={busy} onChange={e=>setModel(e.target.value)}><option value="">Select a model</option>
        {models.map(m=><option key={m.id} value={m.id}>{m.id}{m.status?' · '+m.status:''}</option>)}</select></label>}
      <label className="field">Model ID<input value={model} maxLength="240" disabled={busy} onChange={e=>setModel(e.target.value)}/></label>
      <label className="field">Analysis prompt<textarea value={prompt} maxLength="6000" disabled={busy}
        placeholder="Which passing options were annotated, and what should we verify in the video?"
        onChange={e=>setPrompt(e.target.value)}/></label>
      <div className="two">
        <label><input type="checkbox" checked={tactical} onChange={e=>setTactical(e.target.checked)}/> Tactical analysis</label>
        {tactical&&<span className="muted">Focus: defensive holes, traps, wingers, midfield, transitions.</span>}
      </div>
      <div className="two">
        <label><input type="checkbox" checked={auto} disabled={!registryActive} onChange={e=>setAuto(e.target.checked)}/>
          {' '}Use configured providers automatically</label>
        {auto&&registryActive&&<span className="muted">Falls through quota-limited providers in order.</span>}
      </div>
      <p className="muted">{available?'The selected provider receives your prompt, source description and a text evidence summary. Saved keys are stored encrypted for this user account.':'Start the Football Studio server to use an LLM.'}</p>
      {frames.length>0&&<div>
        <p>Selected frames will be sent to the configured provider when you run the prompt.</p>
        <ul>{frames.map(frame=><li key={frame.id}>
          <img width="112" alt={'Frame at '+(frame.t/1000).toFixed(2)+' seconds'} src={'data:image/jpeg;base64,'+frame.jpeg}/>
          {' '+(frame.t/1000).toFixed(2)+' s '}
          <button type="button" disabled={busy} onClick={()=>onRemoveFrame(frame.id)}>Remove frame</button>
        </li>)}</ul>
      </div>}
      <div className="actions">
        <button disabled={busy||!available||!effectiveBase||!model.trim()} onClick={()=>send('report')}>
          {tactical?'Run tactical analysis':'Run prompt'}
        </button>
      </div>
      <p role="status">{state}</p>
      {currentReport&&<article className="llm-result"><h3>Coaching response</h3>
        {currentReport.served_by&&<p className="muted">Answered by {currentReport.served_by.label}
          {currentReport.served_by.id?` (${currentReport.served_by.id})`:''}.</p>}
        <p>{currentReport.summary}</p>
        {currentReport.findings.length>0&&<ul>{currentReport.findings.map((item,index)=><li key={index}>{item.text}
          <div className="actions">{item.evidence.map(e=>e.start_ms==null?null:<button key={e.id}
            onClick={()=>onSeek(e.start_ms)}>{(e.start_ms/1000).toFixed(2)} s</button>)}</div></li>)}</ul>}
        {currentReport.limitations.length>0&&<><h3>Evidence limits</h3><ul>{currentReport.limitations.map((text,index)=><li key={index}>{text}</li>)}</ul></>}</article>}
    </div>
  </section>;
}
