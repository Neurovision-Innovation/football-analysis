import React,{useEffect,useMemo,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import Hls from 'hls.js';
import {activeCues,emptyTimeline,importTimeline,KINDS,mediaTime,sourceTime,validate} from './timeline';
import {canvasPoint,paint,paintHeat} from './draw';
import Coach from './Coach';
import {sampleFingerprint,sourceMatch} from './identity';
import {downloadSource,parseSource,provenance} from './sources';
import {cuesToSrt,cuesToVtt,downloadText} from './export';
import {uploadFile} from './uploads';
import './style.css';

const baseLayers={video:true,players:true,speeds:true,tactics:true,ball:true,footprint:true,
  referee:true,goals:true,areas:true,lines:true,marks:true,tags:true,annotations:true,metadata:true,
  trails:true,landmarks:true};
const pointsNeeded={attack:2,defence:2,buildup:2,recovery:2,transition:2,pass:2,lane:2,
  space:3,hole:3,highlight:1,tag:1,ball:1,phase:0,calibrate:4,
  mark:1,line:2,area:3,description:0};
const initialSetup={teamA:'Team A',teamB:'Team B',colorA:'#101923',colorB:'#f9d45f',length:105,width:68,
  sampleHz:6,classify:false,calStart:0,calEnd:15,start:0,end:''};

function format(ms, precise=false) {
  const value=Math.max(0,ms/1000);
  const minutes=String(Math.floor(value/60)).padStart(2,'0');
  const sec=String(Math.floor(value%60)).padStart(2,'0');
  return minutes+':'+sec+(precise?'.'+String(Math.floor(value%1*10)):'');
}

function safeTitle(data) {
  return String(data?.title||'football-studio').replace(/[^\p{L}\p{N}]+/gu,'-').slice(0,70);
}

function exportJson(data) {
  const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a');a.href=url;
  a.download=safeTitle(data)+'.timeline.json';
  a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}

function exportSidecar(data,format) {
  const text=format==='vtt'?cuesToVtt(data):cuesToSrt(data);
  downloadText(safeTitle(data)+'.'+format,text);
}

function stats(data,id) {
  const seen=new Set(), cells=new Map();
  let max=null, valid=0, measured=0, distance=0;
  let previous=null;
  const rows=data.segments.flatMap(s=>s.frames.filter(f=>s.start<=f.t&&f.t<s.end)).sort((a,b)=>a.t-b.t);
  for(const f of rows) {
    if(seen.has(f.t)) continue;
    seen.add(f.t);
    const p=f.players[id];
    if(!p) {previous=null;continue;}
    valid++;
    if(Number.isFinite(p.speed)) max=Math.max(max??0,p.speed);
    if(p.pitch && previous && f.t-previous.t<=300 && f.shot===previous.shot) {
      const dt=(f.t-previous.t)/1000;
      const d=Math.hypot(p.pitch[0]-previous.point[0],p.pitch[1]-previous.point[1]);
      if(d/dt<=11) {distance+=d;measured+=dt;}
    }
    previous=p.pitch?{point:p.pitch,t:f.t,shot:f.shot}:null;
    if(p.pitch) {
      const key=p.pitch.map(n=>Math.floor(n/3)).join(',');
      const cell=cells.get(key) || {point:p.pitch,weight:0};
      cell.weight++;
      cells.set(key,cell);
    }
  }
  return {max,valid,measured,distance,cells:[...cells.values()]};
}

function Report({data,onIdentity}) {
  const actorList=Object.keys(data.actors);
  const [actor,setActor]=useState(actorList[0]??'');
  const selected=Object.hasOwn(data.actors,actor)?actor:actorList[0];
  const canvas=useRef();
  const result=useMemo(()=>stats(data,selected),[data,selected]);
  const roster=useMemo(()=>{
    const rows=Object.entries(data.players??{}).map(([id,row])=>({id,...row}));
    rows.sort((a,b)=>(b.minutes??-1)-(a.minutes??-1)||(b.samples??0)-(a.samples??0));
    return rows;
  },[data]);
  const selectedRow=roster.find(row=>row.id===selected);
  useEffect(()=>{
    if(!canvas.current)return;
    const show=()=>paintHeat(canvas.current,data,result.cells);
    show();
    const observer=new ResizeObserver(show);observer.observe(canvas.current);
    return ()=>observer.disconnect();
  },[data,result]);
  return <section className="card report">
    <div className="panel-title"><div><h2>Player analysis</h2><p>{data.title}</p></div><button onClick={()=>window.print()}>Print report</button></div>
    {roster.length>0&&<table className="roster">
      <thead><tr><th>Player</th><th>Team</th><th>Role</th><th>Minutes</th><th>Samples</th>
        <th>Distance</th><th>Top speed</th><th>Confidence</th></tr></thead>
      <tbody>
        {roster.map(row=><tr key={row.id} onClick={()=>setActor(row.id)} aria-current={row.id===selected}>
          <td>{data.actors[row.id]?.shirt!=null?'#'+data.actors[row.id].shirt+' · ':''}{data.actors[row.id]?.label??row.id}</td>
          <td>{row.team??'—'}</td><td>{[row.formation_role,row.role].filter(Boolean).join(' / ')||'—'}</td>
          <td>{row.minutes!=null?row.minutes.toFixed(2):'—'}</td><td>{row.samples}</td>
          <td>{row.distance_m!=null?row.distance_m.toFixed(1)+' m':row.distance_px!=null?row.distance_px.toFixed(0)+' px':'—'}</td>
          <td>{row.top_speed_kmh!=null?row.top_speed_kmh.toFixed(1)+' km/h':'—'}</td>
          <td>{row.avg_confidence!=null?row.avg_confidence.toFixed(2):'—'}</td></tr>)}
      </tbody>
    </table>}
    <div className="report-grid"><div>
      <label className="field">Select player<select value={selected??''} onChange={e=>setActor(e.target.value)}>
        {!actorList.length&&<option value="">No tracks available</option>}
        {actorList.map(id=><option key={id} value={id}>{data.actors[id].shirt!=null?'#'+data.actors[id].shirt+' · ':''}{data.actors[id].label??id}</option>)}
      </select></label>
      {selected&&<label className="field">Verified shirt number
        <input aria-label="Verified shirt number" type="number" min="0" max="999" step="1"
          value={data.actors[selected].shirt??''}
          onChange={e=>onIdentity(selected,e.target.value)}/>
      </label>}
      <dl><dt>Peak observed speed</dt><dd>{result.max==null?'Unavailable':result.max.toFixed(1)+' km/h'}</dd>
        <dt>Accepted track distance</dt><dd>{result.measured?result.distance.toFixed(1)+' m':'Unavailable'}</dd>
        <dt>Linked metric observations</dt><dd>{result.measured.toFixed(1)} s</dd>
        <dt>Track observations</dt><dd>{result.valid}</dd></dl>
      {selectedRow&&<dl><dt>Analyzer samples</dt><dd>{selectedRow.samples}</dd>
        <dt>Analyzer distance</dt><dd>{selectedRow.distance_m!=null?selectedRow.distance_m.toFixed(1)+' m':selectedRow.distance_px!=null?selectedRow.distance_px.toFixed(0)+' px (image-space)':'Unavailable'}</dd>
        <dt>Analyzer top speed</dt><dd>{selectedRow.top_speed_kmh!=null?selectedRow.top_speed_kmh.toFixed(1)+' km/h':'Unavailable'}</dd>
        <dt>Average confidence</dt><dd>{selectedRow.avg_confidence!=null?selectedRow.avg_confidence.toFixed(3):'—'}</dd>
        <dt>Role</dt><dd>{[selectedRow.formation_role,selectedRow.role].filter(Boolean).join(' / ')||'—'}</dd></dl>}
      <p className="muted">{data.coverage}</p>
    </div><div><h3>Observed positions</h3><canvas ref={canvas} className="heat" aria-label="Player heat map"/>
      <p className="muted">{result.cells.length?'Heat intensity represents the number of accepted position samples.':'Metric position samples are unavailable.'}</p>
    </div></div>
  </section>;
}

function Studio() {
  const [data,setData]=useState(null), [segmentId,setSegment]=useState(null);
  const [media,setMedia]=useState(null), [file,setFile]=useState(null), [offset,setOffset]=useState(0);
  const [layers,setLayers]=useState(baseLayers), [playing,setPlaying]=useState(false);
  const [rate,setRate]=useState(1), [muted,setMuted]=useState(false), [time,setTime]=useState(0);
  const [notice,setNotice]=useState(''), [job,setJob]=useState(''), [busy,setBusy]=useState(false);
  const [jobId,setJobId]=useState(''), [retryable,setRetryable]=useState(false);
  const [hlsUrl,setHlsUrl]=useState(null);
  const [tab,setTab]=useState('source'), [setup,setSetup]=useState(initialSetup);
  const [link,setLink]=useState(''), [inputSource,setInputSource]=useState(null), [mediaUrl,setMediaUrl]=useState(null), [description,setDescription]=useState('');
  const [localPath,setLocalPath]=useState('');
  const [calibration,setCalibration]=useState(null), [drawing,setDrawing]=useState(null);
  const [selection,setSelection]=useState(null), [editor,setEditor]=useState(null);
  const [detector,setDetector]=useState(null);
  const [frames,setFrames]=useState([]);
  const [identity,setIdentity]=useState(null), [identityOverride,setIdentityOverride]=useState(false);
  const video=useRef(), videoCanvas=useRef(), radar=useRef(), overlayInput=useRef(), mediaInput=useRef();
  const hlsRef=useRef(null);
  const seekNext=useRef(null), frameTime=useRef(null), mediaRequest=useRef(0), polling=useRef(0), lastUpdate=useRef(0);
  const activeJob=useRef(''), uploadAbort=useRef(null);
  const newFile=useRef(null);
  // Radar view state (zoom + pan)
  const radarZoom=useRef(1);
  const radarPan=useRef({x:0,y:0});
  const radarDrag=useRef({active:false,start:{x:0,y:0},pan:{x:0,y:0}});
  const segment=data?.segments.find(s=>s.id===segmentId)??data?.segments[0];
  const cues=segment?.cues??[];
  const phase=segment?activeCues(segment,time).filter(c=>c.kind==='phase').at(-1):null;
  const directSource=mediaUrl??(inputSource?.kind==='direct'?inputSource:null);
  const source=media??directSource?.url;
  const canAnalyze=Boolean(file||directSource||inputSource?.kind==='veo');
  const selected=cues.find(c=>c.id===selection);
  const identityBlocked=identity?.state==='mismatch'&&!identityOverride;
  const renderState=useRef();
  renderState.current={data,segment,layers,drawing,source,offset,identityBlocked};

  function render(t) {
    const s=renderState.current;
    if(!s?.data||!s.segment)return;
    const layers={...s.layers,
      ...(s.identityBlocked?{players:false,tactics:false,ball:false,footprint:false}:{}),
      // Pass the live radar transform refs so zoom, pan and reset take effect.
      radarZoom:radarZoom.current,radarPan:radarPan.current};
    for(const [ref,view] of [[videoCanvas,'video'],[radar,'radar']]){
      if(ref.current)paint(ref.current,s.data,s.segment,t,view,layers,s.drawing);
    }
  }

  async function checkIdentity(f,timeline,token) {
    if(!f||!timeline)return;
    try {
      const fingerprint=await sampleFingerprint(f);
      if(token!==mediaRequest.current)return;
      setIdentity(sourceMatch(timeline.source,fingerprint));
    } catch(error) {
      if(token===mediaRequest.current)setIdentity({state:'unknown',detail:error.message});
    }
  }

  function postTime(t,force=false) {
    frameTime.current=t;
    render(t);
    const clock=performance.now();
    if(force||clock-lastUpdate.current>70) {
      lastUpdate.current=clock;
      setTime(t);
    }
  }

  function seek(t) {
    if(!segment)return;
    t=Math.min(segment.end,Math.max(segment.start,t));
    const v=video.current;
    if(v&&source&&v.readyState>=1) {
      const at=mediaTime(segment,t,false,offset);
      if(at<-.02 || at>v.duration+.04) {
        setNotice('That timestamp is outside this media file. Check the source offset.');
        return;
      }
      v.currentTime=Math.max(0,Math.min(v.duration,at));
    } else seekNext.current=t;
    postTime(t,true);
  }

  useEffect(()=>{
    if(window.location.protocol!=='file:')fetch('/api/health').then(r=>r.ok?r.json():null).then(info=>setDetector(info?.detector??null)).catch(()=>{});
  },[]);

  useEffect(()=>{
    return ()=>{if(media)URL.revokeObjectURL(media);};
  },[media]);

  useEffect(()=>{
    if(tab!=='review')return;
    const observer=new ResizeObserver(()=>render(frameTime.current??segment?.start??0));
    if(videoCanvas.current)observer.observe(videoCanvas.current);
    if(radar.current)observer.observe(radar.current);
    return ()=>observer.disconnect();
  },[tab,data]);

  useEffect(()=>{render(frameTime.current??segment?.start??0);},[data,segment,layers,drawing,tab,time]);

  useEffect(()=>{
    const v=video.current;
    if(!v||!segment||!source)return;
    v.playbackRate=rate;
    const token=renderState.current.segment.id;
    let handle=null, stopped=false;
    const useVideo=typeof v.requestVideoFrameCallback==='function';
    function tick(_,info) {
      if(stopped)return;
      const state=renderState.current;
      if(state.segment.id===token && state.source===source && !v.seeking && v.readyState>=2) {
        const t=sourceTime(state.segment,useVideo?info.mediaTime:v.currentTime,false,state.offset);
        if(t>=state.segment.end && !v.paused) v.pause();
        if(useVideo || frameTime.current!==t)postTime(t);
      }
      handle=useVideo?v.requestVideoFrameCallback(tick):requestAnimationFrame(tick);
    }
    handle=useVideo?v.requestVideoFrameCallback(tick):requestAnimationFrame(tick);
    return ()=>{stopped=true;if(useVideo)v.cancelVideoFrameCallback(handle);else cancelAnimationFrame(handle);};
  },[source,segment?.id,tab,rate]);

  useEffect(()=>{
    const element=video.current;
    if(!element||!hlsUrl)return;
    if(hlsRef.current){hlsRef.current.destroy();hlsRef.current=null;}
    if(element.canPlayType('application/vnd.apple.mpegurl')) {
      element.src=hlsUrl;element.load();
      setNotice('HLS playback loaded natively.');
      return ()=>{element.removeAttribute('src');element.load();};
    }
    if(!Hls.isSupported()) {
      setNotice('This browser does not support HLS playback.');
      return;
    }
    const client=new Hls({enableWorker:true});
    hlsRef.current=client;
    client.loadSource(hlsUrl);
    client.attachMedia(element);
    client.on(Hls.Events.MANIFEST_PARSED,()=>{
      setNotice('HLS segments ready. Playback uses the source timing.');
      element.play().catch(()=>{});
    });
    client.on(Hls.Events.ERROR,(_event,data)=>{
      if(data.fatal)setNotice('HLS playback failed: '+(data.details??'segment error'));
    });
    return ()=>{
      client.destroy();
      if(hlsRef.current===client)hlsRef.current=null;
    };
  },[hlsUrl]);

  function videoReady() {
    const v=video.current;
    if(newFile.current&&v.duration>0) {
      const {attach:keep,name}=newFile.current;
      newFile.current=null;
      if(!keep) {
        const timeline=emptyTimeline(name.replace(/\.[^.]*$/,''),[v.videoWidth,v.videoHeight],
          Math.round(v.duration*1000));
        setData(timeline);setSegment('match');postTime(0,true);
        return;
      }
      if(data && Math.abs(v.videoWidth/v.videoHeight-data.source.size[0]/data.source.size[1])>.015) {
        setNotice('Video framing differs from this timeline. Image overlays require the matching source framing.');
      }
    }
    const target=seekNext.current??frameTime.current;
    seekNext.current=null;
    if(target!=null)seek(target);
  }

  function openMedia(f,attach=false) {
    if(!f)return;
    const token=++mediaRequest.current;++polling.current;setFrames([]);
    setBusy(false);setJob('');setIdentity(null);setIdentityOverride(false);setHlsUrl(null);
    setFile(f);setMedia(URL.createObjectURL(f));setMediaUrl(null);
    setOffset(attach?(data?.source.offset??0):0);setCalibration(null);
    if(!attach || !data)setData(emptyTimeline(f.name,[16,9],1));
    else checkIdentity(f,data,token);
    newFile.current={attach:attach&&Boolean(data),name:f.name};
    seekNext.current=attach?segment?.start??0:0;
    setDrawing(null);setSelection(null);setEditor(null);setTab('review');
    setNotice(attach?'Source attached to the current timeline.':'Recording opened. Draw annotations or run local analysis.');
  }

  async function openTimeline(f) {
    if(!f)return;
    if(f.size>150*1024*1024) {setNotice('Timeline exceeds the 150 MB local import limit.');return;}
    try {
      const loaded=importTimeline(JSON.parse(await f.text()));
      const token=++mediaRequest.current;++polling.current;setFrames([]);
      setBusy(false);setJob('');setData(loaded);setIdentity(null);setIdentityOverride(false);setHlsUrl(null);
      if(file)checkIdentity(file,loaded,token);
      setDescription(loaded.source.provenance?.description??description);
      setOffset(loaded.source.offset??0);setCalibration(null);setEditor(null);setDrawing(null);
      setSelection(null);setSegment(loaded.segments[0].id);setTab('review');
      seekNext.current=loaded.segments[0].start;
      postTime(seekNext.current,true);
      setNotice(file?'Timeline loaded. Verify the source timestamp and framing.':'Timeline loaded. Attach its source video to play.');
      if(file&&video.current?.readyState>=1) {
        const start=mediaTime(loaded.segments[0],loaded.segments[0].start,false,loaded.source.offset??0);
        if(start>=0&&start<=video.current.duration)video.current.currentTime=start;
      }
    } catch(e){setNotice(e.message);}
  }

  function pickSegment(s) {
    video.current?.pause();
    setSegment(s.id);setEditor(null);setDrawing(null);setSelection(null);
    seekNext.current=s.start;postTime(s.start,true);
    if(video.current?.readyState>=1) {
      const target=mediaTime(s,s.start,false,offset);
      if(target>=0&&target<=video.current.duration)video.current.currentTime=target;
      else setNotice('This sequence lies outside the attached media.');
    }

  }

  function updateCues(nextCues) {
    const next={...data,segments:data.segments.map(s=>s===segment?{...s,cues:nextCues}:s)};
    validate(next);setData(next);
  }

  function startNew() {
    video.current?.pause();setSelection(null);
    const t=Math.max(segment.start,Math.min(Math.round(frameTime.current??time),segment.end-1));
    setEditor({kind:'lane',label:'',start:t/1000,end:Math.min(t+3000,segment.end)/1000});
    setDrawing(null);
  }

  function selectCue(cue) {
    video.current?.pause();setSelection(cue.id);setDrawing(null);
    setEditor({kind:cue.kind,label:cue.label,start:cue.start/1000,end:cue.end/1000,
      note:cue.note??'',geometry:cue.geometry,keyframes:cue.keyframes});
    seek(cue.start);
  }

  function draw(view,keyframe=false,kind=editor?.kind) {
    if(!kind)return;
    video.current?.pause();
    setDrawing({view,kind,points:[],keyframe,t:Math.round(frameTime.current??time)});
  }

  function tap(e,view) {
    if(!drawing || drawing.view!==view)return;
    const p=canvasPoint(e,data,view);
    if(!p)return;
    const limit=drawing.kind==='calibrate'?4:32;
    if(drawing.points.length<limit)setDrawing({...drawing,points:[...drawing.points,p]});
  }

  function finishDrawing() {
    const min=pointsNeeded[drawing.kind];
    if(drawing.points.length<min) {setNotice('Mark at least '+min+' points.');return;}
    if(drawing.kind==='calibrate') {
      setCalibration(drawing.points);
      setSetup(s=>({...s,calStart:drawing.t/1000,calEnd:Math.min(segment.end/1000,drawing.t/1000+15)}));
      setTab('analysis');setDrawing(null);return;
    }
    const target=drawing.view==='video'?'image':'pitch';
    if(drawing.keyframe) {
      const list=editor.keyframes??[];
      const current=list.find(k=>k.t===drawing.t);
      const geometry={...current?.geometry,[target]:drawing.points};
      setEditor({...editor,keyframes:[...list.filter(k=>k.t!==drawing.t),{t:drawing.t,geometry}].sort((a,b)=>a.t-b.t)});
    } else setEditor({...editor,geometry:{...editor.geometry,[target]:drawing.points}});
    setDrawing(null);
  }

  function saveCue() {
    try {
      const id=selection??('cue-'+(crypto.randomUUID?.()??Date.now().toString(36)+'-'+Math.random().toString(36).slice(2)));
      const cue={...editor,id,start:Math.round(Number(editor.start)*1000),end:Math.round(Number(editor.end)*1000)};
      updateCues([...cues.filter(c=>c.id!==id),cue].sort((a,b)=>a.start-b.start||a.id.localeCompare(b.id)));
      setSelection(id);setDrawing(null);setNotice('Saved to the current timeline. Export JSON to retain it.');
      seek(cue.start);
    } catch(e){setNotice(e.message);}
  }

  function removeCue() {
    updateCues(cues.filter(c=>c.id!==selection));setEditor(null);setSelection(null);setDrawing(null);
  }

  async function applyAnalysis(generated, identifier) {
    generated.source.provenance=provenance(inputSource,description);
    setData(generated);setSegment(generated.segments[0].id);setHlsUrl(null);
    if(inputSource?.kind==='veo'&&identifier) {
      setMediaUrl({kind:'direct',url:'/api/jobs/'+identifier+'/source',name:generated.title??'Veo match'});
    }
    setSelection(null);setEditor(null);setDrawing(null);setTab('review');
    seekNext.current=generated.segments[0].start;setNotice(generated.coverage);
  }

  async function pollAnalysis(identifier) {
    const token=polling.current;
    while(token===polling.current) {
      const res=await fetch('/api/jobs/'+identifier);
      if(!res.ok)throw new Error('Could not fetch analysis status.');
      const status=await res.json();
      if(token!==polling.current)return;
      setJob(status.message+(status.state==='running'?' · '+Math.round(status.progress*100)+'%':''));
      if(status.state==='cancelled')throw new Error('Analysis cancelled.');
      if(status.state==='interrupted')throw new Error(status.message);
      if(status.state==='error')throw new Error(status.error??status.message);
      if(status.state==='done') {
        const timeline=await fetch('/api/jobs/'+identifier+'/timeline');
        if(!timeline.ok)throw new Error('Could not read the generated timeline.');
        const generated=importTimeline(await timeline.json());
        if(token!==polling.current)return;
        await applyAnalysis(generated, identifier);
        return;
      }
      await new Promise(resolve=>setTimeout(resolve,1000));
    }
  }

  function buildAnalysisOptions() {
    const config={title:data?.title,offset,pitch:[Number(setup.length),Number(setup.width)],
      sampleHz:Number(setup.sampleHz),teams:[
        {id:'a',name:setup.teamA,color:setup.colorA,classify:setup.classify},
        {id:'b',name:setup.teamB,color:setup.colorB,classify:setup.classify}]};
    if(Number(setup.start)>0) config.start=Number(setup.start);
    if(Number(setup.end)>0) config.end=Number(setup.end);
    return config;
  }

  async function analyze() {
    const token=++polling.current;
    setBusy(true);setRetryable(false);setJobId('');activeJob.current='';
    setJob(file?'Uploading source…':'Downloading source…');
    const config=buildAnalysisOptions();
    if(calibration) config.calibration={mode:'fixed',image:calibration,start:Number(setup.calStart)*1000,end:Number(setup.calEnd)*1000};
    const controller=new AbortController();uploadAbort.current=controller;
    try {
      let submitted;
      if(inputSource?.kind==='veo') {
        setJob('Requesting the Veo recording…');
        const response=await fetch('/api/jobs/veo',{method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({url:inputSource.url,options:config})});
        const body=await response.json();
        if(!response.ok)throw new Error(typeof body.detail==='string'?body.detail:'Could not start the Veo analysis.');
        submitted=body;
        if(token!==polling.current){
          try { await fetch('/api/jobs/'+submitted.id+'/cancel',{method:'POST'}); } catch {}
          return;
        }
        setJob('Veo recording queued for download…');
      } else {
        const recording=file??await downloadSource(directSource);
        if(token!==polling.current)return;
        submitted=await uploadFile(recording,{options:config,signal:controller.signal,onProgress:progress=>{
          if(token===polling.current)setJob('Uploading source… '+Math.round(progress*100)+'%');
        }});
        if(token!==polling.current){
          try { await fetch('/api/jobs/'+submitted.id+'/cancel',{method:'POST'}); } catch {}
          return;
        }
      }
      activeJob.current=submitted.id;setJobId(submitted.id);
      await pollAnalysis(submitted.id);
    } catch(e){
      if(token===polling.current){
        setNotice(e.message);setJob('Analysis failed.');
        if(activeJob.current)setRetryable(true);
      }
    } finally{uploadAbort.current=null;if(token===polling.current)setBusy(false);}
  }

  async function cancelAnalysis() {
    const identifier=activeJob.current;
    uploadAbort.current?.abort();
    ++polling.current;setBusy(false);setJob('Cancelling…');
    if(identifier) {
      try { await fetch('/api/jobs/'+identifier+'/cancel',{method:'POST'}); }
      catch { /* the poll already stopped; the server remains the owner */ }
    }
    setJob('Analysis cancelled.');setRetryable(Boolean(identifier));
  }

  async function retryAnalysis() {
    const identifier=activeJob.current;
    if(!identifier)return;
    const token=++polling.current;
    setBusy(true);setRetryable(false);setJob('Retrying analysis…');
    try {
      const response=await fetch('/api/jobs/'+identifier+'/retry',{method:'POST'});
      const status=await response.json();
      if(!response.ok)throw new Error(typeof status.detail==='string'?status.detail:'Could not retry analysis.');
      if(token!==polling.current)return;
      await pollAnalysis(identifier);
    } catch(e){if(token===polling.current){setNotice(e.message);setJob('Analysis failed.');setRetryable(true);}}
    finally{if(token===polling.current)setBusy(false);}
  }

  function openLink(attachMedia=false) {
    try {
      const next=parseSource(link);
      if(attachMedia && next.kind!=='direct')throw new Error('To attach media to a hosted match, supply a direct video file URL.');
      ++mediaRequest.current;++polling.current;setFrames([]);
      video.current?.pause();setHlsUrl(null);
      if(attachMedia)setMediaUrl(next);else {setInputSource(next);setMediaUrl(null);}
      setMedia(null);setFile(null);setBusy(false);setJob('');setIdentity(null);setIdentityOverride(false);
      setCalibration(null);setDrawing(null);setEditor(null);setSelection(null);setOffset(0);setPlaying(false);
      if(next.kind==='direct') {
        setData(emptyTimeline(next.name,[16,9],1));setSegment('match');
        newFile.current={attach:false,name:next.name};
        seekNext.current=0;setTab('review');setNotice('Direct recording selected.');
      } else {
        setData(null);setSegment(null);newFile.current=null;seekNext.current=null;
        setTab(next.kind==='veo'?'analysis':'source');
        setNotice(next.kind==='veo'?'Veo match linked. Set the team colors and generate the timeline; the server downloads the follow-cam recording.':
          'YouTube source linked. Use the embedded player to review, or attach authorized footage for frame analysis.');
      }
    } catch(e) {setNotice(e.message);}
  }

  async function importLocal() {
    const token=++polling.current;
    setBusy(true);setRetryable(false);setJobId('');activeJob.current='';
    setJob('Importing local footage…');
    try {
      const response=await fetch('/api/jobs/local',{method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({path:localPath,options:buildAnalysisOptions()})});
      const body=await response.json();
      if(!response.ok) throw new Error(typeof body.detail==='string'?body.detail:'Could not import the local file.');
      if(token!==polling.current){
        try { await fetch('/api/jobs/'+body.id+'/cancel',{method:'POST'}); } catch {}
        return;
      }
      activeJob.current=body.id;setJobId(body.id);
      await pollAnalysis(body.id);
    } catch(e){
      if(token===polling.current){setNotice(e.message);setJob('Local import failed.');}
    } finally{if(token===polling.current)setBusy(false);}
  }

  function updateShirt(id,value) {
    const shirt=value===''?null:Number(value);
    if(shirt!==null && (!Number.isInteger(shirt)||shirt<0||shirt>999))return;
    setData({...data,actors:{...data.actors,[id]:{...data.actors[id],shirt}}});
  }

  function changeRate(value) {setRate(value);if(video.current)video.current.playbackRate=value;}
  function play() {
    const v=video.current;
    if(!v||!source)return;
    if(v.paused) {
      if(v.ended || time>=segment.end)seek(segment.start);
      v.play().catch(e=>setNotice(e.message));
    } else v.pause();
  }

  async function autoCalibrate() {
    const v=video.current;
    if(!v || v.readyState<2 || v.seeking) {
      setNotice('Wait for a decoded video frame before calibrating.');
      return;
    }
    v.pause();
    const canvas=document.createElement('canvas');
    const scale=Math.min(1,1280/v.videoWidth,720/v.videoHeight);
    canvas.width=Math.max(1,Math.round(v.videoWidth*scale));
    canvas.height=Math.max(1,Math.round(v.videoHeight*scale));
    try {
      canvas.getContext('2d').drawImage(v,0,0,canvas.width,canvas.height);
      const image=canvas.toDataURL('image/jpeg',.85);
      setNotice('Looking for pitch lines…');
      const response=await fetch('/api/calibration/suggest',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({image,pitch:[Number(setup.length),Number(setup.width)]})});
      const body=await response.json();
      if(!response.ok) throw new Error(typeof body.detail==='string'?body.detail:'Calibration failed.');
      if(!body.corners) {
        setNotice('No usable pitch lines. Mark the four corners manually.'
          +(body.warnings?' '+body.warnings.join(' '):''));
        return;
      }
      const sx=(data.source?.size?.[0]??v.videoWidth)/canvas.width;
      const sy=(data.source?.size?.[1]??v.videoHeight)/canvas.height;
      setCalibration(body.corners.map(([x,y])=>[Math.round(x*sx*100)/100,Math.round(y*sy*100)/100]));
      const start=Math.round((frameTime.current??time)/1000*1000)/1000;
      setSetup(s=>({...s,calStart:start,calEnd:Math.min(segment?.end??time,start+15)}));
      setNotice('Pitch lines detected with confidence '+body.confidence
        +'. Verify the corners before analysis.'+(body.warnings?' '+body.warnings.join(' '):''));
    } catch(error) {
      setNotice(error.name==='SecurityError'
        ?'This media host restricts frame capture. Attach an authorized local copy.':error.message);
    }
  }

  // ---- Radar controls ----
  function radarZoomIn() {
    radarZoom.current = Math.min(3, radarZoom.current * 1.25);
    render(frameTime.current ?? time);
  }
  function radarZoomOut() {
    radarZoom.current = Math.max(0.4, radarZoom.current / 1.25);
    render(frameTime.current ?? time);
  }
  function radarReset() {
    radarZoom.current = 1;
    radarPan.current = {x:0, y:0};
    render(frameTime.current ?? time);
  }
  function radarPanBy(dx, dy) {
    radarPan.current = {x: radarPan.current.x + dx, y: radarPan.current.y + dy};
    render(frameTime.current ?? time);
  }

  function handleKeyDown(e) {
    if (tab !== 'review') return;
    switch(e.key) {
      case 'ArrowLeft': e.preventDefault(); radarPanBy(-30, 0); break;
      case 'ArrowRight': e.preventDefault(); radarPanBy(30, 0); break;
      case 'ArrowUp': e.preventDefault(); radarPanBy(0, -30); break;
      case 'ArrowDown': e.preventDefault(); radarPanBy(0, 30); break;
      case '=': case '+': e.preventDefault(); radarZoomIn(); break;
      case '-': e.preventDefault(); radarZoomOut(); break;
      case '0': e.preventDefault(); radarReset(); break;
    }
  }

  useEffect(()=>{
    window.addEventListener('keydown', handleKeyDown);
    return ()=>window.removeEventListener('keydown', handleKeyDown);
  },[]);

  // Radar canvas mouse drag + wheel
  useEffect(()=>{
    const r = radar.current;
    if(!r) return;
    let startX=0, startY=0, startPan={x:0,y:0};
    function onDown(e){
      radarDrag.current.active=true;
      radarDrag.current.start={x:e.clientX,y:e.clientY};
      radarDrag.current.pan={x:radarPan.current.x,y:radarPan.current.y};
      r.setPointerCapture(e.pointerId);
    }
    function onMove(e){
      if(!radarDrag.current.active) return;
      const dx = e.clientX - radarDrag.current.start.x;
      const dy = e.clientY - radarDrag.current.start.y;
      radarPan.current = {x: radarDrag.current.pan.x + dx, y: radarDrag.current.pan.y + dy};
      render(frameTime.current ?? time);
    }
    function onUp(){
      radarDrag.current.active=false;
      r.releasePointerCapture();
    }
    function onWheel(e){
      e.preventDefault();
      const zoomFactor = e.deltaY > 0 ? 1/1.1 : 1.1;
      const oldZ = radarZoom.current;
      radarZoom.current = Math.min(3, Math.max(0.4, oldZ * zoomFactor));
      // Zoom toward cursor position
      const rect = r.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const zoomDelta = radarZoom.current - oldZ;
      // Adjust pan to keep cursor position fixed
      const scale = 1080 * 1.5; // rough pitch width * scale factor approximation
      radarPan.current.x -= (cx - rect.width/2) * (zoomFactor - 1) * 0.5;
      radarPan.current.y -= (cy - rect.height/2) * (zoomFactor - 1) * 0.5;
      render(frameTime.current ?? time);
    }
    r.addEventListener('pointerdown', onDown);
    r.addEventListener('pointermove', onMove);
    r.addEventListener('pointerup', onUp);
    r.addEventListener('pointercancel', onUp);
    r.addEventListener('wheel', onWheel, {passive:false});
    return ()=>{
      r.removeEventListener('pointerdown', onDown);
      r.removeEventListener('pointermove', onMove);
      r.removeEventListener('pointerup', onUp);
      r.removeEventListener('pointercancel', onUp);
      r.removeEventListener('wheel', onWheel);
    };
  },[]);

  function captureCoachFrame() {
    const v=video.current;
    if (!v || v.readyState<2 || v.seeking) {
      setNotice('Wait for a decoded video frame before capturing it.');
      return;
    }
    v.pause();
    const t=Math.round(v.currentTime*1000+offset);
    if (!Number.isSafeInteger(t) || t<0) {
      setNotice('This frame has no valid source timestamp.');
      return;
    }
    const canvas=document.createElement('canvas');
    const scale=Math.min(1,768/v.videoWidth,768/v.videoHeight);
    canvas.width=Math.max(1,Math.round(v.videoWidth*scale));
    canvas.height=Math.max(1,Math.round(v.videoHeight*scale));
    try {
      canvas.getContext('2d').drawImage(v,0,0,canvas.width,canvas.height);
      const encoded=canvas.toDataURL('image/jpeg',.78);
      if (!encoded.startsWith('data:image/jpeg;base64,')) throw new Error('JPEG encoding failed');
      const jpeg=encoded.split(',')[1];
      if (jpeg.length>700000) throw new Error('Frame encoding exceeds the size limit');
      setFrames(list=>[...list,{id:crypto.randomUUID?.()??String(Date.now()),t,jpeg}].slice(0,3));
      setTab('coach');
      setNotice('Frame selected. Run the prompt to send it to the chosen provider.');
    } catch (error) {
      setNotice(error.name==='SecurityError'?'This media host restricts frame capture. Attach an authorized local copy.':error.message);
    }
  }

  function switchTab(next) {
    video.current?.pause();setTab(next);
    if(next==='review')seekNext.current=frameTime.current??time;
  }

  const [attach,setAttach]=useState(false);
  const drawingHelp=drawing?.kind==='calibrate'?'Mark four pitch corners in order: top left, top right, bottom right, bottom left.':
    drawing?'Click the '+(drawing.view==='video'?'video':'pitch')+' to place points.':'';
  return <>
    <header className="appbar">
      <div className="brand"><div className="logo" aria-hidden="true">N</div><div><strong>Neurovision</strong><small>Football Studio</small></div></div>
      <nav aria-label="Workspace">{[['source','Source'],['review','Review'],['analysis','Analyze'],['report','Player report'],['coach','LLM coach']].map(([key,title])=>
        <button key={key} className={tab===key?'active':''} onClick={()=>switchTab(key)}>{title}</button>)}</nav>
      <div className="files">
        <button onClick={()=>{setAttach(false);mediaInput.current.click();}}>New video</button>
        <button onClick={()=>{setAttach(true);mediaInput.current.click();}}>Attach source</button>
        <button onClick={()=>overlayInput.current.click()}>Import JSON</button>
        <button className="primary" disabled={!data} onClick={()=>exportJson({...data,source:{...data.source,offset,provenance:provenance(inputSource,description)??data.source.provenance}})}>Export JSON</button>
        <button disabled={!data} onClick={()=>{try{exportSidecar(data,'vtt');setNotice('WebVTT annotations exported.');}catch(error){setNotice(error.message);}}}>Export WebVTT</button>
        <button disabled={!data} onClick={()=>{try{exportSidecar(data,'srt');setNotice('SRT annotations exported.');}catch(error){setNotice(error.message);}}}>Export SRT</button>
        <input ref={mediaInput} type="file" accept="video/*,.mkv,.mov" aria-label="Video file" hidden
          onChange={e=>{openMedia(e.target.files[0],attach);e.target.value='';}}/>
        <input ref={overlayInput} type="file" accept=".json,application/json" aria-label="Annotation JSON" hidden
          onChange={e=>{openTimeline(e.target.files[0]);e.target.value='';}}/>
      </div>
    </header>
    <main>
      <div className="mast"><div><h1>{data?.title??'Football Studio'}</h1>
        <p>{file?.name??inputSource?.kind??'Local review'}{data&&'  /  '+data.segments.length+' sequences'}</p></div>
      </div>
      <div className="notice" role="status">{notice}</div>
      {identityBlocked&&<div className="notice mismatch" role="alert">
        <strong>Source mismatch.</strong> {identity.detail} Overlays are hidden to prevent wrong-source evidence.
        {' '}<button type="button" onClick={()=>setIdentityOverride(true)}>Use this file anyway</button>
      </div>}
      {tab==='source'&&<section className="card analysis">
        <div className="panel-title"><div><h2>Match source</h2><p>Veo match link, YouTube video, direct video URL, or local recording</p></div></div>
        <div className="form">
          <label className="field">Source URL<input type="url" value={link} onChange={e=>setLink(e.target.value)}
            placeholder="https://…" onKeyDown={e=>{if(e.key==='Enter')openLink();}}/></label>
          <div className="actions"><button className="primary" disabled={!link.trim()} onClick={()=>openLink()}>Open link</button>
            <button onClick={()=>{setAttach(false);mediaInput.current.click();}}>Choose recording</button>
            {['youtube','veo'].includes(inputSource?.kind)&&<button disabled={!link.trim()}
              onClick={()=>openLink(true)}>Attach direct media URL</button>}</div>
          <label className="field">Source description<textarea maxLength="3000" value={description}
            placeholder="Teams, competition, period, point of interest, or footage notes"
            onChange={e=>setDescription(e.target.value)}/></label>
          {inputSource?.kind==='veo'&&<div>
            <a href={inputSource.url} target="_blank" rel="noreferrer">Open match in Veo</a>
            <p className="muted">Attach the authorized Follow Cam MP4 export for frame analysis and overlays.</p>
          </div>}
          {inputSource?.kind==='youtube'&&<div>
            <iframe className="media-preview" title="YouTube source preview" src={inputSource.embed}
              referrerPolicy="strict-origin-when-cross-origin" allow="encrypted-media; picture-in-picture; web-share" allowFullScreen/>
            <a href={inputSource.url} target="_blank" rel="noreferrer">Watch on YouTube</a>
            <p className="muted">Attach an authorized copy of the recording for frame analysis and overlays.</p>
          </div>}
          <label className="field">Local footage path (inside data/)<input value={localPath}
            placeholder="veo/community-20240720.mp4" onChange={e=>setLocalPath(e.target.value)}/></label>
          <div className="actions"><button disabled={!localPath.trim()||busy} onClick={importLocal}>Import local footage</button></div>
          {directSource&&<button onClick={()=>switchTab('review')}>Open video player</button>}
        </div>
      </section>}
      {tab==='review'&&!data&&<section className="card pad">Open a source or import a timeline to begin.</section>}
      {tab==='review'&&data&&segment&&<>
        {drawing&&<div className="drawingbar"><strong>{drawingHelp}</strong><span>{drawing.points.length} points</span>
          <button onClick={()=>setDrawing({...drawing,points:drawing.points.slice(0,-1)})}>Undo point</button>
          <button onClick={()=>setDrawing(null)}>Cancel</button>
          <button className="primary" onClick={finishDrawing}>Use drawing</button></div>}
        <div className="stages">
          <section className="card stage"><div className="panel-title"><h2>Source video</h2>
            <time>{format(time,true)}</time><button type="button" disabled={!source||frames.length>=3||identityBlocked} onClick={captureCoachFrame}>Capture for LLM</button></div>
            <div className="screen">
              {source?<video ref={video} src={hlsUrl?undefined:source} preload="metadata" playsInline muted={muted}
                onLoadedMetadata={videoReady} onPlay={()=>setPlaying(true)} onPause={()=>setPlaying(false)}
                onSeeked={()=>{if(video.current)postTime(sourceTime(segment,video.current.currentTime,false,offset),true);}}
                onError={()=>setNotice('The browser could not play this format. Attach a clean H.264 MP4 copy with matching timing.')}/>
              :<span>Attach the source video for this timeline.</span>}
              <canvas ref={videoCanvas} className={drawing?.view==='video'?'drawing':''}
                onClick={e=>tap(e,'video')} aria-label="Annotations on source video"/>
            </div>
            <div className="panel-foot"><label><input type="checkbox" checked={layers.video}
              onChange={e=>setLayers({...layers,video:e.target.checked})}/> Draw on video</label>
              {<label>Source offset (s)<input type="number" step=".001" value={offset/1000}
                onChange={e=>{const n=Number(e.target.value)*1000;setOffset(n);setFrames([]);if(video.current)postTime(n+video.current.currentTime*1000,true);}}/></label>}
              {hlsUrl?<button type="button" onClick={()=>{setHlsUrl(null);setNotice('Using the original source file.');}}>Use source file</button>:
                <button type="button" disabled={!jobId} title={jobId?'Generate timestamped HLS segments from the analyzed job':'Analyze a recording first'}
                  onClick={()=>{setHlsUrl('/api/jobs/'+jobId+'/hls/index.m3u8');setNotice('Generating HLS segments from the source…');}}>HLS playback</button>}</div>
          </section>
          <section className="card stage"><div className="panel-title"><h2>Top-down radar</h2>
            <span className="muted">{phase?.label??'Pitch view'}</span></div>
            <div className="screen radar"><canvas ref={radar} className={drawing?.view==='radar'?'drawing':''}
              onClick={e=>tap(e,'radar')} aria-label="Top-down tactical radar"/></div>
            <div className="panel-foot">{data.teams.map(team=><span key={team.id} className="team">
              <i style={{background:team.color}}/>{team.name}</span>)}</div>
            <div className="radar-controls">
              <button type="button" onClick={radarZoomOut} title="Zoom out (−)">−</button>
              <button type="button" onClick={radarReset} title="Reset view (0)">↻</button>
              <button type="button" onClick={radarZoomIn} title="Zoom in (+)">+</button>
              <span className="muted">Zoom: {(radarZoom.current*100).toFixed(0)}%</span>
              <span className="muted">Drag to pan · Arrows to pan · Wheel to zoom</span>
            </div>
          </section>
        </div>
        <section className="card timeline">
          <div className="transport">
            <button type="button" className="primary" onClick={play} disabled={!source}>{playing?'Pause':'Play'}</button>
            <button onClick={()=>seek(time-100)} aria-label="Back one tenth second">−0.1 s</button>
            <button onClick={()=>seek(time+100)} aria-label="Forward one tenth second">+0.1 s</button>
            <div className="seek"><div className="marks">{cues.filter(c=>c.kind==='phase').map(c=>
              <span key={c.id} title={c.label} style={{left:(c.start-segment.start)/(segment.end-segment.start)*100+'%',
                width:(c.end-c.start)/(segment.end-segment.start)*100+'%'}}/>)}</div>
              <input aria-label="Source timeline" type="range" min={segment.start} max={segment.end}
                value={Math.max(segment.start,Math.min(segment.end,Math.round(time)))} onChange={e=>seek(Number(e.target.value))}/></div>
            <select aria-label="Playback speed" value={rate} onChange={e=>changeRate(Number(e.target.value))}>
              {[.25,.5,1,1.5,2].map(n=><option key={n}>{n}</option>)}</select>
            <button onClick={()=>setMuted(!muted)}>{muted?'Unmute':'Mute'}</button>
          </div>
          <div className="layers">{Object.entries({players:'Players',speeds:'Speeds',tactics:'Tactics',ball:'Ball',
            footprint:'Camera area',referee:'Referee',goals:'Goals',areas:'Areas',lines:'Lines',
            marks:'Marks',tags:'Tags',annotations:'Annotations',metadata:'Metadata',trails:'Trails',landmarks:'Landmarks'}).map(([k,name])=>
            <label key={k}><input type="checkbox" checked={layers[k]} onChange={e=>setLayers({...layers,[k]:e.target.checked})}/>{name}</label>)}</div>
        </section>
        <div className="workspace">
          <section className="card list"><div className="panel-title"><h2>Sequences</h2></div>
            {data.segments.map(s=><button key={s.id} aria-current={s===segment} onClick={()=>pickSegment(s)}>
              <time>{format(s.start)}</time><span>{s.title}</span></button>)}</section>
          <section className="card list"><div className="panel-title"><h2>Annotations</h2>
            <button disabled={identityBlocked} onClick={startNew}>Add annotation</button>
            <button disabled={identityBlocked||!segment} onClick={()=>{
              const t=Math.max(segment.start,Math.min(Math.round(frameTime.current??time),segment.end-1));
              setEditor({kind:'mark',label:'',start:t/1000,end:Math.min(t+1500,segment.end)/1000});
              setDrawing(null);}}>Add mark</button></div>
            <div className="cue-list">{!cues.length&&<p className="muted">No annotations yet.</p>}
            {cues.map(c=><button key={c.id} aria-current={c.id===selection} onClick={()=>selectCue(c)}>
              <time>{format(c.start,true)}</time><span>{c.label||KINDS[c.kind][0]}</span></button>)}</div></section>
          <section className="card"><div className="panel-title"><h2>Annotation editor</h2></div>
            {identityBlocked?<p className="pad muted">Resolve or acknowledge the source mismatch before editing annotations.</p>
              :!editor?<p className="pad muted">Select an annotation or add a new one.</p>:<div className="form">
              <label className="field">Type<select aria-label="Annotation type" value={editor.kind} onChange={e=>setEditor({...editor,kind:e.target.value})}>
                {Object.entries(KINDS).map(([k,[name]])=><option key={k} value={k}>{name}</option>)}</select></label>
              <label className="field">Label<input value={editor.label} maxLength="120" onChange={e=>setEditor({...editor,label:e.target.value})}/></label>
              <div className="two">{[['start','Start (source s)'],['end','End (source s)']].map(([key,label])=>
                <label key={key} className="field">{label}<input type="number" value={editor[key]} step=".001"
                  onChange={e=>setEditor({...editor,[key]:e.target.value})}/></label>)}</div>
              <label className="field">Coaching note<textarea value={editor.note??''} onChange={e=>setEditor({...editor,note:e.target.value})}/></label>
              {editor.kind!=='phase'&&<><div className="actions"><button onClick={()=>draw('video')}>Draw on video</button>
                <button onClick={()=>draw('radar')}>Draw on pitch</button></div>
                <div className="actions"><button onClick={()=>draw('video',true)}>Video keyframe</button>
                  <button onClick={()=>draw('radar',true)}>Pitch keyframe</button></div></>}
              {!!editor.keyframes?.length&&<p className="muted">{editor.keyframes.length} keyframes</p>}
              <div className="actions"><button className="primary" onClick={saveCue}>Save annotation</button>
                {selected&&<button onClick={removeCue}>Remove</button>}</div>
            </div>}
          </section>
        </div>
      </>}
      {tab==='analysis'&&<section className="card analysis">
        <div className="panel-title"><div><h2>Analyze a recording</h2><p>{detector?'Local detector: '+detector:'Local analysis server unavailable'}</p></div></div>
        <div className="form">
          <div className="two">{[['teamA','Team A'],['teamB','Team B']].map(([key,label])=><label className="field" key={key}>{label}
            <input maxLength="80" value={setup[key]} onChange={e=>setSetup({...setup,[key]:e.target.value})}/></label>)}</div>
          <div className="two">{[['colorA','Team A kit'],['colorB','Team B kit']].map(([key,label])=><label className="field" key={key}>{label}
            <input type="color" value={setup[key]} onChange={e=>setSetup({...setup,[key]:e.target.value,classify:true})}/></label>)}</div>
          <label><input type="checkbox" checked={setup.classify} onChange={e=>setSetup({...setup,classify:e.target.checked})}/> Use kit colors for team candidates</label>
          <div className="two">{[['length','Pitch length (m)'],['width','Pitch width (m)']].map(([key,label])=><label className="field" key={key}>{label}
            <input type="number" min="1" value={setup[key]} onChange={e=>setSetup({...setup,[key]:e.target.value})}/></label>)}</div>
          <label className="field">Analysis samples per second<input type="number" min="2" max="12" value={setup.sampleHz}
            onChange={e=>setSetup({...setup,sampleHz:e.target.value})}/></label>
          <div className="two">{[['start','Analysis start (source s)'],['end','Analysis end (source s)']].map(([key,label])=>
            <label key={key} className="field">{label}<input type="number" step=".001" value={setup[key]}
              onChange={e=>setSetup({...setup,[key]:e.target.value})}/></label>)}</div>
          <div className="actions"><button disabled={!canAnalyze||!segment} onClick={()=>{setTab('review');draw('video',false,'calibrate');}}>
            {calibration?'Replace fixed-camera corners':'Mark fixed-camera corners'}</button>
            <button disabled={!source||busy} onClick={autoCalibrate}>Auto-calibrate from frame</button>
            {calibration&&<button onClick={()=>setCalibration(null)}>Clear corners</button>}</div>
          {calibration&&<div className="two">{[['calStart','Calibration start (source s)'],['calEnd','Calibration end (source s)']].map(([key,label])=>
            <label key={key} className="field">{label}<input type="number" step=".001" value={setup[key]}
              onChange={e=>setSetup({...setup,[key]:e.target.value})}/></label>)}</div>}
          <p className="muted">{file?.name??directSource?.name??(inputSource?.kind==='veo'?'Veo match (downloaded by the server)':'Attach the recording to analyze its frames.')} Full-pitch calibration requires four visible corners and a fixed camera.
            An analysis creates a new timeline, so export current edits before running it.</p>
          <div className="actions">
            <button className="primary" disabled={!canAnalyze||!detector||busy} onClick={analyze}>{busy?'Analyzing…':'Generate timeline'}</button>
            {busy&&jobId&&<button type="button" onClick={cancelAnalysis}>Cancel analysis</button>}
            {!busy&&retryable&&<button type="button" onClick={retryAnalysis}>Retry analysis</button>}
          </div>
          <p role="status">{job}</p>
        </div>
      </section>}
      {tab==='report'&&data&&<Report data={data} onIdentity={updateShirt}/>}
      {tab==='report'&&!data&&<section className="card pad">Open an analyzed recording to view player metrics.</section>}
      <Coach data={data} segment={segment} description={description} hidden={tab!=='coach'}
        frames={frames} onRemoveFrame={id=>setFrames(items=>items.filter(frame=>frame.id!==id))}
        available={Boolean(detector)} onSeek={timestamp=>{seekNext.current=timestamp;postTime(timestamp,true);setTab('review');}}/>
    </main>
  </>;
}

createRoot(document.getElementById('root')).render(<Studio/>);
