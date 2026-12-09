import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {activeCues,emptyTimeline,frameAt,geometryAt,importTimeline,layerAllows,mediaTime,sourceTime,validate} from '../src/timeline.js';

test('public demo validates and includes timed tactics and ball observations',async()=>{
  const data=importTimeline(JSON.parse(await readFile(new URL('./fixtures/synthetic.json',import.meta.url))));
  const s=data.segments[0];
  assert.ok(s.frames.every(f=>f.ball?.pitch.length===2));
  assert.ok(s.cues.some(c=>c.kind==='pass'));
  assert.ok(s.cues.some(c=>c.kind==='phase'));
  assert.deepEqual(frameAt(s.frames,3500).players.a8.pitch,[39.8,31.25]);
});

test('legacy sidecar maps a synthetic proxy to its source timestamps',()=>{
  const data=importTimeline({
    schema:'neurovision.football-overlay',version:1,match:{title:'Example'},
    coordinate_space:{source_image_px:[320,180],pitch_display_m:[100,60]},
    teams:[{id:'a',name:'Example A',color:'#101923'}],
    sample_proxies:{example:{time_map:[{source_ms:9000,sample_ms:0},{source_ms:10000,sample_ms:500}]}},
    observations:{example:[{time_ms:9000,players:[{track_id:'a1',team_id:'a',
      shirt_number:5,source_px:[11,20],pitch_m:[2,3],estimated_speed_kmh:9}]}]},
    clips:[{id:'one',title:'Example',segment:'example',in_source_ms:9000,
      out_source_ms_exclusive:10000,phases:[{time_ms:9000,name:'Build-up'}],events:[]}],
  });
  const s=data.segments[0];
  assert.equal(mediaTime(s,9500,true,0),.25);
  assert.equal(sourceTime(s,.25,true,0),9500);
  assert.equal(data.actors.a1.shirt,5);
});

test('half-open intervals and motion are deterministic when seeking into an animation',()=>{
  const data=emptyTimeline('Unseen match',[1280,720],2000);
  const s=data.segments[0];
  const cue={id:'shape',kind:'transition',label:'Defence into attack',start:100,end:500,keyframes:[
    {t:100,geometry:{pitch:[[10,10],[30,10]]}},{t:500,geometry:{pitch:[[30,20],[50,20]]}},
  ]};
  s.cues.push(cue);
  validate(data);
  assert.deepEqual(activeCues(s,100),[cue]);
  assert.deepEqual(activeCues(s,500),[]);
  assert.deepEqual(geometryAt(cue,300,{},'radar'),[[20,15],[40,15]]);
  assert.deepEqual(geometryAt(cue,300,{},'video'),[]);
});

test('camera cuts and missing observations do not produce interpolated radar positions',()=>{
  const players={p1:{pitch:[2,2],image:[20,20]}};
  const frames=[{t:0,shot:0,players,ball:{pitch:[3,3]}},
    {t:150,shot:1,players,ball:{pitch:[5,5]}}];
  assert.deepEqual(frameAt(frames,75).players,{});
  assert.equal(frameAt(frames,75).ball,null);
  assert.equal(frameAt(frames,150).ball.pitch[0],5);
});

test('tracked anchors and source offsets have independent coordinate and time spaces',()=>{
  const a={geometry:{image:[{actor:'p'},[140,100]],pitch:[{actor:'p'},[14,10]]}};
  const f={players:{p:{image:[200,150],pitch:[20,15]}}};
  assert.deepEqual(geometryAt(a,100,f,'video'),[[200,150],[140,100]]);
  assert.deepEqual(geometryAt(a,100,f,'radar'),[[20,15],[14,10]]);
  assert.deepEqual(geometryAt(a,100,{players:{}},'radar'),[]);
  const s={};
  assert.equal(sourceTime(s,1.05,false,2000),3050);
  assert.equal(mediaTime(s,3050,false,2000),1.05);
});

test('source identity metadata is validated when present',()=>{
  const data=emptyTimeline('Identity',[1280,720],1000);
  data.source.sha256='a'.repeat(64);
  data.source.fingerprint={algorithm:'sha256-sampled-v1',digest:'b'.repeat(64),size:10,sample_bytes:10,offsets:[0]};
  validate(data);
  data.source.fingerprint.digest='short';
  assert.throws(()=>validate(data),/fingerprint/);
  data.source.fingerprint.digest='b'.repeat(64);
  data.source.fingerprint.offsets=[0,0];
  assert.throws(()=>validate(data),/fingerprint/);
  data.source.sha256='not-a-digest';
  assert.throws(()=>validate(data),/digest/);
});

test('marks, lines, areas and descriptions validate and follow layer rules',()=>{
  const data=emptyTimeline('Layers',[1280,720],1000);
  const s=data.segments[0];
  s.cues=[
    {id:'m',kind:'mark',label:'Goal mouth',start:100,end:300,geometry:{pitch:[[6,34]]}},
    {id:'l',kind:'line',label:'Run',start:300,end:500,geometry:{pitch:[[20,20],[40,30]]}},
    {id:'a',kind:'area',label:'Press zone',start:500,end:700,geometry:{pitch:[[10,10],[40,10],[40,40],[10,40]]}},
    {id:'d',kind:'description',label:'Set piece',start:700,end:900},
  ];
  validate(data);
  const layers={annotations:true,marks:true,tags:true,lines:true,areas:true,tactics:true,ball:true};
  assert.equal(layerAllows('mark',layers),true);
  assert.equal(layerAllows('line',layers),true);
  assert.equal(layerAllows('area',layers),true);
  assert.equal(layerAllows('description',layers),true);
  assert.equal(layerAllows('mark',{...layers,marks:false}),false);
  assert.equal(layerAllows('line',{...layers,lines:false}),false);
  assert.equal(layerAllows('area',{...layers,areas:false}),false);
  assert.equal(layerAllows('attack',{...layers,annotations:false}),false);
  assert.equal(layerAllows('ball',{...layers,ball:false}),false);
  assert.equal(layerAllows('event',{...layers,events:false}),false);
  assert.equal(layerAllows('formation',{...layers,formations:false}),false);
  assert.equal(layerAllows('transition',{...layers,tactics:false}),false);
});

test('events formations and tactics validate in segments',()=>{
  const data=emptyTimeline('Tactics',[1280,720],1000);
  data.actors.p1={label:'P1',team:'a',role:'attacker',formation_role:'attacker'};
  const s=data.segments[0];
  s.events=[
    {id:'ev1',kind:'goal',label:'Goal',start:100,end:200,actors:['p1'],pitch:[[104,34]],image:[[980,340]],note:'Ball in goal.'},
    {id:'ev2',kind:'ball_out',label:'Ball out',start:300,end:350,actors:[],pitch:[[110,50]],image:[[]],note:'Out of bounds.'},
  ];
  s.formations=[
    {id:'fm1',kind:'defense_block',label:'Defense Block',start:0,end:500,actors:[],pitch_positions:{}},
    {id:'fm2',kind:'attacking_block',label:'Attacking Block',start:500,end:1000,actors:[],pitch_positions:{}},
  ];
  s.tactics=[
    {id:'tc1',kind:'transition',label:'Defense to Attack',start:500,end:550,from_block:'defense_block',to_block:'attacking_block',actors:[],pitch_positions:{},note:'Team pushed forward.'},
  ];
  validate(data);
  assert.equal(layerAllows('event',{events:true}),true);
  assert.equal(layerAllows('formation',{formations:true}),true);
  assert.equal(layerAllows('transition',{tactics:true}),true);
  // Reject invalid event kind
  s.events.push({id:'ev3',kind:'invalid_event',label:'Bad',start:600,end:700});
  assert.throws(()=>validate(data),/Invalid event/);
});

test('analyzer start_ms intervals normalise to visible v2 spans',()=>{
  const data=emptyTimeline('Analyzer',[1280,720],10000);
  const s=data.segments[0];
  s.events=[{id:'goal-1',kind:'goal',label:'Goal',start_ms:2500,end_ms:2500,
    pitch:[[100,34]],image:[[900,300]],actors:[]}];
  s.formations=[{id:'block-1',kind:'defense_block',label:'Defense Block',start_ms:0,end_ms:2500,
    pitch_positions:{a:[20,20],b:[25,30],c:[30,25]},actors:[]}];
  s.tactics=[{id:'transition-1',kind:'transition',label:'Defense to Attack',start_ms:2500,end_ms:2500,
    pitch_positions:{},actors:[]}];
  validate(data);
  assert.equal(s.events[0].start,2500);
  assert.ok(s.events[0].end>s.events[0].start);
  assert.equal(s.formations[0].start,0);
  assert.equal(s.formations[0].end,2500);
  assert.ok(s.tactics[0].end>s.tactics[0].start);
});

test('radar interpolates across a 2 Hz sample gap',()=>{
  const frames=[
    {t:0,shot:0,players:{p1:{pitch:[2,2],image:[20,20]}},ball:{pitch:[3,3],image:[30,30]}},
    {t:500,shot:0,players:{p1:{pitch:[4,4],image:[40,40]}},ball:{pitch:[5,5],image:[50,50]}},
  ];
  const at=frameAt(frames,250);
  assert.deepEqual(at.players.p1.pitch,[3,3]);
  assert.deepEqual(at.ball.pitch,[4,4]);
});

test('rejects invalid keyframes, track references and cue timing',()=>{
  const data=emptyTimeline('Invalid',[1280,720],1000);
  const cue={id:'bad',kind:'lane',label:'Out of bounds',start:100,end:1100,geometry:{image:[[3,3],[4,4]]}};
  data.segments[0].cues=[cue];
  assert.throws(()=>validate(data),/interval/);
  cue.end=500;
  cue.geometry.image[1]={actor:'missing'};
  assert.throws(()=>validate(data),/actor reference/);
});

test('calibrated geometry can project into the opposite pane',()=>{
  const matrix=[2,0,10,0,2,5,0,0,1];
  const cue={geometry:{pitch:[[20,10],[30,11]]}};
  assert.deepEqual(geometryAt(cue,200,{projection:{image:matrix}},'video'),[[50,25],[70,27]]);
  assert.deepEqual(geometryAt(cue,200,{},'video'),[]);
});

test('source links distinguish hosted players from real media and do not export signed URL queries', async()=>{
  const {parseSource,provenance}=await import('../src/sources.js');
  const veo=parseSource('https://app.veo.co/matches/20261203-example/');
  assert.equal(veo.kind,'veo');
  const yt=parseSource('https://youtu.be/CH50zuS8DD0?t=30');
  assert.match(yt.embed,/youtube-nocookie\.com\/embed\/CH50zuS8DD0$/);
  const direct=parseSource('https://media.example/match.mp4?signature=private#t=23');
  assert.equal(provenance(direct,'first half').url,'https://media.example/match.mp4');
  assert.throws(()=>parseSource('javascript:alert(1)'),/HTTP/);
});
