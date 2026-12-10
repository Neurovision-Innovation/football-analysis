// Compact, bounded evidence rows for the LLM coach.
// Every row cites a start_ms the player can seek to, and the whole payload is
// capped so huge full-match timelines never exceed the server's API limit.

import {KINDS} from './timeline.js';

const TOTAL_CAP = 120;
const EVENT_CAP = 40;
const BLOCK_CAP = 15;
const TRANSITION_CAP = 15;

// Evenly sample ``items`` down to ``cap`` entries, preserving spread.
function sampleEvenly(items, cap) {
  if (!Array.isArray(items) || items.length <= cap) return Array.isArray(items) ? items.slice() : [];
  if (cap <= 0) return [];
  const out = [];
  for (let index = 0; index < cap; index++) {
    out.push(items[Math.round(index * (items.length - 1) / (cap - 1))]);
  }
  return out;
}

export function buildEvidence(data, segment) {
  if (!data || !segment) return [];
  const evidence=[];
  const ticks=segment.frames.filter(f=>f.t>=segment.start&&f.t<segment.end);
  const players=new Set();
  let world=0,ball=0;
  const speeds=new Map();
  for (const f of ticks) {
    for (const [id,p] of Object.entries(f.players)) {
      players.add(id);
      if (p.pitch && Number.isFinite(p.speed) && p.speed>=0 && (!speeds.has(id)||p.speed>speeds.get(id).speed)) {
        speeds.set(id,{speed:p.speed,t:f.t});
      }
    }
    if (Object.values(f.players).some(p=>p.pitch)) world++;
    if (f.ball?.image||f.ball?.pitch) ball++;
  }
  if (ticks.length) {
    evidence.push({id:'coverage',start_ms:segment.start,detail:
      `Reviewed segment ${segment.title}. ${ticks.length} sampled frames, ${players.size} candidate track IDs, ${world} frames with pitch positions, ${ball} frames with a ball observation. ${data.coverage??''}`.slice(0,1500)});
  }
  for (const [index,[id,peak]] of [...speeds].sort((a,b)=>b[1].speed-a[1].speed).slice(0,12).entries()) {
    const actor=data.actors[id];
    const label=actor?.shirt!=null?`shirt ${actor.shirt}, track ${id}`:`unverified track ${id}`;
    evidence.push({id:'speed-'+index,start_ms:peak.t, detail:
      `Peak available calibrated speed estimate for ${label}: ${peak.speed.toFixed(1)} km/h at ${peak.t} ms. Covers observed samples in this sequence only.`});
  }
  const roster=Object.entries(data.players??{});
  for(const [index,[id,row]] of roster
      .sort((a,b)=>(b[1].samples??0)-(a[1].samples??0)).slice(0,30).entries()) {
    const label=data.actors[id]?.label??id;
    const bits=[`${row.samples} samples`];
    if(row.minutes!=null)bits.push(`${row.minutes.toFixed(2)} min on segment`);
    if(row.distance_m!=null)bits.push(`${row.distance_m.toFixed(1)} m calibrated distance`);
    else if(row.distance_px!=null)bits.push(`${row.distance_px.toFixed(0)} px image-space distance`);
    if(row.top_speed_kmh!=null)bits.push(`peak ${row.top_speed_kmh.toFixed(1)} km/h`);
    if(row.team)bits.push(`team ${row.team}`);
    if(row.formation_role)bits.push(`role ${row.formation_role}`);
    evidence.push({id:'player-'+index,start_ms:row.first_ms??0,detail:
      `Analyzer report for ${label}: ${bits.join(', ')} (avg confidence ${row.avg_confidence??'n/a'}).`.slice(0,1500)});
  }
  if(Array.isArray(data.landmarks)&&data.landmarks.length) {
    evidence.push({id:'landmarks',start_ms:segment.start,detail:
      `${data.landmarks.length} landmarks available: `+data.landmarks.slice(0,12)
        .map(l=>`${l.label}${l.pitch?' (pitch '+l.pitch.map(n=>Math.round(n)).join(',')+')':''}`).join('; ')+'.'
        .slice(0,1500)});
  }
  for(const [index,event] of sampleEvenly(segment.events, EVENT_CAP).entries()) {
    const label=event.label??event.kind??'event';
    const bits=[`${label}${event.kind?` (${event.kind})`:''}`];
    if(event.start_ms!=null)bits.push(`${event.start_ms}—${event.end_ms??event.start_ms} ms`);
    if(Number.isFinite(event.confidence))bits.push(`confidence ${event.confidence}`);
    if(event.note)bits.push(String(event.note));
    evidence.push({id:'event-'+index,start_ms:event.start_ms??segment.start,detail:
      `Detected event: ${bits.join(', ')}. Heuristic detector output; review before use.`.slice(0,1500)});
  }
  for(const [index,block] of sampleEvenly(segment.formations, BLOCK_CAP).entries()) {
    evidence.push({id:'formation-'+index,start_ms:block.start_ms??segment.start,detail:
      `Formation block: ${block.label??block.kind??'block'}, ${block.start_ms??'?'}—${block.end_ms??'?'} ms.`
        .slice(0,1500)});
  }
  for(const [index,tactic] of sampleEvenly(segment.tactics, TRANSITION_CAP).entries()) {
    evidence.push({id:'tactic-'+index,start_ms:tactic.start_ms??segment.start,detail:
      `Formation transition: ${tactic.label??tactic.kind??'transition'}, ${tactic.start_ms??'?'}—${tactic.end_ms??'?'} ms.`
        .slice(0,1500)});
  }
  const cueBudget=Math.max(0,TOTAL_CAP-evidence.length);
  for(const [index,cue] of sampleEvenly(segment.cues, Math.min(cueBudget, 100)).entries()) {
    const name=KINDS[cue.kind]?.[0]??cue.kind;
    evidence.push({id:'cue-'+index,start_ms:cue.start,detail:
      `Timeline annotation (${name}), ${cue.start}—${cue.end} ms: ${cue.label}. ${cue.note??''}`.slice(0,1500)});
  }
  return evidence.slice(0,TOTAL_CAP);
}
