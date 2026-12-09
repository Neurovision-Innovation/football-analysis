export const KINDS = {
  attack: ['Attacking shape', '#83edab'], defence: ['Defensive shape', '#ff96ae'],
  buildup: ['Build-up shape', '#8eafff'], recovery: ['Recovery shape', '#f4c578'],
  pass: ['Observed pass', '#f7fbff'], lane: ['Passing option', '#8bd3ff'],
  space: ['Open space', '#ffc768'], hole: ['Defensive gap', '#ff7d87'],
  highlight: ['Highlight', '#7fe5e6'], tag: ['Tag', '#f7fbff'],
  ball: ['Ball observation', '#f7fbff'], phase: ['Phase', '#9cdbfc'],
  transition: ['Formation transition', '#83edab'],
  mark: ['Mark', '#ffd166'], line: ['Line', '#8bd3ff'],
  area: ['Area', '#8fe1b5'], description: ['Description', '#dfe7f5'],
  // Event kinds
  goal: ['Goal', '#ffd700'], corner_kick: ['Corner kick', '#ffd700'],
  penalty: ['Penalty', '#ff6b6b'], free_kick: ['Free kick', '#4ecdc4'],
  kick_off: ['Kick off', '#4ecdc4'], offside: ['Offside', '#ff6b6b'],
  hand_ball: ['Hand ball', '#ff6b6b'], ball_out: ['Ball out', '#95a5a6'],
  fault: ['Fault', '#e74c3c'],
  // Block types
  defense_block: ['Defensive block', '#ff96ae'], attacking_block: ['Attacking block', '#83edab'],
  midfield_block: ['Midfield block', '#8eafff'],
  // Transition types
  ball_recovery: ['Ball recovery', '#4ecdc4'],
  pass: ['Pass', '#4ecdc4'],
  empty_space: ['Empty space', '#ffc768'],
  block_transition: ['Block transition', '#4ecdc4'],
};

export function layerAllows(kind, layers) {
  if (!layers || layers.annotations === false) return false;
  const map = {ball:'ball', tag:'tags', mark:'marks', line:'lines', pass:'lines', lane:'lines',
    space:'areas', hole:'areas', area:'areas', event:'events', formation:'formations',
    tactic:'tactics', transition:'tactics', event:'events', formation:'formations',
    tactic:'tactics', transition:'tactics'};
  const layer = map[kind] ?? 'tactics';
  return layers[layer] !== false;
}
export const VIEW_KEY = {video: 'image', radar: 'pitch'};
export const point = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
const finite = v => typeof v === 'number' && Number.isFinite(v);
const object = value => value && typeof value === 'object' && !Array.isArray(value);
const idOK = value => typeof value === 'string' && /^[a-zA-Z0-9_-]{1,100}$/.test(value) &&
  !['__proto__', 'constructor', 'prototype'].includes(value);
const fixed = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

// The analyzer emits millisecond-suffixed interval names and zero-length
// instants for single-frame events. Normalise to the v2 `start`/`end`
// contract and give instants a short, visible duration.
function normalizeInterval(row, segment) {
  if (!object(row)) return;
  if (row.start == null && finite(row.start_ms)) row.start = row.start_ms;
  if (row.end == null && finite(row.end_ms)) row.end = row.end_ms;
  if (!finite(row.start) || !finite(row.end) || row.end > row.start) return;
  row.end = Math.min(segment.end, row.start + 1200);
  if (row.end <= row.start) row.start = Math.max(segment.start, row.end - 1);
  if (row.end <= row.start) {
    row.start = segment.start;
    row.end = segment.end;
  }
}

export function lowerBound(rows, time, key = 't') {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid][key] < time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function mapTime(rows, value, from, to) {
  if (!rows?.length) return value;
  const i = lowerBound(rows, value, from);
  if (!i) return rows[0][to];
  if (i === rows.length) return rows[i - 1][to];
  const a = rows[i - 1], b = rows[i];
  return a[to] + (b[to] - a[to]) * ((value - a[from]) / (b[from] - a[from]));
}

export function mediaTime(segment, ms, demo, offset) {
  return (demo ? mapTime(segment.map, ms, 'source_ms', 'sample_ms') : ms - offset) / 1000;
}

export function sourceTime(segment, seconds, demo, offset) {
  return demo ? mapTime(segment.map, seconds * 1000, 'sample_ms', 'source_ms') : seconds * 1000 + offset;
}

function readPair(v, description) {
  if (!point(v) || v.some(n => n <= 0)) throw new Error(description + ' must have two positive dimensions.');
}

function verifyGeometry(shape, actors) {
  if (!object(shape)) throw new Error('Cue geometry is missing.');
  for (const key of ['image', 'pitch']) {
    if (shape[key] == null) continue;
    if (!Array.isArray(shape[key]) || shape[key].length > 120 || !shape[key].every(p =>
      point(p) || (object(p) && idOK(p.actor) && Object.hasOwn(actors, p.actor)))) {
      throw new Error('Invalid coordinate or actor reference in a drawing.');
    }
  }
}

export function validate(data) {
  if (!object(data) || data.schema !== 'neurovision.football-timeline' || data.version !== 2) {
    throw new Error('Unsupported JSON format. Open a Neurovision timeline v2 or the original demo sidecar.');
  }
  if (typeof data.title !== 'string' || !object(data.source)) throw new Error('Missing match or source metadata.');
  readPair(data.source.size, 'Source image');
  if (data.source.sha256 != null && !/^[0-9a-f]{64}$/i.test(data.source.sha256)) {
    throw new Error('Invalid source media digest.');
  }
  if (data.source.fingerprint != null) {
    const f = data.source.fingerprint;
    if (!object(f) || f.algorithm !== 'sha256-sampled-v1' || !/^[0-9a-f]{64}$/i.test(f.digest ?? '')
      || !Number.isInteger(f.size) || f.size < 0 || !Number.isInteger(f.sample_bytes) || f.sample_bytes < 0
      || !Array.isArray(f.offsets) || f.offsets.length > 3
      || !f.offsets.every((n, i) => Number.isInteger(n) && n >= 0 && (!i || n > f.offsets[i - 1]))) {
      throw new Error('Invalid source media fingerprint.');
    }
  }
  readPair(data.pitch, 'Pitch');
  if (data.source.offset != null && !finite(data.source.offset)) throw new Error('Invalid source timestamp offset.');
  if (!object(data.actors) || Object.entries(data.actors).some(([id, actor]) => !idOK(id) || !object(actor))) {
    throw new Error('Invalid actor registry.');
  }
  if (!Array.isArray(data.teams) || data.teams.some(team => !object(team) || !idOK(team.id) ||
    typeof team.name !== 'string' || !/^#[0-9a-f]{6}$/i.test(team.color))) throw new Error('Invalid team registry.');
  const segments = data.segments;
  if (!Array.isArray(segments) || !segments.length || segments.length > 2000) throw new Error('Timeline must have playable segments.');
  const segmentIds = new Set();
  for (const s of segments) {
    if (!object(s) || !idOK(s.id) || segmentIds.has(s.id) || typeof s.title !== 'string' ||
      !finite(s.start) || !finite(s.end) || s.end <= s.start || !Array.isArray(s.frames) ||
      !Array.isArray(s.cues) || s.cues.length > 10000) throw new Error('Invalid segment, time range, or cues.');
    segmentIds.add(s.id);
    let last = -Infinity;
    for (const f of s.frames) {
      if (!object(f) || !finite(f.t) || f.t <= last || !object(f.players) ||
        (f.footprint != null && (!Array.isArray(f.footprint) || f.footprint.length < 3 || !f.footprint.every(point)))) {
        throw new Error('Invalid or unsorted observation.');
      }
      last = f.t;
      for (const [id, info] of Object.entries(f.players)) {
        if (!Object.hasOwn(data.actors, id) || !object(info) || (info.image && !point(info.image)) ||
          (info.pitch && !point(info.pitch)) || (info.speed != null && (!finite(info.speed) || info.speed < 0))) {
          throw new Error('Invalid player observation.');
        }
      }
      if (f.ball != null && (!object(f.ball) || (f.ball.image && !point(f.ball.image)) ||
        (f.ball.pitch && !point(f.ball.pitch)))) throw new Error('Invalid ball observation.');
    }
    const ids = new Set();
    for (const cue of s.cues) {
      if (!object(cue) || !idOK(cue.id) || ids.has(cue.id) || !Object.hasOwn(KINDS, cue.kind) ||
        typeof cue.label !== 'string' || !finite(cue.start) || !finite(cue.end) || cue.end <= cue.start ||
        cue.start < s.start || cue.end > s.end) throw new Error('Invalid cue type, identifier, label or interval.');
      ids.add(cue.id);
      if (cue.geometry != null) verifyGeometry(cue.geometry, data.actors);
      if (cue.keyframes != null) {
        if (!Array.isArray(cue.keyframes) || cue.keyframes.length > 500) throw new Error('Invalid keyframes.');
        let last = -Infinity;
        for (const k of cue.keyframes) {
          if (!finite(k?.t) || k.t <= last || k.t < cue.start || k.t > cue.end) throw new Error('Unsorted or out-of-range keyframes.');
          verifyGeometry(k.geometry, data.actors);
          last = k.t;
        }
      }
    }
    // Events: timestamped match events (goal, corner, penalty, etc.)
    const eventIds = new Set();
    const validEventKinds = new Set(['goal','corner_kick','penalty','free_kick','kick_off',
      'offside','hand_ball','ball_out','fault','pass','ball_recovery','empty_space',
      'block_transition']);
    for (const ev of (s.events ?? [])) {
      normalizeInterval(ev, s);
      if (!object(ev) || !idOK(ev.id) || eventIds.has(ev.id) ||
        !validEventKinds.has(ev.kind) || typeof ev.label !== 'string' ||
        !finite(ev.start) || !finite(ev.end) || ev.end <= ev.start ||
        ev.start < s.start || ev.end > s.end) throw new Error('Invalid event.');
      eventIds.add(ev.id);
      if (ev.actors != null && (!Array.isArray(ev.actors) ||
        !ev.actors.every(a => typeof a === 'string' && Object.hasOwn(data.actors, a)))) {
        throw new Error('Invalid event actors.');
      }
    }
    // Formations: sustained team shapes (defense_block, attacking_block, midfield_block)
    const formationIds = new Set();
    const validFormationKinds = new Set(['defense_block','attacking_block','midfield_block']);
    for (const fm of (s.formations ?? [])) {
      normalizeInterval(fm, s);
      if (!object(fm) || !idOK(fm.id) || formationIds.has(fm.id) ||
        !validFormationKinds.has(fm.kind) || typeof fm.label !== 'string' ||
        !finite(fm.start) || !finite(fm.end) || fm.end <= fm.start ||
        fm.start < s.start || fm.end > s.end) throw new Error('Invalid formation.');
      formationIds.add(fm.id);
      if (fm.pitch_positions != null && !object(fm.pitch_positions)) {
        throw new Error('Invalid formation pitch positions.');
      }
    }
    // Tactics: transitions and pattern observations
    const tacticIds = new Set();
    for (const tac of (s.tactics ?? [])) {
      normalizeInterval(tac, s);
      if (!object(tac) || !idOK(tac.id) || tacticIds.has(tac.id) ||
        typeof tac.label !== 'string' || !finite(tac.start) || !finite(tac.end) ||
        tac.end <= tac.start || tac.start < s.start || tac.end > s.end) throw new Error('Invalid tactic.');
      tacticIds.add(tac.id);
    }
  }
  return data;
}

export function importTimeline(raw) {
  if (raw?.schema !== 'neurovision.football-overlay') return validate(raw);
  if (raw.version !== 1) throw new Error('Unsupported original sidecar version.');
  const drawingKinds = {space:'space', attack_shape:'attack', defensive_shape:'defence',
    observed_direction:'pass', passing_option:'lane', ball:'ball'};
  const actors = {};
  const segments = raw.clips.map(clip => {
    const frames = (raw.observations[clip.segment] || []).map(row => {
      const players = {};
      for (const p of row.players) {
        if (!idOK(p.track_id)) continue;
        actors[p.track_id] ??= {team:p.team_id, label:p.track_id};
        if (p.shirt_number != null) actors[p.track_id].shirt = p.shirt_number;
        players[p.track_id] = {image:p.source_px, pitch:p.pitch_m, speed:p.estimated_speed_kmh};
      }
      return {t:row.time_ms, players, footprint:row.footprint_m};
    });
    const cues = clip.phases.map((p, i) => ({
      id:'phase-' + i, kind:'phase', label:p.name, start:p.time_ms,
      end:clip.phases[i + 1]?.time_ms ?? clip.out_source_ms_exclusive,
    }));
    for (const [eventIndex, e] of clip.events.entries()) {
      // The original drawings were reviewed at a freeze frame, so show the source drawing briefly.
      const start = e.time_ms, end = Math.min(e.time_ms + 380, clip.out_source_ms_exclusive);
      if (end <= start) continue;
      cues.push({id:'event-' + eventIndex, kind:'tag', label:e.title, start, end,
        note:[e.observation, e.coaching_cue].filter(Boolean).join(' ')});
      e.overlays.forEach((v, i) => {
        if (!Object.hasOwn(drawingKinds, v.type)) return;
        cues.push({id:'drawing-' + eventIndex + '-' + i, kind:drawingKinds[v.type], label:v.label ?? '',
          start, end, geometry:{image:v.source_px, pitch:v.pitch_m}, note:v.ball_state || ''});
      });
    }
    return {id:clip.id, title:clip.title, start:clip.in_source_ms, end:clip.out_source_ms_exclusive,
      frames, cues, map:raw.sample_proxies?.[clip.segment]?.time_map};
  });
  return validate({schema:'neurovision.football-timeline', version:2, title:raw.match.title,
    coverage:raw.coverage, source:{size:raw.coordinate_space.source_image_px, offset:0},
    pitch:raw.coordinate_space.pitch_display_m, teams:raw.teams, actors, segments});
}

function interpolateObservation(a, b, f, maxGroundShift) {
  if (!a || !b || a.status !== b.status) return null;
  const next = {...(f < .5 ? a : b)};
  for (const key of ['image', 'pitch']) {
    if (!point(a[key]) || !point(b[key])) { next[key] = null; continue; }
    const shift = Math.hypot(a[key][0] - b[key][0], a[key][1] - b[key][1]);
    next[key] = key === 'pitch' && shift > maxGroundShift ? null : fixed(a[key], b[key], f);
  }
  if (finite(a.speed) && finite(b.speed)) next.speed = a.speed + (b.speed - a.speed) * f;
  if (next.status === 'occluded' || next.status === 'off_camera') return null;
  return next;
}

export function frameAt(frames, t) {
  const idx = lowerBound(frames, t);
  const a = frames[idx - 1], b = frames[idx];
  const near = !a ? b : !b ? a : t - a.t <= b.t - t ? a : b;
  const empty = {players:{}, ball:null, footprint:null, projection:null};
  if (!near || Math.abs(near.t - t) > 300) return empty;
  if (near.t === t) return near;
  if (!a || !b || b.t - a.t > 700 || a.shot !== b.shot) {
    return Math.abs(near.t - t) <= 55 ? near : empty;
  }
  const f = (t - a.t) / (b.t - a.t), players = {};
  const shift = 1.5 + (b.t - a.t) * .012;
  for (const [id, actor] of Object.entries(a.players)) {
    const next = interpolateObservation(actor, b.players[id], f, shift);
    if (next) players[id] = next;
  }
  const ball = b.t - a.t <= 650 ? interpolateObservation(a.ball, b.ball, f, 1 + (b.t - a.t) * .035) : null;
  const footprint = a.footprint && b.footprint && a.footprint.length === b.footprint.length
    ? a.footprint.map((p,i) => fixed(p,b.footprint[i],f)) : null;
  return {players, ball, footprint, projection:footprint ? near.projection : null};
}

export function activeCues(segment, t) {
  // Start with regular cues
  const cues = segment.cues.filter(cue => cue.start <= t && t < cue.end);

  // Add events that are active at time t
  for (const ev of (segment.events ?? [])) {
    if (ev.start <= t && t < ev.end) {
      cues.push(ev);
    }
  }

  // Add formations that are active at time t
  for (const fm of (segment.formations ?? [])) {
    if (fm.start <= t && t < fm.end) {
      cues.push(fm);
    }
  }

  // Add tactics (transitions) that are active at time t
  for (const tac of (segment.tactics ?? [])) {
    if (tac.start <= t && t < tac.end) {
      cues.push(tac);
    }
  }

  return cues;
}

export function geometryAt(cue, t, frame, view) {
  const key = VIEW_KEY[view];
  const resolve = shape => {
    const coords = shape?.[key];
    if (coords?.length) return coords.map(p => point(p) ? p : frame.players[p.actor]?.[key]);
    const other = key === 'image' ? 'pitch' : 'image';
    const matrix = frame.projection?.[key];
    if (!Array.isArray(matrix) || matrix.length !== 9 || !matrix.every(Number.isFinite)) return [];
    return shape?.[other]?.map(p => {
      if (!point(p)) return frame.players[p.actor]?.[key];
      const [x,y] = p, w = matrix[6]*x+matrix[7]*y+matrix[8];
      if (Math.abs(w)<1e-8) return null;
      return [(matrix[0]*x+matrix[1]*y+matrix[2])/w,(matrix[3]*x+matrix[4]*y+matrix[5])/w];
    });
  };
  const keyframes = cue.keyframes || [];
  const i = lowerBound(keyframes, t);
  const after = keyframes[i], before = keyframes[i - 1];
  if (before && after && after.t !== t) {
    const a = resolve(before.geometry), b = resolve(after.geometry);
    if (a?.length && a.length === b?.length && a.every(point) && b.every(point)) {
      return a.map((p,j) => fixed(p,b[j],(t-before.t)/(after.t-before.t)));
    }
  }
  const selected = after?.t === t || !before ? after : before;
  const points = resolve(selected?.geometry ?? cue.geometry);
  return points?.every(point) ? points : [];
}

export function emptyTimeline(title, size, duration, offset = 0) {
  return {schema:'neurovision.football-timeline', version:2, title, source:{size,offset}, pitch:[105,68],
    coverage:'No observations yet. Draw your own cues or run detection.',
    teams:[{id:'a',name:'Team A',color:'#101923'},{id:'b',name:'Team B',color:'#f9d45f'}], actors:{},
    segments:[{id:'match',title:'Full source',start:offset,end:offset+duration,frames:[],cues:[]}]};
}
