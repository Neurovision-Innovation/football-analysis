import {activeCues,frameAt,geometryAt,layerAllows,KINDS,point} from './timeline.js';

const TRAIL_SIZE = 8;
const BALL_TRAIL_SIZE = 6;

// Persistent trail state: actorId -> array of {x,y,t,speed}
const trailState = new Map();
// Ball trail state
const ballTrailState = [];

function setup(canvas) {
  const size = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  const w = size.width, h = size.height;
  if (!w || !h) return null;
  if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  return {ctx,w,h};
}

export function viewport(w,h,size,inset = 0) {
  const scale = Math.min((w - 2*inset) / size[0], (h - 2*inset) / size[1]);
  const x = (w-size[0]*scale)/2, y = (h-size[1]*scale)/2;
  return {x,y,w:size[0]*scale,h:size[1]*scale,scale,
    project: p => [x+p[0]*scale,y+p[1]*scale],
    unproject: p => [(p[0]-x)/scale,(p[1]-y)/scale]};
}

export function canvasPoint(e,data,view) {
  const box = e.currentTarget.getBoundingClientRect();
  const size = view === 'video' ? data.source.size : data.pitch;
  const tx = viewport(box.width,box.height,size,view === 'radar' ? 16 : 0);
  const p = tx.unproject([e.clientX-box.left,e.clientY-box.top]);
  return p.every((v,i) => v>=0 && v<=size[i]) ? p.map(v=>Math.round(v*100)/100) : null;
}

function path(ctx,points,close = false) {
  if (!points.length) return;
  ctx.beginPath();
  points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  if (close) ctx.closePath();
}

function pill(ctx,label,x,y,color = '#eef5fb',size = 11) {
  ctx.font = '650 '+size+'px system-ui';
  const w = ctx.measureText(label).width+11, h = size+7;
  ctx.fillStyle = '#0c141dee';
  ctx.beginPath();
  ctx.roundRect(x-w/2,y-h/2,w,h,4);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label,x,y);
}

function dot(ctx,x,y,r,fill,stroke,width=2) {
  ctx.beginPath();
  ctx.arc(x,y,r,0,Math.PI*2);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.stroke();
}

function arrow(ctx,a,b,color) {
  const angle = Math.atan2(b[1]-a[1],b[0]-a[0]);
  const wing = sign => [b[0] - 11*Math.cos(angle+sign*.44),b[1] - 11*Math.sin(angle+sign*.44)];
  path(ctx,[b,wing(1),wing(-1)],true);
  ctx.fillStyle = color;
  ctx.fill();
}

function speedColor(speed) {
  if (!Number.isFinite(speed) || speed <= 0) return '#8bd3ff';
  if (speed < 5) return '#4ade80';
  if (speed < 10) return '#fbbf24';
  if (speed < 15) return '#f97316';
  return '#ef4444';
}

function speedRadius(speed) {
  if (!Number.isFinite(speed)) return 14;
  return Math.max(10, Math.min(22, 14 + speed * 0.6));
}

const EVENT_COLORS = {
  goal:'#ffd700', corner_kick:'#ffd700', penalty:'#ff6b6b', free_kick:'#4ecdc4',
  kick_off:'#4ecdc4', offside:'#ff6b6b', hand_ball:'#ff6b6b', ball_out:'#95a5a6',
  fault:'#e74c3c', pass:'#4ecdc4', ball_recovery:'#4ecdc4', empty_space:'#ffc768',
  block_transition:'#4ecdc4',
};
const FORMATION_COLORS = {
  defense_block:'#ff96ae', attacking_block:'#83edab', midfield_block:'#8eafff',
};

function firstPoint(value) {
  if (!value) return null;
  if (point(value)) return value;
  if (Array.isArray(value) && point(value[0])) return value[0];
  return null;
}

function eventLine(ev) {
  const direct = Array.isArray(ev?.pitch) ? ev.pitch.filter(point) : [];
  if (direct.length >= 2) return [direct[0], direct[direct.length - 1]];
  const start = firstPoint(ev?.start_pitch);
  const end = firstPoint(ev?.end_pitch);
  return start && end ? [start, end] : null;
}

function centroid(points) {
  return [points.reduce((sum, p) => sum + p[0], 0) / points.length,
    points.reduce((sum, p) => sum + p[1], 0) / points.length];
}

function convexHull(points) {
  const ordered = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (ordered.length < 3) return ordered;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of ordered) {
    while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = ordered.length - 1; i >= 0; i -= 1) {
    const p = ordered[i];
    while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function imageToRadar(image, data, tx) {
  const [w, h] = data.source.size;
  if (!w || !h) return null;
  return [tx.x + image[0] / w * tx.w, tx.y + image[1] / h * tx.h];
}

function eventMark(ctx, kind, x, y, color, label) {
  ctx.beginPath();
  ctx.arc(x, y, 7, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = '#07111b';
  ctx.lineWidth = 2;
  ctx.stroke();
  if (label) pill(ctx, String(label).slice(0, 24), x, y - 14, color, 9);
}

function pitch(ctx,tx,size,footprint,layers) {
  const [length,width] = size;
  ctx.fillStyle = '#152d28';
  ctx.fillRect(tx.x,tx.y,tx.w,tx.h);
  if (footprint?.length >= 3) {
    path(ctx,footprint.map(tx.project),true);
    ctx.fillStyle = '#26634d';
    ctx.fill();
    ctx.strokeStyle='#6ebca1';
    ctx.lineWidth=1.2;
    ctx.stroke();
  }
  if (layers?.areas) {
    ctx.fillStyle='rgba(120,180,150,.07)';
    for (const third of [[0,length/3],[length/3,length*2/3],[length*2/3,length]]) {
      const [a,b]=third;
      ctx.fillRect(tx.project([a,0])[0],tx.y,(b-a)*tx.scale,tx.h);
    }
  }
  ctx.strokeStyle='#aacabe'; ctx.lineWidth=1;
  if (layers?.lines !== false) {
    ctx.strokeRect(tx.x,tx.y,tx.w,tx.h);
    path(ctx,[[length/2,0],[length/2,width]].map(tx.project));ctx.stroke();
    const [cx,cy] = tx.project([length/2,width/2]);
    dot(ctx,cx,cy,Math.min(9.15, width*.22)*tx.scale,'transparent','#aacabe',1);
    dot(ctx,cx,cy,1.8,'#aacabe','#aacabe',1);
    for (const end of [0,length]) for (const [depth,half] of [[16.5,20.16],[5.5,9.16]]) {
      const d=Math.min(depth,length*.2), h=Math.min(half,width*.43);
      const [x,y]=tx.project([end ? end-d : 0,width/2-h]);
      ctx.strokeRect(x,y,d*tx.scale,h*2*tx.scale);
    }
  }
  if (layers?.goals) {
    ctx.strokeStyle='#e6f4f8';
    ctx.lineWidth=2.2;
    for (const end of [0,length]) {
      const depth=Math.min(2,length*.05), half=Math.min(3.66,width*.06);
      const [x,y]=tx.project([end ? end-depth : 0,width/2-half]);
      ctx.strokeRect(x,y,depth*tx.scale,half*2*tx.scale);
    }
  }
  const [cx,cy] = tx.project([length/2,width/2]);
  const r = Math.min(9.15, width*0.22) * tx.scale;
  ctx.beginPath();ctx.arc(cx,cy,r,0,Math.PI*2);ctx.stroke();
}

function cueMark(ctx,cue,coords) {
  const [name,color] = KINDS[cue.kind];
  const [x,y] = coords[0];
  const filled = ['space','hole'].includes(cue.kind);
  ctx.strokeStyle=color;
  ctx.lineWidth=cue.kind === 'lane' ? 2 : 2.7;
  ctx.setLineDash(cue.kind === 'lane' ? [6,4] : []);
  if (filled && coords.length >= 3) {
    path(ctx,coords,true);ctx.fillStyle=color+'36';ctx.fill();ctx.stroke();
  } else if (['ball','highlight','tag'].includes(cue.kind)) {
    dot(ctx,x,y,cue.kind==='ball'?6:11,cue.kind==='ball'?'#fbfeff':'#0a111150',color);
  } else if (coords.length >= 2) {
    path(ctx,coords);ctx.stroke();
    if (['pass','lane'].includes(cue.kind)) arrow(ctx,coords.at(-2),coords.at(-1),color);
  }
  ctx.setLineDash([]);
  if (cue.label && cue.kind !== 'ball') pill(ctx,cue.label.slice(0,50),x,y-14,color);
}

function drawTrail(ctx,tx,actorId,trail,color) {
  if (!trail || trail.length < 2) return;
  ctx.beginPath();
  const len = trail.length;
  trail.forEach((p,i) => {
    const alpha = i / len;
    const [px,py] = tx.project([p.x,p.y]);
    if (i === 0) ctx.moveTo(px,py);
    else ctx.lineTo(px,py);
  });
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.35;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.globalAlpha = 1.0;
}

function drawFormationLines(ctx,tx,players,entities,layers) {
  if (!layers?.tactics) return;
  const byRole = new Map();
  for (const [id,p] of Object.entries(players)) {
    if (!p.pitch || !point(p.pitch)) continue;
    const ent = entities[id];
    if (!ent) continue;
    const role = ent.formation_role || ent.role || 'player';
    if (!byRole.has(role)) byRole.set(role, []);
    byRole.get(role).push({id, pitch: p.pitch});
  }
  for (const [role, members] of byRole) {
    if (members.length < 2) continue;
    members.sort((a,b) => a.pitch[0] - b.pitch[0]);
    ctx.beginPath();
    members.forEach((m,i) => {
      const [x,y] = tx.project(m.pitch);
      i === 0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
    });
    const roleColors = {
      goalkeeper:'#8bd3ff',defender:'#ff96ae',pivot:'#f4c578',
      midfielder:'#8eafff',winger:'#83edab',attacker:'#ff7d87',referee:'#ffdf6b'
    };
    ctx.strokeStyle = roleColors[role] || '#aacabe';
    ctx.globalAlpha = 0.35;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4,4]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1.0;
  }
}

function drawBallTrail(ctx,tx) {
  if (ballTrailState.length < 2) return;
  ctx.beginPath();
  const len = ballTrailState.length;
  ballTrailState.forEach((p,i) => {
    const alpha = i / len;
    const [px,py] = tx.project([p.x,p.y]);
    if (i === 0) ctx.moveTo(px,py);
    else ctx.lineTo(px,py);
  });
  ctx.strokeStyle = '#fff';
  ctx.globalAlpha = 0.4;
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.globalAlpha = 1.0;
}

function eventPoint(ev,data,tx) {
  const pitch = firstPoint(ev?.pitch);
  if (pitch) return tx.project(pitch);
  const image = firstPoint(ev?.image);
  if (image) return imageToRadar(image, data, tx);
  return null;
}

function drawPersistentEvents(ctx,segment,t,tx,layers,data) {
  if (layers.events === false) return;
  const evts=segment.events??[];
  const persistenceMs = 3000;
  for (const ev of evts) {
    const isActive = ev.start <= t && t < ev.end;
    const justEnded = ev.end < t && (t - ev.end) <= persistenceMs;
    if (!isActive && !justEnded) continue;
    const point = eventPoint(ev,data,tx);
    if (!point) continue;
    const [x,y]=point;
    ctx.globalAlpha = justEnded ? 0.4 : 1.0;
    eventMark(ctx,ev.kind,x,y,EVENT_COLORS[ev.kind]??'#95a5a6',ev.label.slice(0,20));
    ctx.globalAlpha = 1.0;
  }
}

function renderFormations(ctx,segment,t,tx,layers) {
  if (layers.tactics === false) return;
  for (const fm of segment.formations??[]) {
    if (!(fm.start <= t && t < fm.end)) continue;
    const pts=Object.values(fm.pitch_positions??{}).filter(point);
    if (pts.length<3) continue;
    const shape=convexHull(pts).map(tx.project);
    ctx.beginPath();
    shape.forEach(([x,y],i)=>i===0?ctx.moveTo(x,y):ctx.lineTo(x,y));
    ctx.closePath();
    const color=FORMATION_COLORS[fm.kind]??'#95a5a6';
    ctx.fillStyle=color+'33';
    ctx.fill();
    ctx.strokeStyle=color;
    ctx.lineWidth=1.5;
    ctx.setLineDash([5,4]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (fm.label) {
      const [x,y]=centroid(shape);
      pill(ctx,fm.label.slice(0,40),x,y,color,10);
    }
  }
}

function renderTactics(ctx,segment,t,tx,layers) {
  if (layers.tactics === false) return;
  for (const tac of segment.tactics??[]) {
    if (!(tac.start <= t && t < tac.end)) continue;
    const pts=Object.values(tac.pitch_positions??{}).filter(point);
    if (pts.length<2) continue;
    ctx.beginPath();
    pts.forEach((p,i)=>{
      const [x,y]=tx.project(p);
      i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
    });
    ctx.strokeStyle='#ffd700';
    ctx.lineWidth=2;
    ctx.setLineDash([6,4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function renderPassingLines(ctx,segment,t,tx,layers) {
  if (layers.tactics === false) return;
  const evts=segment.events??[];
  for (const ev of evts) {
    if (ev.kind !== 'pass') continue;
    if (ev.start <= t && t < ev.end) {
      const line = eventLine(ev);
      if (line) {
        const [x1,y1] = tx.project(line[0]);
        const [x2,y2] = tx.project(line[1]);
        ctx.beginPath();
        ctx.moveTo(x1,y1);
        ctx.lineTo(x2,y2);
        ctx.strokeStyle = '#4ecdc4';
        ctx.lineWidth = 2;
        ctx.setLineDash([8,4]);
        ctx.stroke();
        ctx.setLineDash([]);
        // Draw arrow head at end
        const angle = Math.atan2(y2-y1, x2-x1);
        const headLen = 12;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - headLen * Math.cos(angle - Math.PI/6), y2 - headLen * Math.sin(angle - Math.PI/6));
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - headLen * Math.cos(angle + Math.PI/6), y2 - headLen * Math.sin(angle + Math.PI/6));
        ctx.stroke();
      }
    }
  }
}

function renderEmptyAreas(ctx,segment,t,tx,layers) {
  if (layers.areas === false) return;
  const evts=segment.events??[];
  for (const ev of evts) {
    if (ev.kind !== 'empty_space') continue;
    if (ev.start <= t && t < ev.end) {
      const p = firstPoint(ev.pitch);
      if (p) {
        const [x,y] = tx.project(p);
        ctx.beginPath();
        ctx.arc(x, y, 30 * tx.scale, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(255, 176, 77, 0.3)';
        ctx.fill();
        ctx.strokeStyle = '#ffc768';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }
}

function renderBlockCorrelations(ctx,segment,t,tx,layers) {
  if (layers.tactics === false) return;
  const evts=segment.events??[];
  for (const ev of evts) {
    if (ev.kind !== 'block_transition') continue;
    if (ev.start <= t && t < ev.end) {
      const line = eventLine(ev);
      if (line) {
        const [x1,y1] = tx.project(line[0]);
        const [x2,y2] = tx.project(line[1]);
        ctx.beginPath();
        ctx.moveTo(x1,y1);
        ctx.lineTo(x2,y2);
        ctx.strokeStyle = '#ff6b6b';
        ctx.lineWidth = 3;
        ctx.setLineDash([10,6]);
        ctx.stroke();
        ctx.setLineDash([]);
        // Draw arrow head at end
        const angle = Math.atan2(y2-y1, x2-x1);
        const headLen = 14;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - headLen * Math.cos(angle - Math.PI/6), y2 - headLen * Math.sin(angle - Math.PI/6));
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - headLen * Math.cos(angle + Math.PI/6), y2 - headLen * Math.sin(angle + Math.PI/6));
        ctx.stroke();
      }
    }
  }
}

function renderBallRecovery(ctx,segment,t,tx,layers) {
  if (layers.ball === false) return;
  const evts=segment.events??[];
  const persistenceMs = 3000;
  for (const ev of evts) {
    if (ev.kind !== 'ball_recovery') continue;
    if (ev.start <= t && t < ev.end || ev.end < t && (t - ev.end) <= persistenceMs) {
      const p = firstPoint(ev.pitch);
      if (p) {
        const [x,y]=tx.project(p);
        ctx.beginPath();
        ctx.arc(x, y, 12 * tx.scale, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(78, 205, 196, 0.6)';
        ctx.fill();
        ctx.strokeStyle = '#4ecdc4';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = '#4ecdc4';
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

function actors(ctx,data,frame,tx,view,layers) {
  const placed = [];
  const radius = view==='radar'?14:10;
  const now = frame.t;
  for (const [id,player] of Object.entries(frame.players)) {
    const hasCoords = view === 'video' ? point(player.image)
      : (view === 'radar' ? (point(player.pitch) || point(player.image)) : false);
    if (!hasCoords || ['occluded','off_camera'].includes(player.status)) continue;
    const entity=data.actors[id];
    if (!entity) continue;
    if (entity.role==='referee' && layers?.referee===false) continue;
    const team=data.teams.find(t=>t.id===entity.team);
    const fill=team?.color || '#64748b';
    const roleRings={
      goalkeeper:'#8bd3ff',defender:'#ff96ae',pivot:'#f4c578',
      midfielder:'#8eafff',winger:'#83edab',attacker:'#ff7d87',referee:'#ffdf6b'};
    const ring=roleRings[entity.formation_role??entity.role] ?? '#edf6ff';
    // On video view, always use image coords. On radar, use pitch coords when
    // calibrated; fall back to image coords mapped to radar canvas when not.
    let x, y;
    if (view === 'video') {
      [x, y] = tx.project(player.image);
    } else if (view === 'radar' && player.pitch) {
      [x, y] = tx.project(player.pitch);
    } else if (view === 'radar' && player.image) {
      // No calibration: map image coords directly onto radar canvas so the
      // relative positions of players are still visible.
      const nx = player.image[0] / data.source.size[0];
      const ny = player.image[1] / data.source.size[1];
      x = tx.x + nx * tx.w;
      y = tx.y + ny * tx.h;
    } else {
      continue; // No usable coordinates
    }
    let dx=x,dy=y;
    for (const [ox,oy] of [[0,0],[-20,0],[20,0],[0,-19],[0,19],[24,-18],[-24,18],[-29,-16],[29,16]]) {
      const px=x+ox,py=y+oy;
      if (px<tx.x+radius||py<tx.y+radius||px>tx.x+tx.w-radius||py>tx.y+tx.h-radius) continue;
      if (placed.every(([a,b])=>Math.hypot(a-px,b-py)>radius*1.72)) {dx=px;dy=py;break;}
    }
    placed.push([dx,dy]);

    if (view === 'radar' && layers.trails !== false) {
      if (!trailState.has(id)) trailState.set(id, []);
      const trail = trailState.get(id);
      trail.push({x,y,t:now,speed:player.speed||0});
      if (trail.length > TRAIL_SIZE) trail.shift();
      drawTrail(ctx,tx,id,trail,fill);
    }

    if (dx!==x || dy!==y) {path(ctx,[[x,y],[dx,dy]]);ctx.strokeStyle='#c2dfd7';ctx.lineWidth=1;ctx.stroke();}
    const r = view==='radar' ? speedRadius(player.speed) : radius;
    dot(ctx,dx,dy,r,fill,ring,1.5);
    ctx.fillStyle = parseInt(fill.slice(1,3),16) + parseInt(fill.slice(3,5),16) > 250 ? '#111923':'#ffffff';
    ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.font=(view==='radar'?'700 11px':'750 9px')+' system-ui';
    ctx.fillText(String(entity.shirt ?? entity.label ?? id).slice(0,7),dx,dy);
    if (layers.speeds && Number.isFinite(player.speed)) pill(ctx,player.speed.toFixed(1)+' km/h',
      Math.max(tx.x+28,Math.min(tx.x+tx.w-28,dx)),Math.min(tx.y+tx.h-9,dy+radius+9),'#eef5fb',10);
  }

  if (view === 'radar' && layers.formations !== false) {
    drawFormationLines(ctx,tx,frame.players,data.actors,layers);
  }

  if (view === 'radar' && layers.ball !== false && frame.ball) {
    const bp = frame.ball.pitch && point(frame.ball.pitch) ? frame.ball.pitch : frame.ball.image;
    if (bp && point(bp)) {
      ballTrailState.push({x:bp[0],y:bp[1],t:now});
      if (ballTrailState.length > BALL_TRAIL_SIZE) ballTrailState.shift();
      drawBallTrail(ctx,tx);
    }
  }
}

function formatTime(ms) {
  const seconds=Math.max(0,ms/1000);
  return String(Math.floor(seconds/60)).padStart(2,'0')+':'+String(Math.floor(seconds%60)).padStart(2,'0');
}

export function paint(canvas,data,segment,t,view,layers,preview) {
  const surface=setup(canvas);
  if (!surface) return;
  const {ctx,w,h}=surface;
  const radar=view==='radar';
  let tx;
  if (radar) {
    const z = (layers && layers.radarZoom != null) ? layers.radarZoom : 1;
    const pan = (layers && layers.radarPan) ? layers.radarPan : {x:0,y:0};
    const base = viewport(w,h,data.pitch,16);
    const cx = base.x + base.w/2;
    const cy = base.y + base.h/2;
    const nw = base.w * z;
    const nh = base.h * z;
    tx = {
      x: cx - nw/2 + pan.x,
      y: cy - nh/2 + pan.y,
      w: nw, h: nh, scale: base.scale * z,
      project: p => [cx - nw/2 + pan.x + (p[0] - data.pitch[0]/2) * base.scale * z + nw/2,
                     cy - nh/2 + pan.y + (p[1] - data.pitch[1]/2) * base.scale * z + nh/2],
      unproject: p => [
        data.pitch[0]/2 + (p[0] - (cx - nw/2 + pan.x)) / (base.scale * z),
        data.pitch[1]/2 + (p[1] - (cy - nh/2 + pan.y)) / (base.scale * z)
      ]
    };
  } else {
    tx = viewport(w,h,data.source.size,0);
  }
  const frame=frameAt(segment.frames,t);
  if (radar) pitch(ctx,tx,data.pitch,frame.footprint,layers);
  ctx.save();
  ctx.beginPath();ctx.rect(tx.x,tx.y,tx.w,tx.h);ctx.clip();
  renderLandmarks(ctx,data,tx,view,layers);
  if (!radar && !layers.video) {ctx.restore();return;}
  const timed = activeCues(segment,t);
  if (radar) {
    drawPersistentEvents(ctx,segment,t,tx,layers,data);
    renderFormations(ctx,segment,t,tx,layers);
    renderTactics(ctx,segment,t,tx,layers);
    renderPassingLines(ctx,segment,t,tx,layers);
    renderEmptyAreas(ctx,segment,t,tx,layers);
    renderBlockCorrelations(ctx,segment,t,tx,layers);
    renderBallRecovery(ctx,segment,t,tx,layers);
  }
  if (layers.annotations !== false) for (const cue of timed) {
    if (!layerAllows(cue.kind,layers)) continue;
    const coords=geometryAt(cue,t,frame,view);
    if (coords.length) cueMark(ctx,cue,coords.map(tx.project));
  }
  if (layers.players) actors(ctx,data,frame,tx,view,layers);
  const ball=frame.ball?.[radar?'pitch':'image'];
  if (radar && frame.ball && layers.ball !== false && !['off_camera','occluded'].includes(frame.ball.status)) {
    let bx, by;
    if (frame.ball.pitch && point(frame.ball.pitch)) {
      [bx, by] = tx.project(frame.ball.pitch);
    } else if (frame.ball.image && point(frame.ball.image)) {
      // No calibration: map image coords directly onto radar canvas
      const nx = frame.ball.image[0] / data.source.size[0];
      const ny = frame.ball.image[1] / data.source.size[1];
      bx = tx.x + nx * tx.w;
      by = tx.y + ny * tx.h;
    } else {
      bx = by = null;
    }
    if (bx != null) {
      dot(ctx,bx,by,radar?6:5,'#fff','#152030',2);
      if (layers.speeds && Number.isFinite(frame.ball.speed)) pill(ctx,frame.ball.speed.toFixed(1)+' km/h',
        Math.max(tx.x+28,Math.min(tx.x+tx.w-28,bx)),Math.min(tx.y+tx.h-9,by+9),'#eef5fb',10);
    }
  } else if (layers.ball && point(ball) && !['off_camera','occluded'].includes(frame.ball.status)) {
    dot(ctx,...tx.project(ball),radar?6:5,'#fff','#152030',2);
    if (layers.speeds && Number.isFinite(frame.ball.speed)) pill(ctx,frame.ball.speed.toFixed(1)+' km/h',
      Math.max(tx.x+28,Math.min(tx.x+tx.w-28,tx.project(ball)[0])),Math.min(tx.y+tx.h-9,tx.project(ball)[1]+9),'#eef5fb',10);
  }
  if (layers.metadata) {
    pill(ctx,(data.title?data.title.slice(0,60)+' · ':'')+formatTime(t),
      tx.x+72,tx.y+14,'#dfe7f5',10);
  }
  if (layers.tactics && !radar) {
    const captions = timed.filter(cue => cue.label && layerAllows(cue.kind,layers) && (
      cue.kind==='phase' || cue.kind==='description' || (cue.kind==='tag' && !cue.geometry && !cue.keyframes)
    )).slice(-2);
    captions.forEach((cue, i) => pill(ctx,cue.label.slice(0,60),tx.x+tx.w/2,tx.y+14+i*20,
      KINDS[cue.kind][1],11));
  }
  if (preview?.view===view && preview.points.length) {
    const points=preview.points.map(tx.project);
    if (points.length>1) cueMark(ctx,{kind:preview.kind,label:''},points);
    points.forEach(p=>dot(ctx,...p,5,'#07162b','#66e8f4',2));
  }
  ctx.restore();
}

export function paintHeat(canvas,data,observations) {
  const surface=setup(canvas);if (!surface) return;
  const {ctx,w,h}=surface,tx=viewport(w,h,data.pitch,16);
  pitch(ctx,tx,data.pitch,null);
  const scale=Math.max(9,Math.min(w,h)*.07);
  const max=Math.max(1,...observations.map(p=>p.weight));
  for (const p of observations) {
    const [x,y]=tx.project(p.point);
    const halo=ctx.createRadialGradient(x,y,0,x,y,scale);
    halo.addColorStop(0,'rgba(255,176,77,'+Math.min(.85,.2+.65*p.weight/max)+')');
    halo.addColorStop(1,'rgba(255,176,77,0)');
    ctx.fillStyle=halo;ctx.fillRect(x-scale,y-scale,scale*2,scale*2);
  }
}

const LANDMARK_COLORS = {calibration: '#8fe1b5', suggestion: '#ffd166'};

export function renderLandmarks(ctx, data, tx, view, layers) {
  if (!layers || layers.landmarks === false || !Array.isArray(data?.landmarks)) return;
  const source = data.source?.size ?? [1920, 1080];
  for (const landmark of data.landmarks) {
    let at = null;
    if (view === 'radar') {
      if (point(landmark.pitch)) at = tx.project(landmark.pitch);
      else if (point(landmark.image)) {
        at = [tx.x + landmark.image[0] / source[0] * tx.w,
              tx.y + landmark.image[1] / source[1] * tx.h];
      }
    } else if (point(landmark.image)) {
      at = tx.project(landmark.image);
    }
    if (!at) continue;
    const color = LANDMARK_COLORS[landmark.source] ?? '#f7fbff';
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(at[0] - 5, at[1]); ctx.lineTo(at[0] + 5, at[1]);
    ctx.moveTo(at[0], at[1] - 5); ctx.lineTo(at[0], at[1] + 5);
    ctx.stroke();
    if (landmark.label) pill(ctx, String(landmark.label).slice(0, 40), at[0], at[1] + 12, color, 9);
  }
}
