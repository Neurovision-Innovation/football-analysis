import {activeCues,frameAt,geometryAt,KINDS,point} from './timeline.js';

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
  const wing = sign => [b[0] - 11*Math.cos(angle+sign*.45),b[1] - 11*Math.sin(angle+sign*.45)];
  path(ctx,[b,wing(1),wing(-1)],true);
  ctx.fillStyle=color;
  ctx.fill();
}

function pitch(ctx,tx,size,footprint) {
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
  ctx.strokeStyle='#aacabe'; ctx.lineWidth=1;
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

function actors(ctx,data,frame,tx,view,layers) {
  const placed = [];
  const key = view==='video'?'image':'pitch';
  const radius = view==='radar'?14:10;
  for (const [id,player] of Object.entries(frame.players)) {
    if (!point(player[key]) || ['occluded','off_camera'].includes(player.status)) continue;
    const entity=data.actors[id];
    if (!entity) continue;
    const team=data.teams.find(t=>t.id===entity.team);
    const fill=team?.color || '#64748b';
    const [x,y]=tx.project(player[key]);
    let dx=x,dy=y;
    for (const [ox,oy] of [[0,0],[-20,0],[20,0],[0,-19],[0,19],[24,-18],[-24,18],[-29,-16],[29,16]]) {
      const px=x+ox,py=y+oy;
      if (px<tx.x+radius||py<tx.y+radius||px>tx.x+tx.w-radius||py>tx.y+tx.h-radius) continue;
      if (placed.every(([a,b])=>Math.hypot(a-px,b-py)>radius*1.72)) {dx=px;dy=py;break;}
    }
    placed.push([dx,dy]);
    if (dx!==x || dy!==y) {path(ctx,[[x,y],[dx,dy]]);ctx.strokeStyle='#c2dfd7';ctx.lineWidth=1;ctx.stroke();}
    dot(ctx,dx,dy,radius,fill,'#edf6ff',1.5);
    ctx.fillStyle = parseInt(fill.slice(1,3),16) + parseInt(fill.slice(3,5),16) > 250 ? '#111923':'#ffffff';
    ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.font=(view==='radar'?'700 11px':'750 9px')+' system-ui';
    ctx.fillText(String(entity.shirt ?? entity.label ?? id).slice(0,7),dx,dy);
    if (layers.speeds && Number.isFinite(player.speed)) pill(ctx,player.speed.toFixed(1)+' km/h',
      Math.max(tx.x+28,Math.min(tx.x+tx.w-28,dx)),Math.min(tx.y+tx.h-9,dy+radius+9),'#eef5fb',10);
  }
}

export function paint(canvas,data,segment,t,view,layers,preview) {
  const surface=setup(canvas);
  if (!surface) return;
  const {ctx,w,h}=surface;
  const radar=view==='radar';
  const tx=viewport(w,h,radar?data.pitch:data.source.size,radar?16:0);
  const frame=frameAt(segment.frames,t);
  if (radar) pitch(ctx,tx,data.pitch,layers.footprint?frame.footprint:null);
  ctx.save();
  ctx.beginPath();ctx.rect(tx.x,tx.y,tx.w,tx.h);ctx.clip();
  if (!radar && !layers.video) {ctx.restore();return;}
  const timed = activeCues(segment,t);
  if (layers.tactics || layers.ball) for (const cue of timed) {
    if (cue.kind==='phase' || (cue.kind==='ball' ? !layers.ball : !layers.tactics)) continue;
    const coords=geometryAt(cue,t,frame,view);
    if (coords.length) cueMark(ctx,cue,coords.map(tx.project));
  }
  if (layers.players) actors(ctx,data,frame,tx,view,layers);
  const ball=frame.ball?.[radar?'pitch':'image'];
  if (layers.ball && point(ball) && !['off_camera','occluded'].includes(frame.ball.status)) {
    dot(ctx,...tx.project(ball),radar?6:5,'#fff','#152030',2);
  }
  if (layers.tactics && !radar) {
    const captions = timed.filter(cue => cue.label && (
      cue.kind==='phase' || (cue.kind==='tag' && !cue.geometry && !cue.keyframes)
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
