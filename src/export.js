function pad(value, size = 2) {
  return String(value).padStart(size, '0');
}

export function formatTimestamp(milliseconds, separator = '.') {
  const value = Math.max(0, Math.round(Number(milliseconds) || 0));
  const hours = Math.floor(value / 3600000);
  const minutes = Math.floor(value / 60000) % 60;
  const seconds = Math.floor(value / 1000) % 60;
  const millis = value % 1000;
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}${separator}${pad(millis, 3)}`;
}

function timedCues(timeline) {
  const cues = (timeline?.segments ?? []).flatMap(segment =>
    (segment?.cues ?? []).map(cue => ({ ...cue })));
  const valid = cues
    .filter(cue => Number.isFinite(cue.start) && Number.isFinite(cue.end) && cue.end > cue.start)
    .sort((a, b) => a.start - b.start || String(a.id ?? '').localeCompare(String(b.id ?? '')));
  if (!valid.length) throw new Error('No timed annotations are available to export.');
  return valid;
}

function cleanLine(value) {
  return String(value ?? '')
    .replace(/\r\n?/g, '\n')
    .replace(/-->/g, '→')
    .replace(/\n{2,}/g, '\n')
    .trim();
}

function cueText(cue) {
  const label = cleanLine(cue.label || cue.kind || 'Annotation');
  const metadata = [];
  if (cue.kind) metadata.push(`kind=${cleanLine(cue.kind).replace(/\s+/g, '-')}`);
  if (cue.id) metadata.push(`id=${cleanLine(cue.id).replace(/\s+/g, '-')}`);
  if (cue.actor) metadata.push(`actor=${cleanLine(cue.actor).replace(/\s+/g, '-')}`);
  if (cue.team) metadata.push(`team=${cleanLine(cue.team).replace(/\s+/g, '-')}`);
  const lines = [label];
  if (metadata.length) lines.push(metadata.join('; '));
  const note = cleanLine(cue.note);
  if (note) lines.push(note);
  return lines.join('\n');
}

export function cuesToVtt(timeline) {
  const blocks = ['WEBVTT', ''];
  for (const cue of timedCues(timeline)) {
    if (cue.id) blocks.push(`cue-${cleanLine(cue.id).replace(/\s+/g, '-')}`);
    blocks.push(`${formatTimestamp(cue.start)} --> ${formatTimestamp(cue.end)}`);
    blocks.push(cueText(cue), '');
  }
  return blocks.join('\n').trimEnd() + '\n';
}

export function cuesToSrt(timeline) {
  const blocks = [];
  timedCues(timeline).forEach((cue, index) => {
    blocks.push(String(index + 1));
    blocks.push(`${formatTimestamp(cue.start, ',')} --> ${formatTimestamp(cue.end, ',')}`);
    blocks.push(cueText(cue), '');
  });
  return blocks.join('\n').trimEnd() + '\n';
}

export function downloadText(filename, text) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 0);
}
