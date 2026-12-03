const YOUTUBE = new Set(['youtube.com','www.youtube.com','m.youtube.com','youtu.be','www.youtube-nocookie.com']);
const VIDEO_EXTENSION = /\.(mp4|m4v|mov|webm|mkv)$/i;

export function parseSource(value) {
  let link;
  try { link = new URL(value.trim()); } catch { throw new Error('Enter a complete source URL.'); }
  if (!['https:','http:'].includes(link.protocol) || link.username || link.password) {
    throw new Error('Use an HTTP(S) URL without embedded credentials.');
  }
  if (YOUTUBE.has(link.hostname)) {
    const parts = link.pathname.split('/').filter(Boolean);
    const id = link.hostname === 'youtu.be' ? parts[0] :
      parts[0] === 'watch' ? link.searchParams.get('v') :
      ['embed','shorts','live'].includes(parts[0]) ? parts[1] : '';
    if (!/^[\w-]{11}$/.test(id??'')) throw new Error('Enter a YouTube video URL.');
    return {kind:'youtube',url:'https://www.youtube.com/watch?v='+id,
      embed:'https://www.youtube-nocookie.com/embed/'+id};
  }
  if (link.hostname === 'app.veo.co') {
    const parts = link.pathname.split('/').filter(Boolean);
    if (parts.length !== 2 || parts[0] !== 'matches' || !/^[a-z0-9-]+$/i.test(parts[1])) {
      throw new Error('Enter a Veo match URL from app.veo.co/matches/.');
    }
    return {kind:'veo',url:'https://app.veo.co/matches/'+parts[1]+'/'};
  }
  if (!VIDEO_EXTENSION.test(link.pathname)) {
    throw new Error('Use a Veo match link, a YouTube video link, or a direct MP4, MOV, WebM, M4V or MKV URL.');
  }
  return {kind:'direct',url:link.href, name:decodeURIComponent(link.pathname.split('/').at(-1))};
}

export function provenance(source, description) {
  if (!source && !description.trim()) return null;
  let url;
  if (source?.url) {
    const link = new URL(source.url);
    if (source.kind === 'direct') {
      link.search = '';
      link.hash = '';
    }
    url=link.href;
  }
  return {kind:source?.kind??'file',url,description:description.trim()};
}

export async function downloadSource(source) {
  const maxBytes = 512 * 1024 * 1024;
  let response;
  try { response=await fetch(source.url,{credentials:'omit',referrerPolicy:'no-referrer'}); }
  catch { throw new Error('The browser could not download this URL. If playback works, the media host may block cross-origin downloads. Attach the authorized file instead.'); }
  if (!response.ok || !response.body || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error('The URL did not return a readable video file.');
  }
  if (Number(response.headers.get('content-length'))>maxBytes) {
    await response.body.cancel();throw new Error('Direct imports are limited to 512 MB. Attach the original file for a larger recording.');
  }
  const reader=response.body.getReader(), chunks=[];
  let size=0;
  while (true) {
    const {value,done}=await reader.read();
    if (done) break;
    size+=value.byteLength;
    if (size>maxBytes) {
      await reader.cancel();throw new Error('Direct imports are limited to 512 MB. Attach the original file for a larger recording.');
    }
    chunks.push(value);
  }
  if (!size) throw new Error('The video download was empty.');
  return new File(chunks,source.name,{type:response.headers.get('content-type')??'video/mp4'});
}
