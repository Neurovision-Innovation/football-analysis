const VIDEO = /\.(mp4|m4v|mov|webm|mkv)$/i;
const CHUNK = 8 * 1024 * 1024;

export async function uploadError(response) {
  let detail = 'The upload could not be completed.';
  let expected;
  try {
    const body = await response.json();
    if (typeof body?.detail === 'string') detail = body.detail;
    else if (typeof body?.detail?.message === 'string') {
      detail = body.detail.message;
      if (Number.isInteger(body.detail.expected)) expected = body.detail.expected;
    }
  } catch {}
  const error = new Error(detail);
  error.status = response.status;
  if (expected !== undefined) error.expected = expected;
  return error;
}

async function wait(ms) {
  if (ms > 0) await new Promise(resolve => setTimeout(resolve, ms));
}

async function putChunk(id, file, start, end, fetchImpl, signal, retries, retryDelay) {
  let last;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const response = await fetchImpl('/api/uploads/' + id, {
        method: 'PUT',
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Range': `bytes ${start}-${end - 1}/${file.size}`,
        },
        body: file.slice(start, end),
        signal,
      });
      if (response.ok) return await response.json();
      const error = await uploadError(response);
      if (response.status === 409 && Number.isInteger(error.expected)) {
        // The server already holds a different number of bytes (for example
        // the previous response was lost). Continue from its authoritative
        // offset instead of re-sending acknowledged data.
        return {received: error.expected};
      }
      if (response.status < 500) throw error;
      last = error;
    } catch (error) {
      if (error.name === 'AbortError') throw error;
      last = error;
      if (error.status && error.status < 500) throw error;
    }
    await wait(retryDelay * (attempt + 1));
  }
  throw last ?? new Error('The upload chunk failed.');
}

export async function uploadFile(file, {
  options = {}, fetchImpl = fetch, chunkSize = CHUNK, onProgress = () => {},
  signal, retries = 3, retryDelay = 250,
} = {}) {
  if (!file || !file.size) throw new Error('Choose a non-empty video recording.');
  if (!VIDEO.test(file.name ?? '')) throw new Error('Choose an MP4, MOV, M4V, WebM, or MKV video recording.');
  const begun = await fetchImpl('/api/uploads', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename: file.name, size: file.size }),
    signal,
  });
  if (!begun.ok) throw await uploadError(begun);
  const { id } = await begun.json();
  let offset = 0;
  while (offset < file.size) {
    const end = Math.min(file.size, offset + chunkSize);
    const result = await putChunk(id, file, offset, end, fetchImpl, signal, retries, retryDelay);
    const received = Number.isInteger(result?.received) ? result.received : end;
    if (received === offset) {
      throw new Error('The upload did not advance from the server offset.');
    }
    offset = received;
    onProgress(offset / file.size);
  }
  const completed = await fetchImpl('/api/uploads/' + id + '/complete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ options }),
    signal,
  });
  if (!completed.ok) throw await uploadError(completed);
  return completed.json();
}
