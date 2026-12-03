const SAMPLE_BYTES = 1024 * 1024;
const ALGORITHM = 'sha256-sampled-v1';

function samplePlan(size) {
  if (!size) return {offsets: [], sampleBytes: 0};
  if (size <= 3 * SAMPLE_BYTES) return {offsets: [0], sampleBytes: size};
  return {offsets: [0, Math.floor((size - SAMPLE_BYTES) / 2), size - SAMPLE_BYTES], sampleBytes: SAMPLE_BYTES};
}

const hex = bytes => [...new Uint8Array(bytes)].map(value => value.toString(16).padStart(2, '0')).join('');

export async function sampleFingerprint(file) {
  const size = file.size;
  const {offsets, sampleBytes} = samplePlan(size);
  const header = new TextEncoder().encode(`${ALGORITHM}\n${size}\n${offsets.join(',')}\n${sampleBytes}\n`);
  const parts = [header];
  for (const offset of offsets) {
    parts.push(new Uint8Array(await file.slice(offset, offset + sampleBytes).arrayBuffer()));
  }
  const total = parts.reduce((sum, part) => sum + part.length, 0);
  const bytes = new Uint8Array(total);
  let position = 0;
  for (const part of parts) {
    bytes.set(part, position);
    position += part.length;
  }
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return {algorithm: ALGORITHM, digest: hex(digest), size, sampleBytes, offsets};
}

export function sourceMatch(timelineSource, fingerprint) {
  const expected = timelineSource?.fingerprint;
  if (!expected || !fingerprint) {
    return {state: 'unknown', detail: 'No source fingerprint is stored for this timeline.'};
  }
  if (expected.algorithm !== fingerprint.algorithm || expected.size !== fingerprint.size
      || expected.digest !== fingerprint.digest) {
    return {state: 'mismatch',
      detail: 'This file is a different recording from the one used for the timeline.'};
  }
  return {state: 'verified', detail: 'The attached file matches the sampled timeline source.'};
}
