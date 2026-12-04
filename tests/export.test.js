import test from 'node:test';
import assert from 'node:assert/strict';
import { cuesToSrt, cuesToVtt, formatTimestamp } from '../src/export.js';

const timeline = {
  title: 'Synthetic match',
  segments: [{
    id: 'match', start: 0, end: 10000,
    cues: [
      { id: 'cue-a', kind: 'lane', label: 'Build-up lane', start: 1000, end: 3000,
        note: 'Left half-space.' },
      { id: 'cue-b', kind: 'ball', label: 'Ball observation', start: 4000, end: 4500,
        note: 'Ball leaves the frame.' },
      { id: 'cue-bad', kind: 'tag', label: 'Ignored', start: 5000, end: 5000, note: '' },
    ],
  }],
};

test('formats millisecond timestamps for WebVTT and SRT', () => {
  assert.equal(formatTimestamp(0), '00:00:00.000');
  assert.equal(formatTimestamp(3661234), '01:01:01.234');
  assert.equal(formatTimestamp(3661234, ','), '01:01:01,234');
});

test('exports timestamped WebVTT cues with kind and note metadata', () => {
  const vtt = cuesToVtt(timeline);
  assert.match(vtt, /^WEBVTT\n/);
  assert.match(vtt, /00:00:01\.000 --> 00:00:03\.000/);
  assert.match(vtt, /Build-up lane/);
  assert.match(vtt, /kind=lane/);
  assert.match(vtt, /Left half-space\./);
  assert.doesNotMatch(vtt, /Ignored/);
});

test('exports numbered SRT cues with comma timestamps', () => {
  const srt = cuesToSrt(timeline);
  assert.match(srt, /^1\n00:00:01,000 --> 00:00:03,000\n/);
  assert.match(srt, /2\n00:00:04,000 --> 00:00:04,500\n/);
  assert.match(srt, /Ball leaves the frame\./);
  assert.doesNotMatch(srt, /Ignored/);
});

test('refuses an empty annotation set instead of emitting a broken sidecar', () => {
  assert.throws(() => cuesToVtt({ segments: [] }), /No timed annotations/);
  assert.throws(() => cuesToSrt({ segments: [] }), /No timed annotations/);
});
