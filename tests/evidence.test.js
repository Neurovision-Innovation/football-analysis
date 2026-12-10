import test from 'node:test';
import assert from 'node:assert/strict';

import { buildEvidence } from '../src/evidence.js';

function makeTimeline({ cues = 0, events = 0, formations = 0, tactics = 0, frames = 2 } = {}) {
  const segment = {
    title: 'Full source', start: 0, end: 90000,
    cues: Array.from({ length: cues }, (_, i) => ({
      kind: 'trace', label: 'Cue ' + i, start: i * 9, end: i * 9 + 5,
    })),
    events: Array.from({ length: events }, (_, i) => ({
      id: 'event-' + i, kind: 'pass', label: 'Pass candidate ' + i,
      start_ms: i * 10, end_ms: i * 10 + 4, confidence: 0.5,
    })),
    formations: Array.from({ length: formations }, (_, i) => ({
      id: 'block-' + i, kind: 'defense_block', label: 'Defensive Block',
      start_ms: i * 100, end_ms: i * 100 + 90,
    })),
    tactics: Array.from({ length: tactics }, (_, i) => ({
      id: 'transition-' + i, kind: 'transition', label: 'Defensive Block to Attacking Block',
      start_ms: i * 150, end_ms: i * 150 + 100,
      from_block: 'defense_block', to_block: 'attacking_block',
      note: 'Team shifted from Defense Block to Attacking Block.',
    })),
    frames: frames
      ? [
          { t: 0, players: { p1: { pitch: [10, 20], speed: 3.2 } }, ball: { image: [5, 5] } },
          { t: 90, players: { p1: { pitch: [12, 21], speed: 4.1 } }, ball: { image: [6, 6] } },
        ]
      : [],
  };
  return {
    coverage: 'Test coverage text.',
    actors: { p1: { shirt: 9, label: 'Shirt 9' } }, players: {}, landmarks: [],
    segments: [segment],
  };
}

test('large timelines are capped at 120 rows and keep every evidence family', () => {
  const data = makeTimeline({ cues: 10000, events: 5000, formations: 100, tactics: 60 });
  const rows = buildEvidence(data, data.segments[0]);
  assert.ok(rows.length <= 120, 'expected <=120 rows, got ' + rows.length);
  const ids = new Set(rows.map((row) => row.id));
  assert.equal(ids.size, rows.length, 'ids must be unique');
  assert.ok(rows.some((row) => row.id.startsWith('event-')), 'missing event rows');
  assert.ok(rows.some((row) => row.id.startsWith('formation-')), 'missing formation rows');
  assert.ok(rows.some((row) => row.id.startsWith('tactic-')), 'missing tactic rows');
  assert.ok(rows.some((row) => row.id.startsWith('cue-')), 'missing cue rows');
  assert.ok(rows.some((row) => row.id === 'coverage'));
});

test('event rows carry the detector label, kind and confidence', () => {
  const data = makeTimeline({ events: 3 });
  const rows = buildEvidence(data, data.segments[0]);
  const eventRow = rows.find((row) => row.id === 'event-0');
  assert.ok(eventRow, 'event row missing');
  assert.match(eventRow.detail, /Pass candidate 0/);
  assert.match(eventRow.detail, /pass/);
  assert.match(eventRow.detail, /confidence 0\.5/);
  assert.equal(eventRow.start_ms, 0);
});

test('formation and tactic rows describe blocks and transitions', () => {
  const data = makeTimeline({ formations: 2, tactics: 1 });
  const rows = buildEvidence(data, data.segments[0]);
  const block = rows.find((row) => row.id === 'formation-0');
  assert.ok(block);
  assert.match(block.detail, /Defensive Block/);
  assert.match(block.detail, /defense_block/);
  const transition = rows.find((row) => row.id === 'tactic-0');
  assert.ok(transition);
  assert.match(transition.detail, /defense_block/);
  assert.match(transition.detail, /attacking_block/);
  assert.match(transition.detail, /from .* to /i);
});

test('caps match the plan: at most 40 events, formations and tactics rows', () => {
  const data = makeTimeline({ cues: 0, events: 5000, formations: 100, tactics: 60 });
  const rows = buildEvidence(data, data.segments[0]);
  assert.ok(rows.filter((row) => row.id.startsWith('event-')).length <= 40);
  assert.ok(rows.filter((row) => row.id.startsWith('formation-')).length <= 40);
  assert.ok(rows.filter((row) => row.id.startsWith('tactic-')).length <= 40);
  assert.ok(rows.length <= 120);
  assert.ok(rows.some((row) => row.id.startsWith('event-')));
  assert.ok(rows.some((row) => row.id.startsWith('formation-')));
  assert.ok(rows.some((row) => row.id.startsWith('tactic-')));
});

test('empty and legacy timelines produce no rows and never crash', () => {
  const empty = makeTimeline({ frames: 0 });
  assert.deepEqual(buildEvidence(empty, empty.segments[0]), []);
  const legacy = { coverage: 'x', actors: {}, players: {}, landmarks: null,
    segments: [{ title: 's', start: 0, end: 10, frames: [] }] };
  assert.deepEqual(buildEvidence(legacy, legacy.segments[0]), []);
  assert.deepEqual(buildEvidence(null, null), []);
});
