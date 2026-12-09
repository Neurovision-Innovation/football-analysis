import test from 'node:test';
import assert from 'node:assert/strict';

import { paint } from '../src/draw.js';
import { emptyTimeline } from '../src/timeline.js';

globalThis.window = { devicePixelRatio: 1 };

const layers = {
  video: true, players: true, speeds: true, tactics: true, ball: true,
  footprint: true, referee: true, goals: true, areas: true, lines: true,
  marks: true, tags: true, annotations: true, metadata: true, trails: true,
};

function surface() {
  const calls = { strokeRect: [], fillRect: [], fillText: [] };
  const ctx = {
    measureText: () => ({ width: 10 }),
    createRadialGradient: () => ({ addColorStop() {} }),
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    closePath() {}, stroke() {}, fill() {}, arc() {}, save() {}, restore() {},
    rect() {}, clip() {}, setLineDash() {}, roundRect() {},
    strokeRect(...args) { calls.strokeRect.push(args); },
    fillRect(...args) { calls.fillRect.push(args); },
    fillText(...args) { calls.fillText.push(args); },
  };
  const canvas = {
    width: 0, height: 0,
    getBoundingClientRect: () => ({ width: 640, height: 360 }),
    getContext: () => ctx,
  };
  return { canvas, calls };
}

function draw(view, overrides = {}, zoom, pan) {
  const { canvas, calls } = surface();
  const data = emptyTimeline('Test match', [1920, 1080], 10000);
  const options = { ...layers, ...overrides };
  if (zoom != null) options.radarZoom = zoom;
  if (pan != null) options.radarPan = pan;
  paint(canvas, data, data.segments[0], 0, view, options);
  return calls;
}

test('radar goals render without a stale line-scope variable', () => {
  // The goal boxes used to reference `d`/`h` from the pitch-lines block, so
  // they threw "d is not defined" whenever the radar was painted.
  const calls = draw('radar', { lines: false, goals: true });
  assert.equal(calls.strokeRect.length, 2);
  for (const [, , width, height] of calls.strokeRect) {
    assert.ok(width > 0);
    assert.ok(height > 0);
  }
});

test('radar pitch lines and goals can render independently', () => {
  const linesOnly = draw('radar', { lines: true, goals: false });
  assert.ok(linesOnly.strokeRect.length >= 1);
  const goalsOnly = draw('radar', { lines: false, goals: true });
  assert.equal(goalsOnly.strokeRect.length, 2);
  const neither = draw('radar', { lines: false, goals: false });
  assert.equal(neither.strokeRect.length, 0);
});

test('video paint remains independent of the radar goal layer', () => {
  const calls = draw('video', { lines: false, goals: true });
  assert.equal(calls.strokeRect.length, 0);
});

test('radar zoom and pan transform the pitch rectangle', () => {
  const base = draw('radar', { lines: true, goals: false });
  const zoomed = draw('radar', { lines: true, goals: false }, 2);
  const panned = draw('radar', { lines: true, goals: false }, 1, { x: 32, y: -16 });
  const pitchBase = base.fillRect[0];
  const pitchZoomed = zoomed.fillRect[0];
  const pitchPanned = panned.fillRect[0];
  assert.ok(Math.abs(pitchZoomed[2] - pitchBase[2] * 2) < 1e-6);
  assert.ok(Math.abs(pitchPanned[0] - (pitchBase[0] + 32)) < 1e-6);
  assert.ok(Math.abs(pitchPanned[1] - (pitchBase[1] - 16)) < 1e-6);
});
