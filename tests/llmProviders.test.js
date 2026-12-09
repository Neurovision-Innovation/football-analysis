import test from 'node:test';
import assert from 'node:assert/strict';

import { mergeProviders, probeLocalBases } from '../src/llmProviders.js';

test('registry entries come first in priority order and manual kinds dedupe by base URL', () => {
  const entries = [
    { id: 'local', label: 'Local llama.cpp', base_url: 'http://127.0.0.1:8080/v1',
      enabled: true, priority: 10, state: 'ok' },
    { id: 'nim', label: 'NVIDIA NIM', base_url: 'https://integrate.api.nvidia.com/v1',
      enabled: true, priority: 5, state: 'quota_exhausted' },
  ];
  const merged = mergeProviders(entries);
  const keys = merged.map((item) => item.key);
  assert.equal(new Set(keys).size, keys.length, 'keys must be unique');
  assert.deepEqual(merged.map((item) => item.kind), [
    'nim', 'local', 'local', 'openrouter', 'custom',
  ]);
  assert.equal(merged[0].base, 'https://integrate.api.nvidia.com/v1');
  assert.equal(merged[0].fromRegistry, true);
  assert.equal(merged[1].base, 'http://127.0.0.1:8080/v1');
  assert.equal(merged[1].fromRegistry, true);
  // The manual local kind keeps its default 8081 base (different endpoint).
  assert.equal(merged[2].base, 'http://127.0.0.1:8081/v1');
  assert.equal(merged[2].fromRegistry, false);
  // The manual nvidia kind is dropped: the registry already covers that base.
  assert.equal(merged.some((item) => item.kind === 'nvidia' && !item.fromRegistry), false);
  assert.ok(merged.some((item) => item.kind === 'openrouter' && !item.fromRegistry));
  assert.ok(merged.some((item) => item.kind === 'custom' && !item.fromRegistry));
});

test('empty registry yields exactly the four manual kinds', () => {
  const merged = mergeProviders([]);
  assert.deepEqual(merged.map((item) => item.kind), ['local', 'nvidia', 'openrouter', 'custom']);
  assert.equal(merged.every((item) => !item.fromRegistry), true);
});

test('disabled registry entries are listed but marked', () => {
  const merged = mergeProviders([
    { id: 'p1', label: 'Off', base_url: 'http://127.0.0.1:9000/v1', enabled: false, priority: 1 },
  ]);
  assert.equal(merged[0].enabled, false);
  assert.equal(merged.length, 5);
});

test('probeLocalBases tries the launcher port first, then the running server port', () => {
  assert.deepEqual(probeLocalBases(), ['http://127.0.0.1:8081/v1', 'http://127.0.0.1:8080/v1']);
});
