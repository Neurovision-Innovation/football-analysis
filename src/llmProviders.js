// Merge the server-side provider registry with the built-in manual kinds.
// Registry entries lead (they carry keys, models and health state); the four
// manual kinds stay available unless a registry entry already covers the
// same endpoint base URL.

const MANUAL_KINDS = [
  { kind: 'local', title: 'Local llama.cpp / llama-swap', base: 'http://127.0.0.1:8081/v1' },
  { kind: 'nvidia', title: 'NVIDIA NIM', base: 'https://integrate.api.nvidia.com/v1' },
  { kind: 'openrouter', title: 'OpenRouter', base: 'https://openrouter.ai/api/v1' },
  { kind: 'custom', title: 'Custom OpenAI-compatible provider', base: '' },
];

export function probeLocalBases() {
  // The Windows launcher uses 8081; a manually started llama-server often
  // listens on 8080. Try both before reporting "no models".
  return ['http://127.0.0.1:8081/v1', 'http://127.0.0.1:8080/v1'];
}

export function mergeProviders(registryEntries) {
  const normalized = (Array.isArray(registryEntries) ? registryEntries : [])
    .slice()
    .sort((a, b) => (a.priority ?? 100) - (b.priority ?? 100) || String(a.id).localeCompare(String(b.id)))
    .map((entry) => ({
      key: `reg-${entry.id}`,
      kind: entry.id,
      title: entry.label || entry.id,
      base: entry.base_url,
      model: entry.model || '',
      enabled: entry.enabled !== false,
      state: entry.state || 'new',
      priority: entry.priority ?? 100,
      fromRegistry: true,
    }));
  const covered = new Set(normalized.map((item) => item.base).filter(Boolean));
  const manual = MANUAL_KINDS
    .filter((item) => !item.base || !covered.has(item.base))
    .map((item) => ({
      key: `manual-${item.kind}`,
      kind: item.kind,
      title: item.title,
      base: item.base,
      model: '',
      enabled: true,
      state: 'new',
      fromRegistry: false,
    }));
  return [...normalized, ...manual];
}
