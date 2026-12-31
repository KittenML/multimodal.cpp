// Fetch models in parallel, but do not publish model controls before saved takes are restored.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const source = readFileSync(new URL('../../tools/multimodal/ui/app.js', import.meta.url), 'utf8');
const refresh = source.slice(source.indexOf('let refreshing = null;'), source.indexOf('async function useDevice('));
const boot = source.slice(source.indexOf('const restored = records('), source.indexOf('drawTakes();', source.indexOf('const restored = records(')));
assert.ok(refresh.indexOf('api("/v1/models")') < refresh.indexOf('await restored;') && refresh.indexOf('await restored;') < refresh.indexOf('S.models ='));
assert.ok(boot.includes('await Promise.all([refresh(), restored])'));
const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;
const run = new AsyncFunction('records', 'api', 'S', 'FIRST_MODEL', '$', 'list', 'manifest', 'findVoices', 'drawComputer', 'drawRows', 'drawDock', `${refresh}\n${boot}`);
for (const failed of [false, true]) {
  let release, fetches = 0, controls = 0;
  const disk = new Promise((resolve, reject) => { release = failed ? () => reject(Error('storage unavailable')) : () => resolve([{id: 17, kind: 'speech'}]); });
  const S = {takes: [], models: new Map(), runOn: {}, speech: {model: undefined}, manifests: {}};
  const api = async path => { if (path === '/v1/models') { fetches++; return {json: async () => ({data: [{id: 'kokoro', kind: 'speech', pulled: true}]})}; } return {json: async () => ({})}; };
  const manifest = async id => { S.manifests[id] = {id}; };
  const work = run(() => disk, api, S, {speech: 'kokoro'}, () => ({}), () => [], manifest, async () => {}, () => {}, () => {}, () => { controls++; });
  await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  assert.equal(fetches, 1, 'model fetch must start while storage is pending');
  assert.equal(S.models.size, 0, 'model state was published before storage resolved');
  assert.equal(controls, 0, 'actionable controls were drawn before storage resolved');
  release(); await work; await Promise.resolve();
  assert.equal(S.models.has('kokoro'), true);
  assert.equal(S.speech.on, failed ? undefined : 17);
  assert.equal(S.speech.text, failed ? 'The kettle is on. Come sit down, and tell me about your trip.' : undefined);
}
console.log('PASS model fetch runs during restore without publishing controls early');
