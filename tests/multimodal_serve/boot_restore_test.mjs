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

// An input event includes deleting the last character before the first screen is drawn.
const editor = source.slice(source.indexOf('function claimDraft('), source.indexOf('function show(kind)'));
const start = new Function('S', 'box', 'location', 'PAGES', 'ASK', editor + '\nreturn {claimDraft, switchDraft}');
for (const [hash,kind] of [['','speech'], ['#images','image'], ['#video','video']]) {
  for (const entry of ['typed', 'cleared', 'prefilled', 'untouched']) {
    const state = {speech: {}, image: {}, video: {}};
    const box = {value: entry === 'prefilled' ? 'Mine' : ''};
    const {claimDraft, switchDraft} = start(state, box, {hash}, {images: ['', 'image'], video: ['', 'video']}, state);
    if (entry === 'typed' || entry === 'cleared') {
      box.value = entry === 'typed' ? 'Mine' : '';
      claimDraft();
    }
    // Leaving Speech while the history read is pending saves even an empty edit.
    const restore = new AsyncFunction('records', 'refresh', 'S', 'FIRST_MODEL', boot);
    let release;
    const disk = new Promise(resolve => { release = resolve; });
    const pending = restore(() => disk, () => {}, state, {});
    if (entry !== 'untouched') switchDraft(kind === 'speech' ? 'video' : 'speech');
    release([]);
    await pending;
    const expected = entry === 'untouched' ? state[kind].text ?? '' : entry === 'cleared' ? '' : 'Mine';
    switchDraft(kind);
    assert.equal(box.value, expected, [hash,entry].join(' '));
    switchDraft(kind === 'speech' ? 'video' : 'speech');
    switchDraft(kind);
    assert.equal(box.value, expected);
  }
}
