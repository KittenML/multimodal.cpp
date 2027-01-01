import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const source = readFileSync(new URL('../../tools/multimodal/ui/app.js', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const start = source.indexOf('let setup = "";');
const end = source.indexOf('function closeSetup()', start);
assert.ok(start >= 0 && end > start);
const factory = new Function('S', 'store', 'suggestions', 'manifest', 'drawSetup', '$', 'sanoInventory',
  source.slice(start, end) + '\nreturn {openSetup, anyHere, setup: () => setup};');
async function check(models, inventory, asked = false) {
  let draws = 0;
  const S = {models:new Map(models.map(m => [m.id, m])), computer:{device:{id:'cpu'}}, page:'create'};
  const fixture = factory(S, {get:() => ''}, () => [{m:{id:'other'}, fit:'yes'}], async()=>{}, () => draws++, () => ({focus(){}}), inventory);
  await fixture.openSetup(asked);
  return {here:fixture.anyHere(), setup:fixture.setup(), draws};
}
const empty = [{id:'sano', pulled:false}, {id:'other', pulled:false}];
assert.deepEqual(await check([{id:'sano', pulled:false, voice_packs_pulled:true}], [{id:'hfc', pulled:true}]), {here:true, setup:'', draws:0});
assert.deepEqual(await check([{id:'sano', pulled:false, voice_packs_pulled:true}], null), {here:true, setup:'', draws:0});
assert.deepEqual(await check(empty, [{id:'hfc', pulled:false}]), {here:false, setup:'first', draws:1});
assert.deepEqual(await check(empty, null), {here:false, setup:'first', draws:1});
assert.deepEqual(await check([{id:'other', pulled:true}], null), {here:true, setup:'', draws:0});
assert.deepEqual(await check([{id:'sano', pulled:false, voice_packs_pulled:true}], null, true), {here:true, setup:'asked', draws:1});
assert.deepEqual(await check([{id:'other', pulled:false}], [{id:'hfc', pulled:true}]), {here:false, setup:'first', draws:1});
const first = source.indexOf('const sanoFamily ='), last = source.indexOf('const sanoVoiceKey =', first);
const ready = new Function(source.slice(first, last) + '\nreturn sanoVoiceReady;')();
const rows = [{id:'amy', status:'available', pulled:false, devices:['cpu']}, {id:'hfc', status:'available', pulled:true, devices:['cpu']}];
assert.equal(ready(rows, 'amy', 'cpu'), false);
assert.equal(ready(rows, 'hfc', 'cpu'), true);
console.log('PASS installed alternate suppresses first-use setup without changing model readiness');
