// Read the original frame files with the exact same decoder used by the desktop app.
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {loadH1} from '../web/src/data.js';

const hashes = JSON.parse(await readFile(new URL('../docs/textures.sha256.json',import.meta.url)));
globalThis.window = globalThis;
globalThis.fetch = async file => {
  assert.match(file,/^data\/(?:format\.json|(?:[vd]\d+|info|phase|light)\.gz)$/);
  return new Response(await readFile(new URL('../'+file,import.meta.url)));
};
const {frame, info} = await loadH1();
const steps = info.rows.map(r=>r.step);
assert.equal(steps.length,244);
assert.deepEqual(steps.slice(175,178),[4250000,4300000,4350000]);
assert.deepEqual(steps.slice(235,237),[7250000,7350000]);
assert.equal(steps.at(-1),7651000);
const seen=new Set();
async function test(i,mode) {
  const key=(mode==='value'?'v':'d')+steps[i]+'.gz';
  const bytes=await frame(i,mode);
  assert.equal(createHash('sha256').update(bytes).digest('hex'),hashes[key],key);
  seen.add(key);
}
for(const mode of ['value','delta']){
  for(let i=0;i<steps.length;++i)await test(i,mode);
  console.log(`${mode}: ${steps.length} / ${steps.length} SHA-256 OK`);
}
assert.equal(seen.size,488);
for(const i of [110,175,176,177,235,236,243,242,1,0])
  for(const mode of ['value','delta'])await test(i,mode);
console.log('Random seeks and mode switches OK');
