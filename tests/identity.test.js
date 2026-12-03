import {test} from 'node:test';
import assert from 'node:assert/strict';
import {sampleFingerprint,sourceMatch} from '../src/identity.js';

const SMALL_DIGEST='7bdf30053b134669b549d0ad96270e9b0daad63166567eb23ad67024a02bc076';

test('a small file hashes the whole content with the shared algorithm',async()=>{
  const fingerprint=await sampleFingerprint(new File(['0123456789'],'clip.mp4'));
  assert.equal(fingerprint.algorithm,'sha256-sampled-v1');
  assert.equal(fingerprint.size,10);
  assert.equal(fingerprint.sampleBytes,10);
  assert.deepEqual(fingerprint.offsets,[0]);
  assert.equal(fingerprint.digest,SMALL_DIGEST);
});

test('same size and different bytes is a mismatch, not an unknown',async()=>{
  const file=new File(['abcdefghij'],'other.mp4');
  const fingerprint=await sampleFingerprint(file);
  const source={fingerprint:{...fingerprint,digest:SMALL_DIGEST}};
  const decision=sourceMatch(source,fingerprint);
  assert.equal(decision.state,'mismatch');
  assert.match(decision.detail,/different recording/i);
});

test('matching digest verifies and a missing fingerprint stays unknown',async()=>{
  const file=new File(['0123456789'],'clip.mp4');
  const fingerprint=await sampleFingerprint(file);
  assert.equal(sourceMatch({fingerprint},fingerprint).state,'verified');
  assert.equal(sourceMatch({},fingerprint).state,'unknown');
  assert.equal(sourceMatch({fingerprint},null).state,'unknown');
  assert.equal(sourceMatch({fingerprint:{...fingerprint,size:11}},fingerprint).state,'mismatch');
});
