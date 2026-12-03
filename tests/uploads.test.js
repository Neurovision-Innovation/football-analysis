import {test} from 'node:test';
import assert from 'node:assert/strict';
import {uploadFile,uploadError} from '../src/uploads.js';

function response(status, body) {
  return {ok:status>=200&&status<300,status,json:async()=>body};
}

test('uploads chunks with byte ranges and resumes a transient failure',async()=>{
  const file=new File([new Uint8Array(10)],'match.mp4',{type:'video/mp4'});
  const calls=[],progress=[];
  let failOnce=true;
  const fetchImpl=async(url,init={})=>{
    calls.push({url,method:init.method??'GET',headers:init.headers??{},body:init.body});
    if(url==='/api/uploads')return response(202,{id:'a'.repeat(32),received:0});
    if(url.startsWith('/api/uploads/')&&url.endsWith('/complete'))return response(202,{id:'b'.repeat(32)});
    if(failOnce){failOnce=false;throw new Error('network');}
    return response(200,{received:Number(init.headers['Content-Range'].match(/bytes \d+-(\d+)\/(\d+)/)[1])+1});
  };
  const result=await uploadFile(file,{options:{offset:0},fetchImpl,chunkSize:4,onProgress:n=>progress.push(n)});
  assert.equal(result.id,'b'.repeat(32));
  const puts=calls.filter(call=>call.method==='PUT');
  assert.equal(puts.length,4);
  assert.equal(puts[0].headers['Content-Range'],'bytes 0-3/10');
  assert.equal(puts[1].headers['Content-Range'],'bytes 0-3/10');
  assert.equal(puts[3].headers['Content-Range'],'bytes 8-9/10');
  assert.deepEqual(progress,[0.4,0.8,1]);
  const complete=JSON.parse(calls.at(-1).body);
  assert.deepEqual(complete.options,{offset:0});
});

test('a reported server offset resumes without resending acknowledged bytes',async()=>{
  const file=new File([new Uint8Array(10)],'match.mp4',{type:'video/mp4'});
  const puts=[];
  let conflict=true;
  const fetchImpl=async(url,init={})=>{
    if(url==='/api/uploads')return response(202,{id:'a'.repeat(32),received:0});
    if(url.endsWith('/complete'))return response(202,{id:'b'.repeat(32)});
    puts.push(init.headers['Content-Range']);
    if(conflict){
      conflict=false;
      return response(409,{detail:{message:'Expected offset 4, received 0.',expected:4}});
    }
    return response(200,{received:Number(init.headers['Content-Range'].match(/bytes \d+-(\d+)\//)[1])+1});
  };
  await uploadFile(file,{fetchImpl,chunkSize:4});
  assert.deepEqual(puts,['bytes 0-3/10','bytes 4-7/10','bytes 8-9/10']);
});

test('server errors surface with status and detail',async()=>{
  const file=new File([new Uint8Array(4)],'match.mp4');
  const fetchImpl=async(url)=>{
    if(url==='/api/uploads')return response(413,{detail:'Recording exceeds the configured upload limit.'});
    throw new Error('unexpected');
  };
  await assert.rejects(()=>uploadFile(file,{fetchImpl}),error=>{
    assert.ok(error instanceof Error);
    assert.equal(error.status,413);
    assert.match(error.message,/exceeds/);
    return true;
  });
});

test('empty files and unknown extensions are refused before the request',async()=>{
  let requested=false;
  await assert.rejects(()=>uploadFile(new File([],'empty.mp4'),{fetchImpl:async()=>{requested=true;}}),/empty/);
  await assert.rejects(()=>uploadFile(new File(['x'],'notes.txt'),{fetchImpl:async()=>{requested=true;}}),/video/);
  assert.equal(requested,false);
});

test('uploadError preserves a provider-safe message',async()=>{
  const error=await uploadError(response(507,{detail:'Storage budget exhausted.'}));
  assert.equal(error.status,507);
  assert.equal(error.message,'Storage budget exhausted.');
});
