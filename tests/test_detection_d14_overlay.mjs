import {test} from 'node:test';
import assert from 'node:assert/strict';
import {validateProjection,drawOriginalDetections} from '../frontend/src/originalDetectionOverlay.mjs';
const image={naturalWidth:100,naturalHeight:50};
const detection={class_name:'car',class_id:3,confidence:.86,bbox:[10,5,30,20]};
test('preserves source boxes and scores, draws on restored pixels',()=>{
  const p=validateProjection(image,image,[detection],[100,50]);
  assert.deepEqual(p.boxes,[detection]);
  const calls=[];
  const fake={getContext:()=>({drawImage:(...args)=>calls.push(['draw',...args]),
    strokeRect:(...args)=>calls.push(['box',...args]),measureText:()=>({width:40}),
    fillRect:()=>{},fillText:(...args)=>calls.push(['label',...args])})};
  drawOriginalDetections(fake,image,p);
  assert.deepEqual(calls[0],['draw',image,0,0,100,50]);
  assert.deepEqual(calls[1],['box',10,5,20,15]);
  assert.equal(calls[2][1],'car 0.86');
});
test('blocks geometry mismatch and malformed scores',()=>{
  assert.throws(()=>validateProjection(image,{naturalWidth:90,naturalHeight:50},[detection]));
  assert.throws(()=>validateProjection(image,image,[detection],[200,50]));
  assert.throws(()=>validateProjection(image,image,[{...detection,confidence:NaN}]));
});
test('zero detections is a valid original view',()=>{
  assert.deepEqual(validateProjection(image,image,[],[100,50]).boxes,[]);
});
