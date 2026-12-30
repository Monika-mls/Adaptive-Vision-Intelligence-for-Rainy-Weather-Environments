import { useEffect, useState } from 'react';
import { validateProjection, drawOriginalDetections } from './originalDetectionOverlay.mjs';

function loadImage(url) {
  return new Promise((resolve,reject)=>{
    const image=new Image();
    image.onload=()=>resolve(image);
    image.onerror=()=>reject(new Error('The original or restored image could not be loaded.'));
    image.src=url;
  });
}

export default function OriginalDetectionOverlay({data,images}) {
  // A distinct component is keyed by the result URL; comparison remains untouched.
  const before=data?.before;
  const originalUrl=images?.original, restoredUrl=images?.restored;
  const detections=before?.detections, reportedSize=before?.image_size;
  const [state,setState]=useState({url:null,error:null});
  useEffect(()=>{
    if (!originalUrl || !restoredUrl || !Array.isArray(detections)) return;
    let cancelled=false, objectUrl=null;
    setState({url:null,error:null});
    async function render(){
      try {
        const [original,restored]=await Promise.all([loadImage(originalUrl),loadImage(restoredUrl)]);
        if (cancelled) return;
        const projection=validateProjection(original,restored,detections,reportedSize);
        const canvas=document.createElement('canvas');
        drawOriginalDetections(canvas,restored,projection);
        const blob=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(new Error('PNG encoding failed.')),'image/png'));
        if (cancelled) return;
        objectUrl=URL.createObjectURL(blob);
        setState({url:objectUrl,error:null});
      } catch(error) {
        if (!cancelled) setState({url:null,error:error.message||'Could not create overlay.'});
      }
    }
    render();
    return ()=>{cancelled=true;if(objectUrl)URL.revokeObjectURL(objectUrl);};
  },[originalUrl,restoredUrl,detections,reportedSize]);
  if (!originalUrl || !restoredUrl || !Array.isArray(detections)) return null;
  return <section className="detail-section">
    <h2>Restored image with original detections</h2>
    <div className="notice"><span>Original-image bounding boxes and confidence scores are displayed on the restored image. They are retained detections, not new detections from restoration; false positives may remain.</span></div>
    {state.error?<p className="result-note" role="alert">{state.error}</p>:
      state.url?<div style={{marginTop:14}}>
        <img src={state.url} alt="Restored image with detections obtained before restoration" style={{width:'100%',height:'auto',display:'block',borderRadius:8}}/>
        <div className="result-actions"><a className="download" href={state.url} download="restored_with_original_detections.png">Download annotated overlay</a></div>
        <p className="result-note">{detections.length} original detection{detections.length===1?'':'s'} retained.</p>
      </div>:<p className="result-note" role="status">Preparing original-detection overlay…</p>}
  </section>;
}
