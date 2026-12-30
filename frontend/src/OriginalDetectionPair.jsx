import { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { validateProjection, drawOriginalDetections } from './originalDetectionOverlay.mjs';

const fmt=(v,n=4)=>Number.isFinite(v)?v.toFixed(n):'—';
const signed=v=>Number.isFinite(v)?(v>0?'+':'')+v.toFixed(4):'—';
const pct=v=>Number.isFinite(v)?`${(100*v).toFixed(2)}%`:'—';

function loadImage(url) {
  return new Promise((resolve,reject)=>{
    const image=new Image();
    image.onload=()=>resolve(image);
    image.onerror=()=>reject(new Error('The original or restored image could not be loaded.'));
    image.src=url;
  });
}

export default function OriginalDetectionPair({data,images,Metric,Notice}) {
  const before=data?.before;
  const originalUrl=images?.original, restoredUrl=images?.restored;
  const originalAnnotated=images?.original;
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
    return ()=>{cancelled=true;if(objectUrl) URL.revokeObjectURL(objectUrl);};
  },[originalUrl,restoredUrl,detections,reportedSize]);

  if (!data) return null;
  return <section className="detail-section">
    <h2>Object detection comparison</h2>
    <div className="annotated-grid">
      <div>
        <h3>Original image</h3>
        {originalAnnotated?<img src={originalAnnotated} alt="Original image with object detections"/>:
          <p className="result-note">Original annotated image unavailable.</p>}
        {originalAnnotated&&<a className="download" href={originalAnnotated+'?download=1'}><Download size={15}/>Annotated image</a>}
      </div>
      <div>
        <h3>Restored image</h3>
        {state.error?<p className="result-note" role="alert">{state.error}</p>:
          state.url?<><img src={state.url} alt="Restored image with original-image detections"/>
            <a className="download" href={state.url} download="restored_with_original_detections.png"><Download size={15}/>Annotated image</a></>:
          (!originalUrl || !restoredUrl || !Array.isArray(detections))?<p className="result-note">Original detection overlay unavailable.</p>:
          <p className="result-note" role="status">Preparing annotated image…</p>}
      </div>
    </div>
    <Notice>
    Object detections from the original image are displayed on the restored image.
    </Notice>
    {Array.isArray(detections)&&<><p className="result-note">{detections.length} retained detection{detections.length===1?'':'s'}.</p>
      <ul className="detection-list">{detections.map((d,j)=><li key={j}>{d.class_name} <span>{pct(d.confidence)}</span></li>)}</ul></>}
  </section>;
}
