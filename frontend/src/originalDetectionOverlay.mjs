// Render the original detector's visible outputs without modifying any scores.
// Coordinates are pixel-space xyxy, matching the Phase II detection response.
const palette = ['#22C55E','#FACC15','#38BDF8','#F472B6','#FB923C','#A78BFA'];

export function validateProjection(original, restored, detections, reportedSize) {
  const w=original.naturalWidth, h=original.naturalHeight;
  if (!w || !h || restored.naturalWidth!==w || restored.naturalHeight!==h) {
    throw new Error('Original and restored images must have identical dimensions.');
  }
  if (reportedSize && (!Array.isArray(reportedSize) || reportedSize[0]!==w || reportedSize[1]!==h)) {
    throw new Error('Detector image dimensions do not match the original.');
  }
  if (!Array.isArray(detections)) throw new Error('Original detections are unavailable.');
  return {width:w,height:h,boxes:detections.map(d=>{
    const bbox=Array.isArray(d.bbox)?d.bbox:
      [d.bbox?.x1,d.bbox?.y1,d.bbox?.x2,d.bbox?.y2];
    if (bbox.length!==4 || !bbox.every(Number.isFinite) ||
        !Number.isFinite(d.confidence) || d.confidence<0 || d.confidence>1 ||
        typeof d.class_name!=='string' || !d.class_name.trim()) {
      throw new Error('Invalid original detection coordinates or confidence.');
    }
    const [x1,y1,x2,y2]=bbox.map((v,i)=>Math.max(0,Math.min(i%2?h:w,v)));
    if (x2<=x1 || y2<=y1) throw new Error('An original detection has no visible bounding box.');
    return {...d,bbox:[x1,y1,x2,y2]};
  })};
}

export function drawOriginalDetections(canvas, restored, projection) {
  const {width:w,height:h,boxes}=projection;
  canvas.width=w; canvas.height=h;
  const ctx=canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas drawing is unavailable.');
  ctx.drawImage(restored,0,0,w,h);
  const fontSize=Math.max(12,Math.round(Math.min(w,h)/45));
  ctx.font=`bold ${fontSize}px Arial, sans-serif`;
  ctx.textBaseline='middle';
  ctx.lineWidth=Math.max(2,Math.round(Math.min(w,h)/250));
  for (const d of boxes) {
    const [x1,y1,x2,y2]=d.bbox;
    const color=palette[Number.isInteger(d.class_id)&&d.class_id>=0?d.class_id%palette.length:0];
    ctx.strokeStyle=color;
    ctx.strokeRect(x1,y1,x2-x1,y2-y1);
    const label=`${d.class_name} ${d.confidence.toFixed(2)}`;
    const padding=3, labelHeight=fontSize+2*padding;
    const labelWidth=Math.min(w,ctx.measureText(label).width+2*padding);
    const x=Math.max(0,Math.min(w-labelWidth,x1)), y=Math.max(0,y1-labelHeight);
    ctx.fillStyle=color; ctx.fillRect(x,y,labelWidth,labelHeight);
    ctx.fillStyle='#08111c'; ctx.fillText(label,x+padding,y+labelHeight/2,Math.max(1,labelWidth-2*padding));
  }
}
