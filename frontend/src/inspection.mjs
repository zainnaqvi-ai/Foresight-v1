// Image geometry and scoring also used by the local browser parity test.
export function preparePixels(rgba, width, height, cfg) {
  const { side, cell } = cfg;
  const grid = side / cell;
  const scale = side / Math.max(width, height);
  const rw = Math.max(1, Math.round(width * scale)), rh = Math.max(1, Math.round(height * scale));
  const left = Math.floor((side-rw)/2), top = Math.floor((side-rh)/2);
  const rgb = new Float32Array(side*side*3), input = new Float32Array(rgb.length);
  const valid = new Uint8Array(grid*grid);
  for (let y=0; y<side; y++) {
    for (let x=0; x<side; x++) {
      const i=y*side+x;
      const inside=x>=left && y>=top && x<left+rw && y<top+rh;
      const sx=Math.min(width-1,Math.max(0,(x-left+0.5)*width/rw-0.5));
      const sy=Math.min(height-1,Math.max(0,(y-top+0.5)*height/rh-0.5));
      const x0=Math.floor(sx), y0=Math.floor(sy);
      const x1=Math.min(width-1,x0+1), y1=Math.min(height-1,y0+1);
      const fx=sx-x0, fy=sy-y0;
      for (let c=0; c<3; c++) {
        let byte=cfg.padding_rgb[c];
        if (inside) {
          const a=rgba[4*(y0*width+x0)+c]*(1-fx)+rgba[4*(y0*width+x1)+c]*fx;
          const b=rgba[4*(y1*width+x0)+c]*(1-fx)+rgba[4*(y1*width+x1)+c]*fx;
          byte=Math.floor(a*(1-fy)+b*fy+0.5);
        }
        rgb[3*i+c]=byte/255;
        input[c*side*side+i]=(rgb[3*i+c]-Math.fround(cfg.mean[c]))/Math.fround(cfg.std[c]);
      }
    }
  }
  for (let y=0; y<grid; y++) for (let x=0; x<grid; x++) {
    valid[y*grid+x]=x*cell>=left && (x+1)*cell<=left+rw && y*cell>=top && (y+1)*cell<=top+rh;
  }
  return {rgb,input,valid,width,height,box:[left,top,rw,rh]};
}

export async function decode(blob, cfg) {
  const bitmap=await createImageBitmap(blob,{imageOrientation:"from-image"});
  try {
    const canvas=new OffscreenCanvas(bitmap.width,bitmap.height);
    const context=canvas.getContext("2d",{willReadFrequently:true});
    context.fillStyle="white";
    context.fillRect(0,0,bitmap.width,bitmap.height);
    context.drawImage(bitmap,0,0);
    return preparePixels(context.getImageData(0,0,bitmap.width,bitmap.height).data,bitmap.width,bitmap.height,cfg);
  } finally {bitmap.close();}
}

function unitFeatures(nchw, count, eps) {
  const channels=nchw.length/count, result=new Float32Array(nchw.length);
  for (let i=0; i<count; i++) {
    let sum=0;
    for (let c=0; c<channels; c++) sum+=nchw[c*count+i]**2;
    const norm=Math.sqrt(sum);
    if (!Number.isFinite(norm)) throw new Error("Invalid CNN features.");
    if (norm>eps) for (let c=0; c<channels; c++) result[i*channels+c]=nchw[c*count+i]/norm;
  }
  return result;
}

function patchDistance(test, ref, x, y, rx, ry, cfg) {
  const {side,cell}=cfg;
  let sum=0;
  for (let row=0; row<cell; row++) {
    const t=3*((y*cell+row)*side+x*cell), r=3*((ry*cell+row)*side+rx*cell);
    for (let offset=0; offset<3*cell; offset++) sum+=Math.abs(test.rgb[t+offset]-ref.rgb[r+offset]);
  }
  return sum/(cell*cell*3);
}

export function compare(ref, test, refOutput, testOutput, cfg) {
  const grid=cfg.side/cfg.cell, n=grid*grid, channels=128;
  if (refOutput.length!==n*channels || testOutput.length!==refOutput.length) throw new Error("Unexpected feature dimensions.");
  const rf=unitFeatures(refOutput,n,cfg.eps), tf=unitFeatures(testOutput,n,cfg.eps);
  const cnn=new Float32Array(n).fill(NaN), rgb=new Float32Array(n).fill(NaN), valid=new Uint8Array(n);
  let accepted=0;
  for (let y=0; y<grid; y++) for (let x=0; x<grid; x++) {
    const p=y*grid+x;
    if (!test.valid[p]) continue;
    let bestCnn=Infinity, bestRgb=Infinity;
    for (let ry=Math.max(0,y-cfg.radius); ry<=Math.min(grid-1,y+cfg.radius); ry++) {
      for (let rx=Math.max(0,x-cfg.radius); rx<=Math.min(grid-1,x+cfg.radius); rx++) {
        const q=ry*grid+rx;
        if (!ref.valid[q]) continue;
        let sq=0;
        for (let c=0; c<channels; c++) sq+=(tf[p*channels+c]-rf[q*channels+c])**2;
        bestCnn=Math.min(bestCnn,0.5*sq);
        bestRgb=Math.min(bestRgb,patchDistance(test,ref,x,y,rx,ry,cfg));
      }
    }
    if (Number.isFinite(bestCnn) && Number.isFinite(bestRgb)) {
      cnn[p]=bestCnn; rgb[p]=bestRgb; valid[p]=1; accepted++;
    }
  }
  const count=mask=>mask.reduce((sum,value)=>sum+value,0);
  const minimum=Math.max(cfg.min_cells,Math.ceil(cfg.min_fraction*Math.max(count(ref.valid),count(test.valid))));
  if (accepted<minimum) throw new Error("These images cannot be reliably compared. Please provide images with more similar framing.");
  function aggregate(map) {
    const sorted=map.filter((_,i)=>valid[i]).sort(), k=Math.max(1,Math.ceil(cfg.top_fraction*accepted));
    return sorted.subarray(sorted.length-k).reduce((a,b)=>a+b,0)/k;
  }
  return {cnn,rgb,valid,accepted,scores:{cnn:aggregate(cnn),rgb:aggregate(rgb)}};
}

export function project(map, valid, frame, cfg, width=frame.width, height=frame.height) {
  const [left,top,rw,rh]=frame.box, grid=cfg.side/cfg.cell;
  const result=new Float32Array(width*height).fill(NaN);
  for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
    const px=(left+(x+0.5)*rw/width)/cfg.cell, py=(top+(y+0.5)*rh/height)/cfg.cell;
    if (!valid[Math.floor(py)*grid+Math.floor(px)]) continue;
    const gx=Math.min(grid-1,Math.max(0,px-0.5)), gy=Math.min(grid-1,Math.max(0,py-0.5));
    const x0=Math.floor(gx),y0=Math.floor(gy),fx=gx-x0,fy=gy-y0;
    let total=0, weights=0;
    for (let j=0; j<2; j++) for (let i=0; i<2; i++) {
      const q=Math.min(grid-1,y0+j)*grid+Math.min(grid-1,x0+i);
      if (!valid[q]) continue;
      const w=(i ? fx : 1-fx)*(j ? fy : 1-fy);
      total+=w*map[q]; weights+=w;
    }
    if (weights>0) result[y*width+x]=total/weights;
  }
  return result;
}

export function displayResult(originalMap, width, height, imageScore, settings) {
  const heat = new Float32Array(originalMap.length);
  const red = new Uint8Array(originalMap.length);
  const zones = new Uint32Array(9);
  const detected = imageScore > settings.image_threshold;
  for (let i = 0; i < originalMap.length; i++) {
    const value = originalMap[i];
    if (!Number.isFinite(value)) continue;
    heat[i] = Math.min(1, Math.max(0, value / settings.display_max));
    if (value > settings.spatial_threshold) {
      red[i] = 1;
      const col = Math.floor(3 * ((i % width) + 0.5) / width);
      const row = Math.floor(3 * (Math.floor(i / width) + 0.5) / height);
      zones[3 * row + col]++;
    }
  }
  let explanation = detected
    ? "The image score exceeded the selected sensitivity. No region exceeded the highlighting threshold."
    : "No change exceeded the selected sensitivity.";
  const maxCount = Math.max(...zones);
  if (maxCount > 0) {
    const names = ["upper-left", "upper-center", "upper-right", "center-left", "center", "center-right",
                   "lower-left", "lower-center", "lower-right"];
    const location = names[zones.indexOf(maxCount)];
    explanation = (detected ? "Possible visual deviation in the " : "Below the overall threshold. Local differences in the ")
      + location + " region compared with the supplied reference.";
  }
  return {heat, red, detected, explanation};
}
