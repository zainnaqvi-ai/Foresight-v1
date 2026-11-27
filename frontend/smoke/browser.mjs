import * as ort from "/runtime/ort.wasm.min.mjs";
import {compare,decode,project,displayResult} from "/inspection.mjs";

const read=async path=>{
  const res=await fetch(path);
  if (!res.ok) throw Error("Local asset failed: "+path);
  return res;
};

function comparison(actual,expected,atol,rtol=0) {
  if (actual.length!==expected.length) throw Error("Array size mismatch");
  let maximum=0, mismatches=0;
  for (let i=0; i<actual.length; i++) {
    if (Number.isNaN(actual[i]) && Number.isNaN(expected[i])) continue;
    const e=Math.abs(actual[i]-expected[i]);
    if (!Number.isFinite(e) || e>atol+rtol*Math.abs(expected[i])) mismatches++;
    maximum=Math.max(maximum,e);
  }
  if (mismatches) throw Error("Parity check failed for "+mismatches+" values, max error "+maximum);
  return maximum;
}

export async function run(calibrated) {
  const cfg=await (await read("/protocol.json")).json();
  const expected=await (await read("/fixture/expected.json")).json();
  const tol=expected.tolerances;
  const ref=await decode(await (await read("/fixture/reference.png")).blob(),cfg);
  const query=await decode(await (await read("/fixture/query.png")).blob(),cfg);
  const floats=async name=>new Float32Array(await (await read("/fixture/"+name+".f32")).arrayBuffer());
  const errors={};
  errors.input=comparison(query.input,await floats("input"),tol.input_atol);
  if (JSON.stringify(query.box)!==JSON.stringify(expected.box)) throw Error("Incorrect non-square padding.");
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths="/runtime/";
  const start=performance.now();
  const session=await ort.InferenceSession.create("/model.onnx",{executionProviders:["wasm"]});
  const loadMs=performance.now()-start;
  async function infer(frame) {
    const input=new ort.Tensor("float32",frame.input,[1,3,cfg.side,cfg.side]);
    const t=performance.now();
    try {
      const {layer2}=await session.run({image:input});
      try {
        if (JSON.stringify(layer2.dims)!==JSON.stringify(expected.shape)) throw Error("Invalid layer2 shape");
        return {features:new Float32Array(layer2.data),ms:performance.now()-t};
      } finally {layer2.dispose();}
    } finally {input.dispose();}
  }
  try {
    const a=await infer(ref), b=await infer(query), identical=await infer(ref);
    errors.features=comparison(b.features,await floats("features"),tol.feature_atol,tol.feature_rtol);
    const self=compare(ref,ref,a.features,identical.features,cfg);
    if (Math.max(self.scores.cnn,self.scores.rgb)>tol.identical_atol) throw Error("Identical pair detected a change");
    const result=compare(ref,query,a.features,b.features,cfg);
    if (result.accepted!==expected.valid_cells) throw Error("Invalid common comparison area");
    const peaks={};
    const calibration=calibrated ? await (await read("/calibration.json")).json() : null;
    const identicalHighlights={};
    for (const method of ["cnn","rgb"]) {
      if (calibration) {
        const native=project(self[method],self.valid,ref,cfg);
        const view=displayResult(native,ref.width,ref.height,self.scores[method],calibration.methods[method]);
        identicalHighlights[method]=view.red.reduce((a,b)=>a+b,0);
        if (view.detected || identicalHighlights[method] || view.explanation!=="No change exceeded the selected sensitivity.") {
          throw Error("Calibrated display flagged the identical pair");
        }
      }
      errors[method+"_grid"]=comparison(result[method],await floats(method),tol.score_map_atol);
      errors[method+"_score"]=comparison([result.scores[method]],[expected.expected_scores[method]],tol.score_map_atol);
      const mapped=project(result[method],result.valid,query,cfg);
      errors[method+"_original"]=comparison(mapped,await floats(method+"-original"),tol.score_map_atol);
      let peak=-Infinity, index=-1;
      mapped.forEach((v,i)=>{if (v>peak) {peak=v;index=i;}});
      const x=index%query.width,y=Math.floor(index/query.width);
      const [l,t,r,bottom]=expected.change_bounds;
      if (x<l-12 || x>r+12 || y<t-12 || y>bottom+12) throw Error("Mapped peak misses known edit");
      peaks[method]=[x,y];
    }
    return {backend:"ONNX Runtime Web WASM / one thread",shape:expected.shape,onnx_bytes:expected.bytes,
            onnx_sha256:expected.onnx_sha256,valid_cells:result.accepted,identical:self.scores,
            scores:result.scores,original_peaks:peaks,max_abs_errors:errors,load_ms:loadMs,
            identical_highlight_pixels:identicalHighlights,
            forward_ms:[a.ms,b.ms,identical.ms],tolerances:tol};
  } finally {await session.release();}
}
