import { chromium } from "playwright-core";
import { createServer } from "node:http";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root=fileURLToPath(new URL("../../",import.meta.url));
const chrome=process.env.FORESIGHT_BROWSER || [
  "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe"
].find(existsSync);
if (!chrome) throw Error("Set FORESIGHT_BROWSER to your installed Chromium executable.");
const routes=new Map([
  ["/inspection.mjs","frontend/src/inspection.mjs"],["/browser.mjs","frontend/smoke/browser.mjs"],
  ["/protocol.json","configs/protocol.json"],["/model.onnx","artifacts/model/resnet18-layer2.onnx"]
]);
for (const name of ["ort.wasm.min.mjs","ort-wasm-simd-threaded.mjs","ort-wasm-simd-threaded.wasm"]) {
  routes.set("/runtime/"+name,"frontend/node_modules/onnxruntime-web/dist/"+name);
}
for (const name of ["reference.png","query.png","expected.json","input.f32","features.f32","cnn.f32",
                    "rgb.f32","cnn-original.f32","rgb-original.f32"]) {
  routes.set("/fixture/"+name,"artifacts/smoke/"+name);
}
const calibrated = existsSync(path.join(root,"configs/calibration.json"));
if (calibrated) routes.set("/calibration.json","configs/calibration.json");
const mimes={".json":"application/json",".mjs":"text/javascript",".wasm":"application/wasm",".png":"image/png"};
const server=createServer(async (req,res)=>{
  if (req.url==="/") {res.setHeader("Content-Type","text/html");res.end("<title>Local ONNX smoke test</title>");return;}
  const file=routes.get(req.url);
  if (!file) {res.writeHead(404);res.end();return;}
  try {
    const data=await readFile(path.join(root,file));
    res.setHeader("Content-Type",mimes[path.extname(file)]||"application/octet-stream");
    res.end(data);
  } catch(error) {res.writeHead(500);res.end(error.message);}
});
await new Promise((resolve,reject)=>server.once("error",reject).listen(0,"127.0.0.1",resolve));
let browser;
try {
  browser=await chromium.launch({executablePath:chrome,headless:true});
  const url="http://127.0.0.1:"+server.address().port;
  const page=await browser.newPage();
  const external=[];
  await page.route("**/*",route=>{
    if (new URL(route.request().url()).origin===url) return route.continue();
    external.push(route.request().url());
    return route.abort();
  });
  await page.goto(url);
  const result=await page.evaluate(async ready=>(await import("/browser.mjs")).run(ready),calibrated);
  if (external.length) throw Error("Unexpected external browser request");
  result.browser=browser.version();
  result.external_requests=external.length;
  const reports=path.join(root,"reports");
  await mkdir(reports,{recursive:true});
  await writeFile(path.join(reports,"browser-smoke.json"),JSON.stringify(result,null,2)+"\n");
  console.log(JSON.stringify(result,null,2));
} finally {
  if (browser) await browser.close();
  server.closeAllConnections();
  await new Promise(resolve=>server.close(resolve));
}
