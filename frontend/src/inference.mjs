import cfg from "../../configs/protocol.json";
import calibration from "../../configs/calibration.json";
import { compare, decode, displayResult, project } from "./inspection.mjs";

let ort, session;
async function loadModel() {
  if (session) return session;
  const response = await fetch("/model/resnet18-layer2.onnx");
  if (!response.ok)
    throw Error("The inspection model could not be loaded. Reload the page and try again.");
  const bytes = await response.arrayBuffer();
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hash = Array.from(digest, (n) => n.toString(16).padStart(2, "0")).join(
    "",
  );
  if (hash !== __MODEL_HASH__)
    throw Error(
      "The served model does not match the frozen Foresight checksum.",
    );
  const url = new URL("/runtime/ort.wasm.min.mjs", self.location.origin).href;
  ort = await import(/* @vite-ignore */ url);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("/runtime/", self.location.origin).href;
  session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
  });
  return session;
}

async function features(frame) {
  const image = new ort.Tensor("float32", frame.input, [
    1,
    3,
    cfg.side,
    cfg.side,
  ]);
  try {
    const { layer2 } = await session.run({ image });
    try {
      return new Float32Array(layer2.data);
    } finally {
      layer2.dispose();
    }
  } finally {
    image.dispose();
  }
}

self.onmessage = async ({ data }) => {
  const progress = (label) => self.postMessage({ progress: label });
  try {
    progress("Loading model");
    await loadModel();
    progress("Extracting features");
    const ref = await decode(data.reference, cfg),
      test = await decode(data.query, cfg);
    const a = await features(ref),
      b = await features(test);
    progress("Comparing regions");
    const res = compare(ref, test, a, b, cfg);
    const scale = Math.min(1, 768 / Math.max(test.width, test.height));
    const width = Math.max(1, Math.round(test.width * scale)),
      height = Math.max(1, Math.round(test.height * scale));
    const result = { width, height, cells: res.accepted };
    const transfers = [];
    for (const key of ["cnn", "rgb"]) {
      const map = project(res[key], res.valid, test, cfg, width, height);
      const display = displayResult(
        map,
        width,
        height,
        res.scores[key],
        calibration.methods[key],
      );
      const heat = Uint8Array.from(display.heat, (x) => Math.round(x * 255));
      const valid = Uint8Array.from(map, Number.isFinite);
      result[key] = {
        score: res.scores[key],
        detected: display.detected,
        explanation: display.explanation,
        heat,
        red: display.red,
        valid,
      };
      transfers.push(heat.buffer, display.red.buffer, valid.buffer);
    }
    self.postMessage({ result }, transfers);
  } catch (error) {
    self.postMessage({
      error: error.message || "Unable to analyze these files.",
    });
  }
};
