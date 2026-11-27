import { defineConfig } from "vite";
import { readFileSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";

const localPath = (relative) =>
  fileURLToPath(new URL(relative, import.meta.url));
const freeze = JSON.parse(
  readFileSync(localPath("../configs/freeze.json"), "utf8"),
);
const modelName = "resnet18-layer2.onnx";
const modelHash = freeze.sha256["artifacts/model/" + modelName];

export default defineConfig(({ mode }) => {
  // A normal Netlify build never picks up private artifacts, even if they exist.
  const modelFile = localPath(
    mode === "localmodel"
      ? "../artifacts/model/" + modelName
      : "./model/" + modelName,
  );
  return {
    build: { outDir: mode === "localmodel" ? "dist-local" : "dist" },
    preview: {
      headers: {
        "Content-Security-Policy": readFileSync(
          localPath("../netlify.toml"),
          "utf8",
        ).match(/Content-Security-Policy = "([^"]+)"/)[1],
        "X-Content-Type-Options": "nosniff",
      },
    },
    define: {
      __MODEL_HASH__: JSON.stringify(modelHash),
    },
    worker: { format: "es" },
    plugins: [
      {
        name: "foresight-static-assets",
        buildStart() {
          if (!existsSync(modelFile)) {
            throw Error(mode === "localmodel"
              ? "Local frozen ONNX export missing. See README.md."
              : "Public build requires frontend/model/resnet18-layer2.onnx cleared for redistribution. See LICENSES.md. For local use, run npm run build:local.");
          }
        },
        generateBundle() {
          const emit = (fileName, path) =>
            this.emitFile({
              type: "asset",
              fileName,
              source: readFileSync(localPath(path)),
            });
          for (const name of [
            "ort.wasm.min.mjs",
            "ort-wasm-simd-threaded.mjs",
            "ort-wasm-simd-threaded.wasm",
          ]) {
            emit(
              "runtime/" + name,
              "./node_modules/onnxruntime-web/dist/" + name,
            );
          }
          for (const name of [
            "react",
            "react-dom",
            "scheduler",
            "@fontsource-variable/dm-sans",
          ]) {
            emit(
              "notices/" + name.split("/").pop() + ".txt",
              "./node_modules/" + name + "/LICENSE",
            );
          }
          const source = readFileSync(modelFile);
          if (createHash("sha256").update(source).digest("hex") !== modelHash)
            throw Error("Model differs from the protocol freeze.");
          this.emitFile({
            type: "asset",
            fileName: "model/" + modelName,
            source,
          });
        },
      },
    ],
  };
});
