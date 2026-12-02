import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import calibration from "../../configs/calibration.json";
import summary from "../../reports/heldout/summary.json";
import sample from "../public/examples/pair.json";
import "./style.css";

type Method = "cnn" | "rgb";
type Side = "reference" | "query";
type Photo = {
  url: string;
  name: string;
  width: number;
  height: number;
  blob: Blob;
};
type MapView = {
  score: number;
  detected: boolean;
  explanation: string;
  heat: Uint8Array;
  red: Uint8Array;
  valid: Uint8Array;
};
type Result = { width: number; height: number; cells: number } & Record<
  Method,
  MapView
>;
const names = { cnn: "ResNet18", rgb: "RGB patches" };
const paths = {
  upload: "M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4",
  arrow: "M4 12h15m-6-6 6 6-6 6",
  reset: "M4 10a8 8 0 1 1 1 8M4 4v6h6",
  shield: "m12 3 8 3v6c0 5-5 8-8 10-3-2-8-5-8-10V6z M8 12l3 3 5-6",
  scan: "M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5m4-3h10",
  image: "M3 4h18v16H3z M3 17l6-6 4 4 3-3 5 5 M16 8h.01",
  layers: "m12 3 9 5-9 5-9-5z M3 12l9 5 9-5 M3 16l9 5 9-5",
};
function Icon({
  name,
  size = 18,
}: {
  name: keyof typeof paths;
  size?: number;
}) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
    </svg>
  );
}
async function photo(blob: Blob, name: string): Promise<Photo> {
  if (!["image/jpeg", "image/png", "image/webp"].includes(blob.type))
    throw Error("Choose a JPEG, PNG or WebP image.");
  if (blob.size > 30 * 1024 * 1024)
    throw Error("Choose an image smaller than 30 MB.");
  const bitmap = await createImageBitmap(blob, {
    imageOrientation: "from-image",
  }).catch(() => {
    throw Error(
      "This image could not be decoded. Choose a readable JPEG, PNG or WebP.",
    );
  });
  const { width, height } = bitmap;
  bitmap.close();
  if (width * height > 32_000_000)
    throw Error("Choose an image under 32 megapixels.");
  return { blob, url: URL.createObjectURL(blob), name, width, height };
}
function Card({
  side,
  value,
  select,
}: {
  side: Side;
  value: Photo | null;
  select: (f: File) => void;
}) {
  const title = side === "reference" ? "Normal reference" : "Test image";
  return (
    <section className="card">
      <div className="card-head">
        <div className="card-title">
          <span className={"letter " + side}>
            {side === "reference" ? "A" : "B"}
          </span>
          <h2>{title}</h2>
        </div>
        <label className="upload">
          <Icon name="upload" size={15} />
          {value ? "Replace" : "Upload"}
          <input
            type="file"
            aria-label={title}
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) select(f);
            }}
          />
        </label>
      </div>
      <div className={"photo " + (value ? "" : "empty")}>
        {value ? (
          <img alt={title + " preview"} src={value.url} />
        ) : (
          <>
            <Icon name="image" size={34} />
            <span>
              Choose {side === "reference" ? "a reference" : "a test image"}
            </span>
          </>
        )}
      </div>
      <div className="card-foot">
        <span>{value?.name || "JPEG · PNG · WebP"}</span>
        <span>
          {value ? value.width + " × " + value.height : "Up to 30 MB"}
        </span>
      </div>
    </section>
  );
}

function QueryView({
  result, src, children,
}: {
  result: Result;
  src: string;
  children: ReactNode;
}) {
  return (
    <div className="overlay-stage">
      <div className="overlay-wrap" style={{
        aspectRatio: result.width + "/" + result.height,
        width: "min(100%, " + (360 * result.width) / result.height + "px)",
      }}>
        <img src={src} alt="" />
        {children}
      </div>
    </div>
  );
}

function Overlay({
  result,
  method,
  mode,
  src,
}: {
  result: Result;
  method: Method;
  mode: "regions" | "heat";
  src: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const { width, height } = result,
      values = result[method],
      pixels = ctx.createImageData(width, height);
    const stops = [
      [18, 42, 104],
      [17, 121, 153],
      [98, 201, 168],
      [253, 215, 101],
      [226, 65, 47],
    ];
    for (let i = 0; i < width * height; i++) {
      const p = i * 4;
      if (!values.valid[i]) continue;
      if (mode === "regions") {
        if (!values.red[i]) continue;
        pixels.data.set([255, 38, 53, 192], p);
      } else {
        const t = (values.heat[i] / 255) * 4,
          k = Math.min(3, Math.floor(t)),
          f = t - k;
        for (let c = 0; c < 3; c++)
          pixels.data[p + c] = stops[k][c] * (1 - f) + stops[k + 1][c] * f;
        pixels.data[p + 3] = 180;
      }
    }
    ctx.putImageData(pixels, 0, 0);
  }, [result, method, mode]);
  return (
    <QueryView result={result} src={src}>
      <canvas
        ref={ref}
        width={result.width}
        height={result.height}
        aria-label={mode === "heat"
          ? "Fixed-scale heatmap of visual differences"
          : "Visual differences highlighted in red on the test image"}
      />
    </QueryView>
  );
}
function Benchmark() {
  return (
    <>
      <div className="hero">
        <div className="kicker">
          <i /> HELD-OUT EVALUATION
        </div>
        <h1>
          Benchmark<span>.</span>
        </h1>
        <p>
          One reference board, 40 normal calibration boards and 200 official
          VisA PCB1 test images.
        </p>
      </div>
      <section className="paper">
        <h2>Detection and localization</h2>
        <p>
          Both methods scored all {summary.accepted} images with the same valid
          cells and local search radius. Higher AUROC indicates better ranking
          across thresholds.
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Method",
                  "AUROC",
                  "Precision",
                  "Recall",
                  "False alarms",
                  "Pixel AP",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {summary.metrics.map((m) => (
                <tr key={m.method}>
                  <th>{names[m.method as Method]}</th>
                  <td>{m.auroc.toFixed(4)}</td>
                  <td>{(100 * m.precision).toFixed(1)}%</td>
                  <td>{(100 * m.recall).toFixed(0)}%</td>
                  <td>{m.fp} / 100</td>
                  <td>{m.pixel_ap.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          At the frozen thresholds, ResNet18 missed 64 of 100 defective boards
          and RGB missed 91. Both had low pixel average precision. An image can
          cross its threshold even when the strongest differences fall outside
          the annotated defect.
        </p>
        <p>
          The comparison allows about eight pixels of local movement and does
          not align rotated objects. The benchmark covers one PCB design and
          one reference. Performance on other objects is unverified.
        </p>
      </section>
    </>
  );
}

function App() {
  const [tab, setTab] = useState("workspace"),
    [photos, setPhotos] = useState<Record<Side, Photo | null>>({
      reference: null,
      query: null,
    });
  const [example, setExample] = useState(false),
    [busy, setBusy] = useState(""),
    [error, setError] = useState("");
  const [result, setResult] = useState<Result | null>(null),
    [method, setMethod] = useState<Method>("cnn"),
    [mode, setMode] = useState<"regions" | "heat">("regions");
  const epoch = useRef({ reference: 0, query: 0 }),
    worker = useRef<Worker | null>(null),
    output = useRef<HTMLElement>(null);
  const started = useRef(0),
    [elapsed, setElapsed] = useState(0);
  useEffect(
    () => () => {
      if (photos.reference) URL.revokeObjectURL(photos.reference.url);
    },
    [photos.reference],
  );
  useEffect(
    () => () => {
      if (photos.query) URL.revokeObjectURL(photos.query.url);
    },
    [photos.query],
  );
  function cancel() {
    worker.current?.terminate();
    worker.current = null;
    setBusy("");
    setResult(null);
    setError("");
  }
  async function loadExample() {
    cancel();
    const a = ++epoch.current.reference,
      b = ++epoch.current.query;
    try {
      const [reference, query] = await Promise.all(
        (["reference", "query"] as const).map(async (key) => {
          const response = await fetch("/examples/" + key + ".png");
          if (!response.ok) throw Error("Example images could not be loaded.");
          return photo(await response.blob(), sample[key]);
        }),
      );
      if (a !== epoch.current.reference || b !== epoch.current.query) {
        URL.revokeObjectURL(reference.url);
        URL.revokeObjectURL(query.url);
        return;
      }
      setPhotos({ reference, query });
      setExample(true);
    } catch (err) {
      if (a === epoch.current.reference && b === epoch.current.query)
        setError((err as Error).message);
    }
  }
  useEffect(() => {
    void loadExample();
    return () => {
      epoch.current.reference++;
      epoch.current.query++;
      worker.current?.terminate();
    };
  }, []);
  async function replace(side: Side, file: File) {
    cancel();
    setExample(false);
    const id = ++epoch.current[side];
    setPhotos((old) => ({ ...old, [side]: null }));
    try {
      const value = await photo(file, file.name);
      if (id !== epoch.current[side]) {
        URL.revokeObjectURL(value.url);
        return;
      }
      setPhotos((old) => ({ ...old, [side]: value }));
    } catch (err) {
      if (id === epoch.current[side]) setError((err as Error).message);
    }
  }
  function reset() {
    epoch.current.reference++;
    epoch.current.query++;
    cancel();
    setPhotos({ reference: null, query: null });
    setExample(false);
  }
  function analyze() {
    if (!photos.reference || !photos.query || busy) return;
    setError("");
    setResult(null);
    setBusy("Loading model");
    started.current = performance.now();
    try {
      const w =
        worker.current ??
        new Worker(new URL("./inference.mjs", import.meta.url), {
          type: "module",
        });
      worker.current = w;
      w.onmessage = ({ data }) => {
        if (data.progress) {
          setBusy(data.progress);
          return;
        }
        setBusy("");
        if (data.error) {
          setError(data.error);
          w.terminate();
          worker.current = null;
          return;
        }
        setElapsed((performance.now() - started.current) / 1000);
        setResult(data.result);
        setMethod("cnn");
        setMode("regions");
        requestAnimationFrame(() =>
          output.current?.scrollIntoView({ block: "start" }),
        );
      };
      w.onerror = () => {
        cancel();
        setError(
          "The inspection worker could not start. Use an up-to-date browser on localhost or HTTPS.",
        );
      };
      w.postMessage({
        reference: photos.reference.blob,
        query: photos.query.blob,
      });
    } catch (err) {
      setBusy("");
      setError((err as Error).message);
    }
  }
  const value = result?.[method];
  return (
    <>
      <header>
        <div className="nav">
          <a
            className="brand"
            href="#workspace"
            onClick={() => setTab("workspace")}
          >
            <img src="/mark.svg" alt="" />
            Foresight <small>v1</small>
          </a>
          <nav aria-label="Main navigation">
            {["workspace", "benchmark"].map((t) => (
              <button
                key={t}
                aria-current={tab === t ? "page" : undefined}
                onClick={() => setTab(t)}
              >
                {t === "workspace" ? "Workspace" : "Benchmark"}
              </button>
            ))}
          </nav>
          <span className="device">
            <i /> On-device ML
          </span>
        </div>
      </header>
      <main>
        {tab === "benchmark" ? (
          <Benchmark />
        ) : (
          <>
            <div className="hero">
              <div className="kicker">
                <i /> REFERENCE-BASED INSPECTION
              </div>
              <h1>
                Visual inspection<span>.</span>
              </h1>
              <p>
                Compare a normal reference with a test image to locate visual
                differences.
              </p>
            </div>
            <div className="section-bar">
              <h3>Image pair</h3>
              <div>
                {example ? (
                  <span className="example">VisA PCB1 example</span>
                ) : (
                  <button className="link" onClick={loadExample}>
                    Load PCB example
                  </button>
                )}
                <button className="link" onClick={reset}>
                  <Icon name="reset" size={14} /> Reset
                </button>
              </div>
            </div>
            <div className="pair">
              {(["reference", "query"] as const).map((s) => (
                <Card
                  key={s}
                  side={s}
                  value={photos[s]}
                  select={(f) => replace(s, f)}
                />
              ))}
            </div>
            <div className="actions">
              <div>
                <Icon name="shield" />
                <span>Photos stay on your device.</span>
              </div>
              <button
                className="primary"
                disabled={!photos.reference || !photos.query || !!busy}
                onClick={analyze}
              >
                {busy || "Analyze pair"}
                <Icon name={busy ? "scan" : "arrow"} />
              </button>
            </div>
            <div aria-live="polite" className="sr">
              {busy}
            </div>
            {error && (
              <div className="error" role="alert">
                {error}
              </div>
            )}
            <section className="results" ref={output}>
              <div className="section-bar">
                <h3>Inspection result</h3>
                {result && (
                  <span className="dim">
                    {result.cells.toLocaleString()} cells · {elapsed.toFixed(2)}{" "}
                    s
                  </span>
                )}
              </div>
              {!result || !value ? (
                <div className="pending">
                  <Icon name="scan" size={26} />
                  <span>
                    {busy
                      ? busy + "…"
                      : "Analyze the pair to view scores and spatial differences."}
                  </span>
                </div>
              ) : (
                <div className="result-card">
                  <div className="result-controls">
                    <div className="seg">
                      {(["cnn", "rgb"] as const).map((m) => (
                        <button
                          key={m}
                          aria-pressed={method === m}
                          onClick={() => setMethod(m)}
                        >
                          {names[m]}
                        </button>
                      ))}
                    </div>
                    <div className="seg">
                      {(["regions", "heat"] as const).map((m) => (
                        <button
                          key={m}
                          aria-pressed={mode === m}
                          onClick={() => setMode(m)}
                        >
                          {m === "heat" ? "Heatmap" : "Visual differences"}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className={"result-grid" + (example ? " with-mask" : "")}>
                    <div>
                      {example && <h4 className="view-title">{names[method]} comparison</h4>}
                      <Overlay
                        result={result}
                        method={method}
                        mode={mode}
                        src={photos.query!.url}
                      />
                      <div className="legend">
                        {mode === "heat" ? (
                          <>
                            <span>0</span>
                            <i />
                            <span>
                              {calibration.methods[method].display_max.toFixed(
                                3,
                              )}
                              +
                            </span>
                          </>
                        ) : (
                          <>
                            <b /> Visual differences above{" "}
                            {calibration.methods[
                              method
                            ].spatial_threshold.toFixed(4)}
                          </>
                        )}
                      </div>
                    </div>
                    {example && (
                      <figure className="annotation">
                        <h4 className="view-title">Official ground truth</h4>
                        <QueryView result={result} src={photos.query!.url}>
                          <img src="/examples/query-mask.png" alt="VisA mask marking the bent pin at the lower center of test board 002" />
                        </QueryView>
                        <figcaption className="legend"><b /> Bent pin marked by VisA · PCB1 / 002</figcaption>
                      </figure>
                    )}
                    <div className="reading">
                      <div>
                        <span className="eyebrow">VISUAL DIFFERENCE SCORE</span>
                        <strong data-testid="score" data-value={value.score}>
                          {value.score.toFixed(4)}
                        </strong>
                        <small>
                          Image threshold ·{" "}
                          {calibration.methods[method].image_threshold.toFixed(4)}
                        </small>
                      </div>
                      <div>
                        <h2>
                          {value.detected
                            ? "Visual difference above threshold"
                            : "Within the image threshold"}
                        </h2>
                        <p>{value.explanation}</p>
                      </div>
                    </div>
                  </div>
                  {example && (
                    <p className="example-note">
                      The reference pins point up and the test pins point down.
                      Both methods flagged this board. ResNet18 highlighted part
                      of the bent pin. The RGB highlights missed it entirely.
                    </p>
                  )}
                </div>
              )}
            </section>
            <aside>
              <Icon name="layers" />
              <p>
                Keep the object facing the same way in both photos. Rotation,
                framing and lighting can produce highlights. Thresholds were
                calibrated on PCB1 boards. Results for other objects are exploratory.
              </p>
            </aside>
          </>
        )}
      </main>
      <footer>
        <div>
          <strong>Foresight</strong>
          <span>Reference-based visual inspection</span>
        </div>
        <a href="/notices/credits.html">Credits &amp; licenses ↗</a>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
