// Exercises the two-photo production app on a local preview.
import assert from "node:assert/strict";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { chromium } from "playwright-core";

const root = fileURLToPath(new URL("../../", import.meta.url));
const file = (...parts) => path.join(root, ...parts);
const expected = JSON.parse(
  await readFile(file("artifacts/smoke/expected.json")),
);
const executablePath =
  process.env.FORESIGHT_BROWSER ||
  [
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
  ].find(existsSync);
const origin = process.env.FORESIGHT_PREVIEW || "http://127.0.0.1:4173";
assert.equal(new URL(origin).hostname, "127.0.0.1");
const releaseCheck = process.argv.includes("--release-check");
const folder = file("artifacts", "production-preview");
await mkdir(folder, { recursive: true });
const browser = await chromium.launch({ executablePath, headless: true });
const evidence = {
  browser: browser.version(),
  engine: "ONNX Runtime Web 1.23.2 / WASM, one thread",
  checks: {},
  timings_ms: {},
  scores: {},
  requests: [],
};
const unexpected = [],
  pageErrors = [];
async function newPage(base) {
  const context = await browser.newContext({
    viewport: { width: 1360, height: 940 },
    serviceWorkers: "block",
  });
  context.on("request", (req) => {
    const url = new URL(req.url());
    if (["blob:", "data:"].includes(url.protocol)) return;
    if (
      url.origin !== base ||
      req.method() !== "GET" ||
      req.postData() !== null
    )
      unexpected.push(req.method() + " " + url.pathname);
    else if (!evidence.requests.includes(url.pathname))
      evidence.requests.push(url.pathname);
  });
  const page = await context.newPage();
  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.setDefaultTimeout(45000);
  const response = await page.goto(base);
  assert.match(
    response.headers()["content-security-policy"],
    /wasm-unsafe-eval/,
  );
  await page.getByAltText("Test image preview", { exact: true }).waitFor();
  return page;
}
const label = { reference: "Normal reference", query: "Test image" };
async function upload(page, key, value) {
  await page.getByLabel(label[key], { exact: true }).setInputFiles(value);
  await page.getByAltText(label[key] + " preview", { exact: true }).waitFor();
}
function analyzeButton(page) {
  return page.getByRole("button", { name: "Analyze pair", exact: true });
}
async function run(page) {
  const t = performance.now();
  await analyzeButton(page).click();
  await page.waitForFunction(
    () =>
      document.querySelector('[data-testid="score"]') ||
      document.querySelector('[role="alert"]'),
  );
  const error = page.getByRole("alert");
  if (await error.count()) throw Error(await error.innerText());
  return Math.round(performance.now() - t);
}
async function score(page, method) {
  await page
    .getByRole("button", {
      name: method === "cnn" ? "ResNet18" : "RGB patches",
      exact: true,
    })
    .click();
  return Number(await page.getByTestId("score").getAttribute("data-value"));
}
async function redPoints(page) {
  return page.locator("canvas").evaluate((canvas) => {
    const { width, height } = canvas,
      data = canvas.getContext("2d").getImageData(0, 0, width, height).data;
    let count = 0,
      xsum = 0,
      ysum = 0;
    for (let i = 0; i < width * height; i++)
      if (data[4 * i + 3] > 0) {
        count++;
        xsum += i % width;
        ysum += Math.floor(i / width);
      }
    return {
      width,
      height,
      count,
      centroid: count ? [xsum / count, ysum / count] : [],
    };
  });
}
async function png(page, width, height) {
  const base64 = await page.evaluate(
    ([w, h]) => {
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#284965";
      ctx.fillRect(0, 0, w, h);
      return canvas.toDataURL().split(",")[1];
    },
    [width, height],
  );
  return {
    name: "size-" + width + ".png",
    mimeType: "image/png",
    buffer: Buffer.from(base64, "base64"),
  };
}
async function checkInspection(page) {
  await page.screenshot({
    path: path.join(folder, "workspace-desktop.png"),
    fullPage: true,
  });
  evidence.timings_ms.first_example = await run(page);
  assert.match(
    await page.locator(".reading h2").innerText(),
    /Visual difference above threshold/,
  );
  evidence.scores.example = {
    cnn: await score(page, "cnn"),
    rgb: await score(page, "rgb"),
  };
  const rows = (
    await readFile(file("reports/heldout/predictions.csv"), "utf8")
  ).split(/\r?\n/);
  const record = rows
    .find((r) => r.startsWith("pcb1/Data/Images/Anomaly/002.JPG,"))
    .split(",");
  for (const [key, col] of [
    ["cnn", 7],
    ["rgb", 10],
  ])
    assert.ok(
      Math.abs(evidence.scores.example[key] - Number(record[col])) <
        expected.tolerances.score_map_atol,
    );
  evidence.checks.benchmark_example_parity = true;
  const officialMask = page.getByRole("img", { name: /VisA mask marking the bent pin/ });
  await officialMask.waitFor();
  await officialMask.evaluate(img => img.decode());
  assert.deepEqual(await officialMask.evaluate(img => [img.naturalWidth, img.naturalHeight]), [384, 293]);
  const modelView = page.locator(".overlay-wrap canvas");
  const modelBox = await modelView.boundingBox(), maskBox = await officialMask.boundingBox();
  assert.ok(maskBox.x > modelBox.x && Math.abs(maskBox.y - modelBox.y) < 1);
  assert.ok(Math.abs(maskBox.width - modelBox.width) <= 1 && Math.abs(maskBox.height - modelBox.height) <= 1);
  await page.setViewportSize({ width: 375, height: 812 });
  assert.ok((await officialMask.boundingBox()).y > (await modelView.boundingBox()).y);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.locator(".result-card").screenshot({ path: path.join(folder, "example-mobile.png") });
  await page.setViewportSize({ width: 1360, height: 940 });
  evidence.timings_ms.warm_example = await run(page);
  await page.getByRole("button", { name: "Heatmap", exact: true }).click();
  assert.ok(await officialMask.isVisible());
  await page.screenshot({
    path: path.join(folder, "inspection-desktop.png"),
    fullPage: true,
  });
  await page.getByRole("button", { name: "Benchmark", exact: true }).click();
  assert.equal(await page.locator("tbody tr").count(), 2);
  await page.getByRole("button", { name: "Workspace", exact: true }).click();
  await upload(page, "reference", file("artifacts/smoke/reference.png"));
  await run(page);
  assert.equal(await officialMask.count(), 0);
  await page.getByRole("button", { name: "Load PCB example" }).click();
  await page.getByText("VisA PCB1 example", { exact: true }).waitFor();
  await upload(page, "query", file("frontend/public/examples/query.png"));
  await run(page);
  assert.equal(await officialMask.count(), 0);
  evidence.checks.annotation_only_on_builtin_example = true;
  await upload(page, "reference", file("artifacts/smoke/reference.png"));
  await upload(page, "query", file("artifacts/smoke/query.png"));
  evidence.timings_ms.custom_pair = await run(page);
  const scores = {};
  for (const m of ["cnn", "rgb"]) {
    scores[m] = await score(page, m);
    assert.ok(
      Math.abs(scores[m] - expected.expected_scores[m]) <
        expected.tolerances.score_map_atol,
    );
  }
  evidence.scores.synthetic = scores;
  const red = await redPoints(page);
  assert.deepEqual([red.width, red.height], expected.original);
  const [x, y] = red.centroid,
    [left, top, right, bottom] = expected.change_bounds;
  assert.ok(x >= left && x <= right && y >= top && y <= bottom);
  assert.match(await page.locator(".reading p").innerText(), /lower-right/);
  evidence.checks.original_coordinate_highlights = red;
  await page.getByRole("button", { name: "Heatmap", exact: true }).click();
  const heat = await redPoints(page);
  assert.ok(heat.count > red.count);
  evidence.checks.heatmap_pixels = heat.count;
  await page.setViewportSize({ width: 375, height: 812 });
  await page.screenshot({
    path: path.join(folder, "inspection-mobile.png"),
    fullPage: true,
  });
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  const cards = await page
    .locator(".card")
    .evaluateAll((cards) => cards.map((c) => c.getBoundingClientRect().top));
  assert.ok(cards[1] > cards[0]);
  evidence.checks.mobile_375px = true;
  await upload(page, "query", file("artifacts/smoke/reference.png"));
  await run(page);
  for (const m of ["cnn", "rgb"]) {
    assert.ok(
      Math.abs(await score(page, m)) <= expected.tolerances.identical_atol,
    );
    assert.equal((await redPoints(page)).count, 0);
  }
  evidence.checks.identical_zero_score_and_red = true;
  for (const [mime, text] of [
    ["text/plain", "Choose a JPEG"],
    ["image/png", "could not be decoded"],
  ]) {
    await page
      .getByLabel("Test image", { exact: true })
      .setInputFiles({
        name: "bad." + (mime === "text/plain" ? "txt" : "png"),
        mimeType: mime,
        buffer: Buffer.from("invalid"),
      });
    await page.waitForFunction(
      (t) => document.querySelector('[role="alert"]')?.textContent.includes(t),
      text,
    );
    assert.ok(await analyzeButton(page).isDisabled());
  }
  evidence.checks.invalid_type_and_corrupt_image = true;
  await upload(page, "query", await png(page, 160, 80));
  await run(page);
  evidence.checks.different_dimensions = true;
  await upload(page, "query", await png(page, 8, 400));
  await analyzeButton(page).click();
  await page
    .getByText("These images cannot be reliably compared.", { exact: false })
    .waitFor();
  assert.equal(await page.getByTestId("score").count(), 0);
  evidence.checks.insufficient_overlap = true;
  // Lossless reference decoded from the oriented JPEG by Pillow, independent of the browser.
  await upload(
    page,
    "reference",
    file("artifacts/production-preview/oriented-reference.png"),
  );
  await upload(
    page,
    "query",
    file("artifacts/production-preview/oriented.jpg"),
  );
  await run(page);
  assert.deepEqual(
    await page
      .getByAltText("Test image preview", { exact: true })
      .evaluate((img) => [img.naturalWidth, img.naturalHeight]),
    [320, 160],
  );
  evidence.scores.orientation = {
    cnn: await score(page, "cnn"),
    rgb: await score(page, "rgb"),
  };
  assert.ok(
    evidence.scores.orientation.cnn < 0.005 &&
      evidence.scores.orientation.rgb < 0.005,
  );
  evidence.checks.exif_orientation = true;
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  assert.ok(await analyzeButton(page).isDisabled());
  assert.equal(await page.locator(".photo img").count(), 0);
  evidence.checks.reset = true;
}

try {
  const page = await newPage(origin);
  assert.equal(await page.locator('input[type="file"]').count(), 2);
  if (releaseCheck) {
    const context = page.context();
    const model = "**/model/resnet18-layer2.onnx";
    await context.route(model, route => route.fulfill({ status:404, body:"missing" }));
    await analyzeButton(page).click();
    await page.getByRole("alert").filter({hasText:"could not be loaded"}).waitFor();
    await context.unroute(model);
    await context.route(model, route => route.fulfill({ status:200, body:"incorrect model" }));
    await analyzeButton(page).click();
    await page.getByRole("alert").filter({hasText:"does not match the frozen"}).waitFor();
    await context.unroute(model);
    // Recover from failed asset requests, then exercise arbitrary photo uploads.
    await upload(page,"reference",file("artifacts/smoke/reference.png"));
    await upload(page,"query",file("artifacts/smoke/query.png"));
    evidence.timings_ms.automatic_model_and_pair = await run(page);
    evidence.scores.synthetic = {};
    for (const m of ["cnn","rgb"]) {
      const value = await score(page,m);
      assert.ok(Math.abs(value-expected.expected_scores[m]) < expected.tolerances.score_map_atol);
      evidence.scores.synthetic[m] = value;
    }
    assert.match(await page.locator(".reading p").innerText(), /lower-right/);
    for (const asset of ["/model/resnet18-layer2.onnx","/runtime/ort-wasm-simd-threaded.wasm"]) {
      assert.ok(evidence.requests.includes(asset),asset);
    }
    evidence.checks.two_photo_inputs = true;
    evidence.checks.automatic_model_and_wasm = true;
    evidence.checks.missing_and_incorrect_model_recovery = true;
    evidence.checks.synthetic_score_parity = true;
  } else {
    await checkInspection(page);
  }
  assert.deepEqual(unexpected, []);
  assert.deepEqual(pageErrors, []);
  // Worker runtime loads are also covered by the same-origin CSP in the preview.
  evidence.checks.unexpected_network_requests = unexpected.length;
  evidence.checks.uncaught_page_errors = pageErrors.length;
  evidence.requests.sort();
  await writeFile(
    file(releaseCheck ? "reports/release-browser.json" : "reports/production-browser.json"),
    JSON.stringify(evidence, null, 2) + "\n",
  );
  console.log(JSON.stringify(evidence, null, 2));
} finally {
  await browser.close();
}
