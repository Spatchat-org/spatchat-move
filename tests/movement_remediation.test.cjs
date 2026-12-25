const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { basename, join } = require("node:path");
const { test } = require("node:test");
const { chromium, webkit } = require("playwright");

const base = new URL(process.env.MOVEMENT_URL || "http://127.0.0.1:7860");
assert(["127.0.0.1", "localhost", "[::1]"].includes(base.hostname));
const engine = process.env.BROWSER === "webkit" ? webkit : chromium;
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const view = (page, label) => page.locator(`#movement-shell [data-view="${label}"]`);
const sheet = page => page.getByRole("separator", { name: "Resize results and chat" });
const chat = page => page.locator("#spatchat-chatbot");
const draft = page => page.locator("#spatchat-user-input textarea");
const list = page => page.locator("#spatchat-files-list");
const currentDownload = page => page.locator("#movement-files-results button");
const active = (page, id) => page.locator(`#spatchat-map [data-track-summary][data-name="${id}"]`);

function csv(id, west) {
  return "longitude,latitude,timestamp,animal_id\n" + Array.from({ length: 24 }, (_, index) =>
    [-0.01 * Math.cos(index) + west, 45 + 0.005 * Math.sin(index),
      new Date(Date.UTC(2025, 5, 1, index)).toISOString(), id].join(",")).join("\n");
}

async function room(run, options = {}) {
  const browser = await engine.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true,
      acceptDownloads: true, ...options });
    page.setDefaultTimeout(9000);
    await page.route("**/*", route => {
      const url = new URL(route.request().url());
      if (url.origin === base.origin || ["data:", "blob:"].includes(url.protocol)) return route.continue();
      const file = basename(url.pathname);
      if (["leaflet.js", "leaflet.css"].includes(file)) {
        return route.fulfill({ path: join(process.env.LEAFLET_DIR, file) });
      }
      if (/^jquery.*\.js$/.test(file)) return route.fulfill({ path: process.env.JQUERY_PATH });
      return route.abort();
    });
    await page.goto(base.href);
    await run(page, browser);
  } finally {
    await browser.close();
  }
}

async function upload(page, name, data) {
  const [picker] = await Promise.all([page.waitForEvent("filechooser"), page.locator("#spatchat-file-input").click()]);
  await picker.setFiles({ name, mimeType: "text/csv", buffer: Buffer.from(data) });
}

async function runPrompt(page, prompt) {
  await draft(page).fill(prompt);
  await page.getByRole("button", { name: "Send message" }).click();
}

async function checkArchive(page, control, animal) {
  const [download] = await Promise.all([page.waitForEvent("download"), control.click()]);
  const archive = await download.path();
  const input = execFileSync("/usr/bin/unzip", ["-p", archive, "reproducible_scripts/input_data.csv"], { encoding: "utf8" });
  const geo = JSON.parse(execFileSync("/usr/bin/unzip", ["-p", archive, "mcps_all.geojson"], { encoding: "utf8" }));
  const rows = input.trim().split("\n");
  const columns = rows.shift().split(",");
  const animalIndex = columns.indexOf("animal_id");
  assert(animalIndex >= 0);
  assert.deepEqual([...new Set(rows.map(row => row.split(",")[animalIndex]))], [animal]);
  assert.deepEqual([...new Set(geo.features.map(feature => feature.properties.animal_id))], [animal]);
}

test("Files download provenance, historical ZIP, standardized data and Make active", { timeout: 45_000 }, () => room(async page => {
  await upload(page, "track.csv", csv("Alpha", -122));
  await active(page, "Alpha").waitFor({ state: "attached" });
  await runPrompt(page, "100% MCP");
  const first = chat(page).getByRole("link", { name: "Download results" }).first();
  await first.waitFor();
  await view(page, "Files").click();
  await checkArchive(page, currentDownload(page), "Alpha");
  await upload(page, "track.csv", csv("Beta", -117));
  await active(page, "Beta").waitFor({ state: "attached" });
  await currentDownload(page).waitFor({ state: "hidden" });
  await runPrompt(page, "100% MCP");
  await chat(page).getByRole("link", { name: "Download results" }).nth(1).waitFor();
  await checkArchive(page, currentDownload(page), "Beta");
  await sheet(page).press("End");
  const latestRow = list(page).locator(".virtual-row").filter({hasText: "Current · track_2.csv"}).first();
  await latestRow.waitFor();
  assert(await latestRow.evaluate(row => {
    const owner = row.children[2];
    const viewport = row.closest(".virtual-table-viewport").getBoundingClientRect();
    return owner.getBoundingClientRect().right <= viewport.right + 1;
  }), "The provenance column fits inside the compact viewport");
  await sheet(page).press("Enter");
  await first.click();
  await page.locator("#movement-archive-status").getByText("track.csv", { exact: true }).waitFor();
  await checkArchive(page, page.locator("#movement-archive-download"), "Alpha");
  await upload(page, "rejected.csv", "");
  await chat(page).getByText(/still active/).waitFor();
  await active(page, "Beta").waitFor({ state: "attached" });
  await checkArchive(page, currentDownload(page), "Beta");
  await sheet(page).press("End");
  await list(page).evaluate(table => {
    for (const element of table.querySelectorAll("*")) {
      if (element.scrollHeight > element.clientHeight && /auto|scroll/.test(getComputedStyle(element).overflowY)) {
        element.scrollTop = 0;
      }
    }
  });
  await list(page).getByText("track.csv", { exact: true }).filter({ visible: true }).first().click({ position: { x: 4, y: 8 } });
  await page.getByText("Raw", { exact: true }).waitFor();
  await page.getByText("Standardized", { exact: true }).click();
  await page.locator(".spatchat-files-preview-head").getByText(/Standardized/).waitFor();
  await page.getByRole("button", { name: "Make active" }).click();
  await active(page, "Alpha").waitFor({ state: "attached" });
  await checkArchive(page, currentDownload(page), "Alpha");
}));

test("clearing before queue entry discards the transcript and preserves results and draft", { timeout: 30_000 }, () => room(async page => {
  await upload(page, "clear.csv", csv("Clear", -122));
  await active(page, "Clear").waitFor({ state: "attached" });
  let release, queued;
  const barrier = new Promise(resolve => { release = resolve; });
  const request = new Promise(resolve => { queued = resolve; });
  await page.route(url => url.pathname.endsWith("/queue/join"), async route => {
    if (route.request().postDataJSON()?.data?.[1] === "100% MCP") {
      queued();
      await barrier;
    }
    await route.continue();
  });
  await runPrompt(page, "100% MCP");
  try {
    await Promise.race([request, wait(8000).then(() => assert.fail("Analysis did not enter the queue"))]);
    await draft(page).fill("Draft to keep");
    await chat(page).getByRole("button", { name: "Clear", exact: true }).click();
    await chat(page).waitFor({ state: "hidden" });
  } finally {
    release();
  }
  await view(page, "Files").click();
  await checkArchive(page, currentDownload(page), "Clear");
  assert.equal(await draft(page).inputValue(), "Draft to keep");
  assert.equal(await chat(page).getByText("100% MCP", { exact: true }).count(), 0);
  assert.equal(await sheet(page).count(), 0);
}));

test("Files row selections remain tappable, support bulk keyboard selection, and remove selected rows", { timeout: 35_000 }, () => room(async page => {
  await upload(page, "first.csv", csv("First", -122));
  await active(page, "First").waitFor({ state: "attached" });
  await upload(page, "second.csv", csv("Second", -118));
  await active(page, "Second").waitFor({ state: "attached" });
  await view(page, "Files").click();
  await sheet(page).press("End");
  const box = list(page).locator(".virtual-row input[type=checkbox]").first();
  for (let index = 0; index < 6; index++) {
    await page.setViewportSize(index % 2 ? { width: 568, height: 320 } : { width: 390, height: 844 });
    const selected = await box.isChecked();
    await box.scrollIntoViewIfNeeded();
    const bounds = await box.boundingBox();
    await page.touchscreen.tap(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
    await wait(200);
    assert.notEqual(await box.isChecked(), selected);
  }
  await page.setViewportSize({ width: 390, height: 844 });
  const selectAll = list(page).getByRole("checkbox", { name: "Toggle all: Remove" }).first();
  await selectAll.press("Space");
  const download = page.locator("#spatchat-files-download");
  const [file] = await Promise.all([page.waitForEvent("download"), download.click()]);
  const archive = execFileSync("/usr/bin/unzip", ["-Z1", await file.path()], { encoding: "utf8" });
  assert.match(archive, /first\.csv/);
  assert.match(archive, /second\.csv/);
  await page.locator("#spatchat-files-remove").click();
  await list(page).getByText("first.csv", { exact: true }).waitFor({ state: "hidden" });
  await list(page).getByText("second.csv", { exact: true }).waitFor({ state: "hidden" });
}));

test("Map onboarding respects the attribution, grip edges work, and guidance preserves a draft", { timeout: 35_000 }, () => room(async page => {
  const onboarding = page.locator("#movement-intro .movement-onboarding");
  const card = await onboarding.boundingBox();
  assert(card.x >= 0 && card.x + card.width <= 390);
  const map = page.frameLocator("#spatchat-map iframe");
  const attribution = await map.locator(".leaflet-control-attribution").boundingBox();
  assert(card.y + card.height <= attribution.y);
  await draft(page).fill("Draft before upload");
  await page.locator('#movement-shell summary[aria-label="Room options"]').click();
  await page.locator("#movement-shell").getByRole("button", { name: "All methods and parameters" }).click();
  const help = page.getByRole("dialog", { name: "All methods and parameters" });
  await help.getByText(/dBBMM · Dynamic/).waitFor();
  await help.getByText(/LoCoH · Local/).waitFor();
  await help.getByRole("button", { name: "Close" }).click();
  assert.equal(await draft(page).inputValue(), "Draft before upload");
  const options = page.locator('#movement-shell .movement-bar > details');
  if (await options.evaluate(element => element.open)) await options.locator("summary").first().click();
  await upload(page, "probe.csv", csv("Probe", -122));
  await active(page, "Probe").waitFor({ state: "attached" });
  for (const key of ["Home", "Enter", "End"]) {
    await sheet(page).press(key);
    const hit = await sheet(page).evaluate(element => {
      const r = element.getBoundingClientRect();
      return [1, 9, 22, 34, 41].every(offset =>
        element.contains(document.elementFromPoint(r.left + r.width / 2, r.top + offset)));
    });
    assert(hit, `Grip edges are reachable after ${key}`);
  }
  await runPrompt(page, "show plots");
  await view(page, "Plots").waitFor();
  await page.locator('#movement-shell [data-view="Plots"][aria-current="page"]').waitFor({state: "attached"});
  await runPrompt(page, "show files");
  await page.locator('#movement-shell [data-view="Files"][aria-current="page"]').waitFor({state: "attached"});
}));

test("independent browsers retain distinct active tracks and reports", { timeout: 35_000 }, () => room(async first => {
  await upload(first, "one.csv", csv("BrowserOne", -122));
  await active(first, "BrowserOne").waitFor({ state: "attached" });
  await runPrompt(first, "100% MCP");
  await chat(first).getByRole("link", { name: "Download results" }).waitFor();
  await view(first, "Files").click();
  await room(async second => {
    await upload(second, "two.csv", csv("BrowserTwo", -114));
    await active(second, "BrowserTwo").waitFor({ state: "attached" });
    await runPrompt(second, "100% MCP");
    await chat(second).getByRole("link", { name: "Download results" }).waitFor();
    await view(second, "Files").click();
    assert.equal(await list(second).getByText("one.csv", { exact: true }).count(), 0);
    await checkArchive(second, currentDownload(second), "BrowserTwo");
    await checkArchive(first, currentDownload(first), "BrowserOne");
  });
}));

test("desktop Share exposes historical destinations and a figure can remain open over Map", { timeout: 30_000 },
  () => room(async page => {
    const share = page.getByRole("button", { name: "Share", exact: true });
    await share.click();
    assert.match(await page.getByRole("link", { name: "Share on X" }).getAttribute("href"), /twitter\.com/);
    assert.match(await page.getByRole("link", { name: "Share on Facebook" }).getAttribute("href"), /facebook\.com/);
    await page.getByRole("button", { name: "Copy room link" }).waitFor();
    await share.click();
    await upload(page, "figure.csv", csv("Figure", -123));
    await active(page, "Figure").waitFor({ state: "attached" });
    await runPrompt(page, "Run step lengths and show plots");
    const card = page.locator(".spatchat-thumb").first();
    await card.click();
    await page.getByRole("button", { name: "Beside map" }).click();
    const viewer = page.locator("#spatchat-lightbox.sl-floating[open]");
    await viewer.waitFor();
    assert.equal(await viewer.evaluate(el => getComputedStyle(el).resize), "both");
    await page.locator("#spatchat-map iframe").waitFor();
    const handle = await viewer.locator(".sl-title").boundingBox();
    const before = await viewer.boundingBox();
    await page.mouse.move(handle.x + 10, handle.y + handle.height / 2);
    await page.mouse.down();
    await page.mouse.move(handle.x + 65, handle.y + handle.height / 2 + 30, { steps: 4 });
    await page.mouse.up();
    const after = await viewer.boundingBox();
    assert(after.x > before.x + 30 && after.y > before.y + 10);
    await viewer.getByRole("button", { name: "Close" }).click();
  }, { viewport: { width: 1440, height: 900 }, hasTouch: false }));

test("old map documents are collectable after five redraws", { timeout: 45_000, skip: engine !== chromium },
  () => room(async page => {
    await upload(page, "redraw.csv", csv("Redraw", -122));
    await active(page, "Redraw").waitFor({ state: "attached" });
    const cdp = await page.context().newCDPSession(page);
    await cdp.send("HeapProfiler.enable");
    const mapId = () => page.locator("#spatchat-map iframe").evaluate(iframe => {
      const w = iframe.contentWindow;
      const map = w?.L && Object.values(w).find(value => value instanceof w.L.Map);
      if (!map) return null;
      return map.getContainer().id;
    });
    let previous;
    for (const level of [null, 100, 95, 90, 85, 80]) {
      if (level !== null) await runPrompt(page, `MCP ${level}`);
      let id;
      for (let step = 0; step < 60; step++) {
        id = await mapId();
        if (id && id !== previous) break;
        await wait(80);
      }
      assert(id && id !== previous);
      previous = id;
      await page.locator("#spatchat-map iframe").evaluate(iframe => {
        const w = iframe.contentWindow;
        const map = Object.values(w).find(value => value instanceof w.L.Map);
        (window.movementProbedMaps ??= []).push([new WeakRef(w.document), new WeakRef(map)]);
      });
    }
    for (let i = 0; i < 3; i++) {
      await wait(120);
      await cdp.send("HeapProfiler.collectGarbage");
    }
    const retained = await page.evaluate(() => window.movementProbedMaps.map(pair => pair.map(ref => Boolean(ref.deref()))));
    assert.deepEqual(retained, [[false, false], [false, false], [false, false], [false, false], [false, false], [true, true]]);
  }));

test("desktop plot resize changes measured dimensions with pointer and keyboard", {timeout: 30_000},
  () => room(async page => {
    await upload(page, "resize.csv", csv("Figure", -123));
    await active(page, "Figure").waitFor({state: "attached"});
    await runPrompt(page, "Run step lengths and show plots");
    await page.locator(".spatchat-thumb").first().click();
    await page.getByRole("button", {name: "Beside map"}).click();
    const viewer = page.locator("#spatchat-lightbox.sl-floating[open]");
    const before = await viewer.boundingBox();
    const x = before.x + before.width - 5, y = before.y + before.height - 5;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x - 60, y - 45, {steps: 4});
    await page.mouse.up();
    const after = await viewer.boundingBox();
    assert(after.width < before.width - 35 && after.height < before.height - 25,
      `Pointer resize kept the viewer at ${after.width} × ${after.height}`);
    const control = viewer.getByRole("button", {name: "Resize figure"});
    await control.press("ArrowRight");
    const keyboard = await viewer.boundingBox();
    assert(keyboard.width > after.width, "The arrow key grows the figure");
    assert.equal(await page.locator("#spatchat-tabs [aria-selected=true]").textContent(), "Map");
  }, {viewport: {width: 1440, height: 900}, hasTouch: false}));

test("the composer fits a fixed compact frame at every Chat position", {timeout: 30_000},
  () => room(async page => {
    const url = new URL("/__movement_fixed_frame", base);
    await page.route(url.href, route => route.fulfill({contentType: "text/html",
      body: '<meta name="viewport" content="width=device-width,initial-scale=1"><body style="margin:0"><iframe title="Fixed room" src="/" width="100%" height="620" scrolling="no" style="border:0;display:block"></iframe>'}));
    await page.goto(url.href);
    const frame = page.frameLocator("[title='Fixed room']");
    await frame.locator("#movement-intro").getByRole("button", {name: "Try sample data"}).tap();
    await active(frame, "Sample data").or(frame.locator("#spatchat-map [data-track-summary]")).first().waitFor({state: "attached"});
    for (const key of ["Home", "Enter", "End"]) {
      await sheet(frame).press(key);
      const geometry = await frame.locator("#movement-composer").evaluate(element =>
        ({bottom: element.getBoundingClientRect().bottom, height: innerHeight}));
      assert(geometry.bottom <= geometry.height, `Composer ends at ${geometry.bottom} in a ${geometry.height}px frame`);
    }
  }, {viewport: {width: 390, height: 844}}));

test("Files remains responsive after rotating with a long Chat draft", {timeout: 42_000},
  () => room(async page => {
    await upload(page, "rotation.csv", csv("Rotation", -123));
    await active(page, "Rotation").waitFor({state: "attached"});
    await runPrompt(page, "Run step lengths and show plots");
    await chat(page).getByText(/Step-length analysis complete/).waitFor();
    for (let count = 0; count < 5; count++) {
      await runPrompt(page, "What parameters can I set for MCP?");
      await chat(page).getByText("What parameters can I set for MCP?", {exact: true}).nth(count).waitFor();
      await chat(page).getByText("MCP (Minimum Convex Polygon)", {exact: true}).nth(count).waitFor();
    }
    await sheet(page).press("Home");
    const bubble = chat(page).locator(".bubble-wrap");
    await bubble.evaluate(element => { element.scrollTop = Math.min(43, element.scrollHeight); });
    const bounds = await bubble.boundingBox();
    await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + Math.min(130, bounds.height / 2));
    await page.mouse.wheel(0, 100);
    const text = "first line\nsecond line\nthird line";
    await draft(page).fill(text);
    await page.setViewportSize({width: 844, height: 390});
    await page.setViewportSize({width: 390, height: 844});
    const files = view(page, "Files");
    assert(await files.evaluate(element => {
      const rect = element.getBoundingClientRect();
      return document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2) === element;
    }), "The visible Files tab receives the intended tap");
    await files.tap();
    assert.equal(await files.getAttribute("aria-current"), "page");
    const row = list(page).locator(".virtual-row").filter({hasText: "rotation.csv"}).first();
    await row.waitFor();
    assert.equal(await draft(page).inputValue(), text);
    assert(await files.evaluate(element => document.activeElement === element));
  }));

test("divider uses the rotated viewport when keyboard input precedes its resize frame", {timeout: 25_000},
  () => room(async page => {
    await upload(page, "scale.csv", csv("Scale", -123));
    await active(page, "Scale").waitFor({state: "attached"});
    // Hold only the scheduled room resize to exercise keyboard input before that frame.
    await page.evaluate(() => {
      const raf = window.requestAnimationFrame;
      window.releaseRoomResize = () => { window.requestAnimationFrame = raf; };
      window.requestAnimationFrame = callback => callback.name === "size" ? 0 : raf.call(window, callback);
    });
    try {
      await page.setViewportSize({width: 844, height: 390});
      await sheet(page).press("Home");
      await sheet(page).press("ArrowDown");
      assert.equal(await sheet(page).getAttribute("aria-valuenow"), "160");
      const scale = page.frameLocator("#spatchat-map iframe").locator(".leaflet-control-scale");
      const contained = await scale.evaluate(element => {
        const box = element.getBoundingClientRect();
        const map = document.querySelector(".leaflet-container").getBoundingClientRect();
        return box.top >= map.top && box.bottom <= map.bottom && element.children.length === 2;
      });
      assert(contained, "Both scales remain inside the exposed map");
    } finally {
      await page.evaluate(() => window.releaseRoomResize());
    }
  }));
