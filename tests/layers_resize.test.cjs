// Start the room on localhost. Run with Playwright available to Node:
// LEAFLET_DIR=/path/to/leaflet/dist JQUERY_PATH=/path/to/jquery.min.js node --test tests/layers_resize.test.cjs
// Optional: BROWSER (chromium or webkit), BROWSER_PATH, MOVEMENT_URL, SCREENSHOT_DIR.
const assert = require("node:assert/strict");
const path = require("node:path");
const { test } = require("node:test");
const { setTimeout: delay } = require("node:timers/promises");
const playwright = require("playwright");

const origin = new URL(process.env.MOVEMENT_URL || "http://127.0.0.1:7860");
assert(["localhost", "127.0.0.1", "[::1]"].includes(origin.hostname), "Use a local room");
assert(process.env.LEAFLET_DIR, "Set LEAFLET_DIR to a local Leaflet dist directory");
assert(process.env.JQUERY_PATH, "Set JQUERY_PATH to local jQuery for Folium popups");

const browserType = playwright[process.env.BROWSER || "chromium"];
const desktop = { width: 1440, height: 900 };
const orientations = {
  portrait: { width: 390, height: 844 },
  landscape: { width: 568, height: 320 },
};

async function until(read, ready, description, timeout = 4000) {
  const deadline = Date.now() + timeout;
  let value;
  do {
    value = await read();
    if (ready(value)) return value;
    await delay(30);
  } while (Date.now() < deadline);
  assert.fail(`${description}: ${JSON.stringify(value)}`);
}

async function openRoom(page) {
  await page.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.origin === origin.origin || ["blob:", "data:"].includes(url.protocol)) {
      return route.continue();
    }
    const file = path.basename(url.pathname);
    if (["leaflet.css", "leaflet.js"].includes(file)) {
      return route.fulfill({ path: path.join(process.env.LEAFLET_DIR, file) });
    }
    if (/^jquery.*\.js$/.test(file)) return route.fulfill({ path: process.env.JQUERY_PATH });
    return route.abort();
  });
  await page.goto(origin.href);
}

for (const [orientation, viewport] of Object.entries(orientations)) {
  test(`Layers resize, ${orientation}, then desktop restoration`, { timeout: 45_000 }, async () => {
    const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
    try {
      const page = await browser.newPage({ viewport: desktop });
      await openRoom(page);
      const frame = page.frameLocator("#spatchat-map iframe");
      const dock = frame.locator(".leaflet-control-layers");
      const grip = frame.locator(".spatchat-dock-resize");
      const toggle = frame.locator(".spatchat-layers-toggle");
      const layers = frame.locator(".leaflet-control-layers-list");
      const map = frame.locator(".leaflet-container");
      const height = () => dock.evaluate((element) => element.offsetHeight);

      await grip.scrollIntoViewIfNeeded();
      const originalHeight = await height();
      const { x, y, width, height: gripHeight } = await grip.boundingBox();
      await page.mouse.move(x + width / 2, y + gripHeight / 2);
      await page.mouse.down();
      await page.mouse.move(x + width / 2, y + gripHeight / 2 + 120, { steps: 8 });
      await page.mouse.up();
      const resizedHeight = await height();
      assert(resizedHeight >= originalHeight + 100, "The desktop grip should resize the dock");

      await page.setViewportSize(viewport);
      await page.getByRole("navigation", { name: "Movement views" }).getByRole("button", { name: "Map", exact: true }).click();
      await toggle.waitFor({ state: "visible" });
      await layers.waitFor({ state: "hidden" });
      assert.equal(await toggle.getAttribute("aria-expanded"), "false");
      await toggle.click();
      await layers.waitFor({ state: "visible" });
      assert.equal(await toggle.getAttribute("aria-expanded"), "true");
      await frame.getByText("Blank", { exact: true }).click();
      assert(await layers.getByRole("radio", { name: "Blank", exact: true }).isChecked());
      await toggle.click();
      await layers.waitFor({ state: "hidden" });
      assert.equal(await toggle.getAttribute("aria-expanded"), "false");

      if (process.env.SCREENSHOT_DIR) {
        await page.locator("#spatchat-mapcol").screenshot({
          path: path.join(process.env.SCREENSHOT_DIR, `${browserType.name()}-${orientation}.png`),
        });
      }
      const toggleHeight = await toggle.evaluate((element) => element.offsetHeight);
      assert(Math.abs(await height() - toggleHeight) <= 1, "Collapsed dock should hug the button");

      // This point lies inside the area previously blocked by the oversized dock.
      assert(await dock.evaluate((element) => {
        const rect = element.getBoundingClientRect();
        const target = document.elementFromPoint(rect.left + rect.width / 2, rect.top + 80);
        return target?.closest(".leaflet-container") && !element.contains(target);
      }), "The map beneath the collapsed dock should receive pointer events");
      await map.waitFor({ state: "visible" });
      await map.evaluate((element) => {
        const leafletMap = Object.values(window).find((value) => value instanceof window.L.Map);
        leafletMap.once("zoomend", () => { element.dataset.testZoomed = "true"; });
      });
      await frame.locator(".leaflet-control-zoom-in").click();
      await frame.locator(".leaflet-container[data-test-zoomed]").waitFor();

      await page.setViewportSize(desktop);
      await grip.waitFor({ state: "visible" });
      await toggle.waitFor({ state: "hidden" });
      await layers.waitFor({ state: "visible" });
      assert.equal(await height(), resizedHeight, "Desktop should restore the resized height");
    } finally {
      await browser.close();
    }
  });
}

test("Upload in Chat, open the fitted track, and pan within one world", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait, hasTouch: true });
    await openRoom(page);
    const [chooser] = await Promise.all([
      page.waitForEvent("filechooser"),
      page.locator("#movement-intro").getByRole("button", { name: "Upload CSV", exact: true }).tap(),
    ]);
    await chooser.setFiles({
      name: "track.csv", mimeType: "text/csv",
      buffer: Buffer.from("longitude,latitude\n-122,45\n-121.98,45.01\n"),
    });
    await page.getByText(/Latitude and longitude detected/).first().waitFor();
    await page.locator(".movement-header [data-view=Map]").tap();
    await page.locator("#movement-sheet").getByText("2 locations · 1 animal").waitFor();
    const frame = page.frameLocator("#spatchat-map iframe");
    await frame.getByRole("button", { name: "Fit track" }).waitFor();
    const extent = await frame.locator(".leaflet-container").evaluate(element => {
      const m = window[element.id];
      const center = m.getCenter();
      m.setView([80, 179], m.getMinZoom(), {animate:false});
      m.panInsideBounds(m.options.maxBounds, {animate:false});
      const bounds = m.getBounds();
      return {center, west: bounds.getWest(), east: bounds.getEast(), north: bounds.getNorth()};
    });
    assert(Math.abs(extent.center.lng + 121.99) < 0.03 && Math.abs(extent.center.lat - 45) < 0.03);
    assert(extent.west >= -180.5 && extent.east <= 180.5 && extent.north <= 85.1);
    await frame.getByRole("button", { name: "Fit track" }).tap();
  } finally {
    await browser.close();
  }
});

const mobileView = (page, view) =>
  page.getByRole("navigation", { name: "Movement views" }).getByRole("button", { name: view, exact: true });

async function uploadTrack(page, csv) {
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.locator("#movement-intro").getByRole("button", { name: "Upload CSV", exact: true }).click(),
  ]);
  await chooser.setFiles({ name: "track.csv", mimeType: "text/csv", buffer: Buffer.from(csv) });
  await page.getByText(/Latitude and longitude detected/).first().waitFor();
  await mobileView(page, "Map").click();
}

for (const fixture of [
  { name: "a single location", rows: [[-122, 45]] },
  { name: "identical coordinates across animals", rows: [[-122, 45], [-122, 45]], multipleAnimals: true },
  { name: "high-latitude locations", rows: [[16, 84.65], [19, 84.99]], multipleAnimals: true },
  { name: "widely separated fixes", rows: [[-122, 45], [80, 45]] },
  { name: "global fixes", rows: [[-120, 27], [0, 33], [120, 24]] },
  { name: "antimeridian fixes", rows: [[179.8, 60], [-179.8, 60.05]], maxWidth: 2 },
  { name: "equivalent date-line meridians", rows: [[180, 60], [-180, 60.05]], maxWidth: 2 },
]) {
  test(`Fit track includes and pads ${fixture.name}`, async () => {
    const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
    try {
      const page = await browser.newPage({ viewport: orientations.portrait });
      await openRoom(page);
      const csv = "longitude,latitude,timestamp,animal_id\n" + fixture.rows.map(([lon, lat], i) =>
        `${lon},${lat},2024-01-01T0${i}:00:00Z,${fixture.multipleAnimals ? `Track-${i}` : "Track-A"}`).join("\n");
      await uploadTrack(page, csv);
      const frame = page.frameLocator("#spatchat-map iframe");
      await frame.getByRole("button", { name: "Fit track" }).click();
      // Catch an earlier Leaflet pan reclaiming the camera after the Fit action.
      await page.waitForTimeout(400);
      const result = await frame.locator(".leaflet-container").evaluate(element => {
        const map = window[element.id];
        const size = map.getSize();
        const markers = [];
        map.eachLayer(layer => {
          if (!(layer instanceof L.CircleMarker)) return;
          const coordinate = layer.getLatLng();
          const point = map.latLngToContainerPoint(coordinate);
          markers.push({ lat: coordinate.lat, lng: L.Util.wrapNum(coordinate.lng, [-180, 180]),
            padding: Math.min(point.x, point.y, size.x - point.x, size.y - point.y) });
        });
        const extent = map.getBounds();
        return { markers, width: extent.getEast() - extent.getWest() };
      });
      assert.equal(result.markers.length, fixture.rows.length);
      for (const [lon, lat] of fixture.rows) {
        const point = result.markers.find(({ lat: y, lng: x }) =>
          Math.abs(((lon - x + 540) % 360) - 180) < 1e-6 && Math.abs(lat - y) < 1e-6);
        assert(point?.padding >= 18, `Fix ${lon},${lat} needs a comfortable inset: ${JSON.stringify(result)}`);
      }
      if (fixture.maxWidth) assert(result.width < fixture.maxWidth, "The date line must stay local");
    } finally {
      await browser.close();
    }
  });
}

test("Mixed-extent tracks and MCPs stay connected across the display seam", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    const rows = [
      [179.8, 45, "Date Line"], [-179.8, 45.05, "Date Line"],
      [-179.7, 45.3, "Date Line"], [179.7, 45.3, "Date Line"],
      [-95, 60, "Atlantic"], [0, 60, "Atlantic"],
      [0, 62, "Atlantic"], [-95, 62, "Atlantic"], [95, 45, "Other"],
    ];
    const csv = "longitude,latitude,timestamp,animal_id\n" + rows.map(([lon, lat, animal], i) =>
      `${lon},${lat},2024-01-01T${String(i).padStart(2, "0")}:00:00Z,${animal}`).join("\n");
    await uploadTrack(page, csv);
    const frame = page.frameLocator("#spatchat-map iframe");
    const fit = frame.getByRole("button", { name: "Fit track" });
    const readMap = () => frame.locator(".leaflet-container").evaluate(el => {
      const map = window[el.id];
      const lines = [], polygons = [], fixes = [];
      const rings = coordinates => Array.isArray(coordinates[0]) ? coordinates.flatMap(rings) : [coordinates];
      map.eachLayer(layer => {
        if (layer instanceof L.CircleMarker) {
          const { lat, lng } = layer.getLatLng();
          const { x, y } = map.latLngToContainerPoint([lat, lng]);
          const size = map.getSize();
          fixes.push({ lat, lng, inset: Math.min(x, y, size.x - x, size.y - y) });
        } else if (layer instanceof L.Polyline) {
          for (const ring of rings(layer.getLatLngs())) {
            (layer instanceof L.Polygon ? polygons : lines).push(ring.map(p => [p.lat, p.lng]));
          }
        }
      });
      return { lines, polygons, fixes };
    });
    const assertAtlantic = (rings, kind) => {
      const atlantic = rings.filter(ring => ring.some(([lat]) => lat > 59));
      assert(atlantic.length > 0, `Expected Atlantic ${kind} on the map, got ${JSON.stringify(rings)}`);
      for (const ring of atlantic) {
        const lons = ring.map(([, lng]) => lng);
        const span = Math.max(...lons) - Math.min(...lons);
        assert(Math.abs(span - 95) < 0.01, `Atlantic ${kind} should span 95°, got ${span}°`);
      }
      // The two endpoint fixes sit in different world copies. Each must still
      // meet its path or polygon in that copy.
      for (const displayLon of [0, 265]) {
        assert(atlantic.some(ring => ring.some(([, lon]) => Math.abs(lon - displayLon) < 0.01)),
          `Atlantic ${kind} must reach the fix at display longitude ${displayLon}°`);
      }
    };
    await fit.click();
    const preview = await readMap();
    assert.equal(preview.fixes.length, rows.length);
    assert(preview.fixes.every(fix => fix.inset >= 18), "Every fix is visible with padding");
    assertAtlantic(preview.lines, "track");
    assert(preview.lines.some(ring => ring.every(([lat, lng]) => lat < 46 && Math.abs(lng - 180) < 0.4)),
      "The date-line track stays local");

    await page.locator("#spatchat-user-input textarea").fill("Run 100% MCP");
    await page.getByRole("button", { name: "Send message" }).click();
    await page.locator("body[data-movement-download]").waitFor({ state: "attached" });
    await fit.click();
    const analysis = await readMap();
    assertAtlantic(analysis.lines, "result track");
    assertAtlantic(analysis.polygons, "MCP");
    assert(analysis.polygons.some(ring => ring.every(([lat, lng]) => lat < 46 && Math.abs(lng - 180) < 0.4)),
      "The date-line MCP stays local");
  } finally {
    await browser.close();
  }
});

test("A content-sized host settles with Chat visible beneath every results tab", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    const hostUrl = new URL("/__movement_test_host", origin);
    await page.route(hostUrl.href, route => route.fulfill({
      contentType: "text/html",
      body: '<meta name="viewport" content="width=device-width,initial-scale=1"><style>body{margin:0}iframe{width:100%;border:0;display:block}</style><iframe title="Room" src="/" height="600"></iframe>',
    }));
    await page.goto(hostUrl.href);
    const host = page.locator('iframe[title="Room"]');
    const room = page.frameLocator('iframe[title="Room"]');
    await room.locator('#movement-intro').waitFor();
    await host.evaluate(iframe => iframe.contentDocument.fonts.ready.then(() => undefined));
    const heightsByView = {};
    for (const view of ["Map", "Plots", "Files"]) {
      await mobileView(room, view).click();
      await room.locator("#spatchat-user-input textarea").waitFor();
      const heights = [];
      for (let i = 0; i < 8; i++) {
        const height = await host.evaluate(iframe => {
          const height = iframe.contentDocument.body.scrollHeight;
          iframe.height = height;
          return height;
        });
        heights.push(height);
        await until(() => host.evaluate(iframe => iframe.contentWindow.innerHeight),
          viewport => viewport === height, "Host applied the measured room height");
      }
      heightsByView[view] = heights;
    }
    for (const [view, heights] of Object.entries(heightsByView)) {
      const settled = heights.slice(-3);
      assert(Math.max(...settled) - Math.min(...settled) <= 2, `${view} height did not settle: ${heights}`);
    }
    await mobileView(room, "Map").click();
    await room.locator("#movement-intro").getByRole("button", { name: "Try sample data" }).click();
    await room.getByRole("button", { name: "Analyze", exact: true }).waitFor();
    const allocations = [];
    for (const key of ["Home", "End", "Enter"]) {
      await room.getByRole("separator").press(key);
      for (let i = 0; i < 3; i++) {
        const height = await host.evaluate(iframe => {
          iframe.height = iframe.contentDocument.body.scrollHeight;
          return Number(iframe.height);
        });
        await until(() => host.evaluate(iframe => iframe.contentWindow.innerHeight),
          viewport => viewport === height, "Host applies sheet height");
        if (i === 2) allocations.push(height);
      }
      await room.locator("#spatchat-user-input textarea").waitFor();
    }
    assert(Math.max(...allocations) - Math.min(...allocations) <= 2, `Sheet poses changed the host size: ${allocations}`);
  } finally {
    await browser.close();
  }
});

test("Landscape Layers collapse and stay inside the map when open", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 844, height: 390 } });
    await openRoom(page);
    await mobileView(page, "Map").click();
    const map = page.frameLocator("#spatchat-map iframe");
    const toggle = map.getByRole("button", { name: "Layers", exact: true });
    await toggle.click({ timeout: 4500 });
    const dock = await map.locator(".leaflet-control-layers").boundingBox();
    const canvas = await map.locator(".leaflet-container").boundingBox();
    assert(dock.y + dock.height <= canvas.y + canvas.height, "The Layers dock must fit inside the canvas");
    await map.getByText("Blank", { exact: true }).click();
    await map.getByRole("button", { name: "Close layers" }).click();
    await toggle.waitFor();
  } finally {
    await browser.close();
  }
});

test("Analyze opens suggestions and Escape restores composer focus", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    await uploadTrack(page, "longitude,latitude\n-122,45\n-121.98,45.01\n");
    await mobileView(page, "Files").click();
    await page.locator("#spatchat-files-list").getByText("track.csv", { exact: true }).filter({ visible: true }).first().waitFor();
    await mobileView(page, "Plots").click();
    const action = page.getByRole("button", { name: "Analyze", exact: true });
    await action.waitFor();
    await action.press("Enter");
    const first = page.getByRole("button", { name: "Run movement analysis", exact: true });
    assert(await first.evaluate(button => button === document.activeElement));
    await page.keyboard.press("Escape");
    assert(await action.evaluate(button => button === document.activeElement));
    await first.waitFor({ state: "hidden" });
  } finally {
    await browser.close();
  }
});

test("Files fullscreen has its own opaque surface and shields the room menu", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    await uploadTrack(page, "longitude,latitude\n-122,45\n-121.98,45.01\n");
    await mobileView(page, "Files").click();
    const list = page.locator("#spatchat-files-list");
    await list.getByText("track.csv", { exact: true }).filter({ visible: true }).first().waitFor();
    for (const table of [list, page.locator("#spatchat-files-preview-table")]) {
      const toggle = table.getByRole("button", { name: /fullscreen/i });
      await toggle.click();
      const fullscreen = table.locator(":scope.fullscreen, .fullscreen").first();
      await fullscreen.waitFor();
      const surface = await fullscreen.evaluate(element => {
        const menu = document.querySelector(".movement-bar summary").getBoundingClientRect();
        const hit = document.elementFromPoint(menu.x + menu.width / 2, menu.y + menu.height / 2);
        return { background: getComputedStyle(element).backgroundColor,
          overMenu: hit === element || element.contains(hit),
          top: element.getBoundingClientRect().top };
      });
      assert(!["transparent", "rgba(0, 0, 0, 0)"].includes(surface.background));
      assert(surface.overMenu && surface.top <= 1, JSON.stringify(surface));
      await toggle.click();
      await fullscreen.waitFor({ state: "hidden" });
    }
  } finally {
    await browser.close();
  }
});

test("Persistent chat and accessible split survive tab switches and rotation", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait, hasTouch: true });
    await openRoom(page);
    await uploadTrack(page, "longitude,latitude\n-122,45\n-121.98,45.01\n");
    const divider = page.getByRole("separator", { name: "Resize results and chat" });
    await divider.waitFor();
    const composer = page.locator("#spatchat-user-input textarea");
    const results = page.locator("#spatchat-mapcol");
    const chat = page.locator("#spatchat-sidebar");
    assert((await results.boundingBox()).y < (await chat.boundingBox()).y);
    const height = () => divider.getAttribute("aria-valuenow").then(Number);
    const initial = await height();
    await divider.focus();
    await page.keyboard.press("ArrowUp");
    assert.equal(await height(), initial - 24);
    await page.keyboard.press("End");
    assert.equal(await height(), Number(await divider.getAttribute("aria-valuemax")));
    const box = await divider.boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2 - 54, { steps: 5 });
    await page.mouse.up();
    assert((await height()) < Number(await divider.getAttribute("aria-valuemax")));
    await composer.fill("Draft about step lengths");
    for (const name of ["Plots", "Files", "Map"]) {
      await mobileView(page, name).click();
      assert(await page.getByText(/Latitude and longitude detected/).first().isVisible());
      assert.equal(await composer.inputValue(), "Draft about step lengths");
    }
    const frame = page.frameLocator("#spatchat-map iframe");
    await frame.getByRole("button", { name: "Fit track" }).click();
    await page.locator("#movement-sheet summary").click();
    const inset = await frame.locator(".leaflet-container").evaluate(async container => {
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const map = window[container.id], size = map.getSize();
      let padding = Infinity;
      map.eachLayer(layer => {
        if (!(layer instanceof L.CircleMarker)) return;
        const point = map.latLngToContainerPoint(layer.getLatLng());
        padding = Math.min(padding, point.x, point.y, size.x - point.x, size.y - point.y);
      });
      return padding;
    });
    assert(inset >= 18 && Number.isFinite(inset), `Fit must survive expanding the summary: ${inset}`);
    await page.setViewportSize({ width: 844, height: 390 });
    assert((await results.boundingBox()).y < (await chat.boundingBox()).y);
    await composer.focus();
    await page.setViewportSize({ width: 390, height: 400 });
    await composer.scrollIntoViewIfNeeded();
    const visible = await composer.boundingBox();
    assert(visible.y >= 0 && visible.y + visible.height <= 401);
    assert.equal(await composer.inputValue(), "Draft about step lengths");
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  } finally {
    await browser.close();
  }
});

test("Desktop and compact share the selected results, conversation, and draft", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: desktop });
    await openRoom(page);
    const chat = page.locator("#spatchat-chatbot");
    const draft = page.locator("#spatchat-user-input textarea");
    const upload = page.locator("#spatchat-file-input");
    const [chooser] = await Promise.all([page.waitForEvent("filechooser"), upload.click()]);
    await chooser.setFiles({
      name: "transition-track.csv", mimeType: "text/csv",
      buffer: Buffer.from("longitude,latitude,timestamp,animal_id\n" +
        "-122,45,2024-01-01T00:00:00Z,Field\n-121.99,45.01,2024-01-01T01:00:00Z,Field\n" +
        "-121.98,45,2024-01-01T02:00:00Z,Field"),
    });
    await chat.getByText(/Latitude and longitude detected/).waitFor();
    await draft.fill("Run step lengths");
    await page.getByRole("button", { name: "Send message" }).click();
    await page.locator("#spatchat-download").waitFor();
    await page.getByRole("tab", { name: "Files", exact: true }).click();
    await draft.fill("Check this draft after rotation");

    await page.setViewportSize(orientations.portrait);
    await mobileView(page, "Files").waitFor();
    assert.deepEqual({
      tab: await page.locator(".movement-header [aria-current]").innerText(),
      onboarding: await page.locator("#movement-intro").isVisible(),
      history: await chat.isVisible(),
    }, { tab: "Files", onboarding: false, history: true });
    assert.equal(await draft.inputValue(), "Check this draft after rotation");
    await page.locator('#spatchat-map [data-track-summary][data-name="Field"]').waitFor({ state: "attached" });
    await chat.getByText(/Step-length analysis complete/).waitFor();
    await mobileView(page, "Plots").click();
    await page.locator(".spatchat-thumb").first().waitFor();

    await page.setViewportSize(desktop);
    assert.equal(await page.getByRole("tab", { name: "Plots", exact: true }).getAttribute("aria-selected"), "true");
    await page.locator(".spatchat-thumb").first().waitFor();
    assert.equal(await draft.inputValue(), "Check this draft after rotation");
    await page.getByRole("tab", { name: "Map", exact: true }).click();
    await page.setViewportSize(orientations.landscape);
    assert.equal(await mobileView(page, "Map").getAttribute("aria-current"), "page");
    await chat.getByText(/Step-length analysis complete/).waitFor();
    assert.equal(await draft.inputValue(), "Check this draft after rotation");

    await page.reload();
    await page.locator("#movement-intro").waitFor();
  } finally {
    await browser.close();
  }
});

test("Intentional map zoom and pan survive resizing and rotation", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait, hasTouch: true });
    await openRoom(page);
    await uploadTrack(page, "longitude,latitude\n-122.01,45.01\n-122,45\n-121.98,45.01\n");
    const map = page.frameLocator("#spatchat-map iframe");
    const canvas = map.locator(".leaflet-container");
    const camera = () => canvas.evaluate(el => {
      const m = window[el.id];
      const { lat, lng } = m.getCenter();
      const size = m.getSize();
      return {
        lat, lng, zoom: m.getZoom(), minZoom: m.getMinZoom(), bounded: Boolean(m.options.maxBounds),
        width: size.x, height: size.y, sized: size.x === el.clientWidth && size.y === el.clientHeight,
        animating: m.getPane("mapPane").matches(".leaflet-zoom-anim, .leaflet-pan-anim"),
      };
    });
    const settled = state => state.sized && !state.animating;
    const divider = page.getByRole("separator", { name: "Resize results and chat" });
    const staysAt = (current, previous, action) => {
      assert.equal(current.zoom, previous.zoom, `Zoom changed after ${action}`);
      assert(Math.abs(current.lat - previous.lat) < 0.0002 && Math.abs(current.lng - previous.lng) < 0.0002,
        `Center changed after ${action}: ${JSON.stringify({ current, previous })}`);
    };

    await map.getByRole("button", { name: "Fit track" }).click();
    const fitted = await until(camera, settled, "Initial fit settles");
    await map.getByRole("button", { name: "Zoom in" }).tap();
    const zoomed = await until(camera, state => settled(state) && state.zoom > fitted.zoom, "Touch zoom button works");
    await divider.focus();
    await page.keyboard.press("ArrowDown");
    let resized = await until(camera, state => settled(state) && state.height !== zoomed.height, "Divider resized the map");
    staysAt(resized, zoomed, "divider key");

    await canvas.focus();
    await page.keyboard.press("ArrowRight");
    const panned = await until(camera, state => settled(state) && Math.abs(state.lng - resized.lng) > 0.0003,
      "Keyboard pan moves the map");
    await page.setViewportSize({ width: 844, height: 390 });
    const rotated = await until(camera, state => settled(state) && state.width > panned.width, "Landscape map resizes");
    staysAt(rotated, panned, "rotation");

    await page.setViewportSize(desktop);
    const wide = await until(camera, state => settled(state) && !state.bounded, "Desktop bounds are restored");
    staysAt(wide, panned, "desktop transition");
    await page.setViewportSize(orientations.portrait);
    resized = await until(camera, state => settled(state) && state.width === 390, "Compact map resizes again");
    staysAt(resized, panned, "compact transition");
    assert(resized.bounded && resized.minZoom > 0, "Compact viewport constraints are restored without a refit");

    const pinch = async () => {
      await canvas.evaluate(el => {
        const cx = el.clientWidth / 2, cy = el.clientHeight / 2;
        const event = (type, gap) => {
          const touches = gap ? [-gap, gap].map((dx, identifier) => ({
            identifier, target: el, clientX: cx + dx, clientY: cy,
          })) : [];
          const input = new Event(type, { bubbles: true, cancelable: true });
          Object.defineProperty(input, "touches", { value: touches });
          el.dispatchEvent(input);
        };
        event("touchstart", 35);
        event("touchmove", 60);
        event("touchend", 0);
      });
    };
    await map.getByRole("button", { name: "Fit track" }).click();
    const refitted = await until(camera, state => settled(state) && state.zoom < resized.zoom, "Fit clears manual zoom");
    await pinch();
    const pinched = await until(camera, state => settled(state) && state.zoom > refitted.zoom, "Pinch changes zoom");
    await divider.focus();
    await page.keyboard.press("ArrowUp");
    resized = await until(camera, state => settled(state) && state.height !== pinched.height, "Divider moves after pinch");
    staysAt(resized, pinched, "divider key after pinch");
  } finally {
    await browser.close();
  }
});

test("Short screens keep the scale, composer, and keyboard order usable", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    await uploadTrack(page, "longitude,latitude\n-122,45\n-121.98,45.01\n");
    const divider = page.getByRole("separator", { name: "Resize results and chat" });
    const map = page.frameLocator("#spatchat-map iframe");
    await page.setViewportSize({ width: 390, height: 430 });
    await divider.focus();
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowDown");
    await map.getByRole("button", { name: "Layers", exact: true }).click();
    const scaleClear = await map.locator(".leaflet-control-scale").evaluate(scale => {
      const a = scale.getBoundingClientRect();
      const b = document.querySelector(".leaflet-control-layers").getBoundingClientRect();
      return a.right <= b.left || a.left >= b.right || a.bottom <= b.top || a.top >= b.bottom;
    });
    await map.getByRole("button", { name: "Close layers" }).click();

    const draft = page.locator("#spatchat-user-input textarea");
    const composerVisible = () => page.evaluate(() => {
      const viewport = window.visualViewport;
      const action = document.body.hasAttribute("data-movement-draft") ? "#spatchat-send-btn" : "#movement-analyze button";
      return ["#spatchat-user-input textarea", "#spatchat-file-input", action].every(selector => {
        const control = document.querySelector(selector);
        if (!control) return false;
        const box = control.getBoundingClientRect();
        const hit = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
        return box.top >= viewport.offsetTop && box.bottom <= viewport.offsetTop + viewport.height + 1 &&
          control.contains(hit);
      });
    });
    await until(composerVisible, Boolean, "Short portrait composer controls are unobstructed");
    await page.setViewportSize({ width: 844, height: 390 });
    await page.evaluate(() => scrollTo(0, 0));
    await until(composerVisible, Boolean, "Composer fits in the landscape viewport");
    await draft.focus();
    await draft.fill("Draft while the viewport is reduced");
    await page.setViewportSize({ width: 390, height: 330 });
    await until(composerVisible, Boolean, "Focused composer stays above the simulated keyboard");
    assert.equal(await draft.inputValue(), "Draft while the viewport is reduced");
    assert(await draft.evaluate(element => element === document.activeElement));

    await page.setViewportSize(orientations.portrait);
    const files = mobileView(page, "Files");
    await files.click();
    await page.locator("#spatchat-files-pane").waitFor();
    await files.focus();
    await page.keyboard.press("Tab");
    const focusAfterNavigation = await page.evaluate(() => document.activeElement.closest("#spatchat-mapcol") !== null);
    await divider.focus();
    await page.keyboard.press("Tab");
    const focusAfterDivider = await page.evaluate(() => document.activeElement.closest("#spatchat-sidebar") !== null);
    assert.deepEqual({ scaleClear, focusAfterNavigation, focusAfterDivider },
      { scaleClear: true, focusAfterNavigation: true, focusAfterDivider: true });
  } finally {
    await browser.close();
  }
});

test("Expanded track details keep the map controls and Chat usable in the smallest results pane", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    await page.locator("#movement-intro").getByRole("button", { name: "Try sample data" }).click();
    const map = page.frameLocator("#spatchat-map iframe");
    const canvas = map.locator(".leaflet-container");
    await map.getByRole("button", { name: "Fit track" }).waitFor();
    await page.setViewportSize({ width: 390, height: 430 });
    await page.locator("body[data-movement-short]").waitFor({ state: "attached" });
    const divider = page.getByRole("separator", { name: "Resize results and chat" });
    await divider.focus();
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowDown");
    await until(() => divider.evaluate(el => Number(el.getAttribute("aria-valuenow")) === 160),
      Boolean, "Divider is at its smallest results height");
    const height = () => canvas.evaluate(el => el.clientHeight);
    const collapsedHeight = await height();
    const summary = page.getByRole("region", { name: "Track summary" });
    await summary.locator("summary").click();
    assert(await height() >= collapsedHeight - 2, "Expanding the summary must leave the map usable");
    const geometry = () => canvas.evaluate(el => {
      const rect = selector => el.querySelector(selector).getBoundingClientRect();
      const scale = rect(".leaflet-control-scale");
      const inside = box => box.top >= 0 && box.bottom <= el.clientHeight;
      const clearOf = box => scale.bottom <= box.top || scale.top >= box.bottom ||
        scale.left >= box.right || scale.right <= box.left;
      const zoom = rect(".leaflet-control-zoom");
      const layers = rect(".leaflet-control-layers");
      return inside(scale) && inside(zoom) && inside(layers) && clearOf(zoom) &&
        clearOf(layers) && clearOf(rect(".leaflet-control-attribution"));
    });
    assert(await geometry(), "Scale, zoom, and Layers fit without overlap");
    await map.getByRole("button", { name: "Layers", exact: true }).click();
    assert(await geometry(), "The expanded Layers dock leaves the scale clear");
    await map.getByRole("button", { name: "Close layers" }).click();
    const zoomIn = map.getByRole("button", { name: "Zoom in" });
    await zoomIn.click();
    await summary.locator("summary").focus();
    await page.keyboard.press("Tab");
    const information = summary.getByRole("region", { name: "Track details" });
    assert(await information.evaluate(el => document.activeElement === el), "Summary details are reachable by keyboard");
    await page.keyboard.press("End");
    await until(() => information.evaluate(el => el.scrollTop > 0), Boolean, "Expanded summary scrolls independently");
    const draft = page.locator("#spatchat-user-input textarea");
    await draft.fill("Draft from the small map");
    assert.equal(await draft.inputValue(), "Draft from the small map");
    await page.getByRole("button", { name: "Send message" }).click({ trial: true });
  } finally {
    await browser.close();
  }
});

test("Natural keyboard order follows the desktop and mobile panels after a breakpoint change", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: desktop });
    await openRoom(page);
    await page.getByRole("tab", { name: "Files", exact: true }).click();
    const panel = () => page.evaluate(() =>
      document.activeElement.closest("#spatchat-sidebar, #spatchat-mapcol")?.id);
    const desktopStartsInChat = async () => {
      await page.getByRole("button", { name: "Share", exact: true }).focus();
      await page.keyboard.press("Tab");
      assert.equal(await panel(), "spatchat-sidebar", "Tab after desktop Share enters Chat");
    };
    const crossBreakpoint = async viewport => {
      await page.evaluate(() => {
        window.movementTestBreakpoint = false;
        matchMedia("(max-width: 1024px)").addEventListener("change", () => {
          window.movementTestBreakpoint = true;
        }, { once: true });
      });
      await page.setViewportSize(viewport);
      await page.waitForFunction(() => window.movementTestBreakpoint, null, { polling: 30, timeout: 4000 });
    };
    await desktopStartsInChat();
    const draft = page.locator("#spatchat-user-input textarea");
    await draft.fill("A draft with keyboard focus");
    await crossBreakpoint(orientations.portrait);
    const files = mobileView(page, "Files");
    await files.waitFor();
    assert(await draft.evaluate(el => document.activeElement === el), "Moving the sidebar retains composer focus");
    assert.equal(await draft.inputValue(), "A draft with keyboard focus");
    await files.focus();
    await page.keyboard.press("Tab");
    assert.equal(await panel(), "spatchat-mapcol", "Tab after mobile navigation enters results");
    await mobileView(page, "Map").click();
    await uploadTrack(page, "longitude,latitude\n-122,45\n-121.98,45.01\n");
    await files.click();
    const divider = page.getByRole("separator", { name: "Resize results and chat" });
    await divider.focus();
    await page.keyboard.press("Shift+Tab");
    assert.equal(await panel(), "spatchat-mapcol", "Results precede the mobile divider");
    await divider.focus();
    await page.keyboard.press("Tab");
    assert.equal(await panel(), "spatchat-sidebar", "Chat follows the mobile divider");
    await crossBreakpoint(desktop);
    await desktopStartsInChat();
  } finally {
    await browser.close();
  }
});

test("Mobile scale keeps both accurate units clear of controls through zoom and resize", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    await uploadTrack(page, "longitude,latitude\n-122,45\n-121.98,45.01\n");
    const iframe = page.locator("#spatchat-map iframe");
    const map = iframe.contentFrame();
    const scale = map.locator(".leaflet-control-scale");
    await map.getByRole("button", { name: "Fit track" }).waitFor();
    const checkScale = async () => {
      await until(() => map.locator(".leaflet-container").evaluate(el => {
        const size = window[el.id].getSize();
        return size.x === el.clientWidth && size.y === el.clientHeight;
      }), Boolean, "Leaflet applied the viewport size");
      const state = await scale.evaluate(element => {
        const canvas = document.querySelector(".leaflet-container");
        const map = window[canvas.id];
        const bounds = canvas.getBoundingClientRect();
        const box = element.getBoundingClientRect();
        const overlaps = other => box.left < other.right && box.right > other.left &&
          box.top < other.bottom && box.bottom > other.top;
        const y = map.getSize().y / 2;
        const hundredPixels = map.distance(map.containerPointToLatLng([0, y]), map.containerPointToLatLng([100, y]));
        const fit = document.querySelector(".movement-fit").getBoundingClientRect();
        return {
          inside: box.left >= bounds.left && box.right <= bounds.right && box.top >= bounds.top && box.bottom <= bounds.bottom,
          canFit: fit.top >= bounds.top && fit.bottom <= bounds.bottom,
          obstructedBy: [...document.querySelectorAll(".leaflet-control-attribution, .leaflet-control-zoom, .movement-fit, .leaflet-control-layers")]
            .filter(control => control.getClientRects().length && overlaps(control.getBoundingClientRect()))
            .map(control => control.className),
          scales: [...element.children].map(line => {
            const style = getComputedStyle(line);
            const [value, unit] = line.textContent.trim().split(" ");
            return { value: Number(value), unit, width: line.getBoundingClientRect().width,
              font: parseFloat(style.fontSize), background: style.backgroundColor,
              stroke: getComputedStyle(line, "::after").borderBottomWidth };
          }),
          hundredPixels,
        };
      });
      assert(state.inside, "Scale stays in the map above Chat");
      assert(state.canFit, "Fit track stays within reach in the resized map");
      assert.deepEqual(state.obstructedBy, []);
      assert.equal(state.scales.length, 2);
      assert(["m", "km"].includes(state.scales[0].unit));
      assert(["ft", "mi"].includes(state.scales[1].unit));
      const metersPerUnit = { m: 1, km: 1000, ft: 0.3048, mi: 1609.344 };
      for (const [index, label] of state.scales.entries()) {
        const expected = Math.round(100 * label.value * metersPerUnit[label.unit] / state.hundredPixels);
        assert(Math.abs(label.width - expected) <= 1, `Scale ${index + 1} matches the measured ground distance`);
        assert(label.font >= 11 && label.font <= 12);
        assert.equal(label.background, "rgba(0, 0, 0, 0)");
        assert.equal(label.stroke, "1px");
      }
      const mapBox = await iframe.boundingBox();
      const chatBox = await page.locator("#spatchat-sidebar").boundingBox();
      assert(mapBox.y + mapBox.height <= chatBox.y, "Chat remains below the scale and map");
    };

    await map.getByRole("button", { name: "Fit track" }).click();
    await checkScale();
    const prior = await scale.innerText();
    await map.getByRole("button", { name: "Zoom in" }).click();
    await scale.getByText(prior.split("\n")[0], { exact: true }).waitFor({ state: "hidden" });
    await checkScale();

    await map.getByRole("button", { name: "Layers", exact: true }).click();
    await map.getByText("OpenStreetMap", { exact: true }).click();
    await map.getByRole("button", { name: "Close layers" }).click();
    await map.locator(".leaflet-control-attribution").getByText(/OpenStreetMap/).waitFor();
    await checkScale();
    for (const layer of ["Topographic", "Blank"]) {
      await map.getByRole("button", { name: "Layers", exact: true }).click();
      await map.getByText(layer, { exact: true }).first().click();
      await map.getByRole("button", { name: "Close layers" }).click();
      await checkScale();
    }
    await map.getByRole("button", { name: "Layers", exact: true }).click();
    await map.getByText("OpenStreetMap", { exact: true }).click();
    await map.getByRole("button", { name: "Close layers" }).click();
    await page.setViewportSize({ width: 320, height: 690 });
    await checkScale();

    await page.setViewportSize(orientations.landscape);
    const grip = page.getByRole("separator", { name: "Resize results and chat" });
    await grip.focus();
    for (const key of ["Home", "End"]) {
      await page.keyboard.press(key);
      if (key === "Home") await page.keyboard.press("ArrowDown");
      await checkScale();
    }
  } finally {
    await browser.close();
  }
});

test("Short Map keeps both distance rules clear of basemap attribution", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    page.setDefaultTimeout(8000);
    await openRoom(page);
    await page.locator("#movement-intro").getByRole("button", { name: "Try sample data" }).click();
    const map = page.frameLocator("#spatchat-map iframe");
    const canvas = map.locator(".leaflet-container");
    const fit = map.getByRole("button", { name: "Fit track" });
    await fit.waitFor();
    await page.setViewportSize({ width: 390, height: 430 });
    await page.locator("body[data-movement-short]").waitFor({ state: "attached" });
    const divider = page.getByRole("separator", { name: "Resize results and chat" });
    await divider.focus();
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowDown");
    await page.getByRole("region", { name: "Track summary" }).locator("summary").click();
    await fit.click();

    const waitForZoom = level => until(() => canvas.evaluate(el => {
      const m = window[el.id];
      return { level: m.getZoom(), moving: m.getPane("mapPane").classList.contains("leaflet-zoom-anim") };
    }), zoom => zoom.level === level && !zoom.moving, `Sample settles at zoom ${level}`);
    await until(() => canvas.evaluate(el => window[el.id].getZoom()), zoom => zoom >= 9 && zoom <= 9.5,
      "The sample fits the compact track row");
    await canvas.evaluate(el => window[el.id].setZoom(9, { animate: false }));
    await waitForZoom(9);
    const attribution = map.locator(".leaflet-control-attribution");
    const openBasemap = async (name, credit) => {
      await map.getByRole("button", { name: "Layers", exact: true }).click();
      await map.getByText(name, { exact: true }).first().click();
      await until(() => attribution.innerText(), text => credit.test(text.trim()), `${name} shows its attribution`);
    };
    const closeLayers = () => map.getByRole("button", { name: "Close layers" }).click();
    await openBasemap("OpenStreetMap", /OpenStreetMap/);
    await closeLayers();
    for (const level of [10, 11]) {
      await map.getByRole("button", { name: "Zoom in" }).click();
      await waitForZoom(level);
    }

    const checkClearance = async scene => {
      await until(() => canvas.evaluate(el => {
        const size = window[el.id].getSize();
        return size.x === el.clientWidth && size.y === el.clientHeight;
      }), Boolean, "Leaflet applied the viewport size");
      const state = await canvas.evaluate(el => {
        const m = window[el.id];
        const size = m.getSize();
        const distance = m.distance(m.containerPointToLatLng([0, size.y / 2]),
          m.containerPointToLatLng([100, size.y / 2]));
        const bounds = el.getBoundingClientRect();
        const credit = el.querySelector(".leaflet-control-attribution");
        const a = credit.getBoundingClientRect();
        const inside = r => r.left >= bounds.left && r.right <= bounds.right &&
          r.top >= bounds.top && r.bottom <= bounds.bottom;
        const units = { m: 1, km: 1000, ft: 0.3048, mi: 1609.344 };
        const lines = [...el.querySelectorAll(".leaflet-control-scale-line")].map(line => {
          const r = line.getBoundingClientRect();
          const [value, unit] = line.textContent.trim().split(" ");
          return {
            label: line.textContent, inside: inside(r),
            gap: Math.max(a.left - r.right, r.left - a.right, a.top - r.bottom, r.top - a.bottom),
            error: r.width - Math.round(100 * Number(value) * units[unit] / distance),
          };
        });
        return {
          lines, zoom: m.getZoom(),
          creditVisible: a.width > 0 && a.height > 0 && inside(a) &&
            credit.scrollWidth <= credit.clientWidth + 1 && credit.scrollHeight <= credit.clientHeight + 1,
        };
      });
      assert(state.creditVisible, `${scene} keeps the full attribution visible`);
      assert.equal(state.zoom, 11);
      assert.equal(state.lines.length, 2);
      for (const line of state.lines) {
        assert(line.inside && line.gap >= 4, `${scene} obscures the ${line.label} rule: ${JSON.stringify(line)}`);
        assert(Math.abs(line.error) <= 1, `${scene} must retain Leaflet's distance for ${line.label}`);
      }
      if (await map.getByRole("button", { name: "Close layers" }).isVisible()) {
        await until(() => canvas.evaluate(el => {
          const dock = el.querySelector(".leaflet-control-layers").getBoundingClientRect();
          const credit = el.querySelector(".leaflet-control-attribution").getBoundingClientRect();
          return credit.top - dock.bottom;
        }), gap => gap >= 3, `${scene} leaves the attribution clear of Layers`);
      }
    };
    await map.locator(".leaflet-control-scale").getByText("3 mi", { exact: true }).waitFor();
    await checkClearance("390 × 430 OpenStreetMap with the track summary expanded");

    for (const [name, credit] of [
      ["CartoDB Positron", /CartoDB/], ["Topographic", /OpenTopoMap/],
      ["Satellite", /Esri/], ["Blank", /^Leaflet(?:\s*\|\s*(?:Blank background)?)?$/],
      ["OpenStreetMap", /OpenStreetMap/],
    ]) {
      await openBasemap(name, credit);
      await checkClearance(`${name} while Layers is open`);
      await closeLayers();
    }
    await divider.focus();
    await page.keyboard.press("End");
    await checkClearance("OpenStreetMap after expanding results");
    await page.setViewportSize({ width: 320, height: 430 });
    await divider.focus();
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowDown");
    await checkClearance("320 × 430 OpenStreetMap after shrinking results");
    await openBasemap("Satellite", /Esri/);
    await checkClearance("320 × 430 Satellite after switching from wrapped attribution");
    await closeLayers();
  } finally {
    await browser.close();
  }
});

test("Uploads and analyses keep the selected results tab and expose the latest chat reply", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait, acceptDownloads: true });
    await openRoom(page);
    const composer = page.locator("#spatchat-user-input textarea");
    const chat = page.locator("#spatchat-chatbot");
    const csv = "longitude,latitude,timestamp,animal_id\n" + Array.from({ length: 12 }, (_, i) =>
      `${-122 + .005 * Math.cos(i)},${45 + .005 * Math.sin(i)},2024-01-01T${String(i).padStart(2, "0")}:00:00Z,TRACK_ID`).join("\n");
    for (const [index, view] of ["Map", "Plots", "Files"].entries()) {
      const tab = mobileView(page, view);
      await tab.click();
      const [chooser] = await Promise.all([
        page.waitForEvent("filechooser"), page.getByRole("button", { name: /Upload movement CSV/ }).click(),
      ]);
      await chooser.setFiles({ name: `track-${index}.csv`, mimeType: "text/csv", buffer: Buffer.from(csv.replaceAll("TRACK_ID", `Track-${index}`)) });
      const uploaded = chat.getByText(/Latitude and longitude detected/);
      await uploaded.nth(index).waitFor();
      await page.locator(`#spatchat-map [data-track-summary][data-name="Track-${index}"]`).waitFor({ state: "attached" });
      await composer.fill("Run 100% MCP and step lengths");
      await page.getByRole("button", { name: "Send message" }).click();
      const latest = chat.getByText(/MCP home ranges.*calculated/i).nth(index);
      await latest.waitFor();
      await page.locator("body[data-movement-download]").waitFor({ state: "attached" });
      assert.equal(await tab.getAttribute("aria-current"), "page");
      await until(() => latest.evaluate(node => {
        const history = node.closest(".bubble-wrap");
        if (!history) return false;
        return history.scrollHeight - history.scrollTop - history.clientHeight < 32;
      }), Boolean, "New results stay reachable in the chat history");
    }
    const responseLink = chat.getByRole("link", { name: "Download results" }).last();
    await responseLink.click();
    const action = page.locator("#movement-files-results").getByRole("button", { name: "Download results" });
    await action.waitFor();
    const [archive] = await Promise.all([page.waitForEvent("download"), action.click()]);
    assert.equal(archive.suggestedFilename(), "spatchat_results.zip");
  } finally {
    await browser.close();
  }
});

test("Sample fixes remain padded after opening Fit track immediately in a short landscape pane", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    await page.locator("#movement-intro").getByRole("button", { name: /Try sample data/ }).click();
    const frame = page.locator("#spatchat-map iframe").contentFrame();
    const fit = frame.getByRole("button", { name: "Fit track" });
    await fit.waitFor();
    await page.setViewportSize({ width: 844, height: 390 });
    const grip = page.getByRole("separator", { name: "Resize results and chat" });
    await grip.focus();
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowDown");
    await fit.click();
    const result = await frame.locator(".leaflet-container").evaluate(async element => {
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const m = window[element.id], size = m.getSize();
      const padding = [];
      m.eachLayer(layer => {
        if (!(layer instanceof L.CircleMarker)) return;
        const p = m.latLngToContainerPoint(layer.getLatLng());
        padding.push(Math.min(p.x, p.y, size.x - p.x, size.y - p.y));
      });
      return padding;
    });
    assert.equal(result.length, 70);
    assert(Math.min(...result) >= 18, `All sample fixes need padding, got ${Math.min(...result)}px`);
  } finally {
    await browser.close();
  }
});

test("Expanded shortcuts scroll separately from history and leave the composer reachable", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 765 }, isMobile: true, hasTouch: true });
    await openRoom(page);
    await mobileView(page, "Map").waitFor();
    await uploadTrack(page, "longitude,latitude\n-122,45\n-121.98,45.01\n-121.96,45\n");
    await mobileView(page, "Plots").click();
    const shortcuts = page.getByRole("button", { name: "Analyze", exact: true });
    await shortcuts.click();
    const geometry = () => page.evaluate(() => {
      const row = document.querySelector("#spatchat-input-row").getBoundingClientRect();
      const sidebar = document.querySelector("#spatchat-sidebar").getBoundingClientRect();
      const controls = document.querySelector("#spatchat-chips");
      const history = document.querySelector("#spatchat-chatbot .bubble-wrap");
      return {
        composer: row.bottom <= Math.min(sidebar.bottom, visualViewport.height) + 1,
        commands: controls.scrollHeight > controls.clientHeight && getComputedStyle(controls).overflowY === "auto",
        conversation: history.clientHeight >= 36 && getComputedStyle(history).overflowY === "auto",
      };
    });
    await until(geometry, ({ composer, commands, conversation }) => composer && commands && conversation,
      "Composer fits and the conversation and shortcuts have their own scroll containers");
    await page.getByRole("button", { name: "Behavioral states (HMM)", exact: true }).focus();
    const [before, after] = await page.locator("#spatchat-chips").evaluate(controls => {
      const start = controls.scrollTop;
      controls.scrollTop = controls.scrollHeight;
      return [start, controls.scrollTop];
    });
    assert(before > 0 || after > 0, "Later shortcuts can enter the visible scroll area");
    assert.equal(await page.getByRole("button", { name: "View map", exact: false }).count(), 0);
    await page.keyboard.press("Escape");
    await page.locator(".movement-bar > details > summary").click();
    await page.getByText("Citation", { exact: true }).click();
    await page.getByText("Spatchat: Animal Movement and Home Range Analysis.", { exact: true }).filter({ visible: true }).waitFor();
  } finally {
    await browser.close();
  }
});

test("VisualViewport offsets and keyboard height keep the workspace and composer visible", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait, isMobile: true, hasTouch: true });
    await page.addInitScript(() => {
      // Change the visual viewport alone, as Safari can do when browser chrome or the keyboard moves.
      const viewport = window.visualViewport;
      const height = Object.getOwnPropertyDescriptor(VisualViewport.prototype, "height").get;
      const offsetTop = Object.getOwnPropertyDescriptor(VisualViewport.prototype, "offsetTop").get;
      const layoutHeight = Object.getOwnPropertyDescriptor(Element.prototype, "clientHeight").get;
      const documentHeight = () => layoutHeight.call(document.documentElement);
      let metrics;
      Object.defineProperty(window, "innerHeight", { get: () => metrics?.layoutHeight ?? documentHeight() });
      Object.defineProperty(Element.prototype, "clientHeight", { get() {
        return this === document.documentElement ? metrics?.layoutHeight ?? documentHeight() : layoutHeight.call(this);
      }});
      Object.defineProperties(viewport, {
        height: { get: () => metrics?.height ?? height.call(viewport) },
        offsetTop: { get: () => metrics?.top ?? offsetTop.call(viewport) },
      });
      window.setVisualMetrics = next => {
        metrics = next;
        viewport.dispatchEvent(new Event("resize"));
        viewport.dispatchEvent(new Event("scroll"));
      };
    });
    await openRoom(page);
    await mobileView(page, "Map").waitFor();
    await uploadTrack(page, "longitude,latitude,timestamp\n-122,45,2024-01-01T00:00:00Z\n-121.98,45.01,2024-01-01T01:00:00Z\n-121.96,45,2024-01-01T02:00:00Z\n");
    await mobileView(page, "Files").click();
    await page.locator("#spatchat-files-list").getByText("track.csv", { exact: true }).filter({ visible: true }).first().waitFor();
    const divider = page.getByRole("separator");
    await divider.focus();
    await page.keyboard.press("End");
    for (let step = 0; step < 6; step++) await page.keyboard.press("ArrowUp");
    const draft = page.locator("#spatchat-user-input textarea");
    const read = () => page.evaluate(() => {
      const rect = id => document.getElementById(id).getBoundingClientRect();
      const bottom = visualViewport.offsetTop + visualViewport.height;
      return {
        header: rect("movement-shell").top >= visualViewport.offsetTop - 1 &&
          rect("movement-shell").bottom < bottom,
        composer: rect("spatchat-input-row").bottom <= bottom + 1 && rect("spatchat-input-row").bottom >= bottom - 12,
        results: document.getElementById("spatchat-mapcol").inert ? 0 : Math.round(rect("spatchat-mapcol").height),
        history: document.querySelector("#spatchat-chatbot .bubble-wrap").clientHeight,
        keyboard: document.body.hasAttribute("data-movement-keyboard"),
        shortcuts: Boolean(rect("spatchat-chips").height),
        scroll: window.scrollY,
        pageOverflow: document.documentElement.scrollHeight - document.documentElement.clientHeight,
      };
    });
    const history = page.locator("#spatchat-chatbot .bubble-wrap");
    const setViewport = metrics => page.evaluate(value => window.setVisualMetrics(value), metrics);
    await setViewport({ height: 765, top: 28 });
    await until(read, state => state.header && state.composer && state.scroll === 0 && state.pageOverflow <= 1,
      "The header and composer follow changing browser chrome");
    await draft.focus();
    const message = "Run step lengths\nfor this track";
    await draft.fill(message);
    await setViewport(null);
    const initial = await until(read, state => state.header && state.composer && !state.keyboard,
      "The two-line composer settles before the keyboard opens");
    const share = () => divider.evaluate(element => Number(element.getAttribute("aria-valuenow")) /
      Number(element.getAttribute("aria-valuemax")));
    const initialShare = await share();
    await until(() => history.evaluate(element => element.scrollTop), top => top > 0,
      "Conversation has a scroll position to restore");
    await history.evaluate(element => {
      // Mobile WebKit has no Playwright wheel input. Simulate a reader swipe and its scroll.
      element.dispatchEvent(new Event("touchmove", { bubbles: true }));
      element.scrollTop = 24;
    });
    await until(() => history.evaluate(element => element.scrollTop), top => top === 24,
      "The reader scrolls back in conversation history");
    for (let attempt = 0; attempt < 2; attempt++) {
      await setViewport(attempt === 0 ? { height: 420, top: 88 } : { height: 360, top: 0, layoutHeight: 360 });
      await until(read, state => state.header && state.composer && state.results < initial.results &&
        state.keyboard && !state.shortcuts && state.history >= 36 && state.scroll === 0,
      "Keyboard frees space for Chat with either visual-only or layout resizing");
      const layoutWrites = await page.evaluate(async () => {
        const observer = new MutationObserver(records => { writes += records.length; });
        let writes = 0;
        for (const id of ["movement-workspace", "spatchat-workarea"]) {
          observer.observe(document.getElementById(id), { attributes: true, attributeFilter: ["style"] });
        }
        visualViewport.dispatchEvent(new Event("resize"));
        visualViewport.dispatchEvent(new Event("scroll"));
        await new Promise(requestAnimationFrame);
        writes += observer.takeRecords().length;
        observer.disconnect();
        return writes;
      });
      assert.equal(layoutWrites, 0, "Duplicate viewport events leave the workspace and split styles alone");
      assert.equal(await draft.inputValue(), message);
      assert.equal(await mobileView(page, "Files").getAttribute("aria-current"), "page");
      await setViewport(null);
      await until(read, state => state.composer && state.results === initial.results && state.scroll === initial.scroll &&
        !state.keyboard && !state.shortcuts,
        "Closing the keyboard restores the chosen result height and page position");
      assert.equal(await history.evaluate(element => element.scrollTop), 24, "Chat keeps the reader's position");
    }
    await page.setViewportSize({ width: 844, height: 390 });
    await setViewport({ height: 210, top: 60 });
    await until(read, state => state.header && state.composer && state.history >= 36 && state.scroll === 0,
      "Rotation with a short keyboard viewport leaves room for conversation and composer");
    assert.equal(await draft.inputValue(), message);
    await page.getByRole("button", { name: "Send message" }).click();
    await page.locator("#spatchat-chatbot").getByText(/Step-length analysis complete/).waitFor();
    await setViewport(null);
    await page.setViewportSize(orientations.portrait);
    await until(share, value => Math.abs(value - initialShare) < .005, "Restored portrait panel allocation after submission");
    assert((await read()).composer);
    assert.equal(await mobileView(page, "Files").getAttribute("aria-current"), "page");
  } finally {
    await browser.close();
  }
});

test("Compact Files keeps selection, useful labels and long-name previews at larger text sizes", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 320, height: 650 }, isMobile: true, hasTouch: true });
    await openRoom(page);
    await mobileView(page, "Files").click();
    const files = page.locator("#spatchat-files-list");
    const name = "survey-track-with-a-long-field-observation-name-2024-01-01.csv";
    const [chooser] = await Promise.all([
      page.waitForEvent("filechooser"), page.getByRole("button", { name: "Upload movement CSV or text file" }).click(),
    ]);
    await chooser.setFiles({ name, mimeType: "text/csv", buffer: Buffer.from("longitude,latitude\n-122,45\n-121.98,45.01\n") });
    const filename = files.getByText(name, { exact: true }).filter({ visible: true }).first();
    await filename.waitFor();
    await page.evaluate(() => { document.documentElement.style.fontSize = "125%"; });
    const remove = files.locator('th[title="Remove"]').first();
    assert.equal(await remove.locator(".header.text").isVisible(), false, "No truncated Remove heading");
    const selectAll = files.getByRole("checkbox", { name: "Toggle all: Remove" }).first();
    await selectAll.waitFor();
    for (const label of ["File", "Origin"]) {
      const heading = files.locator(`th[title="${label}"] .header.text`).first();
      await heading.waitFor();
      assert(await heading.evaluate(element => element.scrollWidth <= element.clientWidth + 1), `${label} is readable`);
    }
    await filename.click();
    await page.locator("#spatchat-files-preview-table").getByText("longitude", { exact: true }).filter({ visible: true }).first().waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
    await page.setViewportSize({ width: 568, height: 320 });
    const analyze = page.getByRole("button", { name: "Analyze", exact: true });
    await until(() => analyze.evaluate(button => {
      const rect = button.getBoundingClientRect();
      return rect.bottom <= visualViewport.height + 1 &&
        button.contains(document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2));
    }), Boolean, "The composer remains reachable in landscape with larger text");
  } finally {
    await browser.close();
  }
});

test("The unified composer and full-range sheet retain results after clearing Chat", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 320, height: 650 }, hasTouch: true, acceptDownloads: true });
    await openRoom(page);
    const placement = () => page.locator("body").getAttribute("data-movement-chat");
    const draft = page.locator("#spatchat-user-input textarea");
    const history = page.locator("#spatchat-chatbot");
    const results = page.locator("#spatchat-mapcol");
    const divider = page.getByRole("separator");
    const analyze = page.getByRole("button", { name: "Analyze", exact: true });
    const send = page.getByRole("button", { name: "Send message" });
    await until(placement, state => state === "collapsed", "Empty Chat starts collapsed");
    assert.equal(await divider.count(), 0, "Empty Chat reserves no recovery handle");
    await page.locator("#movement-intro").getByRole("button", { name: "Try sample data" }).tap();
    await analyze.waitFor();
    await analyze.tap();
    const commands = page.locator("#spatchat-chips");
    assert(await commands.evaluate(element => element.scrollHeight > element.clientHeight));
    await commands.getByRole("button", { name: "Run movement analysis", exact: true }).tap();
    assert.equal(await draft.inputValue(), "Run movement analysis");
    assert.equal(await history.getByText("Run movement analysis", { exact: true }).count(), 0, "A suggestion only prefills");
    await commands.waitFor({ state: "hidden" });
    await divider.focus();
    await page.keyboard.press("End");
    assert.equal(await placement(), "collapsed");
    await history.waitFor({ state: "hidden" });
    await divider.tap();
    assert.equal(await placement(), "split", "Tapping the recovery grip restores the split");
    await divider.press("End");
    await send.tap();
    await until(placement, state => state === "split", "Submitting reopens Chat for the response");
    await history.getByText(/Step-length analysis complete/).waitFor();
    await page.locator("body[data-movement-download]").waitFor({ state: "attached" });

    const frame = page.frameLocator("#spatchat-map iframe");
    const camera = () => frame.locator(".leaflet-container").evaluate(element => {
      const map = window[element.id];
      const center = map.getCenter();
      return [map.getZoom(), center.lat, center.lng];
    });
    const oldCamera = await camera();
    await frame.getByRole("button", { name: "Zoom in" }).tap();
    const moved = await until(camera, value => value[0] > oldCamera[0], "Map zoom changes");
    await divider.press("Home");
    assert.equal(await placement(), "expanded");
    await mobileView(page, "Map").tap();
    await until(camera, value => value.every((metric, i) => Math.abs(metric - moved[i]) < .001),
      "The map camera is retained after full expansion");

    await mobileView(page, "Plots").tap();
    await page.locator(".spatchat-thumb").first().waitFor();
    const plots = page.locator("#spatchat-plots-pane");
    await plots.evaluate(element => { element.scrollTop = 48; });
    const plotPosition = await plots.evaluate(element => element.scrollTop);
    assert(plotPosition > 0);
    await page.getByRole("button", { name: "Expand chat", exact: true }).tap();
    assert.equal(await placement(), "expanded");
    assert(await results.evaluate(element => element.inert));
    await mobileView(page, "Plots").tap();
    assert.equal(await placement(), "split");
    assert.equal(await plots.evaluate(element => element.scrollTop), plotPosition);

    await mobileView(page, "Files").tap();
    const download = page.locator("#movement-files-results button");
    await download.waitFor();
    const selected = page.locator('#spatchat-files-list .virtual-row input[type="checkbox"]').first();
    await selected.focus();
    await page.keyboard.press("Space");
    assert(await selected.isChecked());
    await mobileView(page, "Plots").tap();
    await mobileView(page, "Files").tap();
    assert(await selected.isChecked(), "Changing tabs preserves selected files");
    await draft.fill("A draft to keep");
    await history.getByRole("button", { name: "Clear", exact: true }).tap();
    await until(placement, state => state === "collapsed", "Clearing the conversation collapses Chat");
    assert.equal(await draft.inputValue(), "A draft to keep");
    await history.waitFor({ state: "hidden" });
    assert.equal(await divider.count(), 0);
    const [archive] = await Promise.all([page.waitForEvent("download"), download.tap()]);
    assert.equal(archive.suggestedFilename(), "spatchat_results.zip");
    await mobileView(page, "Plots").tap();
    await page.locator(".spatchat-thumb").first().waitFor();
    await mobileView(page, "Map").tap();
    await page.locator("#movement-sheet summary").getByText("70 locations · 2 animals").waitFor();
    await page.locator("#movement-sheet summary").tap();
    await page.getByRole("region", { name: "Track details" }).getByText(/Fox-1.*Fox-2/).waitFor();
    for (const viewport of [{ width: 844, height: 390 }, { width: 820, height: 1180 }, orientations.portrait]) {
      await page.setViewportSize(viewport);
      await until(() => draft.boundingBox(), box => box && box.y >= 0 && box.y + box.height <= viewport.height,
        "The collapsed composer remains in the viewport");
      assert.equal(await placement(), "collapsed");
      assert.equal(await draft.inputValue(), "A draft to keep");
    }
  } finally {
    await browser.close();
  }
});

test("Clearing Chat keeps pending coordinate setup recoverable", async () => {
  const browser = await browserType.launch({ executablePath: process.env.BROWSER_PATH });
  try {
    const page = await browser.newPage({ viewport: orientations.portrait });
    await openRoom(page);
    const [chooser] = await Promise.all([
      page.waitForEvent("filechooser"), page.getByRole("button", { name: /Upload movement CSV/ }).click(),
    ]);
    await chooser.setFiles({
      name: "projected-track.csv", mimeType: "text/csv",
      buffer: Buffer.from("longitude,latitude\n500000,4982950\n501000,4983200\n"),
    });
    const settings = page.getByRole("heading", { name: "Coordinate settings", exact: true });
    await settings.waitFor();
    await page.locator("#spatchat-chatbot").getByRole("button", { name: "Clear", exact: true }).click();
    await page.locator('body[data-movement-chat="collapsed"]').waitFor({ state: "attached" });
    await settings.waitFor({ state: "hidden" });
    await page.getByRole("separator").press("Home");
    await settings.waitFor();
    await page.locator("#spatchat-crs textarea").fill("EPSG:32610");
    await page.getByRole("button", { name: "Confirm Coordinate Settings" }).click();
    await page.locator("#spatchat-map [data-track-summary]").waitFor({ state: "attached" });
    await mobileView(page, "Map").click();
    await page.locator("#movement-sheet summary").getByText("2 locations · 1 animal").waitFor();
  } finally {
    await browser.close();
  }
});
