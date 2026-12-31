---
title: Spatchat Move
emoji: 🏢
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.13.0
app_file: app.py
pinned: false
license: mit
short_description: Animal Movement & Home Range Analysis
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Movement mobile review

This source copy is awaiting independent review. The comparison baseline is the
approved `fix/movement-responsive` worktree at
`193c778143dc52b62c231b1ff849381bd13fd0c7`, including its modified
`app.py` and `map_utils.py` and untracked `tests/layers_resize.test.cjs`.
[Open the interactive comparison gallery](../comparison/index.html).
[Download the review patch against the approved baseline](../comparison/redesign.diff).

### Mobile workspace

Map, Plots, and Files share the upper panel. Chat, the active-track summary,
upload, and the composer remain below it as users change tabs. Compact
onboarding offers **Upload CSV** and **Try sample data**. The raspberry palette
and light and dark themes are retained. Desktop keeps its existing sidebar,
results tabs, and divider.

Drag the mobile divider, or focus it and use Up and Down to resize the panels.
Home and End set the smallest and largest results panes. Standalone mobile uses
the available visual viewport when it changes. Embedded rooms use fixed sizing
inputs so the child cannot feed the host's reported height back into itself.

Fit track fits valid points with padding and uses the shortest covering
longitude interval, including across the date line. While the camera is following a fit, resizing the map keeps the whole track in view.
Wrapped longitudes apply
only to Leaflet display coordinates. Zoom limits leave room for data that
cannot fit inside one fully covered screen. The correction also keeps landscape
Layers inside the map, separates Files fullscreen from the room chrome, and
moves focus to the analysis controls when a user opens Chat from a result.

### Initial split verification and test commands

With the dependencies in `requirements.txt` installed, start the room on
localhost. Run both browser variants with Playwright and a local Leaflet
distribution. Point `JQUERY_PATH` at a local copy of jQuery so offline
tests exercise Folium popups and vector layers. Set `BROWSER_PATH` if an
installed browser is needed.

```sh
GRADIO_SERVER_NAME=127.0.0.1 PORT=7860 python app.py
SPATCHAT_SKIP_LAUNCH=1 python -m pytest -q
export LEAFLET_DIR=/path/to/leaflet/dist JQUERY_PATH=/path/to/jquery.min.js
BROWSER=chromium node --test tests/layers_resize.test.cjs
BROWSER=webkit node --test tests/layers_resize.test.cjs
```

The verification run passed 23 Python tests and 12 browser tests in each of
Chromium and WebKit. The browser fixtures cover nearby, wide, global, and date-line tracks
(including +180° and −180°), the Layers dock in landscape and after desktop
restoration, both Files fullscreen views, contextual keyboard focus, divider
dragging and keyboard bounds, draft and conversation continuity, rotation,
short viewports, and a local content-sized host across all three results
tabs with Chat visible.

An axe smoke check of the local mobile views reported zero violations under the
selected WCAG A/AA rules. This was a scoped automated check. Screenshot sessions used actual Esri and OpenStreetMap tiles and ran a local
100% MCP and step-length analysis. The result archives were checked against
a 24-fix fixture and the first redesign's export. The ZIP members held the
same input and settings, 23 step lengths, and a WGS84 MCP polygon with an
area of about 2.206693 km².

The review used emulation on local Chromium and WebKit. Physical phones,
deployed host and authentication flows, live inference, CartoDB and
OpenTopoMap delivery, and numerical validation of other estimators are
outside this pass. Web Mercator basemaps clip latitudes above about 85.05°
in either hemisphere. Source coordinates and exports keep their original
values. A WebKit ResizeObserver warning was observed during the Files
screenshot flow. Independent review is required before integration.

### Production-quality pass

1. **Baseline.** Replayed the incoming split-layout patch against the approved
   dirty worktree. Before this pass the source differed from the replay only
   in the in-progress scale CSS and its new test. Used Python 3.12.16, Gradio
   6.13.0, Folium 0.16.0, Leaflet 1.9.3 and the local Playwright build
   1.59.0-alpha-1774912654000. The replay passed 23 Python and 12 WebKit tests.
   A Chromium sweep passed 11 of 12 and reported a localhost navigation
   interruption during the Files test. Its targeted retry timed out waiting
   for navigation. The previous implementation run had passed all 12.
2. **Maps.** Leaflet still calculates both scales. The mobile rendering uses
   12px labels with a contrasting halo and thin rules whose widths follow
   Leaflet's calculation. Controls initialize before remote tiles finish.
   With blocked tiles the map offers another basemap and remains interactive.
   Real Esri, OpenStreetMap and OpenTopoMap tiles loaded in local Chromium.
   Blank kept both scales and cleared the fallback notice. The fit fixtures
   include single and coincident fixes, multiple animals, high latitudes,
   global and date-line tracks, and the original −122°/80° repro at 45°N.
   The new scale test failed on the old font size as expected.
3. **Split workspace and Chat.** Upload and analysis leave the user's results
   tab selected. The chat scroller follows replies while the reader is near
   the end and leaves earlier history reachable. Embedded sizing uses the
   room width plus content budgets, independent of the iframe's current
   height. Corrected a stale track summary seen after a second upload from
   Plots. Gradio can update the same summary node in place, so the observer
   now detects changes to its label, date and count.
4. **Plots and Files.** Plot dialogs restore focus to the opening preview after
   closing. Files wraps long names, keeps full tables available in fullscreen,
   and keeps all file operations in the existing Gradio handlers. The overlay
   and dialog were checked with keyboard navigation.
5. **Science and security.** The approved and revised rooms both downloaded a
   result archive for the same 24-fix synthetic track. All 11 decompressed
   members matched byte for byte, including input data, settings, scripts,
   the 23-step table and the 2.206693 km² MCP polygon. ZIP container timestamps
   can differ. Projected conversion now reports invalid WGS84 results before
   saving them, and converter errors are rendered as escaped text. Source
   inspection covered escaped file summaries, per-session file state and
   root checks for download and removal. Provider requests are limited to
   the existing integrations.
6. **Maintainability.** Responsive divider dragging now reuses the measured
   panel budget and batches updates by animation frame. The Leaflet layer
   dock uses the known map identifier and initializes once the iframe DOM is
   ready. Removed the polling loop and two delayed size invalidations.
   Stable component identifiers, explicit view state, a keyboard-operable
   separator and an iframe-local map controller are reusable patterns for
   other rooms. Those rooms were outside this pass.
   Five fresh 390px Chromium pages with remote assets blocked measured median
   navigation-to-divider times of 347ms before and 235ms after. The median
   Map-to-Plots interaction was 49ms before and 47ms after. These local
   timings are descriptive. A burst of 50 synthesized pointer moves caused
   50 synchronous header measurements before and zero after. Event dispatch
   fell from about 28ms to 0.2ms, excluding the batched frame's render work.
7. **Final verification.** All 23 Python tests and all 18 browser tests in
   each of Chromium and WebKit passed. The gallery has 149 captures and
   its filters and keyboard dismissal passed in both browsers. The viewport captures cover 320, 360, 390, 412 and
   430px phones, 768 and 1024px tablets, 1440 and 1600px desktop, and short
   landscape with the divider moved. Browser checks include a simulated
   short keyboard viewport, a local content-sized host and a mocked
   Account destination. Tests confirmed Plot focus restoration, two
   uploads, isolated removal of an earlier file, session separation,
   literal tag-like animal IDs, and EPSG:32631 conversion. Missing and
   out-of-domain projected fixes were rejected. Files shows a bounded
   preview of the first 200 rows while retaining the original CSV.
   The short-landscape sample fit now has one initial camera owner and
   defers fitting until an in-flight zoom ends. A regression covers all 70
   sample fixes after rotating and expanding Chat.

The gallery carries the previous comparison screenshots forward. Final
browser runs used offline routes for repeatability, while the gallery and
provider smoke checks allowed only the required tile providers. WebKit
also emitted a ResizeObserver notification under the Files screenshot
workflow. The scale test was slower in the final WebKit run. Offline tile
recovery was tested with Leaflet assets available locally. Physical-device
keyboard and safe-area behavior, production
embedding and authentication, live inference, CartoDB tile delivery, and
numerical parity for estimators beyond the exported fixture still need
verification where relevant. This pass awaits independent review.

### Corrections after independent review

The starting point was the independently reviewed 149-capture source and
patch. The approved responsive worktree at `193c778` is still the comparison
baseline, including its uncommitted changes.

| Finding | Reproduced before correction | Verification |
| --- | --- | --- |
| Geographic rendering | The mixed-extent fixture drew the Atlantic track across 265° while all fixes were visible. | The track and its MCP each span 95° in the visible world copies. The 0.6° date-line MCP remains local. A synthetic GeoJSON polygon retained its hole and original coordinates. A raster crossing the seam followed its source layer's visibility toggle. |
| Responsive state | After an upload and analysis on desktop, entering compact mode hid Chat, showed onboarding and reset Files to Map. | Files and Plots selections follow the same session across both layouts. History, the draft, the dataset and the generated plot survive. A new session shows onboarding. |
| Camera | Zoom In moved from 13.75 to 14.75, then resizing reset it to 13.75. | The camera retains intentional zoom and pan after divider changes, rotation and both breakpoint transitions. The tests exercise a touch-activated zoom button, a synthesized pinch and Leaflet keyboard pan. Fit track resumes fitting, and the compact bounds return independently of the fit. |
| Short screen | Expanded Layers covered the scale, the landscape composer was below the fold, and Tab moved through Chat before the results and divider. | Scale and Layers remain separate. The composer and its buttons stay clear of scrollable Chat content. Tests cover 390 × 430, 844 × 390 and a reduced 390 × 330 viewport, plus results → divider → Chat keyboard order. |

The Leaflet renderer selects contiguous display copies for paths, polygon
rings and rasters. Source coordinates, estimators and the export writers
retain their original data. The known date-line limitation for unsplit
exported polygons in planar consumers still applies.

The WebKit gallery workflow still emitted an undelivered ResizeObserver
notification. Browser instrumentation observed the warning in the outer
Gradio room with recent callbacks from the virtual table header and
viewport observers. The shared Gradio size binding also appeared around
room setup. The Leaflet observer runs inside the map frame. These traces
localize the warning without identifying the exact triggering callback.
Files, fullscreen and the content-sized host completed with stable sizing.
The scale test now waits for observable Leaflet dimensions. In the previous
independent WebKit run, two iframe animation-frame waits consumed about
60 of the test's 62.7 seconds. The shortened test times measure harness
execution and do not establish browser paint or device interaction latency.

The final matrix passed 23 Python tests, 22 Chromium tests and 22 WebKit
tests. The scale case took 4.6 seconds in Chromium and 4.1 seconds in WebKit
in those full runs. The gallery has 157 captures, with the mixed extent,
desktop transition, short Layers and landscape composer added in both
browsers. The final 24-fix export matched all 11 decompressed members from
the approved room byte for byte. The calculation check matched 23 UTM step
lengths and a 2.206693068 km² MCP hull.

The local verification scope also includes repeated uploads, separate
sessions, literal CSV metadata, root-scoped removal, invalid projected
coordinates, bounded file previews and the mocked Account destination.
Physical-device keyboard and safe-area behavior, the deployed embed and
authentication, live inference, CartoDB delivery and broader numerical
parity remain for separate verification. The corrected patch is ready for
fresh independent review.

### Targeted follow-up on the track summary and focus order

- At 390 × 430, load the sample, press Home on the divider and expand the
  track summary. The short layout keeps the results height available to
  the map and puts the details in a separately scrollable region. Tab
  reaches the region, and End scrolls it. The test also checks scale
  clearance with Layers open, zoom activation and access to the composer.
- At 1440 × 900 with Files selected, Tab from Share enters Chat. On
  compact screens, native focus moves from results to the divider to Chat.
  The room reorders the existing Chat panel when the breakpoint changes.
  The results iframe stays in place, and the draft retains both its value
  and focus during the transition.

Both targeted tests failed before correction in Chromium and WebKit. The
short-screen test reproduced the loss of map height. The keyboard test
landed in results after Share. The full rerun passed 23 Python tests,
24 Chromium tests and 24 WebKit tests. All 11 archive members matched the
approved baseline export byte for byte for the same 24-fix MCP and step
length fixture. The comparison gallery now has 161 captures, including
the expanded summary and desktop Chat focus in both engines.

The WebKit Files capture again reported the intermittent ResizeObserver
notification documented above. In the repeated capture, desktop Files
fullscreen stayed at 900 px in both engines. The exact triggering
callback remains open. Physical-device and deployed-host limitations
still apply. This follow-up awaits targeted independent review.

### Short-map scale and attribution clearance

At 390 × 430, load the sample, put the divider at Home, expand Track
summary, select OpenStreetMap, and zoom to level 11. Before this change,
attribution obscured the end of the 3 mi rule even though its calculated
width was correct. The new regression failed on that overlap in both
Chromium and WebKit.

When the map is at most 160 px tall, the left margin, Leaflet’s 100 px
maximum scale width and an 8 px gap have their own space beside the
attribution. Credits can wrap, and the scrollable Layers dock ends above
the measured attribution height. The existing resize observer updates
that clearance as basemaps and panel sizes change. Leaflet still
calculates the distances and rule widths.

The full rerun passed 23 Python, 25 Chromium and 25 WebKit tests. The new
test checks both rules and the credits for OpenStreetMap, CartoDB
Positron, Topographic, Satellite and Blank. It also checks clearance
with Layers open, at both divider limits and after shrinking the
viewport to 320 × 430. The 24-fix scientific export retained all 11
decompressed archive members byte for byte, including 23 recomputed
steps and the 2.206693068 km² MCP.

### Independent approval

The scale and attribution correction is approved for the reviewed patch
against the approved dirty `193c778` worktree. The reviewed
`comparison/redesign.diff` has SHA-256
`c432d64c994968974db5a317388f5fe979af5631bd1a9422af9bce9ce6a8c42d`.
Independent replay reproduced the reviewed source before this approval
record was added.

All 73 checks passed independently. The new regression detected the
pre-fix clipping in Chromium and WebKit. Tests covered all five
basemaps, expanded Layers, and panel resizing. At 390 × 430 with
OpenStreetMap and zoom 11, the 5 km and 3 mi rules measured 86 px and
83 px, matching an independent distance calculation. Both browsers'
exports matched all 11 approved archive members byte for byte.

A supplemental WebKit file-selection probe found an intermittent
pointer miss on both versions. Keyboard selection and removal worked.
Physical-device touch, text scaling and safe areas, live tile delivery,
production embedding, and authentication remain to be verified.

### iPhone Safari follow-up

The iPhone screenshots showed the room header under browser chrome, an
expanded analysis panel clipping the composer, and Safari panning past
the header and conversation when the keyboard opened. Mobile WebKit
reproduced the layout failures on the approved build. In a 390 × 765
viewport, the expanded Chat panel ended at y=766 and the composer at
y=870. With a simulated 420 px viewport at y=88, the header still began
at y=0.

Standalone compact Movement now anchors the workspace to
`VisualViewport` and applies Safari safe-area insets to its edges.
The keyboard can temporarily give Chat more space without overwriting
the chosen split or active tab. Conversation and analysis shortcuts
scroll independently, with a bounded Chat content area for especially
short screens. The composer remains outside that area. The citation is
available under Room options on mobile and in the desktop footer.
The Map alone shows the track summary. Plots links directly to analysis
shortcuts. The compact Files table has a checkbox column with accessible
labels and retains the native preview and fullscreen interactions.

The shorter divider briefly exposed an attribution clearance failure
just above the map's short-canvas breakpoint. The existing attribution
width reservation now applies throughout the compact map. Leaflet still
computes both scale lengths from the map camera. The hosted iframe
continues to size its panels from its width.

The final run passed 23 Python, 28 Chromium and 28 WebKit checks. The
three new browser cases failed against the approved app in both engines.
They cover expanded shortcut and Chat scrolling, browser chrome offsets,
repeated simulated keyboard opening and closing, retained split and
scroll position, multiline submission, rotation, and the Files list at
125% root text size. The existing suite also covers mixed extents and
Fit track, scale lengths and attribution for all five basemaps,
content-sized iframes, Files fullscreen and desktop focus order.

In the corrected WebKit probe, the 420 px visual viewport at y=88
contained the header starting at y=88 and the composer ending at y=503,
5 px above the simulated keyboard boundary. A separate Chromium trace
identified a queued Chat scroll event that ran after the scroll range
changed. Scroll-follow now accounts for that range change. The repeated
upload and analysis test passed three additional Chromium runs.

The synthetic 24-fix export matched all 11 decompressed members from
the approved responsive baseline, including the recomputed 23 steps,
valid WGS84 MCP and 2.206693068 km² area. One WebKit probe logged the
previously observed ResizeObserver warning. The repeat probes and
host sizing tests showed no sustained growth. The browser checks
simulate viewport metrics and text sizing. Native Safari chrome, actual
keyboard and safe-area insets, device text scaling and production
embedding still require device or production verification.

### Second iPhone Safari check

The four follow-up photos show Movement on the private Wi-Fi URL with
Safari's toolbar visible. The fourth shows Files selected and the
Download results control partly obscured above the composer. The
photos capture the keyboard-closed layout. They provide no measurements
of the keyboard animation or open viewport.

The standalone mobile workspace tracks the visual viewport's height
and offset. It retains a keyboard-closed height for the current width
so Chat can also respond if the layout and visual viewports shrink
together. A bounded follow-up measurement handles viewport updates that
arrive after focus. Unchanged measurements do not rewrite workspace or
split styles. Hosted frames retain the width-based sizing budget.
[VisualViewport reference](https://developer.mozilla.org/en-US/docs/Web/API/VisualViewport)
[WebKit report on delayed viewport updates](https://bugs.webkit.org/show_bug.cgi?id=265578)

The keyboard temporarily gives Chat priority over results and tucks
away the analysis and download controls. Closing it restores the
chosen split, active tab, reader position and disclosure state.
The Download results control shares a row with the analysis toggle
when the keyboard is closed.

The final run passed 23 Python, 28 Chromium and 28 WebKit checks.
The expanded-shortcuts keyboard case and the clipped-download case
failed against the previous Wi-Fi build in WebKit. The revised cases
verify both viewport resize models, repeat open and close, nonzero Chat
scroll restoration, rotation, multiline submission and unchanged
styles on duplicate viewport events. The hosted iframe sizing
regression passed in both engines. All 11 decompressed scientific
export members matched the approved responsive baseline.

The keyboard tests simulate viewport measurements in Chromium and
WebKit. Native keyboard behavior on the iPhone and production embedding
remain unverified for this revision.

### Unified mobile composer and Chat sheet

The previous Map analysis action and Chat analysis toggle opened the
same shortcuts. The mobile composer now offers Analyze when a mapped
dataset is available and the draft is empty. Choosing a suggestion
fills the draft for review. Typing first exposes Send. Upload still
uses the native CSV control and the desktop shortcuts retain their
existing submission behavior.

The same Chat sheet serves Map, Plots and Files. End collapses it to
the composer, Home expands Chat, and Enter restores a split. Arrow
keys resize the sheet. The grip also supports a tap and a continuous
drag with endpoint snapping. An expanded Chat keeps the results
mounted and inert. Selecting a result tab restores access to that
panel, and the keyboard can temporarily reclaim space without
overwriting the user's split. Native Chat clear changes conversation
visibility independently of the dataset, analysis, files and draft.
A pending coordinate form keeps its recovery grip after clearing.

Map metadata opens within the compact track row, leaving the map
canvas, controls, scale and attribution clear. Files exposes the
existing results archive, and a completed analysis links to that
control. Desktop retains its original Download results button.

The [before-and-after gallery](../comparison/chat-sheet.html)
shows all three sheet positions across Map, Plots and Files, plus
the Analyze menu. Both builds use the same synthetic sample in
390 × 844 WebKit, with Blank selected in the Map captures. The
previous build's images use its nearest available divider limits.

The starting source passed 23 Python and 28 browser checks in each
engine. The review build covers 23 Python, 30 Chromium and 30 WebKit
checks. New cases cover the three sheet positions, discarded
conversation with retained draft and results, suggestion prefill,
preview scroll, file selection, camera retention and recovery of
projected coordinate setup. The local content-sized host settles at
the same height in all three positions. Keyboard viewport changes,
rotation and multiline submission are exercised in browser simulation.

The Files download matched all 11 decompressed members of the approved
24-fix archive. The local checks also exercised a long filename,
literal metadata for 14 animals, isolated sessions, removal of an
earlier synthetic file and known projected coordinates. Native iPhone
keyboard, touch interaction and production embedding remain for
independent verification.

### Dataset and result ownership

The isolated remediation candidate stages uploads before activation and retains
older datasets and completed runs in Files. Choose a previously uploaded CSV,
preview its raw or standardized values, and use **Make active** to restore its
map, plots and current archive. The current download includes cumulative
results after multiple analyses. An earlier Chat reply links to its own
immutable run. The combined archive records which run supplied each result
and includes its available individual archives. Each raw file revision has
its own Files row and standardized schema. Clearing Chat discards obsolete
transcript updates while keeping the dataset, draft and saved results.

To recreate scientific results, extract an archive and use its
`reproducible_scripts/requirements.txt` and runner. Run `reproduce.py` for
an individual run or `reproduce_cumulative.py` to replay the combined
publication. Both accept an empty output directory. They use the same
estimators and projected raster exporters as the application.

Use **All methods and parameters** in Room options or Analyze for examples and
data requirements. Desktop plot enlargement offers **Beside map** for a
movable, resizable figure. Share lists the original destinations and a
copy-link action.

[Remediation and verification](../comparison/remediation.md) ·
[Historical feature parity](../comparison/feature-parity.md) ·
[Visual comparison](../comparison/chat-sheet.html#remediation)
