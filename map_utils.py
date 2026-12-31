# map_utils.py
import folium
import numpy as np
from branca.element import MacroElement, Template


def _add_layer_control_style_patch(m):
    root = m.get_root()
    if getattr(root, "_spatchat_layer_control_style_patch_added", False):
        return
    setattr(root, "_spatchat_layer_control_style_patch_added", True)
    patch = MacroElement()
    patch.map_name = m.get_name()
    patch._template = Template("""
    {% macro html(this, kwargs) %}
    <style>
      .leaflet-control-layers,
      .leaflet-control-layers.spatchat-draggable-control {
        background: rgba(30, 30, 30, 0.9) !important;
        color: #f5f5f5 !important;
        border-radius: 8px !important;
        border: none !important;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.35) !important;
      }
      .leaflet-control-layers-toggle {
        background-color: transparent !important;
        border-radius: 8px !important;
        filter: invert(1) brightness(1.25);
      }
      .leaflet-control-layers-expanded {
        padding: 0 !important;
        background: transparent !important;
      }
      .leaflet-control-layers-list,
      .leaflet-control-layers form,
      .leaflet-control-layers .leaflet-control-layers-base,
      .leaflet-control-layers .leaflet-control-layers-overlays,
      .leaflet-control-layers .leaflet-control-layers-separator {
        background: transparent !important;
        color: inherit !important;
        border-color: rgba(255, 255, 255, 0.08) !important;
      }
      .leaflet-control-layers label {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 7px 10px;
        margin: 0;
        color: #f5f5f5 !important;
        font-size: 12px;
        line-height: 1.3;
      }
      .leaflet-control-layers label:hover {
        background: rgba(255, 255, 255, 0.05);
      }
      .leaflet-control-layers input[type="checkbox"],
      .leaflet-control-layers input[type="radio"] {
        accent-color: #8ec5ff;
      }
      .leaflet-control-layers .leaflet-control-layers-separator {
        margin: 0;
      }
      .leaflet-control-layers,
      .leaflet-control-layers .leaflet-control-layers-list {
        scrollbar-color: rgba(255, 255, 255, 0.18) rgba(255, 255, 255, 0.06);
        scrollbar-width: thin;
      }
      .leaflet-control-layers::-webkit-scrollbar,
      .leaflet-control-layers .leaflet-control-layers-list::-webkit-scrollbar {
        width: 10px;
        height: 10px;
      }
      .leaflet-control-layers::-webkit-scrollbar-track,
      .leaflet-control-layers .leaflet-control-layers-list::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.06);
      }
      .leaflet-control-layers::-webkit-scrollbar-thumb,
      .leaflet-control-layers .leaflet-control-layers-list::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.18);
        border-radius: 999px;
      }
      .leaflet-control-layers::-webkit-scrollbar-thumb:hover,
      .leaflet-control-layers .leaflet-control-layers-list::-webkit-scrollbar-thumb:hover {
        background: rgba(255, 255, 255, 0.26);
      }
      .leaflet-control-layers.spatchat-draggable-control {
        z-index: 9998 !important;
        width: 280px;
        min-width: 220px;
        max-width: calc(100% - 28px);
        min-height: 120px;
        max-height: calc(100% - 28px);
        display: flex;
        flex-direction: column;
        overflow: hidden;
      }
      .leaflet-control-layers.spatchat-draggable-control .leaflet-control-layers-list {
        flex: 1 1 auto;
        min-height: 0;
        overflow: auto;
      }
      .spatchat-layer-control-handle {
        padding: 8px 10px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.02em;
        cursor: move;
        user-select: none;
        background: rgba(255, 255, 255, 0.08);
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
      }
      .spatchat-layer-control-tools {
        display: flex;
        padding: 8px 10px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        background: rgba(255, 255, 255, 0.04);
      }
      .spatchat-layer-control-btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        appearance: none;
        border: 1px solid rgba(255, 255, 255, 0.18);
        background: rgba(24, 24, 24, 0.92) !important;
        color: #ffffff !important;
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 11px;
        font-weight: 600;
        line-height: 1.2;
        cursor: pointer;
      }
      .spatchat-layer-control-btn:hover {
        background: rgba(48, 48, 48, 0.98) !important;
      }
      .spatchat-dock-resize {
        position: absolute;
        right: 0;
        bottom: 0;
        width: 18px;
        height: 18px;
        cursor: nwse-resize;
        z-index: 10000;
        user-select: none;
      }
      .spatchat-dock-resize::before {
        content: "";
        position: absolute;
        right: 4px;
        bottom: 4px;
        width: 10px;
        height: 10px;
        border-right: 2px solid rgba(255, 255, 255, 0.65);
        border-bottom: 2px solid rgba(255, 255, 255, 0.65);
        border-bottom-right-radius: 2px;
      }
    </style>
    <script>
    (function() {
      function enableDrag(container, handle, mapContainer) {
        if (!container || !handle || !mapContainer || handle.dataset.spatchatDragBound === '1') return;
        handle.dataset.spatchatDragBound = '1';
        handle.addEventListener('mousedown', function(event) {
          if (event.button !== 0) return;
          event.preventDefault();
          event.stopPropagation();

          var mapRect = mapContainer.getBoundingClientRect();
          var rect = container.getBoundingClientRect();
          if (container.parentElement !== mapContainer) mapContainer.appendChild(container);
          container.style.position = 'absolute';
          container.style.left = (rect.left - mapRect.left) + 'px';
          container.style.top = (rect.top - mapRect.top) + 'px';
          container.style.right = 'auto';
          container.style.bottom = 'auto';

          var startX = event.clientX;
          var startY = event.clientY;
          var startLeft = rect.left - mapRect.left;
          var startTop = rect.top - mapRect.top;

          function onMove(moveEvent) {
            var nextLeft = startLeft + (moveEvent.clientX - startX);
            var nextTop = startTop + (moveEvent.clientY - startY);
            var maxLeft = Math.max(0, mapContainer.clientWidth - container.offsetWidth);
            var maxTop = Math.max(0, mapContainer.clientHeight - container.offsetHeight);
            container.style.left = Math.max(0, Math.min(nextLeft, maxLeft)) + 'px';
            container.style.top = Math.max(0, Math.min(nextTop, maxTop)) + 'px';
          }

          function onUp() {
            document.removeEventListener('mousemove', onMove);
            document.removeEventListener('mouseup', onUp);
          }

          document.addEventListener('mousemove', onMove);
          document.addEventListener('mouseup', onUp);
        });
      }

      function enableResize(container, handle, mapContainer, options) {
        if (!container || !handle || !mapContainer || handle.dataset.spatchatResizeBound === '1') return;
        handle.dataset.spatchatResizeBound = '1';
        var minWidth = (options && options.minWidth) || 220;
        var minHeight = (options && options.minHeight) || 120;
        handle.addEventListener('mousedown', function(event) {
          if (event.button !== 0) return;
          event.preventDefault();
          event.stopPropagation();

          var mapRect = mapContainer.getBoundingClientRect();
          var rect = container.getBoundingClientRect();
          if (container.parentElement !== mapContainer) mapContainer.appendChild(container);
          container.style.position = 'absolute';
          container.style.left = (rect.left - mapRect.left) + 'px';
          container.style.top = (rect.top - mapRect.top) + 'px';

          var startX = event.clientX;
          var startY = event.clientY;
          var startWidth = rect.width;
          var startHeight = rect.height;
          var startLeft = rect.left - mapRect.left;
          var startTop = rect.top - mapRect.top;

          function onMove(moveEvent) {
            var maxWidth = Math.max(minWidth, mapContainer.clientWidth - startLeft);
            var maxHeight = Math.max(minHeight, mapContainer.clientHeight - startTop);
            var nextWidth = Math.max(minWidth, Math.min(startWidth + (moveEvent.clientX - startX), maxWidth));
            var nextHeight = Math.max(minHeight, Math.min(startHeight + (moveEvent.clientY - startY), maxHeight));
            container.style.width = Math.round(nextWidth) + 'px';
            container.style.height = Math.round(nextHeight) + 'px';
            container.style.maxWidth = 'none';
            container.style.maxHeight = 'none';
          }

          function onUp() {
            document.removeEventListener('mousemove', onMove);
            document.removeEventListener('mouseup', onUp);
          }

          document.addEventListener('mousemove', onMove);
          document.addEventListener('mouseup', onUp);
        });
      }

      function initLayerControlDrag(map) {
        var mapContainer = map && map.getContainer ? map.getContainer() : null;
        if (!mapContainer) return false;
        var layerControl = mapContainer.querySelector('.leaflet-control-layers') || document.querySelector('.leaflet-control-layers');
        if (!layerControl) return false;
        layerControl.classList.add('spatchat-draggable-control');
        if (!layerControl.style.width) layerControl.style.width = '280px';

        var handle = layerControl.querySelector('.spatchat-layer-control-handle');
        if (!handle) {
          handle = document.createElement('div');
          handle.className = 'spatchat-layer-control-handle';
          handle.textContent = 'Layers';
          layerControl.insertBefore(handle, layerControl.firstChild);
        }

        var overlaysList = layerControl.querySelector('.leaflet-control-layers-overlays');
        var overlayInputs = Array.from(layerControl.querySelectorAll('.leaflet-control-layers-overlays input[type="checkbox"]'));
        var tools = layerControl.querySelector('.spatchat-layer-control-tools');
        if (!overlayInputs.length) {
          if (tools) tools.remove();
        } else if (!tools) {
          tools = document.createElement('div');
          tools.className = 'spatchat-layer-control-tools';
          var toggleBtn = document.createElement('button');
          toggleBtn.type = 'button';
          toggleBtn.className = 'spatchat-layer-control-btn';
          toggleBtn.textContent = 'All layers on/off';
          toggleBtn.addEventListener('click', function(event) {
            event.preventDefault();
            event.stopPropagation();
            var inputs = Array.from(layerControl.querySelectorAll('.leaflet-control-layers-overlays input[type="checkbox"]'));
            var anyUnchecked = inputs.some(function(input) { return !input.checked; });
            inputs.forEach(function(input) {
              if (!!input.checked !== anyUnchecked) input.click();
            });
          });
          tools.appendChild(toggleBtn);
          if (overlaysList) overlaysList.insertAdjacentElement('beforebegin', tools);
        }

        var resize = layerControl.querySelector('.spatchat-dock-resize');
        if (!resize) {
          resize = document.createElement('div');
          resize.className = 'spatchat-dock-resize';
          resize.title = 'Resize layers dock';
          layerControl.appendChild(resize);
        }

        enableDrag(layerControl, handle, mapContainer);
        enableResize(layerControl, resize, mapContainer, { minWidth: 220, minHeight: 120 });
        return true;
      }

      document.addEventListener("DOMContentLoaded", () => {
        const map = window["{{ this.map_name }}"];
        if (map) initLayerControlDrag(map);
      }, { once: true });
    })();
    </script>
    {% endmacro %}
    """)
    root.add_child(patch)


def apply_map_control_patches(m):
    _add_layer_control_style_patch(m)
    # The observer below also handles Leaflet in a hidden Gradio tab.
    m.options["trackResize"] = False
    # Both the empty map and the separate preview/results renderer use this iframe hook.
    mobile = MacroElement()
    mobile.map_name = m.get_name()
    mobile._template = Template("""
    {% macro html(this, kwargs) %}
    <style>
      .spatchat-layers-toggle, .movement-fit { display: none; }
      .movement-compact .movement-fit, .movement-compact .spatchat-layers-toggle {
        display: block; min-height: 44px; border: 0; border-radius: 12px;
        padding: 0 12px; background: #fff; color: #17212b; font: 650 14px system-ui; white-space: nowrap;
        box-shadow: 0 2px 8px #0003; cursor: pointer;
      }
      .movement-compact .leaflet-control-layers.leaflet-control {
        display: flex; flex-direction: column; position: absolute;
        inset: 10px 10px auto auto !important;
        margin: 0; padding: 0; width: min(260px, 100vw - 132px) !important;
        height: auto !important; min-width: 0; min-height: 0; max-width: none;
        max-height: calc(100dvh - 20px - var(--movement-attribution-height, 0px)) !important; overflow: hidden;
      }
      .movement-compact .leaflet-control-layers:has(.spatchat-layers-toggle[aria-expanded="false"]) {
        width: 80px !important;
      }
      .movement-compact .spatchat-layers-toggle {
        flex: none; width: 100%; color: #fff; background: #24262b; box-shadow: none;
      }
      .movement-compact .spatchat-layers-toggle[aria-expanded="false"] ~ .leaflet-control-layers-list,
      .movement-compact :is(.spatchat-layer-control-handle, .spatchat-dock-resize) { display: none; }
      .movement-compact .leaflet-control-layers-list { overflow: auto; overscroll-behavior: contain; }
      .movement-compact .leaflet-control-layers :is(label, button, .spatchat-animal-header) { min-height: 44px; }
      .movement-compact .leaflet-bar { border: 0; border-radius: 12px; overflow: hidden; }
      .movement-compact .leaflet-bar a { width: 44px; height: 44px; line-height: 44px; color: #17212b; }
      .movement-compact .leaflet-bar a.leaflet-disabled { color: #6d7680; }
      .movement-tile-status { display: none; }
      .movement-compact .movement-tile-status:not([hidden]) {
        display: block; position: absolute; left: 50%; top: 10px; transform: translateX(-50%);
        z-index: 600; max-width: 48%; padding: 5px 8px; border-radius: 8px;
        color: #fff; background: #24262b; font: 600 12px/1.3 system-ui; pointer-events: none;
      }
      .movement-compact .leaflet-bottom.leaflet-left { block-size: 100%; }
      .movement-compact .leaflet-control-scale {
        --movement-scale-inset: 24px;
        position: absolute; inset-inline-start: 12px;
        inset-block-end: clamp(0px, 100% - 38px, var(--movement-scale-inset));
        margin: 0; pointer-events: none;
        filter: drop-shadow(0 0 1px #111) drop-shadow(0 1px 1px #111);
      }
      .movement-compact .leaflet-control-scale .leaflet-control-scale-line {
        position: relative; margin: 0; padding: 0 0 5px;
        border: 0; background: transparent; color: #fff;
        font: 600 12px/14px system-ui, sans-serif; text-shadow: none;
      }
      /* Span the exact width Leaflet writes for each distance. */
      .movement-compact .leaflet-control-scale-line::after {
        content: ""; position: absolute; inset: auto 0 1px; height: 4px;
        box-sizing: border-box; border: 1px solid currentColor; border-top: 0;
      }
      /* Allow for the scale's 12px offset, its 100px maximum width and 8px of clearance. */
      .movement-compact .leaflet-control-attribution {
        box-sizing: border-box; max-inline-size: calc(100vw - 120px);
        overflow-wrap: anywhere; text-align: right;
      }
      @media (max-height: 224px) {
        .movement-compact .leaflet-control-zoom { display: flex; margin-top: 6px; }
        .movement-compact .leaflet-control-zoom-in { border-bottom: 0; border-right: 1px solid #ccc; }
        .movement-compact .leaflet-top .movement-fit { position: absolute; top: 6px; left: 108px; margin: 0; }
        .movement-compact .leaflet-control-layers.leaflet-control {
          inset: 6px 10px auto auto !important;
          max-height: calc(100dvh - 10px - var(--movement-attribution-height, 0px)) !important;
        }
        .movement-compact .leaflet-control-scale { --movement-scale-inset: 17px; }
        .movement-compact .leaflet-control-attribution { font-size: 12px; }
      }
      @media (max-height: 120px) {
        .movement-compact .leaflet-control-scale { --movement-scale-inset: 7px; }
      }
      @media (max-height: 224px) and (max-width: 480px) {
        .movement-compact:has(.spatchat-layers-toggle[aria-expanded="true"]) .movement-fit { visibility: hidden; }
      }
      .movement-compact :is(button, a, input):focus-visible { outline: 2px solid #fa6a98; outline-offset: -3px; }
    </style>
    <script>
    document.addEventListener("DOMContentLoaded", function() {
      const map = window["{{ this.map_name }}"];
      if (map) {
        // Read the room viewport without giving the parent a reference to this map document.
        const compact = { get matches() {
          try { return window.parent.innerWidth <= 1024; }
          catch { return window.innerWidth <= 1024; }
        } };
        const bounds = map.options.spatchatTrackBounds && L.latLngBounds(map.options.spatchatTrackBounds);
        const shifted = map.options.spatchatWrapTrack;
        const meridian = shifted ? bounds.getCenter().lng : 0;
        const world = L.latLngBounds([-85.05112878, meridian - 180], [85.05112878, meridian + 180]);
        const previousMin = map.getMinZoom();
        const previousSnap = map.options.zoomSnap;
        const previousViscosity = map.options.maxBoundsViscosity;
        const tiles = new Map();
        let followFit = true;
        let pendingFit = false;
        let lastSize;
        let lastCompact;
        let resizeTask;
        let waitingForMotion = false;
        const container = map.getContainer();
        const tileStatus = L.DomUtil.create("div", "movement-tile-status", container);
        tileStatus.setAttribute("role", "status");
        tileStatus.textContent = "Basemap unavailable. Try another in Layers.";
        tileStatus.hidden = true;
        const watchedTiles = new WeakSet();
        function watchTiles(layer) {
          if (!(layer instanceof L.TileLayer)) return;
          tileStatus.hidden = true;
          if (watchedTiles.has(layer)) return;
          watchedTiles.add(layer);
          let failed = false;
          let loaded = false;
          layer.on("loading", () => { failed = loaded = false; });
          layer.on("tileerror", () => { failed = true; });
          layer.on("tileload", () => { loaded = true; });
          layer.on("load", () => {
            if (map.hasLayer(layer)) tileStatus.hidden = loaded || !failed;
          });
        }
        map.eachLayer(watchTiles);
        map.on("layeradd", event => watchTiles(event.layer));

        const keepManualView = () => {
          followFit = false;
          pendingFit = false;
        };
        map.on("dragstart boxzoomstart", keepManualView);
        container.addEventListener("wheel", keepManualView, { passive: true, capture: true });
        container.addEventListener("dblclick", keepManualView, true);
        container.addEventListener("touchstart", event => {
          if (event.touches.length > 1) keepManualView();
        }, { passive: true, capture: true });
        container.addEventListener("click", event => {
          if (event.target.closest(".leaflet-control-zoom")) keepManualView();
        }, true);
        container.addEventListener("keydown", event => {
          if (event.target === container && (event.key.startsWith("Arrow") || ["+", "-", "="].includes(event.key))) {
            keepManualView();
          }
        }, true);

        // Render connected geometries in each visible world copy. Wrapping
        // vertices independently can send a line or polygon across the globe.
        // Only Leaflet display coordinates are changed.
        if (bounds) {
          const translated = new WeakSet();
          const wrap = (lng, center = meridian) => L.Util.wrapNum(lng, [center - 180, center + 180], true);
          const offset = (p, delta) => L.latLng(p.lat, p.lng + delta, p.alt);
          const flat = values => !Array.isArray(values[0]);
          function unwrap(line, center) {
            return line.map(p => {
              const lng = wrap(p.lng, center);
              center = lng;
              return L.latLng(p.lat, lng, p.alt);
            });
          }
          function copies(west, east) {
            const first = Math.ceil((world.getWest() - east) / 360);
            const last = Math.floor((world.getEast() - west) / 360);
            return Array.from({length: last - first + 1}, (_, i) => 360 * (i + first));
          }
          function copyShape(rings) {
            if (!rings[0]?.length) return [];
            const outer = unwrap(rings[0], meridian);
            const {west, east} = outer.reduce(({west, east}, p) =>
              ({west: Math.min(west, p.lng), east: Math.max(east, p.lng)}),
              {west: Infinity, east: -Infinity});
            const holes = rings.slice(1).map(ring => unwrap(ring, (west + east) / 2));
            return copies(west, east).map(delta =>
              [outer, ...holes].map(ring => ring.map(p => offset(p, delta))));
          }
          function translatePath(layer) {
            const coordinates = layer.getLatLngs();
            if (layer instanceof L.Polygon) {
              const polygons = flat(coordinates[0] || []) ? [coordinates] : coordinates;
              layer.setLatLngs(polygons.flatMap(copyShape));
            } else {
              const lines = flat(coordinates) ? [coordinates] : coordinates;
              layer.setLatLngs(lines.flatMap(line => copyShape([line]).map(([copy]) => copy)));
            }
          }
          function translateImage(layer) {
            const extent = layer.getBounds();
            const mid = extent.getCenter().lng;
            const offsetToWorld = wrap(mid) - mid;
            const west = extent.getWest() + offsetToWorld;
            const east = extent.getEast() + offsetToWorld;
            const at = delta => [[extent.getSouth(), west + delta], [extent.getNorth(), east + delta]];
            layer.setBounds(at(0));
            const adjacent = copies(west, east).filter(delta => delta !== 0);
            if (!adjacent.length) return;
            // Keep raster copies tied to their original overlay toggle.
            const images = adjacent.map(delta => L.imageOverlay(layer.getElement().src, at(delta), layer.options));
            const show = () => images.forEach(image => image.addTo(map));
            layer.on("add", show);
            layer.on("remove", () => images.forEach(image => image.remove()));
            images.forEach(image => translated.add(image));
            show();
          }
          function translate(layer) {
            if (translated.has(layer)) return;
            translated.add(layer);
            if (layer instanceof L.Polyline) translatePath(layer);
            else if (layer instanceof L.ImageOverlay) translateImage(layer);
            else if (shifted && (layer instanceof L.Marker || layer instanceof L.CircleMarker)) {
              const p = layer.getLatLng();
              layer.setLatLng(L.latLng(p.lat, wrap(p.lng), p.alt));
            }
          }
          map.eachLayer(translate);
          map.on("layeradd", event => translate(event.layer));
        }

        function constrainTiles(layer) {
          if (!(layer instanceof L.TileLayer)) return;
          if (!tiles.has(layer)) {
            tiles.set(layer, { noWrap: layer.options.noWrap, minZoom: layer.options.minZoom,
              minNativeZoom: layer.options.minNativeZoom });
          }
          const original = tiles.get(layer);
          const next = compact.matches ? { noWrap: !shifted, minZoom: -2, minNativeZoom: 0 } : original;
          if (Object.keys(next).every(key => layer.options[key] === next[key])) return;
          Object.assign(layer.options, next);
          // Leaflet caches its wrapping range when a tile layer is added.
          // A newly added grid already has native wrapping state. Recalculate it on reset.
          if (map.hasLayer(layer)) layer.getEvents().viewreset.call(layer);
        }
        if (bounds) map.on("layeradd", event => constrainTiles(event.layer));

        function fitOptions() {
          const size = map.getSize();
          return {
            paddingTopLeft: L.point(24, Math.min(100, Math.round(size.y / 3))),
            paddingBottomRight: L.point(24, 28),
            maxZoom: 18,
            animate: false,
          };
        }
        function constrainViewport() {
          const zoom = map.getZoom();
          if (!compact.matches) {
            map.setMaxBounds(null);
            map.setMinZoom(Math.min(previousMin, zoom));
            return;
          }
          const coverZoom = map.getBoundsZoom(world, true);
          if (!bounds) {
            map.setMinZoom(Math.max(previousMin, coverZoom));
            map.setMaxBounds(world);
            return;
          }
          // A larger viewport can show beyond one world copy at the current
          // zoom. Preserve the camera and constrain panning when it fits.
          map.setMinZoom(Math.max(-2, Math.min(coverZoom, zoom)));
          const worldPixels = L.bounds(map.project(world.getNorthWest()), map.project(world.getSouthEast()));
          map.setMaxBounds(worldPixels.contains(map.getPixelBounds()) ? world : null);
        }

        function sizeMap() {
          const size = L.point(container.clientWidth, container.clientHeight);
          if (!size.x || !size.y) return;
          const resized = !lastSize?.equals(size);
          const compactNow = compact.matches;
          const layoutChanged = lastCompact !== compactNow;
          if (!resized && !layoutChanged && !pendingFit) return;
          // Let Leaflet finish the user's camera movement before changing the viewport.
          if (map.getPane("mapPane").matches(".leaflet-zoom-anim, .leaflet-pan-anim")) {
            if (!waitingForMotion) {
              waitingForMotion = true;
              map.once("moveend", () => {
                waitingForMotion = false;
                sizeMap();
              });
            }
            return;
          }
          lastSize = size;
          lastCompact = compactNow;
          if (layoutChanged) {
            map.options.zoomSnap = compactNow ? 0.25 : previousSnap;
            map.options.maxBoundsViscosity = compactNow ? 1 : previousViscosity;
            if (bounds) map.eachLayer(constrainTiles);
          }
          if (resized) map.invalidateSize({ animate: false, debounceMoveend: true });
          if (compactNow && bounds && followFit) {
            map.stop();
            map.setMaxBounds(null);
            map.setMinZoom(-2);
            map.fitBounds(bounds, fitOptions());
          }
          pendingFit = false;
          constrainViewport();
        }

        const fit = bounds && L.control({position: "topleft"});
        if (fit) {
          fit.onAdd = () => {
            const button = L.DomUtil.create("button", "movement-fit");
            button.type = "button";
            button.textContent = "Fit track";
            L.DomEvent.disableClickPropagation(button);
            button.onclick = () => {
              pendingFit = followFit = true;
              sizeMap();
            };
            return button;
          };
        }
        let fitMounted = false;
        const attribution = container.querySelector(".leaflet-control-attribution");
        function setLayout() {
          document.documentElement.classList.toggle("movement-compact", compact.matches);
          if (fit && fitMounted !== compact.matches) {
            fitMounted = compact.matches;
            if (fitMounted) fit.addTo(map);
            else fit.remove();
          }
          if (attribution) {
            const height = `${attribution.offsetHeight}px`;
            if (container.style.getPropertyValue("--movement-attribution-height") !== height) {
              container.style.setProperty("--movement-attribution-height", height);
            }
          }
          sizeMap();
        }
        function scheduleLayout() {
          if (resizeTask !== undefined) return;
          resizeTask = requestAnimationFrame(() => {
            resizeTask = undefined;
            setLayout();
          });
        }
        const resize = new ResizeObserver(scheduleLayout);
        resize.observe(container);
        if (attribution) resize.observe(attribution);
        window.addEventListener("resize", setLayout);
        window.addEventListener("pagehide", () => {
          resize.disconnect();
          cancelAnimationFrame(resizeTask);
          window.removeEventListener("resize", setLayout);
        }, { once: true });
        // A single initial camera owner avoids a Folium zoom racing the mobile fit.
        if (bounds && !compact.matches) map.fitBounds(bounds, { animate: false });
        setLayout();
      }
      const layers = document.querySelector(".leaflet-control-layers");
      if (!layers) return;
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "spatchat-layers-toggle";
      toggle.textContent = "Layers";
      toggle.setAttribute("aria-expanded", "false");
      toggle.onclick = function() {
        const open = toggle.getAttribute("aria-expanded") === "true";
        toggle.setAttribute("aria-expanded", String(!open));
        toggle.textContent = open ? "Layers" : "Close layers";
      };
      layers.prepend(toggle);
    });
    </script>
    {% endmacro %}
    """)
    m.get_root().add_child(mobile)


def render_empty_map():
    m = folium.Map(location=[20, 0], zoom_start=2, control_scale=True, tiles=None)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)
    folium.TileLayer("CartoDB positron", name="CartoDB Positron", attr="CartoDB", show=False).add_to(m)
    folium.TileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", attr="OpenTopoMap", name="Topographic", show=False).add_to(m)
    from map_layers import BLANK_TILE
    folium.TileLayer(tiles=BLANK_TILE, attr=" ", name="Blank", show=False).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
        show=True,
    ).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    apply_map_control_patches(m)
    hint = """
    <div class="spatchat-map-empty-hint">
      <div class="spatchat-map-empty-hint-card">
        <div class="spatchat-map-empty-hint-icon">📍</div>
        <div>Use the + beside the chat message box to upload a CSV, or drop it here.</div>
        <div class="spatchat-map-empty-hint-sub">Coordinates required &middot; timestamps and animal IDs optional</div>
      </div>
    </div>
    """
    return hint + m._repr_html_()


def fit_map_to_bounds(m, df):
    """Fit valid fixes on the shortest longitude interval, including at the date line."""
    coordinates = df[["latitude", "longitude"]].to_numpy(dtype=float)
    valid = (np.isfinite(coordinates).all(axis=1)
             & (np.abs(coordinates[:, 0]) <= 90)
             & (np.abs(coordinates[:, 1]) <= 180))
    if not valid.any():
        return m
    lat, lon = coordinates[valid].T
    longitudes = np.unique(lon)
    # The shortest covering interval is what remains after cutting the largest gap.
    # Prefer the ordinary WGS84 range when equal gaps allow either representation.
    gaps = np.diff(longitudes, append=longitudes[0] + 360)
    west, east = longitudes[0], longitudes[-1]
    gap = int(np.argmax(gaps))
    wraps = bool(gaps[gap] > gaps[-1])
    if wraps:
        west, east = longitudes[gap + 1], longitudes[gap] + 360
    m.options["spatchatWrapTrack"] = wraps
    bounds = [[float(lat.min()), float(west)], [float(lat.max()), float(east)]]
    m.options["spatchatTrackBounds"] = bounds
    return m
