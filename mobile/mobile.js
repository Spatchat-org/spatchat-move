(() => {
  const compact = matchMedia("(max-width: 1024px)");
  const byId = id => document.getElementById(id);
  let shell, tabs, map, handle, sheet;
  let hasTrack = false;
  let view = "Map", followChat = true, hasConversation = false, observedConversation = false;
  let conversationRevision = 0, chatGeneration = 0, helpTrigger;
  const input = () => byId("spatchat-user-input")?.querySelector("textarea, input");
  const analyzeButton = () => byId("movement-analyze")?.querySelector("button");
  const downloadControl = () => byId("spatchat-download");
  const coordinatesPending = () => Boolean(byId("spatchat-coordinates")?.querySelector(".coordinate-heading"));

  function setSuggestions(open, focus = false) {
    const button = analyzeButton();
    if (!button) return;
    button.setAttribute("aria-expanded", String(open));
    document.body.toggleAttribute("data-movement-suggestions", open);
    if (focus) (open ? byId("spatchat-chips").querySelector(".spatchat-chip:not(#spatchat-sample-btn)") : button)?.focus({ preventScroll: true });
  }

  function syncComposer() {
    const field = input();
    if (!field) return;
    const placeholder = compact.matches && hasTrack ? "Ask about your data…" : "Message Spatchat...";
    if (field.placeholder !== placeholder) field.placeholder = placeholder;
    const draft = Boolean(field.value.trim());
    document.body.toggleAttribute("data-movement-draft", draft);
    const send = byId("spatchat-send-btn");
    if (send) send.disabled = !draft;
    if (draft) setSuggestions(false);
  }

  function selectNativeTab(name = view) {
    const panel = shell.querySelector(`nav [data-view="${name}"]`).dataset.panel;
    const tab = tabs.querySelector(`[role="tab"][aria-controls="${panel}"]:not([disabled])`);
    if (tab && tab.getAttribute("aria-selected") !== "true") tab.click();
  }

  function preloadCompactPanes() {
    const panes = [...shell.querySelectorAll("nav [data-panel]")];
    let loading;
    const observer = new MutationObserver(preload);
    function preload() {
      if (!compact.matches) {
        loading = undefined;
        observer.disconnect();
        return;
      }
      if (loading && !byId(loading)) return;
      const next = panes.find(button => !byId(button.dataset.panel));
      if (next) {
        loading = next.dataset.panel;
        selectNativeTab(next.dataset.view);
      } else {
        loading = undefined;
        observer.disconnect();
      }
    }
    function start() {
      if (!compact.matches) return;
      observer.observe(tabs, {childList: true});
      preload();
    }
    start();
    compact.addEventListener("change", () => {
      if (compact.matches) start();
      else {
        loading = undefined;
        observer.disconnect();
        selectNativeTab();
      }
    });
  }

  function setView(next, focus = false) {
    const button = shell.querySelector(`nav [data-view="${next}"]`);
    if (!button) return;
    view = next;
    if (document.body.dataset.movementView !== next) document.body.dataset.movementView = next;
    if (!button.hasAttribute("aria-current")) {
      shell.querySelector("nav [aria-current]")?.removeAttribute("aria-current");
      button.setAttribute("aria-current", "page");
    }
    if (focus) {
      setSuggestions(false);
      sheet?.showResults();
      button.focus({ preventScroll: true });
    }
  }

  function syncSelectedTab() {
    if (compact.matches) return;
    const panel = tabs.querySelector('[role="tab"][aria-selected="true"]')?.getAttribute("aria-controls");
    const button = [...shell.querySelectorAll("nav [data-panel]")].find(button => button.dataset.panel === panel);
    if (button && button.dataset.view !== view) setView(button.dataset.view);
  }

  function updateOnboarding() {
    document.body?.toggleAttribute("data-movement-home", !hasConversation && !hasTrack && !coordinatesPending());
  }

  function updateTrack() {
    const frame = map.querySelector("iframe");
    if (frame) frame.title = "Interactive movement map";
    const summary = map.querySelector("[data-track-summary]");
    hasTrack = Boolean(summary);
    document.body.toggleAttribute("data-movement-download", Boolean(map.querySelector("[data-movement-result]")));
    document.body.toggleAttribute("data-movement-track", hasTrack);
    updateOnboarding();
    const metadata = byId("movement-sheet");
    metadata.querySelector("[data-track-detail]").textContent = summary?.textContent || "";
    metadata.querySelector("[data-track-period]").textContent = summary?.dataset.period || "";
    metadata.querySelector("[data-track-animals]").textContent = summary?.dataset.animals || "Animal identities unavailable";
    syncComposer();
  }

  window.spatchatMovement = {
    begin(text = "") {
      conversationRevision++;
      hasConversation = true;
      updateOnboarding();
      followChat = true;
      setSuggestions(false);
      sheet?.reveal();
      const navigation = text.trim().match(/^(?:(?:please )?(?:show|view|open|display) (?:the )?)?(plots|files)[.! ]*$/i);
      if (compact.matches && navigation) {
        const name = navigation[1].toLowerCase();
        requestAnimationFrame(() => setView(name === "files" ? "Files" : "Plots", true));
      }
    },
    stampChat(history) {
      const dataset = map?.querySelector("[data-movement-dataset]")?.dataset.movementDataset || "none";
      const layout = compact.matches ? "mobile" : "desktop";
      return [{
        role: "system",
        content: [{ type: "text", text: "" }],
        metadata: { title: `movement:${chatGeneration}:${dataset}:${layout}` },
      }, ...(history ?? [])];
    },
    clearChat() {
      chatGeneration++;
      this.resetChat();
    },
    resetChat() {
      conversationRevision++;
      document.body.removeAttribute("data-movement-unread");
      hasConversation = false;
      observedConversation = false;
      updateOnboarding();
      sheet?.collapse();
    },
    conversationChanged(messages) {
      const initial = "Upload a CSV with coordinates or try the sample data.";
      const meaningfulPart = part => {
        if (typeof part === "string") return Boolean(part.trim()) && part.trim() !== initial;
        if (part?.type === "text") return meaningfulPart(part.text);
        return Boolean(part);
      };
      const meaningful = Array.isArray(messages) && messages.some(message => {
        const content = message?.content;
        return Array.isArray(content) ? content.some(meaningfulPart) : meaningfulPart(content);
      });
      if (observedConversation && !meaningful) this.resetChat();
      if (meaningful && document.body.dataset.movementChat === "collapsed") {
        document.body.setAttribute("data-movement-unread", "");
      }
      observedConversation = meaningful;
      if (meaningful && !hasConversation) {
        hasConversation = true;
        updateOnboarding();
        sheet?.refresh();
      }
    },
    prefill(text) {
      if (!compact.matches) return false;
      const field = input();
      if (!field) return false;
      field.value = text;
      field.dispatchEvent(new Event("input", { bubbles: true }));
      field.focus({ preventScroll: true });
      return true;
    },
  };

  function click(event) {
    const exportLink = event.target.closest('#spatchat-chatbot a[href^="#movement-archive-"]');
    if (exportLink) {
      event.preventDefault();
      setView("Files", true);
      const request = byId("movement-archive-request")?.querySelector("textarea, input");
      if (request) {
        request.value = exportLink.getAttribute("href").slice("#movement-archive-".length);
        request.dispatchEvent(new Event("input", { bubbles: true }));
        byId("movement-archive-resolve")?.click();
      }
      byId("movement-archive-status")?.scrollIntoView({ block: "nearest" });
      return;
    }
    const helpAction = event.target.closest('button[data-action="methods"],button[data-action="close-methods"]');
    if (helpAction) {
      const dialog = byId("movement-method-help");
      if (helpAction.dataset.action === "methods") {
        helpTrigger = helpAction;
        dialog?.showModal();
      } else dialog?.close();
      return;
    }
    const copy = event.target.closest('button[data-action="copy-room"]');
    if (copy) {
      const url = "https://spatchat.org/browse/?room=move";
      const fallback = () => window.prompt("Copy the room link", url);
      if (navigator.clipboard?.writeText) navigator.clipboard.writeText(url).then(() => {
        copy.textContent = "Link copied";
      }, fallback);
      else fallback();
      return;
    }
    if (!event.target.closest("#movement-composer")) setSuggestions(false);
    const button = event.target.closest("button[data-view], button[data-action]");
    if (!compact.matches || !button?.closest("[data-movement-controls]")) return;
    if (button.dataset.view) {
      setView(button.dataset.view, true);
      return;
    }

    switch (button.dataset.action) {
      case "analyze": {
        const open = button.getAttribute("aria-expanded") !== "true";
        setSuggestions(open, open);
        break;
      }
      case "sheet":
        sheet.toggle();
        break;
      case "download":
        downloadControl()?.click();
        break;
      case "theme":
        window.spatchatToggleTheme();
        break;
      case "share": {
        const url = "https://spatchat.org/browse/?room=move";
        if (navigator.share) navigator.share({ url }).catch(() => {});
        else window.prompt("Copy the room link", url);
        break;
      }
      case "upload":
        byId("spatchat-file-input").click();
        break;
      case "sample":
        byId("spatchat-sample-btn").click();
        break;
    }
    const menu = button.closest(".movement-menu")?.parentElement;
    if (menu) {
      menu.open = false;
      menu.querySelector("summary").focus();
    }
  }

  function setupChat() {
    const chat = byId("spatchat-chatbot");
    byId("movement-method-help")?.addEventListener("close", () => {
      if (helpTrigger?.isConnected) helpTrigger.focus();
    });
    const history = () => chat.querySelector(".bubble-wrap");
    let previousTop = 0, previousRange = 0;
    byId("spatchat-status").setAttribute("role", "status");
    byId("spatchat-send-btn").setAttribute("aria-label", "Send message");
    const composer = byId("movement-composer");
    composer.addEventListener("input", syncComposer);
    composer.addEventListener("focusin", event => {
      if (event.target === input()) setSuggestions(false);
    });
    composer.addEventListener("keydown", event => {
      if (event.key === "Escape" && document.body.hasAttribute("data-movement-suggestions")) {
        event.preventDefault();
        setSuggestions(false, true);
      }
    });
    composer.addEventListener("focusout", event => {
      if (event.relatedTarget && !composer.contains(event.relatedTarget)) setSuggestions(false);
    });
    const progress = byId("spatchat-status");
    function syncProgress() {
      document.body.toggleAttribute("data-movement-working", Boolean(progress?.textContent.trim()));
    }
    new MutationObserver(syncProgress).observe(progress, { childList: true, subtree: true, characterData: true });
    syncComposer();
    compact.addEventListener("change", syncComposer);
    function readingHistory(event) {
      if (history()?.contains(event.target) && (event.type === "touchmove" || event.deltaY < 0)) followChat = false;
    }
    chat.addEventListener("wheel", readingHistory, { passive: true });
    chat.addEventListener("touchmove", readingHistory, { passive: true });
    chat.addEventListener("scroll", event => {
      if (event.target !== history()) return;
      const { scrollHeight, scrollTop, clientHeight } = event.target;
      const range = scrollHeight - clientHeight;
      const nearEnd = range - scrollTop < 32;
      // Resizing or appending a reply can change both the scroll range and the queued scroll position.
      if (nearEnd || (range === previousRange && scrollTop < previousTop)) followChat = nearEnd;
      previousTop = scrollTop;
      previousRange = range;
    }, true);
    let frame;
    new MutationObserver(() => {
      if (!compact.matches || !followChat || frame) return;
      frame = requestAnimationFrame(() => {
        frame = null;
        const scroller = history();
        if (followChat && scroller) {
          scroller.scrollTop = scroller.scrollHeight;
          previousTop = scroller.scrollTop;
          previousRange = scroller.scrollHeight - scroller.clientHeight;
        }
      });
    }).observe(chat, { subtree: true, childList: true, characterData: true });
  }

  function setupPanelOrder(sidebar, results, splitter) {
    const workarea = sidebar.parentElement;
    function reorder() {
      const before = compact.matches ? splitter : results;
      if (sidebar.nextElementSibling === before) return;
      // Move only Chat so the results iframe keeps its camera and map state.
      if (typeof workarea.moveBefore === "function") {
        workarea.moveBefore(sidebar, before);
        return;
      }
      const active = document.activeElement;
      workarea.insertBefore(sidebar, before);
      if (sidebar.contains(active) && document.activeElement !== active) {
        active.focus({ preventScroll: true });
      }
    }
    compact.addEventListener("change", reorder);
    reorder();
  }

  function setupDivider() {
    const workarea = byId("spatchat-workarea");
    const workspace = byId("movement-workspace");
    const separator = byId("movement-resize");
    const results = byId("spatchat-mapcol");
    const sidebar = byId("spatchat-sidebar");
    const composer = byId("movement-composer");
    const toggle = byId("movement-sheet-action").querySelector("button");
    const viewport = window.visualViewport;
    const embedded = window.self !== window.top;
    const meta = document.querySelector('meta[name="viewport"]');
    const originalMeta = meta?.content;
    const history = () => byId("spatchat-chatbot").querySelector(".bubble-wrap");
    const isEditing = element => element?.matches("#spatchat-sidebar :is(textarea, input:not([type=file]))") ?? false;
    const split = .54;
    let preferred = 1, previousResults = 1, preferredSplit = split;
    let limits, drag, dragFrame, resizeFrame, settleTimer;
    let keyboard = false, restingViewport, readingPosition;

    function applyHeight() {
      if (!limits) return;
      const { available, divider, composerHeight, minimumResults } = limits;
      const showDivider = hasConversation || coordinatesPending() || preferred < 1;
      const budget = Math.max(0, available - (showDivider ? divider : 0));
      const max = Math.max(0, budget - composerHeight);
      let top = Math.round(max * preferred);
      if (keyboard && hasConversation) {
        const keyboardMax = budget - Math.max(144, composerHeight + 64);
        top = keyboardMax < minimumResults ? 0 : Math.min(top, keyboardMax);
      }
      const placement = top === 0 ? "expanded" : top === max ? "collapsed" : "split";
      if (top === limits.top && max === limits.max && budget === limits.budget && showDivider === limits.showDivider) return;
      limits.top = top;
      limits.max = max;
      limits.budget = budget;
      limits.showDivider = showDivider;
      document.body.dataset.movementChat = placement;
      if (placement !== "collapsed") document.body.removeAttribute("data-movement-unread");
      document.body.toggleAttribute("data-movement-no-divider", !showDivider);
      document.body.toggleAttribute("data-movement-results-hidden", placement === "expanded");
      results.inert = placement === "expanded";
      if (top > 0) workarea.style.setProperty("--movement-results-preserved", `${top}px`);
      workarea.style.setProperty("--movement-results-height", `${top}px`);
      workarea.style.setProperty("--movement-chat-height", `${budget - top}px`);
      handle.setAttribute("aria-valuemax", max);
      handle.setAttribute("aria-valuenow", top);
      handle.setAttribute("aria-valuetext", placement === "split" ? `${top} pixels for results` : `Chat ${placement}`);
      toggle.setAttribute("aria-label", placement === "expanded" ? "Collapse chat" : "Expand chat");
      toggle.firstElementChild.textContent = placement === "expanded" ? "⌄" : "⌃";
    }

    function place(value) {
      if (value === 0 && preferred > 0 && !drag && limits?.top >= limits.minimumResults) previousResults = preferred;
      preferred = Math.max(0, Math.min(1, value));
      if (!drag && preferred > 0 && preferred < 1) preferredSplit = preferred;
      applyHeight();
    }

    function moveTo(height, snap = false) {
      if (!limits.max) return;
      const { max, minimumResults } = limits;
      const value = snap && height < Math.min(minimumResults, max / 2) ? 0 :
        snap && max - height < 28 ? 1 :
        snap && Math.abs(height - max * split) < 20 ? split : height / max;
      place(value);
    }

    function size() {
      resizeFrame = null;
      const body = document.body;
      const standalone = compact.matches && !embedded;
      body.toggleAttribute("data-movement-standalone", standalone);
      if (!embedded && meta) {
        const content = standalone ? `${originalMeta}, viewport-fit=cover` : originalMeta;
        if (meta.content !== content) meta.content = content;
      }
      if (!compact.matches) {
        for (const state of ["short", "keyboard", "results-hidden", "chat", "no-divider"]) body.removeAttribute(`data-movement-${state}`);
        results.inert = false;
        keyboard = false;
        restingViewport = readingPosition = undefined;
        limits = undefined;
        return;
      }
      // Leave the layout in place during pinch zoom. Safari owns the magnified viewport.
      if (standalone && viewport?.scale > 1.01) return;
      const height = Math.round(viewport?.height || window.innerHeight);
      const short = height < 550;
      let restorePosition;
      if (standalone) {
        const editing = isEditing(document.activeElement);
        const width = document.documentElement.clientWidth;
        const restingHeight = restingViewport?.width === width ? restingViewport.height : 0;
        const referenceHeight = Math.max(window.innerHeight, document.documentElement.clientHeight, restingHeight);
        const keyboardOpen = (keyboard || editing) && referenceHeight - height > 85;
        if (keyboardOpen && !keyboard) {
          const scroller = history();
          if (scroller) {
            readingPosition = {
              top: scroller.scrollTop,
              atEnd: scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop < 32,
              revision: conversationRevision,
            };
          }
        }
        if (!keyboardOpen && keyboard) {
          restorePosition = readingPosition;
          readingPosition = undefined;
        }
        keyboard = keyboardOpen;
        if (!keyboard && !editing) restingViewport = { width, height };
        for (const [property, value] of [
          ["--movement-viewport-height", `${height}px`],
          ["--movement-viewport-top", `${Math.round(viewport?.offsetTop ?? 0)}px`],
        ]) {
          if (workspace.style.getPropertyValue(property) !== value) workspace.style.setProperty(property, value);
        }
      }
      body.toggleAttribute("data-movement-short", short);
      body.toggleAttribute("data-movement-keyboard", keyboard);
      // Cap the natural content-sized layout at the frame's current viewport.
      const naturalBudget = Math.min(820, Math.max(620, workarea.clientWidth + 340)) - shell.offsetHeight - 37;
      const frameBudget = height - Math.ceil(workarea.getBoundingClientRect().top + window.scrollY);
      const available = embedded ? Math.max(0, Math.min(naturalBudget, frameBudget)) : workarea.clientHeight;
      const divider = parseFloat(getComputedStyle(separator).getPropertyValue("--movement-divider-size"));
      const chatStyle = getComputedStyle(sidebar);
      const composerHeight = Math.ceil(composer.getBoundingClientRect().height +
        parseFloat(chatStyle.paddingTop) + parseFloat(chatStyle.paddingBottom));
      const minimumResults = short ? 160 : 180;
      limits = { ...limits, available, divider, composerHeight, minimumResults };
      applyHeight();
      if (restorePosition?.revision === conversationRevision) {
        const scroller = history();
        if (scroller) scroller.scrollTop = restorePosition.atEnd ? scroller.scrollHeight : restorePosition.top;
      }
    }

    function measureBeforeInput() {
      if (resizeFrame != null) cancelAnimationFrame(resizeFrame);
      size();
    }

    handle.addEventListener("keydown", event => {
      if (!["ArrowUp", "ArrowDown", "Home", "End", "Enter", " "].includes(event.key)) return;
      measureBeforeInput();
      if (!limits) return;
      const { top, max, minimumResults } = limits;
      const next = { ArrowUp: top <= minimumResults ? 0 : top - 24,
        ArrowDown: top === 0 ? minimumResults : top + 24,
        Home: 0, End: max, Enter: max * preferredSplit, " ": max * preferredSplit }[event.key];
      event.preventDefault();
      moveTo(next);
    });
    handle.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      measureBeforeInput();
      if (!limits || keyboard) return;
      drag = { y: event.clientY, height: limits.top, previous: preferred };
      handle.setPointerCapture(event.pointerId);
    });
    handle.addEventListener("pointermove", event => {
      if (!drag) return;
      drag.next = drag.height + event.clientY - drag.y;
      if (!dragFrame) dragFrame = requestAnimationFrame(() => {
        dragFrame = null;
        if (drag) moveTo(drag.next);
      });
    });
    function finishDrag() {
      if (!drag) return;
      const { height, next, previous } = drag;
      drag = undefined;
      cancelAnimationFrame(dragFrame);
      dragFrame = null;
      if (next === undefined || Math.abs(next - height) < 5) place(previous === 1 ? preferredSplit : previous === 0 ? preferredSplit : 1);
      else {
        moveTo(next, true);
        if (preferred === 0 && previous > 0) previousResults = previous;
      }
    }
    handle.addEventListener("pointerup", finishDrag);
    handle.addEventListener("lostpointercapture", finishDrag);
    handle.addEventListener("pointercancel", () => {
      if (!drag) return;
      const { previous } = drag;
      drag = undefined;
      cancelAnimationFrame(dragFrame);
      dragFrame = null;
      place(previous);
    });
    function resize() {
      if (!resizeFrame) resizeFrame = requestAnimationFrame(size);
    }
    window.addEventListener("resize", resize);
    compact.addEventListener("change", resize);
    new ResizeObserver(resize).observe(composer);
    if (!embedded) {
      viewport?.addEventListener("resize", resize);
      viewport?.addEventListener("scroll", resize);
      // Safari can publish the new viewport after focus and the keyboard animation settle.
      function settleAfterFocus(event) {
        if (!compact.matches || !isEditing(event.target)) return;
        resize();
        clearTimeout(settleTimer);
        settleTimer = setTimeout(resize, 400);
      }
      workspace.addEventListener("focusin", settleAfterFocus);
      workspace.addEventListener("focusout", settleAfterFocus);
    }
    size();
    return {
      reveal() { if (preferred === 1) place(Math.min(preferredSplit, .7)); else applyHeight(); },
      collapse() { place(1); },
      showResults() { if (preferred === 0) place(previousResults); },
      toggle() { measureBeforeInput(); place(preferred === 0 ? 1 : 0); },
      refresh: resize,
    };
  }

  function mount() {
    shell = byId("movement-shell");
    tabs = byId("spatchat-tabs");
    map = byId("spatchat-map");
    handle = byId("movement-resize-handle");
    const sidebar = byId("spatchat-sidebar");
    const results = byId("spatchat-mapcol");
    const splitter = byId("spatchat-splitter");
    if (!shell?.querySelector("nav") || !tabs || !map || !handle || !sidebar || !results || !splitter) return false;
    const nativeShare = shell.querySelector('button[data-action="share"]');
    if (nativeShare && navigator.share) nativeShare.hidden = false;
    updateOnboarding();
    setView(view);
    syncSelectedTab();
    setupPanelOrder(sidebar, results, splitter);
    sheet = setupDivider();
    setupChat();
    updateTrack();
    document.addEventListener("click", click);
    new MutationObserver(updateTrack).observe(map, {
      subtree: true, childList: true, characterData: true,
      attributes: true, attributeFilter: ["data-name", "data-period", "data-animals"],
    });
    const navigation = byId("movement-navigation");
    new MutationObserver(() => {
      const requested = navigation.querySelector("[data-requested-view]")?.dataset.requestedView;
      if (compact.matches && requested) setView(requested, true);
    }).observe(navigation, { childList: true, subtree: true });
    // Gradio 6.13 mounts inactive panes on its first native selection.
    // Warm them while the compact CSS keeps the user's visible pane in place.
    preloadCompactPanes();
    const tabList = tabs.querySelector('[role="tablist"]') || tabs.querySelector(".tab-wrapper");
    if (tabList) new MutationObserver(syncSelectedTab).observe(tabList, {
      subtree: true, childList: true, attributes: true, attributeFilter: ["aria-selected"],
    });
    return true;
  }

  if (!mount()) {
    const observer = new MutationObserver(() => {
      if (mount()) observer.disconnect();
    });
    observer.observe(document.documentElement, { subtree: true, childList: true });
  }
})();
