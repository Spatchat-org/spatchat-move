"""Shared controls for the Movement mobile views."""

UPLOAD_ACTIONS = """
<div class="movement-actions" data-movement-controls>
  <button type="button" class="movement-primary" data-action="upload">
    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
         stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 16V3m-5 5 5-5 5 5M4 15v5a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-5"/></svg>
    Upload CSV
  </button>
  <button type="button" class="movement-link" data-action="sample">Try sample data <span aria-hidden="true">→</span></button>
</div>
"""


METHOD_HELP = """
<dialog id="movement-method-help" aria-labelledby="movement-method-title">
  <h2 id="movement-method-title">All methods and parameters</h2>
  <button type="button" data-action="close-methods" autofocus>Close</button>
  <p>Upload a CSV with geographic coordinates, or specify a projected CRS.
    Use an animal ID to separate individuals. Time-based methods require ordered,
    valid timestamps; use one row per fix.</p>
  <dl>
    <dt>MCP · Minimum convex polygon</dt><dd>Coordinates. Try <code>100% MCP</code> or <code>MCP 50,95</code>.</dd>
    <dt>KDE · Kernel density estimate</dt><dd>Coordinates. Try <code>KDE 50,95 bandwidth=140m res=30 kernel=epanechnikov</code>.</dd>
    <dt>AKDE · Autocorrelated KDE</dt><dd>Timestamped fixes. Try <code>AKDE 50,95 model=ou res=50</code>.</dd>
    <dt>LoCoH · Local convex hull</dt><dd>Coordinates. Try <code>LoCoH isopleths=50,95 k=10</code>, or set radius with <code>r=900</code> or adaptive distance with <code>a=350</code>.</dd>
    <dt>dBBMM · Dynamic Brownian bridge</dt><dd>Timestamped fixes. Try <code>dBBMM 50,95 res=75 buf=600 subs=15</code>. Use <code>locerr=30 window=31 margin=11</code> for GPS uncertainty and model settings.</dd>
    <dt>Displacement and cumulative distance</dt><dd>Timestamped fixes. Try <code>Run displacement</code>.</dd>
    <dt>Step length and distribution</dt><dd>Timestamped fixes. Try <code>Run step lengths</code>.</dd>
    <dt>Turning angles</dt><dd>Timestamped fixes. Try <code>Run turning angles</code>.</dd>
    <dt>Autocorrelation</dt><dd>Timestamped fixes. Try <code>Run autocorrelation</code>.</dd>
    <dt>HMM · Behavioral states</dt><dd>Timestamped fixes. Try <code>Behavioral states (HMM) states=3</code>.</dd>
  </dl>
  <p>Ask Chat for method parameters or interpretation. To correct detected metadata,
    enter a request such as <code>ID column is tag_id</code> or <code>Timestamp column is datetime</code>.</p>
</dialog>
"""

SHARE_LINKS = """
<details class="movement-share-menu">
  <summary>Share room</summary>
  <button type="button" data-action="copy-room">Copy room link</button>
  <button type="button" data-action="share" hidden>Share with device</button>
  <a target="_blank" rel="noopener noreferrer" href="https://twitter.com/intent/tweet?url=https%3A%2F%2Fspatchat.org%2Fbrowse%2F%3Froom%3Dmove">Share on X</a>
  <a target="_blank" rel="noopener noreferrer" href="https://www.facebook.com/sharer/sharer.php?u=https%3A%2F%2Fspatchat.org%2Fbrowse%2F%3Froom%3Dmove">Share on Facebook</a>
</details>
"""
