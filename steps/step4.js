// Step 4 — Multi-head attention.
//
// Step 3 built exactly one attention computation: one set of Query/Key/Value
// weight matrices, one attention pattern. This step runs several of those
// in parallel ("heads"), each with its own weight matrices and a smaller
// slice of the vector to work with, then combines what they each found.

function buildVocab(corpus) {
  const chars = Array.from(new Set(corpus)).sort();
  const charToId = new Map(chars.map((ch, i) => [ch, i]));
  return { chars, charToId };
}

function display(ch) {
  if (ch === " ") return "␣";
  if (ch === "\n") return "↵";
  return ch;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function hashRandom(id, dim) {
  const x = Math.sin(id * 12.9898 + dim * 78.233) * 43758.5453;
  return 2 * (x - Math.floor(x)) - 1;
}

function tokenEmbedding(id, size) {
  return Array.from({ length: size }, (_, dim) => hashRandom(id, dim));
}

function positionalEncoding(pos, size) {
  return Array.from({ length: size }, (_, k) => {
    const i = Math.floor(k / 2);
    const freq = 1 / Math.pow(10000, (2 * i) / size);
    return k % 2 === 0 ? Math.sin(pos * freq) : Math.cos(pos * freq);
  });
}

function combinedVector(ch, pos, charToId, size) {
  const emb = tokenEmbedding(charToId.get(ch), size);
  const pe = positionalEncoding(pos, size);
  return emb.map((v, k) => v + pe[k]);
}

// Same "stand-in for a learned weight matrix" as Step 3: deterministic, so
// stable across renders, with no learned structure (untrained model).
function hash3(a, b, c) {
  const x = Math.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453;
  return 2 * (x - Math.floor(x)) - 1;
}

function project(vec, matId, outSize) {
  return Array.from({ length: outSize }, (_, j) => {
    let sum = 0;
    for (let i = 0; i < vec.length; i++) sum += vec[i] * hash3(matId, i, j);
    return sum / Math.sqrt(vec.length);
  });
}

function dot(a, b) {
  return a.reduce((s, v, i) => s + v * b[i], 0);
}

function softmaxRow(row) {
  const finite = row.filter(Number.isFinite);
  const max = finite.length ? Math.max(...finite) : 0;
  const exps = row.map((x) => (Number.isFinite(x) ? Math.exp(x - max) : 0));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => (sum > 0 ? e / sum : 0));
}

function divisors(n) {
  const out = [];
  for (let d = 1; d <= n; d++) if (n % d === 0) out.push(d);
  return out;
}

// One head's worth of attention: identical recipe to Step 3, just scoped to
// headDim-sized vectors and its own weight matrices (matId offset by head).
function computeHeadAttention(vectors, head, headDim, causal) {
  const qId = head * 10 + 1, kId = head * 10 + 2, vId = head * 10 + 3;
  const Q = vectors.map((v) => project(v, qId, headDim));
  const K = vectors.map((v) => project(v, kId, headDim));
  const V = vectors.map((v) => project(v, vId, headDim));
  const n = vectors.length;

  const masked = Q.map((_, i) => K.map((_, j) => causal && j > i));
  const scores = Q.map((q, i) => K.map((k, j) => (masked[i][j] ? -Infinity : dot(q, k) / Math.sqrt(headDim))));
  const weights = scores.map((row) => softmaxRow(row));
  const output = weights.map((wRow) => {
    const out = new Array(headDim).fill(0);
    for (let j = 0; j < n; j++) for (let k = 0; k < headDim; k++) out[k] += wRow[j] * V[j][k];
    return out;
  });

  return { weights, output, masked };
}

function isDark() {
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function divergingColor(value, domainMax) {
  const dark = isDark();
  const cool = dark ? [0x39, 0x87, 0xe5] : [0x2a, 0x78, 0xd6];
  const warm = dark ? [0xe6, 0x67, 0x67] : [0xe3, 0x49, 0x48];
  const mid = dark ? [0x38, 0x38, 0x35] : [0xf0, 0xef, 0xec];
  const t = Math.max(-1, Math.min(1, value / domainMax));
  const target = t >= 0 ? warm : cool;
  const frac = Math.abs(t);
  const rgb = mid.map((m, i) => Math.round(m + (target[i] - m) * frac));
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function sequentialColor(value) {
  const dark = isDark();
  const t = Math.max(0, Math.min(1, value));
  const low = dark ? [0x1a, 0x1a, 0x19] : [0xcd, 0xe2, 0xfb];
  const high = dark ? [0x6d, 0xa7, 0xec] : [0x0d, 0x36, 0x6b];
  const rgb = low.map((l, i) => Math.round(l + (high[i] - l) * t));
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function maxAbs(rowsList) {
  let m = 1e-6;
  for (const rows of rowsList) for (const r of rows) for (const v of r.values) m = Math.max(m, Math.abs(v));
  return m;
}

function renderHeatmap(rows, size, domainMax, { showHeader = true, compact = false, segmentSize = null } = {}) {
  const segClass = (k) => (segmentSize && (k + 1) % segmentSize === 0 && k !== size - 1) ? " seg-end" : "";
  const header = showHeader ? `
    <div class="heatmap-header">
      <span class="row-label">dim &rarr;</span>
      <span class="heatmap-cells">
        ${Array.from({ length: size }, (_, k) => `<span class="heatmap-cell${segClass(k)}">${k}</span>`).join("")}
      </span>
    </div>` : "";
  const body = rows.map(({ label, values }) => `
    <div class="heatmap-row">
      <span class="row-label">${escapeHtml(label)}</span>
      <span class="heatmap-cells">
        ${values.map((v, k) => `<span class="heatmap-cell${segClass(k)}" style="background:${divergingColor(v, domainMax)}" title="${v.toFixed(3)}"></span>`).join("")}
      </span>
    </div>`).join("");
  return `<div class="heatmap${compact ? " compact" : ""}">${header}${body}</div>`;
}

function renderAttentionMatrix(labels, weights, masked, { compact = false } = {}) {
  const header = `
    <div class="heatmap-header">
      <span class="row-label">key &rarr;</span>
      <span class="heatmap-cells">
        ${labels.map((l) => `<span class="heatmap-cell">${escapeHtml(l.glyph)}</span>`).join("")}
      </span>
    </div>`;
  const body = labels.map((rowLabel, i) => `
    <div class="heatmap-row">
      <span class="row-label">${escapeHtml(rowLabel.full)}</span>
      <span class="heatmap-cells">
        ${labels.map((_, j) => masked[i][j]
          ? `<span class="heatmap-cell masked" title="masked — can't look ahead"></span>`
          : `<span class="heatmap-cell" style="background:${sequentialColor(weights[i][j])}" title="${(weights[i][j] * 100).toFixed(1)}%"></span>`
        ).join("")}
      </span>
    </div>`).join("");
  return `<div class="heatmap${compact ? " compact" : ""}">${header}${body}</div>`;
}

function renderMatrix(matrix, rowLabels, colLabels, { decimals = 2, maskedMatrix = null, formatCell = null, maskedText = "&minus;&infin;" } = {}) {
  const header = `<tr><th></th>${colLabels.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
  const body = matrix.map((row, i) => {
    const cells = row.map((v, j) => {
      const isMasked = maskedMatrix && maskedMatrix[i][j];
      const text = isMasked ? maskedText : (formatCell ? formatCell(v) : v.toFixed(decimals));
      return `<td${isMasked ? ' style="color:var(--text-muted);font-style:italic"' : ""}>${text}</td>`;
    }).join("");
    return `<tr><th>${escapeHtml(rowLabels[i])}</th>${cells}</tr>`;
  }).join("");
  return `<div style="overflow-x:auto"><table class="vocab-table">${header}${body}</table></div>`;
}

export function render(container) {
  container.innerHTML = `
    <p class="step-eyebrow">Step 4 of 7</p>
    <h1 class="step-title">Multi-head attention — running several attentions in parallel</h1>

    <div class="prose">
      <p>
        Step 3 built exactly one attention computation: one Query weight
        matrix, one Key weight matrix, one Value weight matrix, one
        resulting attention pattern. That's one specific "lens" for
        deciding what's relevant — but there could be many useful lenses at
        once. Maybe one is good at spotting "the word right before me."
        Another might be good at "the subject of this sentence, way back at
        the start." A single attention computation has to squeeze all of
        that into one pattern.
      </p>
      <p>
        <b>Multi-head attention</b>'s fix: instead of consulting one
        generalist, consult several specialists at once — each looking at
        the same input, each with its <i>own</i> weight matrices, each free
        to pick up on a different kind of pattern. Then combine what they
        each found.
      </p>

      <h3>Try it</h3>
    </div>

    <div class="panel">
      <h4>Shared settings</h4>
      <div class="field">
        <label for="corpus-input">Corpus (vocabulary, same as Steps 1&ndash;3)</label>
        <textarea id="corpus-input" rows="2">the quick brown fox jumps over the lazy dog</textarea>
      </div>
      <div class="field">
        <label for="text-input">Text</label>
        <input id="text-input" type="text" value="the fox" />
      </div>
      <div class="field" style="max-width:220px">
        <label for="size-select">Numbers per token (d_model)</label>
        <select id="size-select">
          <option value="4">4</option>
          <option value="8" selected>8</option>
          <option value="16">16</option>
        </select>
      </div>
      <div class="field" style="max-width:220px">
        <label for="heads-select">Number of heads</label>
        <select id="heads-select"></select>
      </div>
      <div class="field">
        <label><input type="checkbox" id="causal-checkbox" checked /> Causal mask: only allow looking at <i>earlier</i> positions</label>
      </div>
      <p class="prose" style="margin:4px 0 0; font-size:13px">
        <code>d_model</code> defaults to 8 here (Steps 2&ndash;3 defaulted to
        4) so that with 2 heads, <code>head_dim = 4</code> &mdash; each head
        gets the same vector size you already looked at in earlier steps,
        there are just two of them now. Set it back to 4 if you want to see
        a more cramped <code>head_dim = 2</code> example instead.
      </p>
      <p class="prose" id="headdim-note" style="margin:4px 0 0; font-size:13px"></p>
    </div>

    <div class="prose">
      <p>
        Each head repeats <i>exactly</i> the Step 3 recipe — its own Q/K/V
        weight matrices, scaled dot-product scores, causal mask, softmax,
        weighted sum of Value — just working with <code>head_dim</code>
        numbers instead of the full <code>d_model</code>. If any of that
        sounds unfamiliar, Step 3 walks through it number by number; here
        we focus on what's new: doing it several times and combining the
        results.
      </p>
    </div>

    <div class="panel">
      <h4>Each head's attention pattern</h4>
      <p class="prose" style="margin:0 0 10px; font-size:13px">
        Same input, same positions — but different weight matrices per head
        produce different patterns. Watch these change independently as you
        adjust the number of heads.
      </p>
      <div id="heads-attention-output" class="head-grid"></div>
    </div>

    <div class="panel">
      <h4>Each head's output (before combining)</h4>
      <div id="heads-output-output" class="head-grid"></div>
    </div>

    <div class="prose">
      <h3>Concatenating the heads back together</h3>
      <p>
        Concatenation isn't a computation — it's just placing lists next to
        each other to make one longer list. Head 0's <code>head_dim</code>
        numbers become dims 0..<code>head_dim-1</code> of the combined
        vector, head 1's numbers become the next <code>head_dim</code>
        dims, and so on, until you're back to a full <code>d_model</code>-
        sized vector per position. The thicker line every few columns below
        marks where one head's numbers end and the next head's begin.
      </p>
    </div>

    <div class="panel">
      <h4>Concatenated vector (one segment per head)</h4>
      <div id="concat-output"></div>
    </div>

    <div class="prose">
      <p>
        There's a problem left: right now, dims from head 0 and dims from
        head 1 just sit next to each other in the same list — nothing has
        actually mixed information <i>across</i> heads yet. So there's one
        more weight matrix, <b>W_O</b> (the output projection), applied to
        the whole concatenated vector — the same multiply-and-sum mechanic
        from Step 3's weight matrix explanation, just applied once more so
        the heads' findings can blend together into the final result.
      </p>
    </div>

    <div class="panel">
      <h4>Output projection: concatenated vector &times; W_O</h4>
      <div id="projection-output"></div>
    </div>

    <details class="prose">
      <summary>The exact formula, and how real models size their heads</summary>
      <p>
        <code>MultiHead(Q, K, V) = Concat(head_1, ..., head_h) &middot; W_O</code>,
        where each <code>head_i = Attention(X W_i^Q, X W_i^K, X W_i^V)</code>
        using that head's own weight matrices. Note the total amount of
        "room" is the same whether you use 1 head of size <code>d_model</code>
        or 8 heads of size <code>d_model/8</code> — splitting doesn't cost
        extra compute or parameters, it trades some room-per-head for more
        independent perspectives.
      </p>
      <p>
        Real models use far more heads than our 1&ndash;16 dropdown: GPT-2
        small uses 12 heads of size 64 (<code>d_model = 768</code>); larger
        models scale both up together, e.g. 96 heads of size 128
        (<code>d_model = 12288</code>) in GPT-3's largest configuration.
        The per-head size tends to stay in a fairly narrow band even as
        models grow — models add more heads rather than making each one
        much bigger.
      </p>
      <p>
        What comes out of this step is one context-aware vector per
        position, same shape as the input (<code>d_model</code> numbers).
        Step 5 covers what happens to that vector next: normalization, a
        per-position feedforward network, and residual connections.
      </p>
    </details>
  `;

  const corpusInput = container.querySelector("#corpus-input");
  const textInput = container.querySelector("#text-input");
  const sizeSelect = container.querySelector("#size-select");
  const headsSelect = container.querySelector("#heads-select");
  const causalCheckbox = container.querySelector("#causal-checkbox");
  const headdimNote = container.querySelector("#headdim-note");
  const headsAttentionOutput = container.querySelector("#heads-attention-output");
  const headsOutputOutput = container.querySelector("#heads-output-output");
  const concatOutput = container.querySelector("#concat-output");
  const projectionOutput = container.querySelector("#projection-output");

  function syncHeadsSelect(size) {
    const prev = headsSelect.value ? parseInt(headsSelect.value, 10) : null;
    const opts = divisors(size);
    headsSelect.innerHTML = opts.map((d) => `<option value="${d}">${d}</option>`).join("");
    const fallback = opts.includes(2) ? 2 : opts[0];
    headsSelect.value = String(opts.includes(prev) ? prev : fallback);
  }

  function update() {
    const { charToId } = buildVocab(corpusInput.value);
    const size = parseInt(sizeSelect.value, 10);
    syncHeadsSelect(size);
    const numHeads = parseInt(headsSelect.value, 10);
    const headDim = size / numHeads;
    const causal = causalCheckbox.checked;
    const text = textInput.value;
    const positions = Array.from(text);

    headdimNote.innerHTML = `<code>head_dim = d_model / heads = ${size} / ${numHeads} = ${headDim}</code> — each head works with ${headDim} number${headDim === 1 ? "" : "s"} per position.`;

    const unknown = Array.from(new Set(text)).filter((ch) => !charToId.has(ch));
    const targets = [headsAttentionOutput, headsOutputOutput, concatOutput, projectionOutput];
    if (positions.length === 0) {
      targets.forEach((el) => { el.innerHTML = `<p class="prose">Type some text above.</p>`; });
      return;
    }
    if (unknown.length > 0) {
      const msg = `<div class="callout warn">Text uses a character not in the corpus: ${unknown.map((c) => `<code>${escapeHtml(display(c))}</code>`).join(" ")}. Add it to the corpus above.</div>`;
      targets.forEach((el) => { el.innerHTML = msg; });
      return;
    }

    const vectors = positions.map((ch, pos) => combinedVector(ch, pos, charToId, size));
    const labels = positions.map((ch, i) => ({ glyph: display(ch), full: `pos ${i}: ${display(ch)}` }));
    const posLabels = positions.map((ch, i) => `${i}:${display(ch)}`);

    const heads = Array.from({ length: numHeads }, (_, h) => computeHeadAttention(vectors, h, headDim, causal));

    // per-head attention patterns
    headsAttentionOutput.innerHTML = heads.map((h, idx) => `
      <div class="head-card">
        <h5>head ${idx}</h5>
        ${renderAttentionMatrix(labels, h.weights, h.masked, { compact: true })}
      </div>`).join("");

    // per-head outputs
    const headOutDomain = maxAbs(heads.map((h) => positions.map((ch, i) => ({ values: h.output[i] }))));
    headsOutputOutput.innerHTML = heads.map((h, idx) => `
      <div class="head-card">
        <h5>head ${idx} output</h5>
        ${renderHeatmap(positions.map((ch, i) => ({ label: `pos ${i}: ${display(ch)}`, values: h.output[i] })), headDim, headOutDomain, { compact: true })}
      </div>`).join("");

    // concatenation
    const concatRows = positions.map((ch, i) => ({
      label: `pos ${i}: ${display(ch)}`,
      values: heads.flatMap((h) => h.output[i]),
    }));
    const concatDomain = maxAbs([concatRows]);
    concatOutput.innerHTML = renderHeatmap(concatRows, size, concatDomain, { segmentSize: headDim });

    // output projection W_O
    const woId = 999;
    const projected = concatRows.map((r) => project(r.values, woId, size));
    const wi = Math.min(1, positions.length - 1);
    const concatVec = concatRows[wi].values;
    const terms = concatVec.map((x, k) => `(${x.toFixed(2)})(${hash3(woId, k, 0).toFixed(2)})`).join(" + ");
    const products = concatVec.map((x, k) => x * hash3(woId, k, 0));
    const productsStr = products.map((p) => p.toFixed(3)).join(" + ");
    const rawSum = products.reduce((s, p) => s + p, 0);
    const finalVal = rawSum / Math.sqrt(size);
    const projRows = positions.map((ch, i) => ({ label: `pos ${i}: ${display(ch)}`, values: projected[i] }));
    const projDomain = maxAbs([projRows]);
    projectionOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px">
        <b>Worked example</b> — output dim 0 at position ${wi}: the whole concatenated vector dotted against W_O's column 0, same multiply-and-sum from Step 3's weight matrix explanation:
      </p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:12px; overflow-x:auto; white-space:nowrap">
        ${terms}<br/>
        = ${productsStr}<br/>
        = ${rawSum.toFixed(3)}
      </div>
      <p class="prose" style="margin:10px 0 4px; font-size:13px">
        (We then divide by &radic;${size} purely to keep numbers in a reasonable
        range as vectors get longer — the same rough idea as real weight
        initialization schemes, unrelated to attention's softmax-stability
        scaling from Step 3. Final value: <code>${rawSum.toFixed(3)} / &radic;${size} = ${finalVal.toFixed(3)}</code>.)
      </p>
      <p class="prose" style="margin:10px 0 4px; font-size:13px">Full result — this is what continues into Step 5:</p>
      ${renderHeatmap(projRows, size, projDomain)}
    `;
  }

  corpusInput.addEventListener("input", update);
  textInput.addEventListener("input", update);
  sizeSelect.addEventListener("change", update);
  headsSelect.addEventListener("change", update);
  causalCheckbox.addEventListener("change", update);
  update();
}
