// Step 3 — Self-attention (single head).
//
// Takes the combined (embedding + positional encoding) vectors from Step 2
// and lets every position gather information from other positions, weighted
// by how relevant each one is.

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

// A stand-in for "three separate learned weight matrices" — deterministic,
// so re-rendering is stable, but with no learned structure (untrained model).
function hash3(a, b, c) {
  const x = Math.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453;
  return 2 * (x - Math.floor(x)) - 1;
}

// matId distinguishes Query (1) / Key (2) / Value (3) so each gets its own
// "random weight matrix," exactly like three separate linear layers would.
function project(vec, matId) {
  const size = vec.length;
  return Array.from({ length: size }, (_, j) => {
    let sum = 0;
    for (let i = 0; i < size; i++) sum += vec[i] * hash3(matId, i, j);
    return sum / Math.sqrt(size);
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

function combinedVector(ch, pos, charToId, size) {
  const emb = tokenEmbedding(charToId.get(ch), size);
  const pe = positionalEncoding(pos, size);
  return emb.map((v, k) => v + pe[k]);
}

function computeAttention(positions, charToId, size, causal) {
  const vectors = positions.map((ch, pos) => combinedVector(ch, pos, charToId, size));
  const Q = vectors.map((v) => project(v, 1));
  const K = vectors.map((v) => project(v, 2));
  const V = vectors.map((v) => project(v, 3));
  const n = positions.length;

  const masked = Q.map((_, i) => K.map((_, j) => causal && j > i));
  const scores = Q.map((q, i) => K.map((k, j) => (masked[i][j] ? -Infinity : dot(q, k) / Math.sqrt(size))));
  const weights = scores.map((row) => softmaxRow(row));
  const output = weights.map((wRow) => {
    const out = new Array(size).fill(0);
    for (let j = 0; j < n; j++) for (let k = 0; k < size; k++) out[k] += wRow[j] * V[j][k];
    return out;
  });

  return { Q, K, V, weights, output, masked };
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

function renderHeatmap(rows, size, domainMax, { showHeader = true } = {}) {
  const header = showHeader ? `
    <div class="heatmap-header">
      <span class="row-label">dim &rarr;</span>
      <span class="heatmap-cells">
        ${Array.from({ length: size }, (_, k) => `<span class="heatmap-cell">${k}</span>`).join("")}
      </span>
    </div>` : "";
  const body = rows.map(({ label, values }) => `
    <div class="heatmap-row">
      <span class="row-label">${escapeHtml(label)}</span>
      <span class="heatmap-cells">
        ${values.map((v) => `<span class="heatmap-cell" style="background:${divergingColor(v, domainMax)}" title="${v.toFixed(3)}"></span>`).join("")}
      </span>
    </div>`).join("");
  return `<div class="heatmap">${header}${body}</div>`;
}

function renderAttentionMatrix(labels, weights, masked) {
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
  return `<div class="heatmap">${header}${body}</div>`;
}

// Plain numeric table — no color, just the actual numbers, for showing the
// literal arithmetic instead of a colored abstraction of it.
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

// One fully spelled-out dot product: (a1)(b1) + (a2)(b2) + ... = sum,
// so the arithmetic behind a single matrix cell is visible, not just implied.
function dotProductWorked(a, b) {
  const terms = a.map((x, k) => `(${x.toFixed(2)})(${b[k].toFixed(2)})`).join(" + ");
  const products = a.map((x, k) => x * b[k]);
  const productsStr = products.map((p) => p.toFixed(3)).join(" + ");
  const sum = products.reduce((s, p) => s + p, 0);
  return { terms, productsStr, sum };
}

export function render(container) {
  container.innerHTML = `
    <p class="step-eyebrow">Step 3 of 7</p>
    <h1 class="step-title">Self-attention — letting tokens look at each other</h1>

    <div class="prose">
      <p>
        Every position now has a vector (from Step 2: its token's embedding
        plus its positional pattern). But that vector still only knows
        about <i>itself</i> — it has no information about its neighbors.
        Knowing token <code>o</code> sits at position 2 doesn't tell you
        it's part of <code>"fox"</code> unless something also looks at the
        <code>f</code> before it and the <code>x</code> after it.
      </p>
      <p>
        <b>Self-attention</b> is the mechanism that fixes this: every
        position gathers information from every other position, weighted by
        how relevant each one is. Here's the idea in plain terms, before any
        formulas:
      </p>
      <ul>
        <li>Every position asks a <b>question</b>: "what am I looking for?"</li>
        <li>Every position also wears a <b>label</b> describing what it has to offer, so questions can be matched against it.</li>
        <li>Every position holds some actual <b>content</b> — the information it'll hand over if its label gets picked.</li>
      </ul>
      <p>
        A position's question gets compared against <i>every</i> label in
        the sequence (including its own). Good matches mean "listen to this
        position a lot"; poor matches mean "mostly ignore it." Then you
        collect a blend of everyone's content, weighted by how good their
        match was.
      </p>
      <p>
        The technical names: question = <b>Query</b>, label = <b>Key</b>,
        content = <b>Value</b> — <b>Q</b>, <b>K</b>, <b>V</b> for short. All
        three are produced from the <i>same</i> input vector, each passed
        through its own separate <b>weight matrix</b>.
      </p>

      <h3>What's a weight matrix?</h3>
      <p>
        A weight matrix is just a grid of numbers that turns one list of
        numbers into another list of numbers, using the exact same
        multiply-and-sum (dot product) mechanic you'll see in the arithmetic
        panels below. Toy example, unrelated to tokens — just the mechanic
        in isolation. Input <code>x = [1, 2]</code>, and a weight matrix:
      </p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:12.5px">
        W = [ 0.5&nbsp;&nbsp;&minus;1.0 ]<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;[ 2.0&nbsp;&nbsp;&nbsp;0.5 ]
      </div>
      <p>
        To get a 2-number output, compute one output number per column of
        <code>W</code>: multiply the whole input against that column,
        number by number, and add up the results.
      </p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:12.5px">
        output[0] = (1)(0.5) + (2)(2.0) = 0.5 + 4.0 = 4.5<br/>
        output[1] = (1)(&minus;1.0) + (2)(0.5) = &minus;1.0 + 1.0 = 0.0
      </div>
      <p>
        <code>output = [4.5, 0.0]</code>. That's the whole mechanic — one
        dot product per output number, each using a different slice of the
        matrix. Q, K, and V each come from feeding the same input vector
        through its <i>own</i> weight matrix, exactly like this, just bigger
        (4/8/16 numbers instead of 2) — random and untrained here, like
        everything else in this tutorial.
      </p>
      <div class="callout warn">
        Naming trap: "weight" gets reused for two unrelated things here. A
        <b>weight matrix</b> (this) is the grid of learned numbers doing the
        multiply-and-sum above. An <b>attention weight</b> (a few panels
        down — the softmax percentages) is a completely different thing
        that happens to share the same English word.
      </div>

      <h3>Try it</h3>
      <p>These settings drive every panel below.</p>
    </div>

    <div class="panel">
      <h4>Shared settings</h4>
      <div class="field">
        <label for="corpus-input">Corpus (vocabulary, same as Steps 1&ndash;2)</label>
        <textarea id="corpus-input" rows="2">the quick brown fox jumps over the lazy dog</textarea>
      </div>
      <div class="field">
        <label for="text-input">Text</label>
        <input id="text-input" type="text" value="the fox" />
      </div>
      <div class="field" style="max-width:220px">
        <label for="size-select">Numbers per token (d_model)</label>
        <select id="size-select">
          <option value="4" selected>4</option>
          <option value="8">8</option>
          <option value="16">16</option>
        </select>
      </div>
      <div class="field">
        <label><input type="checkbox" id="causal-checkbox" checked /> Causal mask: only allow looking at <i>earlier</i> positions</label>
      </div>
    </div>

    <div class="panel">
      <h4>One position's Query, Key, and Value</h4>
      <div class="field" style="max-width:260px">
        <label for="pos-select">Pick a position in the text</label>
        <select id="pos-select"></select>
      </div>
      <div id="single-pos-output"></div>
    </div>

    <div class="prose">
      <p>
        Now the same thing, for every position at once — this is what
        actually gets compared in the next panel.
      </p>
    </div>

    <div class="panel">
      <h4>Every position's Query, Key, and Value</h4>
      <div id="qkv-output"></div>
    </div>

    <div class="prose">
      <h3>Matching questions to labels</h3>
      <p>
        For each position's Query, we compare it against every position's
        Key (a similarity score — higher means "this Key matches what I'm
        looking for"). Those scores get converted into percentages that add
        up to 100% (the technical name is <b>softmax</b>) — that's literally
        "how much attention to pay to each position."
      </p>
      <p>
        With the causal mask on, a position is only allowed to match against
        positions <i>at or before</i> itself — the blocked (grayed) cells
        below show why: this is what makes GPT a GPT. When you eventually
        generate text one token at a time, future tokens genuinely don't
        exist yet, so training has to respect the same rule or the model
        would learn a shortcut it can't use at inference time.
      </p>
    </div>

    <div class="panel">
      <h4>The actual arithmetic: scores = Query &times; Key<sup>T</sup></h4>
      <p class="prose" style="margin:0 0 8px; font-size:13px">
        Every score is a <b>dot product</b>: multiply each pair of matching
        numbers and add them up. Row <i>i</i> of Query against row
        <i>j</i> of Key gives the score at position (i, j) — that's what
        "Query times Key-transposed" means, spelled out below with real
        numbers from above.
      </p>
      <div id="scores-math-output"></div>
    </div>

    <div class="panel">
      <h4>Attention weights (rows = asking, columns = answering)</h4>
      <p class="prose" style="margin:0 0 8px; font-size:13px">Same scores as above, divided by sqrt(d_model), masked, then turned into percentages per row (softmax). Darker = more attention. Hover a cell for its exact percentage.</p>
      <div id="attention-output"></div>
    </div>

    <div class="prose">
      <h3>Collecting the content</h3>
      <p>
        Last step: for each position, blend together everyone's Value
        vector using those percentages as weights. A position that got 70%
        of its attention on itself and 30% on one neighbor ends up with a
        vector that's 70% its own content and 30% that neighbor's content.
      </p>
    </div>

    <div class="panel">
      <h4>The actual arithmetic: output = weights &times; Value</h4>
      <p class="prose" style="margin:0 0 8px; font-size:13px">
        Another dot product, this time each row of the weights matrix
        against each <i>column</i> of Value — every output number is a
        weighted sum of that one column's values across all positions.
      </p>
      <div id="weights-math-output"></div>
    </div>

    <div class="panel">
      <h4>Attention output — the new, context-aware vector per position</h4>
      <div id="output-output"></div>
    </div>

    <details class="prose">
      <summary>The exact math, self- vs. cross-attention, and what's next</summary>
      <p>
        The similarity score between a Query and a Key is a dot product,
        divided by <code>sqrt(d_model)</code>:
        <code>score = (Q &middot; K) / sqrt(d_model)</code>. The division
        matters purely for numerical stability — without it, scores grow
        larger as the vectors get longer, which pushes softmax toward
        near-zero/near-one extremes and makes training unstable. Softmax
        itself is <code>exp(score_i) / sum(exp(score_j))</code> — turning
        arbitrary numbers into positive percentages that sum to 1.
      </p>
      <p>
        This is called <b>self</b>-attention because Q, K, and V all come
        from the same sequence. In encoder-decoder models (e.g. machine
        translation), <b>cross-attention</b> uses Queries from one sequence
        (say, the sentence being generated) against Keys/Values from another
        (the source sentence being translated) — same mechanism, different
        source for K/V.
      </p>
      <p>
        What we built here is a <i>single</i> attention computation. Real
        models run several of these in parallel, each with its own Q/K/V
        weight matrices, so different heads can specialize in different
        kinds of relationships (nearby-word patterns, long-range references,
        etc.). That's <b>multi-head attention</b> — Step 4.
      </p>
    </details>
  `;

  const corpusInput = container.querySelector("#corpus-input");
  const textInput = container.querySelector("#text-input");
  const sizeSelect = container.querySelector("#size-select");
  const causalCheckbox = container.querySelector("#causal-checkbox");
  const posSelect = container.querySelector("#pos-select");
  const singlePosOutput = container.querySelector("#single-pos-output");
  const qkvOutput = container.querySelector("#qkv-output");
  const scoresMathOutput = container.querySelector("#scores-math-output");
  const attentionOutput = container.querySelector("#attention-output");
  const weightsMathOutput = container.querySelector("#weights-math-output");
  const outputOutput = container.querySelector("#output-output");

  function update() {
    const { charToId } = buildVocab(corpusInput.value);
    const size = parseInt(sizeSelect.value, 10);
    const causal = causalCheckbox.checked;
    const text = textInput.value;
    const positions = Array.from(text);

    const unknown = Array.from(new Set(text)).filter((ch) => !charToId.has(ch));
    if (positions.length === 0) {
      posSelect.innerHTML = "";
      [singlePosOutput, qkvOutput, scoresMathOutput, attentionOutput, weightsMathOutput, outputOutput].forEach((el) => {
        el.innerHTML = `<p class="prose">Type some text above.</p>`;
      });
      return;
    }
    if (unknown.length > 0) {
      const msg = `<div class="callout warn">Text uses a character not in the corpus: ${unknown.map((c) => `<code>${escapeHtml(display(c))}</code>`).join(" ")}. Add it to the corpus above.</div>`;
      posSelect.innerHTML = "";
      [singlePosOutput, qkvOutput, scoresMathOutput, attentionOutput, weightsMathOutput, outputOutput].forEach((el) => { el.innerHTML = msg; });
      return;
    }

    // position selector
    const prevPos = posSelect.value !== "" ? parseInt(posSelect.value, 10) : 0;
    posSelect.innerHTML = positions.map((ch, i) => `<option value="${i}">pos ${i}: ${escapeHtml(display(ch))}</option>`).join("");
    posSelect.value = String(Math.min(prevPos, positions.length - 1));

    const { Q, K, V, weights, output, masked } = computeAttention(positions, charToId, size, causal);

    // single position Q/K/V
    const selPos = parseInt(posSelect.value, 10);
    const qkvDomain = maxAbs([
      [{ values: Q[selPos] }], [{ values: K[selPos] }], [{ values: V[selPos] }],
    ]);
    singlePosOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px">Query (its question)</p>
      ${renderHeatmap([{ label: "Q", values: Q[selPos] }], size, qkvDomain)}
      <p class="prose" style="margin:10px 0 4px; font-size:13px">Key (its label)</p>
      ${renderHeatmap([{ label: "K", values: K[selPos] }], size, qkvDomain, { showHeader: false })}
      <p class="prose" style="margin:10px 0 4px; font-size:13px">Value (its content)</p>
      ${renderHeatmap([{ label: "V", values: V[selPos] }], size, qkvDomain, { showHeader: false })}
    `;

    // full Q/K/V tables
    const qRows = positions.map((ch, i) => ({ label: `pos ${i}: ${display(ch)}`, values: Q[i] }));
    const kRows = positions.map((ch, i) => ({ label: `pos ${i}: ${display(ch)}`, values: K[i] }));
    const vRows = positions.map((ch, i) => ({ label: `pos ${i}: ${display(ch)}`, values: V[i] }));
    const fullDomain = maxAbs([qRows, kRows, vRows]);
    qkvOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px"><b>Query</b> (one row per position)</p>
      ${renderHeatmap(qRows, size, fullDomain)}
      <p class="prose" style="margin:10px 0 4px; font-size:13px"><b>Key</b></p>
      ${renderHeatmap(kRows, size, fullDomain)}
      <p class="prose" style="margin:10px 0 4px; font-size:13px"><b>Value</b></p>
      ${renderHeatmap(vRows, size, fullDomain)}
    `;

    // ---- the actual arithmetic: scores = Q x K^T ----
    const n = positions.length;
    const posLabels = positions.map((ch, i) => `${i}:${display(ch)}`);
    const dimLabels = Array.from({ length: size }, (_, k) => `d${k}`);
    const rawScores = Q.map((q) => K.map((k) => dot(q, k)));
    const scaledScores = rawScores.map((row) => row.map((s) => s / Math.sqrt(size)));

    const wi = Math.min(1, n - 1);
    const wj = 0;
    const worked = dotProductWorked(Q[wi], K[wj]);
    scoresMathOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px"><b>Q</b> (rows = positions, columns = dims)</p>
      ${renderMatrix(Q, posLabels, dimLabels, { decimals: 2 })}
      <p class="prose" style="margin:10px 0 4px; font-size:13px"><b>K</b></p>
      ${renderMatrix(K, posLabels, dimLabels, { decimals: 2 })}
      <p class="prose" style="margin:14px 0 4px; font-size:13px">
        <b>Worked example</b> — score at (query pos ${wi}, key pos ${wj}), i.e. row ${wi} of Q against row ${wj} of K, dimension by dimension:
      </p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:12.5px; overflow-x:auto; white-space:nowrap">
        Q[${wi}]&middot;K[${wj}] = ${worked.terms}<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${worked.productsStr}<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${worked.sum.toFixed(3)}<br/>
        scaled: ${worked.sum.toFixed(3)} / &radic;${size} = ${(worked.sum / Math.sqrt(size)).toFixed(3)}
      </div>
      <p class="prose" style="margin:14px 0 4px; font-size:13px">Every score, the same way — raw dot products:</p>
      ${renderMatrix(rawScores, posLabels, posLabels, { decimals: 3 })}
      <p class="prose" style="margin:10px 0 4px; font-size:13px">Divided by sqrt(d_model) = sqrt(${size}), then masked (causal cells forced to &minus;&infin; so softmax turns them into exactly 0%):</p>
      ${renderMatrix(scaledScores, posLabels, posLabels, { decimals: 3, maskedMatrix: masked })}
    `;

    // attention matrix
    const labels = positions.map((ch, i) => ({ glyph: display(ch), full: `pos ${i}: ${display(ch)}` }));
    attentionOutput.innerHTML = renderAttentionMatrix(labels, weights, masked);

    // ---- the actual arithmetic: output = weights x V ----
    const wi2 = n - 1;
    const vCol0 = V.map((v) => v[0]);
    const outTerms = weights[wi2].map((w, j) => `(${(w * 100).toFixed(1)}%)(${vCol0[j].toFixed(2)})`).join(" + ");
    const outProducts = weights[wi2].map((w, j) => w * vCol0[j]);
    const outProductsStr = outProducts.map((p) => p.toFixed(3)).join(" + ");
    const outSum = outProducts.reduce((s, p) => s + p, 0);
    weightsMathOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px"><b>weights</b> (rows = positions, columns = positions — same numbers as the heatmap above)</p>
      ${renderMatrix(weights, posLabels, posLabels, { formatCell: (v) => (v * 100).toFixed(1) + "%", maskedMatrix: masked, maskedText: "&mdash;" })}
      <p class="prose" style="margin:10px 0 4px; font-size:13px"><b>V</b></p>
      ${renderMatrix(V, posLabels, dimLabels, { decimals: 2 })}
      <p class="prose" style="margin:14px 0 4px; font-size:13px">
        <b>Worked example</b> — output at position ${wi2}, dimension 0: row ${wi2} of weights against column 0 of V:
      </p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:12.5px; overflow-x:auto; white-space:nowrap">
        output[${wi2}][d0] = ${outTerms}<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${outProductsStr}<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${outSum.toFixed(3)}
      </div>
      <p class="prose" style="margin:14px 0 4px; font-size:13px">Same process for every dimension, giving the full output matrix:</p>
      ${renderMatrix(output, posLabels, dimLabels, { decimals: 3 })}
    `;

    // output
    const outRows = positions.map((ch, i) => ({ label: `pos ${i}: ${display(ch)}`, values: output[i] }));
    const outDomain = maxAbs([outRows]);
    outputOutput.innerHTML = renderHeatmap(outRows, size, outDomain);
  }

  corpusInput.addEventListener("input", update);
  textInput.addEventListener("input", update);
  sizeSelect.addEventListener("change", update);
  causalCheckbox.addEventListener("change", update);
  posSelect.addEventListener("change", update);
  update();
}
