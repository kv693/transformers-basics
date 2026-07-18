// Step 6 — The transformer block, stacked into a full model.
//
// Every ingredient exists now: tokenization (1), embeddings + position (2),
// self-attention (3), multi-head attention (4), LayerNorm/feedforward/
// residuals (5). This step assembles them into ONE repeatable block,
// stacks several, and adds the final piece — turning the last vector back
// into a prediction over the vocabulary.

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

function layerNormalize(vec) {
  const n = vec.length;
  const mean = vec.reduce((a, b) => a + b, 0) / n;
  const variance = vec.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
  return vec.map((v) => (v - mean) / Math.sqrt(variance + 1e-5));
}

function divisors(n) {
  const out = [];
  for (let d = 1; d <= n; d++) if (n % d === 0) out.push(d);
  return out;
}

// One head of one block's attention — namespaced by block index so every
// block gets its own independent weight matrices, never shared across blocks.
function headAttention(vectors, block, head, headDim, causal) {
  const base = block * 10000 + head * 10;
  const Q = vectors.map((v) => project(v, base + 1, headDim));
  const K = vectors.map((v) => project(v, base + 2, headDim));
  const V = vectors.map((v) => project(v, base + 3, headDim));
  const n = vectors.length;
  const masked = Q.map((_, i) => K.map((_, j) => causal && j > i));
  const scores = Q.map((q, i) => K.map((k, j) => (masked[i][j] ? -Infinity : dot(q, k) / Math.sqrt(headDim))));
  const weights = scores.map((row) => softmaxRow(row));
  return weights.map((wRow) => {
    const out = new Array(headDim).fill(0);
    for (let j = 0; j < n; j++) for (let k = 0; k < headDim; k++) out[k] += wRow[j] * V[j][k];
    return out;
  });
}

// One full block: pre-norm multi-head attention + residual, then pre-norm
// feedforward + residual. Every block has its own attention heads, its own
// output projection, and its own feedforward weights (block-namespaced ids).
function runBlock(vectors, block, numHeads, headDim, hiddenMultiplier, causal) {
  const size = vectors[0].length;
  const n = vectors.length;

  const ln1 = vectors.map((v) => layerNormalize(v));
  const headOutputs = Array.from({ length: numHeads }, (_, h) => headAttention(ln1, block, h, headDim, causal));
  const concatRows = Array.from({ length: n }, (_, i) => headOutputs.flatMap((h) => h[i]));
  const woId = block * 10000 + 9000;
  const attnProjected = concatRows.map((r) => project(r, woId, size));
  const afterAttn = vectors.map((v, i) => v.map((val, k) => val + attnProjected[i][k]));

  const ln2 = afterAttn.map((v) => layerNormalize(v));
  const w1Id = block * 10000 + 9100, w2Id = block * 10000 + 9200;
  const hiddenSize = size * hiddenMultiplier;
  const ffnOut = ln2.map((v) => {
    const hidden = project(v, w1Id, hiddenSize).map((x) => Math.max(0, x));
    return project(hidden, w2Id, size);
  });
  const afterFfn = afterAttn.map((v, i) => v.map((val, k) => val + ffnOut[i][k]));

  return afterFfn;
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

// One fully spelled-out dot product, same style as Steps 3-4's worked examples.
function dotProductWorked(a, b) {
  const terms = a.map((x, k) => `(${x.toFixed(2)})(${b[k].toFixed(2)})`).join(" + ");
  const products = a.map((x, k) => x * b[k]);
  const productsStr = products.map((p) => p.toFixed(3)).join(" + ");
  const sum = products.reduce((s, p) => s + p, 0);
  return { terms, productsStr, sum };
}

function renderLogits(chars, logits, domainMax) {
  const header = `
    <div class="heatmap-header">
      <span class="row-label">token &rarr;</span>
      <span class="heatmap-cells">
        ${chars.map((ch) => `<span class="heatmap-cell">${escapeHtml(display(ch))}</span>`).join("")}
      </span>
    </div>`;
  const body = `
    <div class="heatmap-row">
      <span class="row-label">logit</span>
      <span class="heatmap-cells">
        ${logits.map((v) => `<span class="heatmap-cell" style="background:${divergingColor(v, domainMax)}" title="${v.toFixed(3)}"></span>`).join("")}
      </span>
    </div>`;
  return `<div class="heatmap">${header}${body}</div>`;
}

function flowStep(label, shape) {
  return `<div class="flow-step">${escapeHtml(label)}<div class="shape">${escapeHtml(shape)}</div></div>`;
}

export function render(container) {
  container.innerHTML = `
    <p class="step-eyebrow">Step 6 of 7</p>
    <h1 class="step-title">The transformer block, stacked into a full model</h1>

    <div class="prose">
      <p>
        Every ingredient exists now. This step assembles them into one
        repeatable unit — a <b>transformer block</b> — stacks several of
        them, and adds the one piece that hasn't shown up yet: turning the
        very last vector back into a prediction over the vocabulary.
      </p>
      <p>One block, in the pre-norm style from Step 5:</p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:13px">
        x = x + MultiHeadAttention(LayerNorm(x))<br/>
        x = x + FeedForward(LayerNorm(x))
      </div>
      <p>
        That's it — nothing new. Stack this block <code>N</code> times back
        to back, each with its <i>own</i> independent weight matrices (block
        1 and block 2 never share weights), and you have the "body" of a
        GPT-style model. From here on, the causal mask is always on — we're
        committing to a decoder-only, GPT-style model, the kind that
        generates text one token at a time.
      </p>

      <h3>Try it</h3>
    </div>

    <div class="panel">
      <h4>Shared settings</h4>
      <div class="field">
        <label for="corpus-input">Corpus (vocabulary, same as earlier steps)</label>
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
      <div class="field" style="max-width:220px">
        <label for="hidden-select">Feedforward hidden size</label>
        <select id="hidden-select">
          <option value="2">2&times; d_model</option>
          <option value="4" selected>4&times; d_model</option>
        </select>
      </div>
      <div class="field" style="max-width:220px">
        <label for="blocks-select">Number of blocks (depth)</label>
        <select id="blocks-select">
          <option value="1">1</option>
          <option value="2" selected>2</option>
          <option value="3">3</option>
          <option value="4">4</option>
        </select>
      </div>
      <div class="field" style="max-width:260px">
        <label for="pos-select">Position to inspect closely below</label>
        <select id="pos-select"></select>
      </div>
    </div>

    <div class="prose">
      <h3>Watching one position's vector evolve</h3>
      <p>
        Same position, same starting vector, after each successive block.
        The numbers keep changing — each block mixes in a bit more context
        from other positions (via attention) and does a bit more per-position
        processing (via the feedforward network) — but the <i>shape</i>
        never changes: still exactly <code>d_model</code> numbers, all the
        way through.
      </p>
    </div>

    <div class="panel">
      <h4>One position, block by block</h4>
      <div id="evolve-output"></div>
    </div>

    <div class="prose">
      <h3>Shape flow, start to finish</h3>
    </div>

    <div class="panel">
      <div id="flow-output"></div>
    </div>

    <div class="prose">
      <h3>Turning the final vector into a prediction</h3>
      <p>
        After the last block, one more LayerNorm stabilizes the
        representation. Then comes the <b>output projection</b> (also
        called the "unembedding" or "LM head"): a comparison between the
        final vector and <i>every</i> row of the vocabulary. Here's a nice
        detail — we reuse the exact same embedding table from Step 2,
        just read in the opposite direction. Each vocabulary entry's score
        (its <b>logit</b>) is simply how well the final vector matches that
        token's embedding row: <code>logit[token] = final_vector &middot;
        embedding[token]</code>. Real models frequently do exactly this —
        called <b>weight tying</b> — instead of learning an entirely
        separate output matrix.
      </p>
      <p>
        We only actually need this for the <i>last</i> position — that's
        "predict the next token, given everything so far." The result is
        one raw score per vocabulary entry: bigger means the model
        currently favors that token more, but on their own the numbers
        don't mean much yet.
      </p>
    </div>

    <div class="panel">
      <h4>Logits for the next token (last position)</h4>
      <div id="logits-output"></div>
    </div>

    <details class="prose">
      <summary>How deep do real models actually go, and what's next</summary>
      <p>
        GPT-2 small stacks 12 blocks (<code>d_model=768</code>, 12 heads);
        GPT-3's largest configuration stacks 96 blocks
        (<code>d_model=12288</code>, 96 heads). Every block has entirely its
        own weight matrices — depth is what lets early blocks pick up
        local/nearby patterns while later blocks combine those into more
        abstract ones, similar to how deeper layers in any deep network
        tend to represent more abstract features.
      </p>
      <p>
        These logits are raw, unnormalized scores — not probabilities, and
        not a chosen next token yet. Step 7 turns them into actual
        probabilities (softmax), samples a next token from that
        distribution, appends it to the sequence, and repeats — the actual
        text-generation loop, run end to end.
      </p>
    </details>
  `;

  const corpusInput = container.querySelector("#corpus-input");
  const textInput = container.querySelector("#text-input");
  const sizeSelect = container.querySelector("#size-select");
  const headsSelect = container.querySelector("#heads-select");
  const hiddenSelect = container.querySelector("#hidden-select");
  const blocksSelect = container.querySelector("#blocks-select");
  const posSelect = container.querySelector("#pos-select");
  const evolveOutput = container.querySelector("#evolve-output");
  const flowOutput = container.querySelector("#flow-output");
  const logitsOutput = container.querySelector("#logits-output");

  function syncHeadsSelect(size) {
    const prev = headsSelect.value ? parseInt(headsSelect.value, 10) : null;
    const opts = divisors(size);
    headsSelect.innerHTML = opts.map((d) => `<option value="${d}">${d}</option>`).join("");
    const fallback = opts.includes(2) ? 2 : opts[0];
    headsSelect.value = String(opts.includes(prev) ? prev : fallback);
  }

  function update() {
    const { chars, charToId } = buildVocab(corpusInput.value);
    const size = parseInt(sizeSelect.value, 10);
    syncHeadsSelect(size);
    const numHeads = parseInt(headsSelect.value, 10);
    const headDim = size / numHeads;
    const hiddenMultiplier = parseInt(hiddenSelect.value, 10);
    const numBlocks = parseInt(blocksSelect.value, 10);
    const text = textInput.value;
    const positions = Array.from(text);

    const unknown = Array.from(new Set(text)).filter((ch) => !charToId.has(ch));
    const targets = [evolveOutput, flowOutput, logitsOutput];
    if (positions.length === 0) {
      posSelect.innerHTML = "";
      targets.forEach((el) => { el.innerHTML = `<p class="prose">Type some text above.</p>`; });
      return;
    }
    if (unknown.length > 0) {
      const msg = `<div class="callout warn">Text uses a character not in the corpus: ${unknown.map((c) => `<code>${escapeHtml(display(c))}</code>`).join(" ")}. Add it to the corpus above.</div>`;
      posSelect.innerHTML = "";
      targets.forEach((el) => { el.innerHTML = msg; });
      return;
    }

    const prevPos = posSelect.value !== "" ? parseInt(posSelect.value, 10) : 0;
    posSelect.innerHTML = positions.map((ch, i) => `<option value="${i}">pos ${i}: ${escapeHtml(display(ch))}</option>`).join("");
    posSelect.value = String(Math.min(prevPos, positions.length - 1));
    const selPos = parseInt(posSelect.value, 10);

    // run the stack
    let current = positions.map((ch, pos) => combinedVector(ch, pos, charToId, size));
    const stages = [current];
    for (let b = 0; b < numBlocks; b++) {
      current = runBlock(current, b, numHeads, headDim, hiddenMultiplier, true);
      stages.push(current);
    }

    // ---- evolve panel ----
    const evolveRows = stages.map((stageVecs, i) => ({
      label: i === 0 ? "input" : `after block ${i}`,
      values: stageVecs[selPos],
    }));
    const evolveDomain = maxAbs([evolveRows]);
    evolveOutput.innerHTML = renderHeatmap(evolveRows, size, evolveDomain);

    // ---- shape flow ----
    const n = positions.length;
    let flowHtml = flowStep("token ids", `(${n},)`) + `<div class="flow-arrow">&darr; embed + position</div>`;
    flowHtml += flowStep("embeddings + positional encoding", `(${n}, ${size})`);
    for (let b = 0; b < numBlocks; b++) {
      flowHtml += `<div class="flow-arrow">&darr; block ${b + 1} (attention + FFN, each with residual)</div>`;
      flowHtml += flowStep(`after block ${b + 1}`, `(${n}, ${size})`);
    }
    flowHtml += `<div class="flow-arrow">&darr; final LayerNorm</div>`;
    flowHtml += flowStep("normalized", `(${n}, ${size})`);
    flowHtml += `<div class="flow-arrow">&darr; output projection (weight-tied with the Step 2 embedding table)</div>`;
    flowHtml += flowStep("logits", `(${n}, ${chars.length}) — one row per position, one score per vocab entry`);
    flowOutput.innerHTML = `<div class="flow">${flowHtml}</div>`;

    // ---- logits for last position ----
    const lastVec = layerNormalize(current[n - 1]);
    const embeddings = chars.map((ch) => tokenEmbedding(charToId.get(ch), size));
    const logits = embeddings.map((emb) => dot(lastVec, emb));
    const logitsDomain = maxAbs([chars.map((ch, i) => ({ values: [logits[i]] }))]);
    const bestIdx = logits.indexOf(Math.max(...logits));
    const worked = dotProductWorked(lastVec, embeddings[bestIdx]);
    logitsOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px">final vector (last position, after final LayerNorm)</p>
      ${renderHeatmap([{ label: "final", values: lastVec }], size, maxAbs([[{ values: lastVec }]]))}
      <p class="prose" style="margin:10px 0 4px; font-size:13px">
        <b>Worked example</b> — the logit for the current highest-scoring
        token, <code>${escapeHtml(display(chars[bestIdx]))}</code>: dot the
        final vector against that token's own embedding row from Step 2.
      </p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:12.5px; overflow-x:auto; white-space:nowrap">
        logit['${escapeHtml(display(chars[bestIdx]))}'] = final &middot; embedding['${escapeHtml(display(chars[bestIdx]))}']<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${worked.terms}<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${worked.productsStr}<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${worked.sum.toFixed(3)}
      </div>
      <p class="prose" style="margin:10px 0 4px; font-size:13px">Same dot product, repeated against every vocabulary entry's embedding row:</p>
      ${renderLogits(chars, logits, logitsDomain)}
      <p class="prose" style="margin:10px 0 0; font-size:13px">
        Highest-scoring token right now: <code>${escapeHtml(display(chars[bestIdx]))}</code>
        (logit ${logits[bestIdx].toFixed(3)}). Meaningless with random,
        untrained weights — but this exact number is what Step 7's softmax
        and sampling will operate on.
      </p>
    `;
  }

  corpusInput.addEventListener("input", update);
  textInput.addEventListener("input", update);
  sizeSelect.addEventListener("change", update);
  headsSelect.addEventListener("change", update);
  hiddenSelect.addEventListener("change", update);
  blocksSelect.addEventListener("change", update);
  posSelect.addEventListener("change", update);
  update();
}
