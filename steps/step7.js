// Step 7 — End-to-end inference: the actual generation loop.
//
// Everything from Steps 1-6 (tokenizer, embeddings, attention, transformer
// blocks, output projection) is reused here to run real autoregressive
// generation: predict one token, append it, feed the longer sequence back
// in, repeat. This is exactly what happens when any LLM "writes" text —
// only difference from a production model is that these weights are random
// and untrained, so the output is gibberish. The mechanism is identical.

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

// The full model, start to finish: text -> logits for the next token.
function runModel(positions, charToId, chars, size, numHeads, headDim, hiddenMultiplier, numBlocks) {
  let current = positions.map((ch, pos) => combinedVector(ch, pos, charToId, size));
  for (let b = 0; b < numBlocks; b++) current = runBlock(current, b, numHeads, headDim, hiddenMultiplier, true);
  const lastVec = layerNormalize(current[current.length - 1]);
  return chars.map((ch) => dot(lastVec, tokenEmbedding(charToId.get(ch), size)));
}

function softmaxWithTemperature(logits, temperature) {
  const t = Math.max(temperature, 1e-3);
  return softmaxRow(logits.map((l) => l / t));
}

function applyTopK(probs, k) {
  if (!k || k >= probs.length) return probs;
  const sorted = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const keep = new Set(sorted.slice(0, k).map((x) => x[1]));
  const filtered = probs.map((p, i) => (keep.has(i) ? p : 0));
  const sum = filtered.reduce((a, b) => a + b, 0);
  return sum > 0 ? filtered.map((p) => p / sum) : probs;
}

function sampleIndex(probs) {
  const r = Math.random();
  let cum = 0;
  for (let i = 0; i < probs.length; i++) {
    cum += probs[i];
    if (r <= cum) return i;
  }
  return probs.length - 1;
}

function isDark() {
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function sequentialColor(value) {
  const dark = isDark();
  const t = Math.max(0, Math.min(1, value));
  const low = dark ? [0x1a, 0x1a, 0x19] : [0xcd, 0xe2, 0xfb];
  const high = dark ? [0x6d, 0xa7, 0xec] : [0x0d, 0x36, 0x6b];
  const rgb = low.map((l, i) => Math.round(l + (high[i] - l) * t));
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function renderProbBar(chars, probs) {
  const header = `
    <div class="heatmap-header">
      <span class="row-label">token &rarr;</span>
      <span class="heatmap-cells">
        ${chars.map((ch) => `<span class="heatmap-cell">${escapeHtml(display(ch))}</span>`).join("")}
      </span>
    </div>`;
  const body = `
    <div class="heatmap-row">
      <span class="row-label">P(token)</span>
      <span class="heatmap-cells">
        ${probs.map((p) => `<span class="heatmap-cell" style="background:${sequentialColor(p)}" title="${(p * 100).toFixed(1)}%"></span>`).join("")}
      </span>
    </div>`;
  return `<div class="heatmap">${header}${body}</div>`;
}

export function render(container) {
  container.innerHTML = `
    <p class="step-eyebrow">Step 7 of 7</p>
    <h1 class="step-title">End-to-end inference — the generation loop</h1>

    <div class="prose">
      <p>
        Step 6 ended with logits for the next token: raw, unnormalized
        scores, one per vocabulary entry. This step closes the loop —
        turning those logits into an actual chosen token, appending it, and
        repeating. That loop, run over and over, is <b>generation</b> — it's
        exactly what's happening, one token at a time, whenever any LLM
        "writes" something.
      </p>
      <p>
        Our weights are random and untrained, so the text this produces
        will be nonsense. That's expected and fine — the entire point of
        this step is that the <i>mechanism</i> is fully real and complete,
        identical to what a trained model does; only the numbers inside are
        meaningless.
      </p>

      <h3>Try it</h3>
    </div>

    <div class="panel">
      <h4>Shared settings</h4>
      <div class="field">
        <label for="corpus-input">Corpus (vocabulary)</label>
        <textarea id="corpus-input" rows="2">the quick brown fox jumps over the lazy dog</textarea>
      </div>
      <div class="field">
        <label for="text-input">Text so far (also the generation prompt below)</label>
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
    </div>

    <div class="prose">
      <h3>1. From logits to probabilities: temperature + softmax</h3>
      <p>
        Softmax (from Step 3) turns arbitrary scores into a proper
        probability distribution — positive, summing to 100%. Before that,
        we divide every logit by a <b>temperature</b>: <code>softmax(logits
        / T)</code>. Low temperature (below 1) sharpens the distribution —
        the model's current favorite gets pushed toward 100%. High
        temperature (above 1) flattens it — every token becomes more
        equally likely. <code>T = 1</code> leaves the distribution
        unchanged.
      </p>
      <div class="field" style="max-width:320px">
        <label for="temp-input">Temperature: <span id="temp-value"></span></label>
        <input id="temp-input" type="range" min="0.1" max="2" step="0.1" value="1" style="width:100%" />
      </div>
    </div>

    <div class="panel">
      <h4>Probability distribution over the vocabulary (last position)</h4>
      <div id="prob-output"></div>
    </div>

    <div class="prose">
      <h3>2. Turning probabilities into a choice</h3>
      <p>
        <b>Greedy</b> decoding always takes the single highest-probability
        token — deterministic, same input always gives the same output.
        <b>Sampling</b> instead treats the distribution as a weighted
        lottery: a token sitting at 40% probability wins about 40% of the
        time you draw, not every time. Optionally restrict the lottery to
        only the <code>top-k</code> highest-probability tokens first, so a
        long tail of near-zero options never gets picked purely by bad luck.
      </p>
      <p class="prose" style="margin:4px 0; font-size:13px" id="greedy-note"></p>
    </div>

    <div class="prose">
      <h3>3. The actual generation loop</h3>
      <p>
        Predict the next token for the current text &rarr; append it &rarr;
        the sequence is now one token longer &rarr; predict again from
        scratch on the new, longer sequence &rarr; repeat. Every single
        iteration re-runs the <i>entire</i> model (embeddings through every
        block) on the whole sequence so far — real production systems cache
        earlier work to avoid redoing it (a technique called KV caching),
        which we skip here for clarity.
      </p>
    </div>

    <div class="panel">
      <h4>Generate</h4>
      <div class="field">
        <label>Strategy</label>
        <div class="radio-row">
          <label><input type="radio" name="strategy" value="sample" checked /> Sample</label>
          <label><input type="radio" name="strategy" value="greedy" /> Greedy</label>
        </div>
      </div>
      <div class="field" style="max-width:220px">
        <label for="topk-select">Top-k (sample mode only)</label>
        <select id="topk-select">
          <option value="0">off (full distribution)</option>
          <option value="3">3</option>
          <option value="5" selected>5</option>
          <option value="10">10</option>
        </select>
      </div>
      <div class="field" style="max-width:220px">
        <label for="steps-select">Tokens to generate</label>
        <select id="steps-select">
          <option value="10">10</option>
          <option value="20" selected>20</option>
          <option value="30">30</option>
        </select>
      </div>
      <button class="nav-btn primary" id="generate-btn" type="button">Generate</button>

      <div style="margin-top:16px">
        <p class="prose" style="margin:0 0 6px; font-size:13px">Generated text</p>
        <div class="generated-text" id="generated-text">Click Generate.</div>
      </div>

      <div style="margin-top:14px">
        <p class="prose" style="margin:0 0 6px; font-size:13px">Step-by-step trace (scroll for more)</p>
        <div class="trace-log" id="trace-log"></div>
      </div>
    </div>

    <details class="prose">
      <summary>Top-p sampling, why real output isn't gibberish, and wrapping up</summary>
      <p>
        <b>Top-p (nucleus) sampling</b>, often used alongside or instead of
        top-k, keeps the smallest set of highest-probability tokens whose
        probabilities add up to some threshold <code>p</code> (e.g. 90%) —
        adaptive per step, unlike top-k's fixed count. Production systems
        commonly combine temperature, top-k, and top-p together, plus
        repetition penalties and other decoding tricks layered on top of
        this exact same core loop.
      </p>
      <p>
        <b>Why a real model's output isn't gibberish:</b> every weight
        matrix here — token embeddings, Q/K/V projections, feedforward
        weights, the lot — is deterministic noise standing in for what
        training actually produces. Training repeatedly runs this exact
        forward pass, compares the predicted next-token probabilities
        against real text, and nudges every one of these matrices very
        slightly to make the correct next token more likely — billions of
        times, over enormous amounts of text. Nothing about the
        architecture changes; only the numbers inside these same matrices
        do.
      </p>
      <p>
        <b>What you've built:</b> a tokenizer, embeddings with positional
        encoding, scaled dot-product self-attention, multi-head attention,
        LayerNorm, a feedforward network, residual connections, a stack of
        transformer blocks, an output projection tied back to the
        embedding table, and a real autoregressive sampling loop — every
        mechanical piece of a GPT-style language model, run end to end, in
        the browser, from scratch.
      </p>
    </details>
  `;

  const corpusInput = container.querySelector("#corpus-input");
  const textInput = container.querySelector("#text-input");
  const sizeSelect = container.querySelector("#size-select");
  const headsSelect = container.querySelector("#heads-select");
  const hiddenSelect = container.querySelector("#hidden-select");
  const blocksSelect = container.querySelector("#blocks-select");
  const tempInput = container.querySelector("#temp-input");
  const tempValue = container.querySelector("#temp-value");
  const probOutput = container.querySelector("#prob-output");
  const greedyNote = container.querySelector("#greedy-note");
  const topkSelect = container.querySelector("#topk-select");
  const stepsSelect = container.querySelector("#steps-select");
  const generateBtn = container.querySelector("#generate-btn");
  const generatedText = container.querySelector("#generated-text");
  const traceLog = container.querySelector("#trace-log");

  function syncHeadsSelect(size) {
    const prev = headsSelect.value ? parseInt(headsSelect.value, 10) : null;
    const opts = divisors(size);
    headsSelect.innerHTML = opts.map((d) => `<option value="${d}">${d}</option>`).join("");
    const fallback = opts.includes(2) ? 2 : opts[0];
    headsSelect.value = String(opts.includes(prev) ? prev : fallback);
  }

  function currentConfig() {
    const { chars, charToId } = buildVocab(corpusInput.value);
    const size = parseInt(sizeSelect.value, 10);
    syncHeadsSelect(size);
    const numHeads = parseInt(headsSelect.value, 10);
    const headDim = size / numHeads;
    const hiddenMultiplier = parseInt(hiddenSelect.value, 10);
    const numBlocks = parseInt(blocksSelect.value, 10);
    return { chars, charToId, size, numHeads, headDim, hiddenMultiplier, numBlocks };
  }

  function update() {
    tempValue.textContent = parseFloat(tempInput.value).toFixed(1);
    const { chars, charToId, size, numHeads, headDim, hiddenMultiplier, numBlocks } = currentConfig();
    const text = textInput.value;
    const positions = Array.from(text);

    const unknown = Array.from(new Set(text)).filter((ch) => !charToId.has(ch));
    if (positions.length === 0) {
      probOutput.innerHTML = `<p class="prose">Type some text above.</p>`;
      greedyNote.textContent = "";
      return;
    }
    if (unknown.length > 0) {
      probOutput.innerHTML = `<div class="callout warn">Text uses a character not in the corpus: ${unknown.map((c) => `<code>${escapeHtml(display(c))}</code>`).join(" ")}.</div>`;
      greedyNote.textContent = "";
      return;
    }

    const logits = runModel(positions, charToId, chars, size, numHeads, headDim, hiddenMultiplier, numBlocks);
    const temperature = parseFloat(tempInput.value);
    const probs = softmaxWithTemperature(logits, temperature);
    probOutput.innerHTML = renderProbBar(chars, probs);

    const bestIdx = logits.indexOf(Math.max(...logits));
    greedyNote.innerHTML = `Greedy would currently pick <code>${escapeHtml(display(chars[bestIdx]))}</code> — and notice that doesn't change as you move the temperature slider above. Temperature only reshapes the distribution's spread; greedy only ever looks at which single entry is largest, which temperature never reorders.`;
  }

  function runGeneration() {
    const { chars, charToId, size, numHeads, headDim, hiddenMultiplier, numBlocks } = currentConfig();
    const promptText = textInput.value;
    const positions = Array.from(promptText);

    const unknown = Array.from(new Set(promptText)).filter((ch) => !charToId.has(ch));
    if (positions.length === 0 || unknown.length > 0) {
      generatedText.textContent = "Fix the text/corpus above first (empty text or a character outside the vocabulary).";
      traceLog.innerHTML = "";
      return;
    }

    const temperature = parseFloat(tempInput.value);
    const strategy = container.querySelector('input[name="strategy"]:checked').value;
    const topK = parseInt(topkSelect.value, 10);
    const numSteps = parseInt(stepsSelect.value, 10);

    const seq = positions.slice();
    const traceRows = [];
    for (let s = 0; s < numSteps; s++) {
      const logits = runModel(seq, charToId, chars, size, numHeads, headDim, hiddenMultiplier, numBlocks);
      let probs = softmaxWithTemperature(logits, temperature);
      let chosenIdx;
      if (strategy === "greedy") {
        chosenIdx = probs.indexOf(Math.max(...probs));
      } else {
        probs = applyTopK(probs, topK);
        chosenIdx = sampleIndex(probs);
      }
      const sorted = chars.map((ch, i) => [ch, probs[i]]).sort((a, b) => b[1] - a[1]);
      const runnerUp = sorted.find(([ch]) => ch !== chars[chosenIdx]) || sorted[0];
      traceRows.push(`<div class="trace-row">pos ${seq.length}: predicted <b>${escapeHtml(display(chars[chosenIdx]))}</b> (${(probs[chosenIdx] * 100).toFixed(1)}%) — runner-up <b>${escapeHtml(display(runnerUp[0]))}</b> (${(runnerUp[1] * 100).toFixed(1)}%)</div>`);
      seq.push(chars[chosenIdx]);
    }

    generatedText.innerHTML = `<span class="prompt-part">${escapeHtml(promptText)}</span><span class="generated-part">${escapeHtml(seq.slice(positions.length).join(""))}</span>`;
    traceLog.innerHTML = traceRows.join("");
  }

  corpusInput.addEventListener("input", update);
  textInput.addEventListener("input", update);
  sizeSelect.addEventListener("change", update);
  headsSelect.addEventListener("change", update);
  hiddenSelect.addEventListener("change", update);
  blocksSelect.addEventListener("change", update);
  tempInput.addEventListener("input", update);
  generateBtn.addEventListener("click", runGeneration);
  update();
}
