// Step 5 — LayerNorm, feedforward network, and residual connections.
//
// Attention (Steps 3-4) produces one new, context-aware vector per
// position. This step covers the three ingredients that sit around
// attention in a real transformer block, each solving its own problem:
// keeping numbers well-scaled (LayerNorm), giving each position room to
// "think" on its own (feedforward network), and letting information skip
// past a layer unchanged if needed (residual connections). Step 6 wires
// all of this — plus attention — into one repeatable block.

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

// Single-head self-attention, exactly like Step 3 — reused here purely to
// produce realistic "post-attention" vectors to feed into this step's demos.
function computeAttentionOutput(positions, charToId, size, causal) {
  const vectors = positions.map((ch, pos) => combinedVector(ch, pos, charToId, size));
  const Q = vectors.map((v) => project(v, 1, size));
  const K = vectors.map((v) => project(v, 2, size));
  const V = vectors.map((v) => project(v, 3, size));
  const n = positions.length;
  const masked = Q.map((_, i) => K.map((_, j) => causal && j > i));
  const scores = Q.map((q, i) => K.map((k, j) => (masked[i][j] ? -Infinity : dot(q, k) / Math.sqrt(size))));
  const weights = scores.map((row) => softmaxRow(row));
  return weights.map((wRow) => {
    const out = new Array(size).fill(0);
    for (let j = 0; j < n; j++) for (let k = 0; k < size; k++) out[k] += wRow[j] * V[j][k];
    return out;
  });
}

function layerNorm(vec) {
  const n = vec.length;
  const mean = vec.reduce((a, b) => a + b, 0) / n;
  const variance = vec.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
  const eps = 1e-5;
  const normalized = vec.map((v) => (v - mean) / Math.sqrt(variance + eps));
  return { mean, variance, normalized };
}

function feedForward(vec, hiddenMultiplier) {
  const size = vec.length;
  const hiddenSize = size * hiddenMultiplier;
  const hiddenPre = project(vec, 501, hiddenSize);
  const hiddenPost = hiddenPre.map((v) => Math.max(0, v));
  const out = project(hiddenPost, 502, size);
  return { hiddenPre, hiddenPost, out };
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

export function render(container) {
  container.innerHTML = `
    <p class="step-eyebrow">Step 5 of 7</p>
    <h1 class="step-title">LayerNorm, feedforward, and residual connections</h1>

    <div class="prose">
      <p>
        Attention gives every position a new vector, built from a blend of
        other positions' content. Three more ingredients sit around that
        attention step in a real transformer, each fixing a separate
        problem. We'll look at each on its own here; Step 6 assembles all
        of them (plus attention) into one repeatable block.
      </p>

      <h3>Try it</h3>
      <p>These settings feed all three sections below.</p>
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
          <option value="4" selected>4</option>
          <option value="8">8</option>
          <option value="16">16</option>
        </select>
      </div>
      <div class="field" style="max-width:260px">
        <label for="pos-select">Position to inspect closely below</label>
        <select id="pos-select"></select>
      </div>
      <p class="prose" style="margin:4px 0 0; font-size:13px">
        The vectors below are this text's single-head attention output —
        exactly what Step 3 computed, used here as a realistic starting
        point.
      </p>
    </div>

    <div class="prose">
      <h3>1. Keeping the numbers well-behaved (LayerNorm)</h3>
      <p>
        Stack enough layers of matrix multiplications on top of each other
        (which is exactly what a deep transformer does) and the scale of
        the numbers can drift — some vectors end up huge, some tiny, some
        off-center from zero. That makes training unstable, the same way
        it's hard to compare a test scored out of 10 against one scored out
        of 1000 without putting them on the same scale first.
      </p>
      <p>
        <b>Layer Normalization (LayerNorm)</b> fixes this per position,
        independently of every other position: take one position's vector,
        subtract its own average (<b>mean</b>) and divide by its own spread
        (<b>standard deviation</b>), so it ends up centered on 0 with a
        consistent scale.
      </p>
    </div>

    <div class="panel">
      <h4>LayerNorm, worked on the selected position</h4>
      <div id="layernorm-output"></div>
    </div>

    <div class="prose">
      <h3>2. Giving each position room to think alone (feedforward network)</h3>
      <p>
        Attention's output is a weighted <i>average</i> of other positions'
        content — which is inherently limited: averaging things together is
        a "straight-line" (linear) operation, no matter how cleverly you
        pick the weights. The <b>feedforward network</b> (sometimes called
        an MLP) gives each position a chance to do something less
        straight-line with its own vector, in isolation from every other
        position.
      </p>
      <p>
        The recipe: expand the vector to a bigger size (a wider space to
        work in), apply an <b>activation function</b> — a simple nonlinear
        rule applied number by number — then shrink back down to the
        original size. We'll use the simplest activation, <b>ReLU</b>:
        <code>ReLU(x) = max(0, x)</code> — literally "keep positive numbers,
        zero out negative ones."
      </p>
      <p>
        The nonlinearity matters more than it looks: two matrix multiplies
        back-to-back with nothing nonlinear between them collapse into just
        one bigger matrix multiply — no extra capability. The activation
        function is what stops that collapse and lets the network represent
        genuinely richer functions than a straight line.
      </p>
      <div class="field" style="max-width:220px">
        <label for="hidden-select">Hidden layer size (multiple of d_model)</label>
        <select id="hidden-select">
          <option value="2">2&times;</option>
          <option value="4" selected>4&times;</option>
        </select>
      </div>
    </div>

    <div class="panel">
      <h4>Feedforward network, worked on the selected position</h4>
      <div id="ffn-output"></div>
    </div>

    <div class="prose">
      <h3>3. Letting information skip past unchanged (residual connections)</h3>
      <p>
        Picture a highway with occasional off-ramps: traffic that has
        nothing to do at an off-ramp just stays on the highway and
        continues straight through. A <b>residual connection</b> (or "skip
        connection") gives a layer the same option — instead of a layer's
        output <i>replacing</i> the input, it gets <i>added on top of</i>
        the original input: <code>output = input + layer(input)</code>.
      </p>
      <p>
        This matters once you stack many layers (Step 6 stacks several
        full blocks): a layer that hasn't learned anything useful yet can
        contribute close to nothing and the original signal still passes
        through untouched, rather than every layer being forced to
        perfectly reconstruct everything it received just to avoid losing
        it.
      </p>
    </div>

    <div class="panel">
      <h4>Residual connection: input + feedforward output</h4>
      <div id="residual-output"></div>
    </div>

    <details class="prose">
      <summary>The exact LayerNorm formula, real activation functions, and pre-norm vs. post-norm</summary>
      <p>
        <b>LayerNorm:</b> for a vector <code>x</code> with mean <code>&mu;</code>
        and variance <code>&sigma;&sup2;</code> (both computed across that
        one vector's own numbers), <code>LayerNorm(x) = &gamma; &middot;
        (x &minus; &mu;) / &radic;(&sigma;&sup2; + &epsilon;) + &beta;</code>.
        <code>&epsilon;</code> is a tiny constant (like 1e-5) purely to
        avoid dividing by zero. <code>&gamma;</code> (scale) and
        <code>&beta;</code> (shift) are learned per-dimension numbers —
        initialized to 1 and 0, so before training LayerNorm's own
        adjustment does nothing and the output is just the plain
        normalized vector, exactly what's shown above.
      </p>
      <p>
        <b>Real activation functions:</b> ReLU is simple but has a sharp
        corner at 0. Most current LLMs use smoother variants — <b>GELU</b>
        (GPT-2, GPT-3, BERT) or <b>SwiGLU</b> (Llama, PaLM, and others) —
        which behave similarly (small/negative inputs suppressed, large
        positive inputs pass through) but curve smoothly instead of
        snapping at exactly zero, which tends to help training.
      </p>
      <p>
        <b>Pre-norm vs. post-norm:</b> we applied LayerNorm and then fed the
        result into the feedforward network, matching how GPT-style models
        do it: <code>x = x + Sublayer(LayerNorm(x))</code> ("pre-norm").
        The original 2017 Transformer paper normalized <i>after</i> the
        residual add instead: <code>x = LayerNorm(x + Sublayer(x))</code>
        ("post-norm"). Pre-norm has become the near-universal choice in
        modern LLMs because it trains more stably as models get deeper —
        Step 6 uses pre-norm throughout.
      </p>
    </details>
  `;

  const corpusInput = container.querySelector("#corpus-input");
  const textInput = container.querySelector("#text-input");
  const sizeSelect = container.querySelector("#size-select");
  const posSelect = container.querySelector("#pos-select");
  const hiddenSelect = container.querySelector("#hidden-select");
  const layernormOutput = container.querySelector("#layernorm-output");
  const ffnOutput = container.querySelector("#ffn-output");
  const residualOutput = container.querySelector("#residual-output");

  function update() {
    const { charToId } = buildVocab(corpusInput.value);
    const size = parseInt(sizeSelect.value, 10);
    const hiddenMultiplier = parseInt(hiddenSelect.value, 10);
    const text = textInput.value;
    const positions = Array.from(text);

    const unknown = Array.from(new Set(text)).filter((ch) => !charToId.has(ch));
    const targets = [layernormOutput, ffnOutput, residualOutput];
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

    const attnOutput = computeAttentionOutput(positions, charToId, size, true);
    const x = attnOutput[selPos];

    // ---- 1. LayerNorm ----
    const { mean, variance, normalized } = layerNorm(x);
    const xDomain = maxAbs([[{ values: x }], [{ values: normalized }]]);
    layernormOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px">Input <code>x</code> (pos ${selPos}'s attention output)</p>
      ${renderHeatmap([{ label: "x", values: x }], size, xDomain)}
      <p class="prose" style="margin:10px 0 4px; font-size:13px">
        mean = ${mean.toFixed(3)}, variance = ${variance.toFixed(3)}
      </p>
      <div class="callout" style="font-family:'SF Mono',Menlo,Consolas,monospace; font-size:12.5px; overflow-x:auto; white-space:nowrap">
        normalized[0] = (x[0] &minus; mean) / &radic;(variance + &epsilon;)<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= (${x[0].toFixed(3)} &minus; ${mean.toFixed(3)}) / &radic;(${variance.toFixed(3)} + 1e-5)<br/>
        &nbsp;&nbsp;&nbsp;&nbsp;= ${normalized[0].toFixed(3)}
      </div>
      <p class="prose" style="margin:10px 0 4px; font-size:13px">Full normalized vector (&gamma;=1, &beta;=0 since untrained, so this is the final LayerNorm output too):</p>
      ${renderHeatmap([{ label: "normalized", values: normalized }], size, xDomain, { showHeader: false })}
    `;

    // ---- 2. Feedforward network ----
    const { hiddenPre, hiddenPost, out } = feedForward(normalized, hiddenMultiplier);
    const hiddenDomain = maxAbs([[{ values: hiddenPre }], [{ values: hiddenPost }]]);
    ffnOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px">Expand: normalized vector (${size} numbers) &times; W1 &rarr; hidden vector (${size * hiddenMultiplier} numbers)</p>
      ${renderHeatmap([{ label: "hidden (pre-activation)", values: hiddenPre }], size * hiddenMultiplier, hiddenDomain)}
      <p class="prose" style="margin:10px 0 4px; font-size:13px">
        Apply ReLU to every number: hidden[0] = max(0, ${hiddenPre[0].toFixed(3)}) = ${hiddenPost[0].toFixed(3)}
      </p>
      ${renderHeatmap([{ label: "hidden (after ReLU)", values: hiddenPost }], size * hiddenMultiplier, hiddenDomain, { showHeader: false })}
      <p class="prose" style="margin:10px 0 4px; font-size:13px">Shrink back: hidden vector (${size * hiddenMultiplier} numbers) &times; W2 &rarr; back to ${size} numbers</p>
      ${renderHeatmap([{ label: "FFN output", values: out }], size, maxAbs([[{ values: out }]]))}
    `;

    // ---- 3. Residual connection ----
    const residual = x.map((v, k) => v + out[k]);
    const resDomain = maxAbs([[{ values: x }], [{ values: out }], [{ values: residual }]]);
    residualOutput.innerHTML = `
      <p class="prose" style="margin:4px 0; font-size:13px">input (this position's attention output, before LayerNorm)</p>
      ${renderHeatmap([{ label: "x", values: x }], size, resDomain)}
      <div class="heatmap-plus">+</div>
      <p class="prose" style="margin:4px 0; font-size:13px">feedforward output</p>
      ${renderHeatmap([{ label: "FFN(x)", values: out }], size, resDomain, { showHeader: false })}
      <div class="heatmap-eq">=</div>
      <p class="prose" style="margin:4px 0; font-size:13px"><b>block output — what continues to the next layer</b></p>
      ${renderHeatmap([{ label: "x + FFN(x)", values: residual }], size, resDomain, { showHeader: false })}
    `;
  }

  corpusInput.addEventListener("input", update);
  textInput.addEventListener("input", update);
  sizeSelect.addEventListener("change", update);
  posSelect.addEventListener("change", update);
  hiddenSelect.addEventListener("change", update);
  update();
}
