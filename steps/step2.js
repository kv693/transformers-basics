// Step 2 — Embeddings + positional encoding.
//
// Picks up where Step 1 left off: a sequence of bare integer token ids.
// This step turns each id into a list of numbers (the embedding), then
// adds a second list that encodes *where* the token sits in the sequence
// (the positional encoding).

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

// Stand-in for "randomly initialized weights": same (id, dim) always gives
// the same number back, so the picture is stable, but there's no learned
// structure in it at all — which is realistic, since this model is untrained.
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
    <p class="step-eyebrow">Step 2 of 7</p>
    <h1 class="step-title">Turning token ids into something meaningful</h1>

    <div class="prose">
      <p>
        In Step 1, <code>"the fox"</code> became <code>[20, 8, 5, 0, 6, 15, 24]</code>.
        Here's the problem with stopping there: <code>20</code> is just a
        label. It's not "bigger" or "more" than <code>5</code> in any
        meaningful sense — it's like a locker number. Locker <code>20</code>
        isn't related to locker <code>5</code> just because 20 &gt; 5.
      </p>
      <p>
        A single number also can't hold much information. So instead of
        describing a token with <i>one</i> number, we describe it with a
        <i>whole list</i> of numbers — say, 4 of them instead of 1. That
        gives us room to eventually capture something real: how a token is
        typically used, what it tends to appear near, and so on. That list
        of numbers is called an <b>embedding</b>.
      </p>
    </div>

    <div class="panel">
      <h4>Look at one token's embedding</h4>
      <div class="field" style="max-width:260px">
        <label for="token-select">Pick a token from the vocabulary below</label>
        <select id="token-select"></select>
      </div>
      <p class="prose" style="margin:0 0 8px; font-size:13px">
        Below, each colored square is one number from that token's list.
        We call each slot in the list a <b>dimension</b> — "dim" for short.
        Dim 0 is the 1st number, dim 1 is the 2nd, dim 2 is the 3rd, and so
        on. That's all "dim" means here: which position in the list you're
        looking at, labeled along the top.
      </p>
      <div id="single-token-output"></div>
    </div>

    <div class="prose">
      <p>
        Each number in that list is meaningless <i>on its own</i>. What
        matters is the whole pattern together — and right now, that pattern
        is random, because this model has never been trained. In a trained
        model, this exact same lookup happens, except the numbers have been
        adjusted, bit by bit, over millions of examples, until tokens that
        get used in similar ways end up with similar lists of numbers.
        We're only building the plumbing here, not the training — so ours
        stays random, but the mechanism is identical.
      </p>
      <p>
        That list of numbers lives in a lookup table — one row per token in
        the vocabulary. Every token gets its own fixed-size list:
      </p>
    </div>

    <div class="panel">
      <h4>The full lookup table</h4>
      <div class="field">
        <label for="corpus-input">Corpus (defines the vocabulary, same as Step 1)</label>
        <textarea id="corpus-input" rows="2">the quick brown fox jumps over the lazy dog</textarea>
      </div>
      <div class="field" style="max-width:220px">
        <label for="size-select">Numbers per token</label>
        <select id="size-select">
          <option value="4" selected>4</option>
          <option value="8">8</option>
          <option value="16">16</option>
        </select>
      </div>
      <p class="prose" style="margin:4px 0 8px; font-size:13px">
        Red = positive, blue = negative, pale = near zero. Hover any square for its exact value.
      </p>
      <div id="embedding-table-output"></div>
      <p class="prose" style="margin:10px 0 0; font-size:13px">
        <b>The technical name for "how many dims each token has" is <code>d_model</code></b>
        (short for "model dimension" — it's literally just a count, e.g.
        <code>d_model = 8</code> means every token's list has 8 dims, dim 0
        through dim 7). Real models use 768 to well over 10,000 dims — we
        use 4&ndash;16 here purely so every number fits on screen.
      </p>
    </div>

    <div class="prose">
      <h3>Order still isn't captured</h3>
      <p>
        Embeddings solve "what does this token mean," but not "where is it."
        The next step (attention) combines information across tokens based
        on how similar they are — not based on where they sit. Left alone,
        it would treat <code>"cat sat mat"</code> and <code>"mat sat cat"</code>
        identically, because as a set of tokens, they're the same.
      </p>
      <p>
        The fix: give every <i>position</i> (1st token, 2nd token, 3rd
        token, ...) its own fixed, repeating numeric pattern, and add that
        pattern into the embedding. Position 0 always gets the same
        pattern, position 1 always gets a different one, and so on — no
        training needed, it's just arithmetic based on the position number.
      </p>
    </div>

    <div class="panel">
      <h4>Positional pattern for each position in your text</h4>
      <div class="field">
        <label for="text-input">Text</label>
        <input id="text-input" type="text" value="the fox" />
      </div>
      <div id="pe-output"></div>
    </div>

    <details class="prose">
      <summary>Curious about the exact formula, and how real models do this?</summary>
      <p>
        <code>pos</code> is the position number (0, 1, 2, ...). <code>i</code>
        picks which <i>pair</i> of dimensions we're filling in — dims 0&amp;1
        are pair <code>i=0</code>, dims 2&amp;3 are pair <code>i=1</code>, and
        so on. The <code>10000^(2i/size)</code> part just computes a
        different <b>speed</b> for each pair: pair 0 is fast, later pairs are
        progressively slower. With <code>size = 8</code> (4 pairs), the
        speeds come out as a clean sequence: 1, 0.1, 0.01, 0.001.
      </p>
      <table class="vocab-table">
        <tr><th>dims</th><th>speed</th><th>pos 0&rarr;1</th><th>pos 0&rarr;2</th></tr>
        <tr><td>0, 1</td><td>1</td><td>swings a lot (sin 1 = 0.84)</td><td>swings more (sin 2 = 0.91)</td></tr>
        <tr><td>2, 3</td><td>0.1</td><td>barely moves (sin 0.1 = 0.10)</td><td>still small (sin 0.2 = 0.20)</td></tr>
        <tr><td>4, 5</td><td>0.01</td><td>nearly frozen</td><td>nearly frozen</td></tr>
        <tr><td>6, 7</td><td>0.001</td><td>frozen</td><td>frozen</td></tr>
      </table>
      <p>
        <b>Think of it as a multi-handed clock.</b> Dims 0&ndash;1 are the
        second hand — they sweep fast and change on every position. Dims
        2&ndash;3 are the minute hand, slower. Dims 6&ndash;7 are the hour
        hand, barely moving across a short sequence. Reading <i>all the
        hands at once</i> gives every position a combination that's
        essentially never repeated — just like a clock face pins down a
        unique moment in time. And it's why nearby positions look similar
        but not identical: position 5 and position 6 agree on the slow
        hands and differ only on the fast one, the same way 3:00:05 and
        3:00:06 look almost the same on a clock face. Try switching the
        "numbers per token" dropdown above to 8 and compare columns 0&ndash;1
        vs. 6&ndash;7 in the heatmap — you'll see the fast columns' colors
        change from row to row, while the slow columns barely change at all.
      </p>
      <p>
        This specific fixed-wave version is what the original 2017 "Attention
        Is All You Need" paper used. It's not the only option:
      </p>
      <p>
        <b>GPT-2's alternative — a learned table instead of a formula.</b>
        Instead of computing position 5's pattern with sin/cos, GPT-2 builds
        a <i>second</i> embedding table — same idea as the token embedding
        table above, except the row index is a position number instead of a
        token id. Row 5 is "whatever numbers position 5 currently has,"
        starting random and adjusted by training, exactly like token
        embeddings. The catch: it only has rows for positions seen during
        training — feed it a longer sequence and there's no row to look up.
        The sine/cosine version has no such ceiling, since it's pure
        arithmetic: you can compute position 47,000 even having only
        trained on sequences of length 2048.
      </p>
      <p>
        <b>RoPE — rotating instead of adding.</b> Rather than adding a
        position vector on top of the embedding, RoPE treats pairs of
        dimensions as (x, y) coordinates and <i>rotates</i> them by an angle
        proportional to the position — like turning a dial. The useful
        property: the rotation <i>difference</i> between token 3 and token 5
        is exactly the same as between token 30 and token 32 (both "2
        positions apart"), so the model learns relative distance directly.
        Many current models (Llama and others) use this because it tends to
        generalize better to long sequences.
      </p>
      <p>
        All three exist to solve the exact same problem — attention (next
        step) needs to be told, from outside itself, where each token sits.
      </p>
    </details>

    <div class="prose">
      <h3>Putting the two together</h3>
      <p>
        The last step is the simplest one: add the token's embedding and
        its position's pattern together, number by number. Whatever comes
        out is what actually gets fed into the transformer.
      </p>
    </div>

    <div class="panel">
      <h4>Token embedding + positional pattern = model input</h4>
      <div id="combined-output"></div>
    </div>
  `;

  const corpusInput = container.querySelector("#corpus-input");
  const textInput = container.querySelector("#text-input");
  const sizeSelect = container.querySelector("#size-select");
  const tokenSelect = container.querySelector("#token-select");
  const singleTokenOutput = container.querySelector("#single-token-output");
  const embeddingTableOutput = container.querySelector("#embedding-table-output");
  const peOutput = container.querySelector("#pe-output");
  const combinedOutput = container.querySelector("#combined-output");

  let currentVocab = null;

  function syncTokenSelect(chars, charToId) {
    const prevChar = tokenSelect.value !== "" && currentVocab ? currentVocab.chars[parseInt(tokenSelect.value, 10)] : null;
    tokenSelect.innerHTML = chars.map((ch) => `<option value="${charToId.get(ch)}">${escapeHtml(display(ch))} (id ${charToId.get(ch)})</option>`).join("");
    if (prevChar !== null && charToId.has(prevChar)) {
      tokenSelect.value = String(charToId.get(prevChar));
    }
    currentVocab = { chars, charToId };
  }

  function update() {
    const { chars, charToId } = buildVocab(corpusInput.value);
    const size = parseInt(sizeSelect.value, 10);
    const text = textInput.value;

    if (chars.length === 0) {
      tokenSelect.innerHTML = "";
      singleTokenOutput.innerHTML = `<p class="prose">Empty corpus — nothing to pick from yet.</p>`;
      embeddingTableOutput.innerHTML = `<p class="prose">Empty corpus — nothing to build a vocabulary from yet.</p>`;
    } else {
      syncTokenSelect(chars, charToId);
      const id = parseInt(tokenSelect.value, 10);
      const ch = chars[id];
      singleTokenOutput.innerHTML = `
        <p class="prose" style="margin:4px 0 8px">
          Token <code>${escapeHtml(display(ch))}</code> (id ${id}) as a list of ${size} numbers — this exact list is what "meaning" looks like to the model, before any training happens:
        </p>
        ${renderHeatmap([{ label: `${escapeHtml(display(ch))}`, values: tokenEmbedding(id, size) }], size, 1, { showHeader: true })}
      `;

      const rows = chars.map((c) => {
        const cid = charToId.get(c);
        return { label: `${cid}: ${display(c)}`, values: tokenEmbedding(cid, size) };
      });
      embeddingTableOutput.innerHTML = renderHeatmap(rows, size, 1);
    }

    // positional encoding for the typed text
    const positions = Array.from(text);
    if (positions.length === 0) {
      peOutput.innerHTML = `<p class="prose">Type some text above.</p>`;
    } else {
      const peRows = positions.map((ch, pos) => ({ label: `pos ${pos}: ${display(ch)}`, values: positionalEncoding(pos, size) }));
      peOutput.innerHTML = renderHeatmap(peRows, size, 1);
    }

    // combined
    const unknown = Array.from(new Set(text)).filter((ch) => !charToId.has(ch));
    if (positions.length === 0) {
      combinedOutput.innerHTML = `<p class="prose">Nothing to combine yet.</p>`;
    } else if (unknown.length > 0) {
      combinedOutput.innerHTML = `
        <div class="callout warn">
          <code>${escapeHtml(text)}</code> uses a character not in the corpus above
          (${unknown.map((c) => `<code>${escapeHtml(display(c))}</code>`).join(" ")}) — add it to the corpus, or change the text.
        </div>`;
    } else {
      const embRows = positions.map((ch, pos) => ({ label: `pos ${pos}: ${display(ch)}`, values: tokenEmbedding(charToId.get(ch), size) }));
      const peRows = positions.map((ch, pos) => ({ label: `pos ${pos}: ${display(ch)}`, values: positionalEncoding(pos, size) }));
      const sumRows = positions.map((ch, pos) => ({
        label: `pos ${pos}: ${display(ch)}`,
        values: embRows[pos].values.map((v, k) => v + peRows[pos].values[k]),
      }));
      combinedOutput.innerHTML = `
        <p class="prose" style="margin:4px 0; font-size:13px">token embedding</p>
        ${renderHeatmap(embRows, size, 1)}
        <div class="heatmap-plus">+</div>
        <p class="prose" style="margin:4px 0; font-size:13px">positional pattern</p>
        ${renderHeatmap(peRows, size, 1)}
        <div class="heatmap-eq">=</div>
        <p class="prose" style="margin:4px 0; font-size:13px"><b>model input</b></p>
        ${renderHeatmap(sumRows, size, 2)}
      `;
    }
  }

  corpusInput.addEventListener("input", update);
  textInput.addEventListener("input", update);
  sizeSelect.addEventListener("change", update);
  tokenSelect.addEventListener("change", update);
  update();
}
