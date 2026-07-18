// Step 1 — Tokenization: text <-> integers.
//
// This is the "01_tokenizer.py" logic, ported to JS so it runs live in the
// browser: build a character-level vocabulary from a corpus, then encode /
// decode any text against it, with every token colored consistently.

const COLORS = [
  "var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)",
  "var(--series-5)", "var(--series-6)", "var(--series-7)", "var(--series-8)",
];

function buildVocab(corpus) {
  const chars = Array.from(new Set(corpus)).sort();
  const charToId = new Map(chars.map((ch, i) => [ch, i]));
  return { chars, charToId };
}

function display(ch) {
  // Make whitespace visible instead of collapsing invisibly in a chip.
  // These are stand-in glyphs for display only — the real token is still
  // the space/newline character itself, distinct from any visible "." or
  // other character with its own id (hover a chip to see the raw char).
  if (ch === " ") return "␣"; // U+2423 OPEN BOX, the conventional "space" symbol
  if (ch === "\n") return "↵"; // return arrow stand-in for newline
  return ch;
}

function labelFor(ch) {
  if (ch === " ") return "space character (U+0020)";
  if (ch === "\n") return "newline character (U+000A)";
  return `character ${JSON.stringify(ch)}`;
}

function colorForId(id) {
  return COLORS[id % COLORS.length];
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function render(container) {
  container.innerHTML = `
    <p class="step-eyebrow">Step 1 of 7</p>
    <h1 class="step-title">Tokenization — text &harr; integers</h1>

    <div class="prose">
      <p>
        Neural networks only understand numbers — vectors, matrices, tensors.
        Text isn't a number, so before a transformer can touch a sentence,
        something has to translate it into a sequence of integers. That
        translator is called a <b>tokenizer</b>.
      </p>
      <p>
        Each integer is a <b>token id</b>, and it indexes into a fixed
        <b>vocabulary</b> — the complete list of "units" the model knows
        about. You choose the granularity of a unit:
      </p>
      <div class="callout">
        <b>Token vs. vocabulary — easy to conflate.</b> <b>Vocab size</b> is
        how many <i>distinct</i> token types exist — 27 in our example
        corpus below. A <b>token</b> is one <i>occurrence</i> of a
        vocabulary unit inside a sequence: encoding <code>"the fox"</code>
        (7 characters) produces <b>7 tokens</b>, each drawn from that pool
        of 27 possible types. And a token isn't inherently "a character" —
        it's just whatever atomic unit the tokenizer's vocabulary happens to
        be built from: a whole word for a word-level tokenizer, or a
        variable-length chunk like <code>ization</code> for BPE. What never
        changes: the model doesn't see the string at all, only the integer id.
      </div>
      <ul>
        <li><b>Character</b> — <code>t</code>, <code>h</code>, <code>e</code>. Tiny vocab (~50&ndash;200), long sequences.</li>
        <li><b>Word</b> — <code>the</code>, <code>fox</code>. Huge vocab (100k+), breaks on typos / unseen words.</li>
        <li><b>Subword (BPE)</b> — <code>the</code>, <code>token</code>, <code>ization</code>. What real LLMs use: ~30k&ndash;100k vocab, short sequences, and it can represent any string by falling back to smaller pieces.</li>
      </ul>
      <div class="callout">
        <b>Byte-Pair Encoding (BPE)</b>, used by GPT/Llama/Claude-style models, starts
        from individual bytes and repeatedly merges the most frequent adjacent
        pair into a new vocabulary entry, tens of thousands of times. It's a
        separate, fairly mechanical algorithm — once you have a sequence of
        integers, everything downstream (embeddings, attention, ...) doesn't
        know or care whether those integers came from characters, words, or
        BPE merges.
      </div>
      <p>
        So below we use the simplest possible tokenizer &mdash; <b>one token per
        character</b> &mdash; to keep the vocabulary tiny and legible, and spend
        the rest of this tutorial on what happens <i>after</i> tokenization.
      </p>

      <h3>Try it</h3>
      <p>Edit the corpus to change the vocabulary, or edit the text to encode. Everything below recomputes live.</p>
    </div>

    <div class="panel">
      <h4>1 &middot; Build a vocabulary from a corpus</h4>
      <div class="field">
        <label for="corpus-input">Corpus (every unique character here becomes part of the vocabulary)</label>
        <textarea id="corpus-input" rows="2">the quick brown fox jumps over the lazy dog</textarea>
      </div>
      <div id="vocab-output"></div>
    </div>

    <div class="panel">
      <h4>2 &middot; Encode / decode</h4>
      <div class="field">
        <label for="text-input">Text to encode (must only use characters from the corpus above)</label>
        <input id="text-input" type="text" value="the fox" />
      </div>
      <div id="encode-output"></div>
    </div>
  `;

  const corpusInput = container.querySelector("#corpus-input");
  const textInput = container.querySelector("#text-input");
  const vocabOutput = container.querySelector("#vocab-output");
  const encodeOutput = container.querySelector("#encode-output");

  function update() {
    const corpus = corpusInput.value;
    const { chars, charToId } = buildVocab(corpus);

    // ---- vocab table ----
    if (chars.length === 0) {
      vocabOutput.innerHTML = `<p class="prose" style="margin-top:8px">Empty corpus — nothing to build a vocabulary from yet.</p>`;
    } else {
      const rows = chars.map((ch) => {
        const id = charToId.get(ch);
        return `<div class="token-chip" title="${escapeHtml(labelFor(ch))} &rarr; id ${id}">
          <span class="ch" style="background:${colorForId(id)}">${escapeHtml(display(ch))}</span>
          <span class="id">${id}</span>
        </div>`;
      }).join("");
      vocabOutput.innerHTML = `
        <div class="result-line"><span class="label">vocab_size</span>${chars.length}</div>
        <div class="result-line"><span class="label">char &rarr; id (␣ = space, ↵ = newline — hover any chip to confirm the exact character; these symbols are display stand-ins, not real vocabulary characters, so "␣" is never confusable with an actual "." or other symbol you typed)</span></div>
        <div class="token-strip">${rows}</div>
      `;
    }

    // ---- encode / decode ----
    const text = textInput.value;
    const unknown = Array.from(new Set(text)).filter((ch) => !charToId.has(ch));

    if (unknown.length > 0) {
      encodeOutput.innerHTML = `
        <div class="callout warn">
          Can't encode &mdash; these characters aren't in the vocabulary:
          ${unknown.map((c) => `<code>${escapeHtml(display(c))}</code>`).join(" ")}.
          Add them to the corpus above, or remove them from the text.
          (A real tokenizer either grows its vocab from more training text,
          or &mdash; like BPE &mdash; falls back to raw bytes so nothing is ever truly "unknown".)
        </div>`;
      return;
    }

    const ids = Array.from(text).map((ch) => charToId.get(ch));
    const decoded = ids.map((id) => chars[id]).join("");
    const roundTripOk = decoded === text;

    const chips = Array.from(text).map((ch) => {
      const id = charToId.get(ch);
      return `<div class="token-chip" title="${escapeHtml(labelFor(ch))} &rarr; id ${id}">
        <span class="ch" style="background:${colorForId(id)}">${escapeHtml(display(ch))}</span>
        <span class="id">${id}</span>
      </div>`;
    }).join("");

    encodeOutput.innerHTML = `
      <div class="result-line"><span class="label">encode(${JSON.stringify(text)})</span></div>
      <div class="token-strip">${chips}</div>
      <div class="result-line"><span class="label">as an array (this is what actually flows into the model)</span>[${ids.join(", ")}]</div>
      <div class="result-line"><span class="label">decode(ids) &rarr; back to text</span>${escapeHtml(JSON.stringify(decoded))}</div>
      <div class="result-line">
        round-trip decode(encode(text)) === text:
        <span class="${roundTripOk ? "status-ok" : "status-bad"}">${roundTripOk ? "yes ✓" : "no ✗"}</span>
      </div>
    `;
  }

  corpusInput.addEventListener("input", update);
  textInput.addEventListener("input", update);
  update();
}
