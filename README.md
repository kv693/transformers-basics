# Transformer Basics — an interactive tutorial on how GPT-style models work

**This is a tutorial, not a language model.** It's a step-by-step,
interactive explainer — in your browser, no frameworks or build step — that
walks through how a GPT-style transformer actually works: tokenization,
embeddings, attention, feedforward layers, and the generation loop, each as
its own live, tweakable demo.

Under the hood it does run the real mechanics — genuine matrix
multiplications, softmax, attention, all in plain JavaScript you can read
top to bottom — but the weights are randomly initialized and never trained.
That's intentional: the goal is watching data flow through the
architecture *correctly*, step by step, not producing a model that's
actually useful for anything. Nothing here should be mistaken for "an LLM
implemented in JS" — it's a teaching tool that happens to be built out of
the same mechanical pieces a real one is.

## Running it

```bash
python3 -m http.server 8765
```

Then open **http://localhost:8765** and use the sidebar to move through the
7 steps in order.

## The path

| # | Step | Concept |
|---|------|---------|
| 1 | Tokenizer | Turning text into integers (character-level tokenizer, vocab) |
| 2 | Embeddings | Turning integers into vectors, plus positional encoding |
| 3 | Self-Attention | Scaled dot-product self-attention — the core idea of transformers |
| 4 | Multi-Head Attention | Splitting attention into several parallel heads |
| 5 | LayerNorm + FFN | Normalization, the feedforward network, residual connections |
| 6 | Transformer Block + Full Model | Assembling everything, stacking blocks, output projection |
| 7 | End-to-End Inference | Temperature, sampling, and the real autoregressive generation loop |

## Mental model

A decoder-only transformer (what GPT is) does one job, repeatedly:

```
"Given the tokens so far, predict a probability distribution over the next token."
```

Everything else — attention, layers, heads, positional encoding — exists to
compute that distribution well. The pipeline is always:

```
text → token ids → embeddings (+ position) → N × [attention → FFN] → final logits → probabilities → sample next token
                                                                                                            │
                                                                        append token, feed the new sequence back in
```

That loop (predict one token, append it, repeat) is *inference* /
*generation*. Step 7 implements it end to end, live, with a real
step-by-step trace of every generated token.

## Structure

- `index.html`, `app.js`, `styles.css` — app shell, sidebar navigation, palette.
- `steps/step1.js` … `steps/step7.js` — one module per concept above. Each is
  self-contained (duplicates its own small tokenizer/embedding/attention
  helpers rather than importing from other steps), so any file can be read
  top to bottom on its own.
