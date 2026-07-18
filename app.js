// Step registry: as each concept gets built, flip `built: true` and add
// its module path. Unbuilt steps show in the sidebar (so you can see the
// whole roadmap) but are not clickable yet.
const STEPS = [
  { id: 1, title: "Tokenizer", built: true, module: "./steps/step1.js" },
  { id: 2, title: "Embeddings", built: true, module: "./steps/step2.js" },
  { id: 3, title: "Self-Attention", built: true, module: "./steps/step3.js" },
  { id: 4, title: "Multi-Head Attention", built: true, module: "./steps/step4.js" },
  { id: 5, title: "LayerNorm + FFN", built: true, module: "./steps/step5.js" },
  { id: 6, title: "Transformer Block + Full Model", built: true, module: "./steps/step6.js" },
  { id: 7, title: "End-to-End Inference", built: true, module: "./steps/step7.js" },
];

const navList = document.getElementById("nav-list");
const main = document.getElementById("main");

function renderNav(activeId) {
  navList.innerHTML = "";
  for (const step of STEPS) {
    const item = document.createElement("div");
    item.className = "nav-item" + (step.id === activeId ? " active" : "") + (!step.built ? " disabled" : "");
    item.innerHTML = `<span class="n">${step.id}</span><span>${step.title}</span>`;
    if (step.built) {
      item.addEventListener("click", () => goTo(step.id));
    }
    navList.appendChild(item);
  }
}

async function goTo(id) {
  const step = STEPS.find((s) => s.id === id);
  if (!step || !step.built) return;

  location.hash = `step-${id}`;
  renderNav(id);
  main.innerHTML = "";

  const mod = await import(step.module);

  const container = document.createElement("div");
  main.appendChild(container);
  mod.render(container);

  renderStepNav(container, id);
}

function renderStepNav(container, id) {
  const prev = STEPS.find((s) => s.id === id - 1);
  const next = STEPS.find((s) => s.id === id + 1);

  const bar = document.createElement("div");
  bar.className = "step-nav";

  const prevBtn = document.createElement("button");
  prevBtn.className = "nav-btn";
  prevBtn.textContent = "← Previous";
  prevBtn.disabled = !prev || !prev.built;
  if (prev && prev.built) prevBtn.addEventListener("click", () => goTo(prev.id));

  const nextBtn = document.createElement("button");
  nextBtn.className = "nav-btn primary";
  nextBtn.textContent = next ? (next.built ? `Next: ${next.title} →` : "Next step not built yet") : "That's the last step";
  nextBtn.disabled = !next || !next.built;
  if (next && next.built) nextBtn.addEventListener("click", () => goTo(next.id));

  bar.appendChild(prevBtn);
  bar.appendChild(nextBtn);
  container.appendChild(bar);
}

function init() {
  const hash = location.hash.match(/^#step-(\d+)$/);
  const startId = hash ? parseInt(hash[1], 10) : 1;
  const startStep = STEPS.find((s) => s.id === startId && s.built) ? startId : 1;
  goTo(startStep);
}

init();
