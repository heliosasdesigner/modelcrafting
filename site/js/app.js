/**
 * ModelCrafting — Static Knowledge Site
 * Main application logic: routing, rendering, navigation, search
 */

// ============================================================
// State
// ============================================================
let DATA = null;
let CURRENT_TOPIC = null;

// ============================================================
// Model Type Selector — Paradigm → Architecture taxonomy
// ============================================================
const MODEL_TAXONOMY = {
  supervised: {
    label: 'Supervised Learning',
    architectures: [
      { value: 'transformer', label: '⚡ Transformer (GPT)', active: true },
      { value: 'diffusion',   label: '🌀 Diffusion Models',  active: false },
      { value: 'cnn',         label: '🔲 CNN',               active: false },
      { value: 'rnn',         label: '🔁 RNN / LSTM',        active: false },
    ]
  },
  unsupervised: {
    label: 'Unsupervised Learning',
    architectures: [
      { value: 'vae',         label: '🧬 VAE',               active: false },
      { value: 'gan',         label: '🎭 GAN',               active: false },
      { value: 'autoencoder', label: '📦 Autoencoder',       active: false },
      { value: 'clustering',  label: '🔘 Clustering',        active: false },
    ]
  },
  reinforcement: {
    label: 'Reinforcement Learning',
    architectures: [
      { value: 'dqn',         label: '🎮 DQN',               active: false },
      { value: 'ppo',         label: '🏋️ PPO / A3C',         active: false },
      { value: 'mcts',        label: '🌲 MCTS / AlphaGo',    active: false },
    ]
  }
};

// Placeholder outlines for architectures that don't have content yet
const ARCHITECTURE_OUTLINES = {
  diffusion: {
    title: '🌀 Diffusion Models',
    sections: [
      { icon: '📐', label: 'Forward Process', items: ['Noise Schedule', 'Gaussian Transitions', 'Variance Preserving'] },
      { icon: '🔄', label: 'Reverse Process', items: ['Denoising Network', 'Score Matching', 'Langevin Dynamics'] },
      { icon: '🏗️', label: 'Architecture', items: ['U-Net Backbone', 'Time Embeddings', 'Cross-Attention Conditioning'] },
      { icon: '🎨', label: 'Applications', items: ['Image Generation', 'Inpainting', 'Text-to-Image'] },
    ]
  },
  cnn: {
    title: '🔲 CNN',
    sections: [
      { icon: '🧱', label: 'Fundamentals', items: ['Convolution Operation', 'Pooling Layers', 'Stride & Padding'] },
      { icon: '📊', label: 'Classic Architectures', items: ['LeNet', 'AlexNet', 'VGG', 'ResNet'] },
      { icon: '🔬', label: 'Modern Techniques', items: ['Batch Normalization', 'Depthwise Separable Conv', 'Feature Pyramid Networks'] },
    ]
  },
  rnn: {
    title: '🔁 RNN / LSTM',
    sections: [
      { icon: '🔗', label: 'Sequence Modeling', items: ['Vanilla RNN', 'Backprop Through Time', 'Vanishing Gradients'] },
      { icon: '🚪', label: 'Gated Architectures', items: ['LSTM Cell', 'GRU Cell', 'Peephole Connections'] },
      { icon: '↔️', label: 'Advanced', items: ['Bidirectional RNN', 'Seq2Seq', 'Attention (Bahdanau)'] },
    ]
  },
  vae: {
    title: '🧬 VAE',
    sections: [
      { icon: '📦', label: 'Foundations', items: ['Latent Space', 'Encoder Network', 'Decoder Network'] },
      { icon: '📐', label: 'Theory', items: ['ELBO', 'KL Divergence', 'Reparameterization Trick'] },
      { icon: '🎨', label: 'Variants', items: ['β-VAE', 'VQ-VAE', 'Conditional VAE'] },
    ]
  },
  gan: {
    title: '🎭 GAN',
    sections: [
      { icon: '⚔️', label: 'Core Concepts', items: ['Generator', 'Discriminator', 'Minimax Game'] },
      { icon: '📈', label: 'Training', items: ['Mode Collapse', 'Wasserstein Loss', 'Spectral Normalization'] },
      { icon: '🏗️', label: 'Architectures', items: ['DCGAN', 'StyleGAN', 'CycleGAN'] },
    ]
  },
  autoencoder: {
    title: '📦 Autoencoder',
    sections: [
      { icon: '🔻', label: 'Basics', items: ['Encoder', 'Bottleneck', 'Decoder'] },
      { icon: '🧩', label: 'Variants', items: ['Sparse AE', 'Denoising AE', 'Contractive AE'] },
      { icon: '🎯', label: 'Applications', items: ['Dimensionality Reduction', 'Anomaly Detection', 'Feature Learning'] },
    ]
  },
  clustering: {
    title: '🔘 Clustering',
    sections: [
      { icon: '📍', label: 'Partitioning', items: ['K-Means', 'K-Medoids', 'Mini-Batch K-Means'] },
      { icon: '🌳', label: 'Hierarchical', items: ['Agglomerative', 'Divisive', 'Dendrograms'] },
      { icon: '📊', label: 'Density-Based', items: ['DBSCAN', 'OPTICS', 'Mean Shift'] },
    ]
  },
  dqn: {
    title: '🎮 DQN',
    sections: [
      { icon: '🧠', label: 'Foundations', items: ['Q-Learning', 'Bellman Equation', 'Temporal Difference'] },
      { icon: '🎯', label: 'Deep Q-Networks', items: ['Experience Replay', 'Target Network', 'Double DQN'] },
      { icon: '🚀', label: 'Extensions', items: ['Dueling DQN', 'Prioritized Replay', 'Rainbow'] },
    ]
  },
  ppo: {
    title: '🏋️ PPO / A3C',
    sections: [
      { icon: '📜', label: 'Policy Gradient', items: ['REINFORCE', 'Advantage Function', 'Baseline'] },
      { icon: '✂️', label: 'PPO', items: ['Clipped Objective', 'GAE', 'Mini-Batch Updates'] },
      { icon: '🔀', label: 'Actor-Critic', items: ['A2C', 'A3C (Async)', 'SAC'] },
    ]
  },
  mcts: {
    title: '🌲 MCTS / AlphaGo',
    sections: [
      { icon: '🌲', label: 'Tree Search', items: ['Selection', 'Expansion', 'Simulation', 'Backpropagation'] },
      { icon: '🧠', label: 'Neural MCTS', items: ['Policy Network', 'Value Network', 'Self-Play'] },
      { icon: '🏆', label: 'Applications', items: ['AlphaGo', 'AlphaZero', 'MuZero'] },
    ]
  },
};

let CURRENT_PARADIGM = 'supervised';
let CURRENT_ARCHITECTURE = 'transformer';

function initModelTypeSelector() {
  populateArchitectureDropdown(CURRENT_PARADIGM);
}

function populateArchitectureDropdown(paradigm) {
  const sel = document.getElementById('mts-architecture');
  if (!sel) return;
  const archs = MODEL_TAXONOMY[paradigm]?.architectures || [];
  sel.innerHTML = archs.map(a =>
    `<option value="${a.value}" ${a.value === CURRENT_ARCHITECTURE ? 'selected' : ''}>${a.label}</option>`
  ).join('');
  // If current architecture isn't in this paradigm, select the first one
  if (!archs.find(a => a.value === CURRENT_ARCHITECTURE)) {
    CURRENT_ARCHITECTURE = archs[0]?.value || null;
    if (CURRENT_ARCHITECTURE) sel.value = CURRENT_ARCHITECTURE;
  }
}

function onParadigmChange(paradigm) {
  CURRENT_PARADIGM = paradigm;
  CURRENT_ARCHITECTURE = null;
  populateArchitectureDropdown(paradigm);
  rebuildSidebar();
}

function onArchitectureChange(arch) {
  CURRENT_ARCHITECTURE = arch;
  rebuildSidebar();
}

// ============================================================
// Bootstrap
// ============================================================
document.addEventListener('DOMContentLoaded', async () => {
  try {
    const resp = await fetch('content/topics.json');
    DATA = await resp.json();
    initModelTypeSelector();
    initSidebar();
    initSearch();
    initMobileMenu();
    handleRoute();
    window.addEventListener('hashchange', handleRoute);
    initScrollAnimations();
  } catch (e) {
    console.error('Failed to load topics:', e);
    document.getElementById('page-container').innerHTML =
      '<p style="padding:40px;color:#f43f5e;">Failed to load content. Run <code>python main.py</code> first to generate the site data.</p>';
  }
});

// ============================================================
// Routing
// ============================================================
function handleRoute() {
  const hash = window.location.hash.slice(1);
  if (hash.startsWith('stage-')) {
    const stageId = parseInt(hash.replace('stage-', ''), 10);
    showStage(stageId);
  } else if (hash && hash !== 'home') {
    showTopic(hash);
  } else {
    showLanding();
  }
}

function navigate(topicId) {
  window.location.hash = topicId;
}

// ============================================================
// Landing Page
// ============================================================
function showLanding() {
  CURRENT_TOPIC = null;
  document.getElementById('landing-page').style.display = '';
  document.getElementById('topic-page').style.display = 'none';
  document.getElementById('stage-page').style.display = 'none';
  document.getElementById('breadcrumbs').innerHTML = '<span class="breadcrumb-home">ModelCrafting</span>';

  // Update active nav
  document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));

  renderHero();
  renderModelStages();
  renderCoreTopics();
  renderExploreTopics();
  renderLearningPath();
  renderTimeline();

  window.scrollTo(0, 0);
  setTimeout(() => {
    initScrollAnimations();
    renderAllCharts();
  }, 100);
}

// ============================================================
// Stage Index Page
// ============================================================
function showStage(stageId) {
  CURRENT_TOPIC = null;
  document.getElementById('landing-page').style.display = 'none';
  document.getElementById('topic-page').style.display = 'none';
  document.getElementById('stage-page').style.display = '';
  
  const stageData = STAGE_MAP.find(s => s.stage === stageId);
  if (!stageData) {
    showLanding();
    return;
  }

  // Update Breadcrumbs
  document.getElementById('breadcrumbs').innerHTML = `
    <span class="breadcrumb-link" onclick="navigate('home')">ModelCrafting</span>
    <span class="breadcrumb-sep">/</span>
    <span class="breadcrumb-current">${stageData.label}</span>
  `;

  // Update Header
  document.getElementById('stage-header').innerHTML = `
    <div class="topic-meta">
      <span class="badge badge-core">Stage ${stageId}</span>
    </div>
    <h1 class="topic-title">${stageData.icon} ${stageData.label.split('—')[1].trim()}</h1>
    <p class="topic-summary-text">Components and architecture flow for Stage ${stageId}.</p>
  `;

  // Update nav active state
  document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));

  // Render diagram
  renderStageDiagram(stageId);

  // Render component topics
  const container = document.getElementById('stage-topics-grid');
  const stageTopics = DATA.topics.filter(t => stageData.noteNumbers.includes(t.noteNumber)).sort((a,b) => a.noteNumber - b.noteNumber);
  
  container.innerHTML = stageTopics.map(t => {
    const cat = t.category;
    return `
      <div class="topic-card fade-in" onclick="navigate('${t.id}')">
        <div style="display: flex; gap: 8px; margin-bottom: 10px; align-items: center;">
          <span class="badge badge-core">${stageData.icon} Stage ${stageId}</span>
          <span class="badge" style="background:var(--bg-secondary);color:var(--text-secondary);font-size:0.6rem;">${cat}</span>
        </div>
        <div class="topic-card-title">${cleanTitle(t.title)}</div>
        <div class="topic-card-summary">${escapeHtml(t.summary)}</div>
      </div>
    `;
  }).join('');

  window.scrollTo(0, 0);
}

function renderHero() {
  const coreCount = DATA.topics.filter(t => t.category === 'Core').length;
  const exploreCount = DATA.topics.filter(t => t.category === 'Explore').length;
  
  document.getElementById('hero-stats').innerHTML = `
    <div class="hero-stat fade-in">
      <div class="hero-stat-value core-val">${coreCount}</div>
      <div class="hero-stat-label">Core Concepts</div>
    </div>
    <div class="hero-stat fade-in" style="transition-delay:0.1s">
      <div class="hero-stat-value explore-val">${exploreCount}</div>
      <div class="hero-stat-label">Explorations</div>
    </div>
    <div class="hero-stat fade-in" style="transition-delay:0.2s">
      <div class="hero-stat-value total-val">${DATA.topics.length}</div>
      <div class="hero-stat-label">Total</div>
    </div>
  `;
}

function renderModelStages() {
  const container = document.getElementById('model-stages');
  if (!container) return;
  container.innerHTML = DATA.modelStages.map((s, i) => `
    <div class="stage-card fade-in">
      <div class="stage-num">Stage ${s.stage}</div>
      <div class="stage-name">${s.name}</div>
      <div class="stage-detail"><strong>Params:</strong> ${s.params}</div>
      <div class="stage-detail"><strong>Context:</strong> ${s.context}</div>
      <div class="stage-detail">${s.components}</div>
      ${i < DATA.modelStages.length - 1 ? '<div class="stage-connector">→</div>' : ''}
    </div>
  `).join('');
}

function renderCoreTopics() {
  const container = document.getElementById('core-topics');
  const core = DATA.topics.filter(t => t.tier === 'core').sort((a,b) => a.noteNumber - b.noteNumber);
  
  container.innerHTML = core.map(t => {
    const cat = t.category;
    const stage = STAGE_MAP.find(s => s.noteNumbers.includes(t.noteNumber));
    const stageLabel = stage ? stage.label.split('—')[0].trim() : 'Reference';
    const stageIcon = stage ? stage.icon : '📖';
    
    return `
      <div class="topic-card fade-in" onclick="navigate('${t.id}')">
        <div style="display: flex; gap: 8px; margin-bottom: 10px; align-items: center;">
          <span class="badge badge-core">${stageIcon} ${stageLabel}</span>
          <span class="badge" style="background:var(--bg-secondary);color:var(--text-secondary);font-size:0.6rem;">${cat}</span>
        </div>
        <div class="topic-card-title">${cleanTitle(t.title)}</div>
        <div class="topic-card-summary">${escapeHtml(t.summary)}</div>
      </div>
    `;
  }).join('');
}

function renderExploreTopics() {
  const container = document.getElementById('explore-topics');
  const exploreTopics = DATA.topics.filter(t => t.tier === 'explore');

  const groups = {};
  DATA.exploreCategories.forEach(c => groups[c] = []);
  exploreTopics.forEach(t => {
    if (groups[t.category]) groups[t.category].push(t);
  });
  
  let html = '';
  for (const cat of DATA.exploreCategories) {
    const topics = groups[cat] || [];
    if (!topics.length) continue;
    const question = DATA.exploreQuestions[cat] || '';
    html += `
      <div class="explore-group fade-in">
        <div class="explore-group-header">
          ${cat}
          <span class="explore-group-question">${question}</span>
        </div>
        <div class="explore-group-items">
          ${topics.map(t => `
            <div class="topic-card explore-card" onclick="navigate('${t.id}')">
              <span class="depth-badge">${t.depthEmoji}</span>
              <div class="topic-card-title">${t.title}</div>
              <div class="topic-card-summary">${escapeHtml(t.summary)}</div>
            </div>
          `).join('')}
        </div>
      </div>
    `;
  }
  container.innerHTML = html;
}

function renderLearningPath() {
  const container = document.getElementById('learning-path');
  const topicMap = {};
  DATA.topics.forEach(t => topicMap[t.title] = t);

  container.innerHTML = DATA.learningOrder.map((name, i) => {
    const t = topicMap[name];
    const depth = t ? t.depthEmoji : '🔴';
    const id = t ? t.id : slugify(name);
    return `
      <div class="path-item fade-in" onclick="navigate('${id}')">
        <div class="path-num">${i + 1}</div>
        <div class="path-title">${name}</div>
        <div class="path-depth">${depth}</div>
      </div>
    `;
  }).join('');
}

function renderTimeline() {
  const container = document.getElementById('timeline');
  container.innerHTML = DATA.milestones.map(m => `
    <div class="timeline-item fade-in">
      <div class="timeline-dot"></div>
      <div class="timeline-year">${m.year}</div>
      <div class="timeline-name">${m.name}</div>
      <div class="timeline-desc">${m.desc}</div>
    </div>
  `).join('');
}

// ============================================================
// Topic Page
// ============================================================
async function showTopic(topicId) {
  document.getElementById('landing-page').style.display = 'none';
  document.getElementById('stage-page').style.display = 'none';
  document.getElementById('topic-page').style.display = '';

  // Find topic metadata
  const topic = DATA.topics.find(t => t.id === topicId);
  if (!topic) {
    document.getElementById('topic-content').innerHTML = '<p>Topic not found.</p>';
    return;
  }
  CURRENT_TOPIC = topic;

  // Update nav active state
  document.querySelectorAll('.nav-item').forEach(el => {
    el.classList.toggle('active', el.dataset.id === topicId);
  });

  // Load note content
  let note;
  try {
    const resp = await fetch(`content/notes/${topicId}.json`);
    note = await resp.json();
  } catch (e) {
    document.getElementById('topic-content').innerHTML = '<p style="color:var(--accent-rose);">Could not load topic content.</p>';
    return;
  }

  // Breadcrumbs
  const tierLabel = topic.tier === 'core' ? 'Core' : 'Explore';
  document.getElementById('breadcrumbs').innerHTML = `
    <span class="breadcrumb-link" onclick="navigate('home')">Home</span>
    <span class="breadcrumb-sep">›</span>
    <span class="breadcrumb-link">${tierLabel}</span>
    <span class="breadcrumb-sep">›</span>
    <span class="breadcrumb-link">${topic.category}</span>
    <span class="breadcrumb-sep">›</span>
    <span class="breadcrumb-current">${cleanTitle(topic.title)}</span>
  `;

  // Header
  const headerClass = topic.tier === 'core' ? 'core-header' : 'explore-header';
  document.getElementById('topic-header').className = `topic-header ${headerClass}`;
  document.getElementById('topic-header').innerHTML = `
    <div class="topic-meta">
      <span class="badge ${topic.tier === 'core' ? 'badge-core' : 'badge-explore'}">${tierLabel}</span>
      <span class="badge" style="background:var(--bg-secondary);color:var(--text-secondary)">${topic.category}</span>
      ${topic.depth ? `<span class="depth-chip">${topic.depthEmoji} ${capitalize(topic.depth)}</span>` : ''}
    </div>
    <h2 class="topic-title">${cleanTitle(topic.title)}</h2>
    ${topic.summary ? `<p class="topic-summary-text">${escapeHtml(topic.summary)}</p>` : ''}
  `;

  // Content — render markdown
  const rendered = renderMarkdown(note.processedMarkdown || note.rawMarkdown);
  document.getElementById('topic-content').innerHTML = rendered;

  // Syntax highlight
  Prism.highlightAllUnder(document.getElementById('topic-content'));

  // KaTeX render
  if (window.renderMathInElement) {
    renderMathInElement(document.getElementById('topic-content'), {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true },
      ],
      throwOnError: false,
    });
  }

  // Sidebar: TOC + related + open questions
  renderTopicSidebar(note);

  // Prev/Next nav
  renderTopicNav(topic);

  // Render mermaid blocks in content
  if (typeof renderMermaidInContent === 'function') renderMermaidInContent();

  window.scrollTo(0, 0);
}

function renderTopicSidebar(note) {
  const sidebar = document.getElementById('topic-sidebar');
  let html = '';

  // Table of contents from sections
  if (note.sections && note.sections.length > 1) {
    html += '<div class="toc-title">On This Page</div><ul class="toc-list">';
    note.sections.forEach(s => {
      if (s.title && s.level >= 2 && s.level <= 4) {
        const cls = s.level === 3 ? 'toc-h3' : s.level === 4 ? 'toc-h4' : '';
        const anchor = slugify(s.title);
        html += `<li class="toc-item ${cls}" onclick="scrollToSection('${anchor}')">${s.title}</li>`;
      }
    });
    html += '</ul>';
  }

  // Related notes (prereqs)
  if (note.prereqs && note.prereqs.length) {
    html += '<div class="related-section"><div class="related-title">Prerequisites</div>';
    note.prereqs.forEach(p => {
      const slug = findTopicSlug(p);
      html += `<a class="related-link" href="#${slug}">${cleanTitle(p)}</a>`;
    });
    html += '</div>';
  }

  // Open questions (Explore)
  if (note.openQuestions && note.openQuestions.length) {
    html += '<div class="open-questions"><div class="oq-title">Open Questions</div>';
    note.openQuestions.forEach(q => {
      const cls = q.done ? 'oq-done' : '';
      const check = q.done ? '☑' : '☐';
      html += `<div class="oq-item"><span class="oq-check">${check}</span><span class="${cls}">${escapeHtml(q.text)}</span></div>`;
    });
    html += '</div>';
  }

  sidebar.innerHTML = html;
}

function renderTopicNav(topic) {
  // Remove existing nav
  const existing = document.querySelector('.topic-nav');
  if (existing) existing.remove();

  // Find prev/next by order within same tier
  const sameTier = DATA.topics
    .filter(t => t.tier === topic.tier)
    .sort((a, b) => (a.order || a.noteNumber || 999) - (b.order || b.noteNumber || 999));
  
  const idx = sameTier.findIndex(t => t.id === topic.id);
  const prev = idx > 0 ? sameTier[idx - 1] : null;
  const next = idx < sameTier.length - 1 ? sameTier[idx + 1] : null;

  if (prev || next) {
    const nav = document.createElement('div');
    nav.className = 'topic-nav';
    nav.innerHTML = `
      ${prev ? `
        <div class="topic-nav-btn prev" onclick="navigate('${prev.id}')">
          <div class="topic-nav-label">← Previous</div>
          <div class="topic-nav-title">${cleanTitle(prev.title)}</div>
        </div>
      ` : '<div></div>'}
      ${next ? `
        <div class="topic-nav-btn next" onclick="navigate('${next.id}')">
          <div class="topic-nav-label">Next →</div>
          <div class="topic-nav-title">${cleanTitle(next.title)}</div>
        </div>
      ` : '<div></div>'}
    `;
    document.getElementById('topic-page').appendChild(nav);
  }
}

// ============================================================
// Markdown Rendering
// ============================================================
function renderMarkdown(md) {
  if (!md) return '';

  // Use marked.js with custom renderer
  const renderer = new marked.Renderer();

  // Custom heading with anchors
  renderer.heading = function(text, level) {
    // Handle marked v12+ object format
    if (typeof text === 'object' && text.text) {
      level = text.depth;
      text = text.text;
    }
    const anchor = slugify(String(text));
    return `<h${level} id="${anchor}">${text}</h${level}>`;
  };

  // Custom code blocks
  renderer.code = function(code, lang) {
    // Handle marked v12+ object format
    if (typeof code === 'object' && code.text) {
      lang = code.lang;
      code = code.text;
    }
    const language = lang || 'text';
    const prismLang = Prism.languages[language] ? language : 'text';
    try {
      const highlighted = Prism.highlight(code, Prism.languages[prismLang] || Prism.languages.text, prismLang);
      return `<pre><code class="language-${prismLang}">${highlighted}</code></pre>`;
    } catch {
      return `<pre><code>${escapeHtml(code)}</code></pre>`;
    }
  };

  marked.setOptions({
    renderer,
    gfm: true,
    breaks: false,
  });

  let html = marked.parse(md);

  return html;
}

// ============================================================
// Sidebar Navigation
// ============================================================
// Stage mapping — which core topics belong to each model evolution stage
const STAGE_MAP = [
  {
    stage: 1, label: 'Stage 1 — Bigram', icon: '🟢',
    noteNumbers: [1, 2, 3, 4, 5],
    desc: 'Data, tokenization, training loop, bigram model'
  },
  {
    stage: 2, label: 'Stage 2 — + Self-Attention', icon: '🔵',
    noteNumbers: [6, 7],
    desc: 'Math trick, Q/K/V, causal masking'
  },
  {
    stage: 3, label: 'Stage 3 — + Multi-Head', icon: '🟣',
    noteNumbers: [8, 14],
    desc: 'Parallel heads, score functions'
  },
  {
    stage: 4, label: 'Stage 4 — + FFN & Blocks', icon: '🟠',
    noteNumbers: [9, 10, 11],
    desc: 'Feed-forward, residuals, LayerNorm, transformer block'
  },
  {
    stage: 5, label: 'Stage 5 — Full GPT', icon: '⚡',
    noteNumbers: [12, 13, 15],
    desc: 'Full architecture, positional encoding, encoder vs decoder'
  },
];

const REFERENCE_NOTES = [16, 17, 18];

function initSidebar() {
  rebuildSidebar();
}

function rebuildSidebar() {
  const nav = document.getElementById('sidebar-nav');
  if (!nav || !DATA) return;

  // If we're on the active Transformer architecture, show the real content
  if (CURRENT_PARADIGM === 'supervised' && CURRENT_ARCHITECTURE === 'transformer') {
    renderTransformerSidebar(nav);
  } else {
    renderPlaceholderSidebar(nav);
  }
}

function renderTransformerSidebar(nav) {
  let html = '';
  const coreTopics = DATA.topics.filter(t => t.tier === 'core').sort((a, b) => a.noteNumber - b.noteNumber);

  // Model Evolution stages
  for (const stage of STAGE_MAP) {
    const topics = coreTopics.filter(t => stage.noteNumbers.includes(t.noteNumber));
    html += `<div class="nav-section">
      <div class="nav-section-header">
        <span class="chevron" onclick="toggleNavSection(this.parentElement)" style="padding-right: 6px; cursor: pointer;">▼</span>
        <span onclick="navigate('stage-${stage.stage}')" style="cursor: pointer; flex: 1;">${stage.icon} ${stage.label}</span>
      </div>
      <div class="nav-items">`;
    topics.forEach(t => {
      html += `<div class="nav-item" data-id="${t.id}" onclick="navigate('${t.id}')">
        <span class="depth-dot implemented"></span>${cleanTitle(t.title)}
      </div>`;
    });
    html += '</div></div>';
  }

  // Reference section
  const refTopics = coreTopics.filter(t => REFERENCE_NOTES.includes(t.noteNumber));
  if (refTopics.length) {
    html += `<div class="nav-section">
      <div class="nav-section-header" onclick="toggleNavSection(this)">
        <span class="chevron">▼</span> 📖 Reference
      </div>
      <div class="nav-items">`;
    refTopics.forEach(t => {
      html += `<div class="nav-item" data-id="${t.id}" onclick="navigate('${t.id}')">
        <span class="depth-dot implemented"></span>${cleanTitle(t.title)}
      </div>`;
    });
    html += '</div></div>';
  }

  // Divider
  html += '<div style="border-top:1px solid var(--border);margin:8px 16px;"></div>';

  // Explore sections — grouped by category
  html += `<div class="nav-section">
    <div class="nav-section-header" onclick="toggleNavSection(this)">
      <span class="chevron">▼</span> 🔭 Exploring
    </div>
    <div class="nav-items">`;
  for (const cat of DATA.exploreCategories) {
    const topics = DATA.topics.filter(t => t.tier === 'explore' && t.category === cat);
    if (!topics.length) continue;
    html += `<div class="nav-section">
      <div class="nav-section-header" onclick="toggleNavSection(this)" style="padding-left:24px">
        <span class="chevron">▼</span> ${cat}
      </div>
      <div class="nav-items">`;
    topics.forEach(t => {
      const depthCls = t.depth || 'name-only';
      html += `<div class="nav-item" data-id="${t.id}" onclick="navigate('${t.id}')" style="padding-left:40px">
        <span class="depth-dot ${depthCls}"></span>${t.title}
      </div>`;
    });
    html += '</div></div>';
  }
  html += '</div></div>';

  nav.innerHTML = html;

  // Progress summary
  const implemented = DATA.topics.filter(t => t.depth === 'implemented').length;
  const pct = Math.round((implemented / DATA.totalTopics) * 100);
  document.getElementById('progress-summary').innerHTML = `
    <div class="progress-label">${implemented} / ${DATA.totalTopics} topics implemented (${pct}%)</div>
    <div class="progress-bar-bg"><div class="progress-bar-fill" style="width:${pct}%"></div></div>
  `;
}

function renderPlaceholderSidebar(nav) {
  const outline = ARCHITECTURE_OUTLINES[CURRENT_ARCHITECTURE];
  if (!outline) {
    nav.innerHTML = '<div style="padding: 20px 16px; color: var(--text-muted); font-size: 0.85rem;">Select an architecture to explore.</div>';
    document.getElementById('progress-summary').innerHTML = '';
    return;
  }

  let html = '';
  html += `<div style="padding: 12px 16px 8px;">
    <div style="font-size: 0.95rem; font-weight: 700; margin-bottom: 4px;">${outline.title}</div>
    <div style="display: inline-block; padding: 2px 8px; font-size: 0.6rem; text-transform: uppercase; letter-spacing: 0.06em; background: var(--accent-amber); color: #000; border-radius: 4px; font-weight: 600;">Planned</div>
  </div>`;

  for (const section of outline.sections) {
    html += `<div class="nav-section">
      <div class="nav-section-header" onclick="toggleNavSection(this)">
        <span class="chevron">▼</span> ${section.icon} ${section.label}
      </div>
      <div class="nav-items">`;
    for (const item of section.items) {
      html += `<div class="nav-item" style="opacity: 0.5; cursor: default;">
        <span class="depth-dot name-only"></span>${item}
      </div>`;
    }
    html += '</div></div>';
  }

  nav.innerHTML = html;

  // Progress for placeholder
  const total = outline.sections.reduce((sum, s) => sum + s.items.length, 0);
  document.getElementById('progress-summary').innerHTML = `
    <div class="progress-label">0 / ${total} topics implemented (0%)</div>
    <div class="progress-bar-bg"><div class="progress-bar-fill" style="width:0%"></div></div>
  `;
}

function toggleNavSection(header) {
  header.classList.toggle('collapsed');
  const items = header.nextElementSibling;
  if (items) items.classList.toggle('collapsed');
}

// ============================================================
// Search
// ============================================================
function initSearch() {
  const input = document.getElementById('search-input');
  const results = document.getElementById('search-results');

  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    if (q.length < 2) {
      results.classList.remove('active');
      return;
    }
    const matches = DATA.topics.filter(t =>
      t.title.toLowerCase().includes(q) ||
      (t.summary && t.summary.toLowerCase().includes(q)) ||
      (t.category && t.category.toLowerCase().includes(q))
    ).slice(0, 8);

    if (!matches.length) {
      results.classList.remove('active');
      return;
    }

    results.innerHTML = matches.map(t => `
      <div class="search-result-item" onclick="navigate('${t.id}'); document.getElementById('search-input').value='';">
        <div class="sr-tier">${t.tier} / ${t.category}</div>
        <div>${t.depthEmoji || '✅'} ${cleanTitle(t.title)}</div>
      </div>
    `).join('');
    results.classList.add('active');
  });

  // Close on outside click
  document.addEventListener('click', e => {
    if (!e.target.closest('.sidebar-search')) results.classList.remove('active');
  });
}

// ============================================================
// Mobile Menu
// ============================================================
function initMobileMenu() {
  const btn = document.getElementById('menu-btn');
  const sidebar = document.getElementById('sidebar');
  const overlay = document.getElementById('sidebar-overlay');
  const close = document.getElementById('sidebar-close');

  btn.addEventListener('click', () => {
    sidebar.classList.add('open');
    overlay.classList.add('active');
  });

  const closeSidebar = () => {
    sidebar.classList.remove('open');
    overlay.classList.remove('active');
  };

  close.addEventListener('click', closeSidebar);
  overlay.addEventListener('click', closeSidebar);
}

// ============================================================
// Scroll Animations
// ============================================================
function initScrollAnimations() {
  const observer = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) e.target.classList.add('visible');
    });
  }, { threshold: 0.1 });

  document.querySelectorAll('.fade-in').forEach(el => observer.observe(el));
}

// ============================================================
// Helpers
// ============================================================
function cleanTitle(title) {
  return title.replace(/^\d+\s*-\s*/, '');
}

function escapeHtml(text) {
  if (!text) return '';
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function slugify(text) {
  return text.toLowerCase().replace(/[^\w\s-]/g, '').replace(/[\s_]+/g, '-').replace(/^-+|-+$/g, '');
}

function capitalize(s) {
  return s.charAt(0).toUpperCase() + s.slice(1).replace(/-/g, ' ');
}

function findTopicSlug(title) {
  const t = DATA.topics.find(t => t.title === title);
  return t ? t.id : slugify(title);
}

function scrollToSection(anchor) {
  const el = document.getElementById(anchor);
  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}
