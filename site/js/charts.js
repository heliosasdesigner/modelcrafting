/**
 * ModelCrafting — Charts & Diagrams
 * Renders Mermaid flowcharts and Chart.js visualizations
 */

// ============================================================
// Mermaid Diagram Definitions
// ============================================================

const ARCH_HERO_DIAGRAM = `graph TD
  A["📝 Input Text"] --> B["🔢 Tokenizer"]
  B --> C["Token IDs<br/><code>(B, T)</code>"]
  C --> D["Token Embedding<br/><code>vocab × n_embd</code>"]
  C --> E["Position Embedding<br/><code>block_size × n_embd</code>"]
  D --> F["➕ Add"]
  E --> F
  F --> G["Transformer Block ×N"]
  G --> H["Layer Norm"]
  H --> I["Linear Head"]
  I --> J["Logits → Softmax"]
  J --> K["🎯 Next Token"]
  
  style A fill:#1a1f2e,stroke:#f59e0b,color:#f1f5f9
  style K fill:#1a1f2e,stroke:#10b981,color:#f1f5f9
  style G fill:#3b82f6,stroke:#3b82f6,color:#f1f5f9`;

const ARCH_FULL_DIAGRAM = `graph LR
  subgraph INPUT ["1. Input Pipeline"]
    direction TB
    T1["Raw Text<br/>Shakespeare"] --> T2["Character Tokenizer<br/>65 chars → integers"]
    T2 --> T3["PyTorch Tensor<br/>shape: (1.1M,)"]
    T3 --> T4["Batching<br/>(B, block_size)"]
  end
  
  subgraph EMBED ["2. Embeddings"]
    direction TB
    E1["Token Embedding<br/>nn.Embedding(65, 384)"]
    E2["Position Embedding<br/>nn.Embedding(256, 384)"]
    E1 --> E3["➕ x = tok + pos<br/>(B, T, 384)"]
    E2 --> E3
  end
  
  subgraph BLOCK ["3. Transformer Block ×6"]
    direction TB
    B1["LayerNorm"] --> B2["Multi-Head Attention<br/>6 heads × 64 dim"]
    B2 --> B3["➕ Residual"]
    B3 --> B4["LayerNorm"]
    B4 --> B5["Feed-Forward<br/>384 → 1536 → 384"]
    B5 --> B6["➕ Residual"]
  end
  
  subgraph OUTPUT ["4. Output"]
    direction TB
    O1["Final LayerNorm"] --> O2["Linear Head<br/>(384 → 65)"]
    O2 --> O3["Cross-Entropy Loss"]
    O2 --> O4["Softmax → Sample"]
    O4 --> O5["Generated Text"]
  end
  
  INPUT --> EMBED --> BLOCK --> OUTPUT
  
  style INPUT fill:#111827,stroke:#f59e0b,color:#f1f5f9
  style EMBED fill:#111827,stroke:#3b82f6,color:#f1f5f9
  style BLOCK fill:#111827,stroke:#8b5cf6,color:#f1f5f9
  style OUTPUT fill:#111827,stroke:#10b981,color:#f1f5f9`;

const EVOLUTION_FLOW = `graph LR
  S1["🟢 Stage 1<br/><b>Bigram</b><br/>4,225 params<br/>1-token context"] 
  S2["🔵 Stage 2<br/><b>+ Self-Attention</b><br/>~9K params<br/>8-token context"]
  S3["🟣 Stage 3<br/><b>+ Multi-Head</b><br/>~9K params<br/>4 parallel heads"]
  S4["🟠 Stage 4<br/><b>+ FFN & Blocks</b><br/>~10K params<br/>+ MLP layer"]
  S5["⚡ Stage 5<br/><b>Full GPT</b><br/>10.8M params<br/>256-token context"]
  
  S1 -->|"+Q/K/V"| S2
  S2 -->|"+heads"| S3
  S3 -->|"+MLP"| S4
  S4 -->|"+blocks<br/>+dropout<br/>+LN"| S5
  
  style S1 fill:#064e3b,stroke:#10b981,color:#f1f5f9
  style S2 fill:#1e3a5f,stroke:#3b82f6,color:#f1f5f9
  style S3 fill:#3b1f6e,stroke:#8b5cf6,color:#f1f5f9
  style S4 fill:#4a2c0a,stroke:#f59e0b,color:#f1f5f9
  style S5 fill:#1a1f2e,stroke:#06b6d4,color:#f1f5f9`;

// --- Stage Specific Diagrams ---

const STAGE_1_DIAGRAM = `graph LR
  subgraph Pipeline ["Bigram Language Model (Stage 1)"]
    direction LR
    A["Raw Text"] -->|01 - Data Prep| B["Tokenizer"]
    B -->|02 - Batching| C["Inputs: (B, T)"]
    C --> D["Token Embedding<br/>(vocab_size, n_embd)"]
    D --> E["Logits<br/>(B, T, vocab_size)"]
    E -->|03 - Logits & Loss| F["Softmax"]
    F --> G["Next Token"]
    
    style A fill:#1a1f2e,stroke:#10b981
    style D fill:#064e3b,stroke:#10b981
    style G fill:#1a1f2e,stroke:#10b981
  end`;

const STAGE_2_DIAGRAM = `graph LR
  subgraph Pipeline ["Self-Attention (Stage 2)"]
    direction LR
    A["Inputs: (B, T, C)"] --> B["Linear: Key"]
    A --> C["Linear: Query"]
    A --> D["Linear: Value"]
    
    B --> E["Attention Scores<br/>(Q @ K.T)"]
    C --> E
    E --> F["Mask (tril) & Softmax"]
    F --> G["Weighted Aggregation<br/>(Scores @ V)"]
    D --> G
    
    style E fill:#1e3a5f,stroke:#3b82f6
    style F fill:#1e3a5f,stroke:#3b82f6
    style G fill:#1e3a5f,stroke:#3b82f6
  end`;

const STAGE_3_DIAGRAM = `graph TB
  subgraph Pipeline ["Multi-Head Attention (Stage 3)"]
    direction TB
    In["Input Tensor (B, T, C)"]
    
    In --> H1["Head 1 (dim = C/h)"]
    In --> H2["Head 2 (dim = C/h)"]
    In --> H3["..."]
    In --> H4["Head h (dim = C/h)"]
    
    H1 --> Cat["Concatenate<br/>(B, T, C)"]
    H2 --> Cat
    H3 --> Cat
    H4 --> Cat
    
    Cat --> Out["Linear Projection"]
    
    style H1 fill:#3b1f6e,stroke:#8b5cf6
    style H2 fill:#3b1f6e,stroke:#8b5cf6
    style H3 fill:#3b1f6e,stroke:#8b5cf6
    style H4 fill:#3b1f6e,stroke:#8b5cf6
  end`;

const STAGE_4_DIAGRAM = `graph TB
  subgraph Pipeline ["Feed-Forward & Blocks (Stage 4)"]
    direction TB
    In["Input (B, T, C)"]
    
    In --> LN1["LayerNorm"]
    LN1 --> MHA["Multi-Head Attention"]
    MHA --> Add1["+ Residual Add"]
    In --> Add1
    
    Add1 --> LN2["LayerNorm"]
    LN2 --> FFN["Feed-Forward Network<br/>(Linear -> ReLU -> Linear)"]
    FFN --> Add2["+ Residual Add"]
    Add1 --> Add2
    
    Add2 --> Out["Output (B, T, C)"]
    
    style MHA fill:#3b1f6e,stroke:#8b5cf6
    style FFN fill:#4a2c0a,stroke:#f59e0b
    style Add1 stroke:#a78bfa,stroke-width:2px,stroke-dasharray: 5 5
    style Add2 stroke:#a78bfa,stroke-width:2px,stroke-dasharray: 5 5
  end`;

const STAGE_5_DIAGRAM = ARCH_FULL_DIAGRAM;

const STAGE_DIAGRAMS = {
  1: STAGE_1_DIAGRAM,
  2: STAGE_2_DIAGRAM,
  3: STAGE_3_DIAGRAM,
  4: STAGE_4_DIAGRAM,
  5: STAGE_5_DIAGRAM
};

// ============================================================
// Render Mermaid Diagrams
// ============================================================

async function renderMermaidDiagram(containerId, definition) {
  const container = document.getElementById(containerId);
  if (!container) return;
  
  try {
    const id = 'mermaid-' + containerId + '-' + Date.now();
    const { svg } = await mermaid.render(id, definition);
    container.innerHTML = svg;
    
    // Make SVG responsive
    const svgEl = container.querySelector('svg');
    if (svgEl) {
      svgEl.style.maxWidth = '100%';
      svgEl.style.height = 'auto';
    }
  } catch (e) {
    console.warn('Mermaid render failed for', containerId, e);
    container.innerHTML = `<pre style="color:var(--text-muted);font-size:0.8rem;">${definition}</pre>`;
  }
}

function renderAllDiagrams() {
  renderMermaidDiagram('arch-flow', ARCH_HERO_DIAGRAM);
  renderMermaidDiagram('arch-mermaid', ARCH_FULL_DIAGRAM);
  renderMermaidDiagram('evolution-flow', EVOLUTION_FLOW);
}

function renderStageDiagram(stageNumber) {
  const definition = STAGE_DIAGRAMS[stageNumber];
  if (definition) {
    renderMermaidDiagram('stage-diagram-container', definition);
  }
}

// ============================================================
// Chart.js — Parameter Growth
// ============================================================

const CHART_COLORS = {
  blue: '#3b82f6',
  cyan: '#06b6d4',
  violet: '#8b5cf6',
  emerald: '#10b981',
  amber: '#f59e0b',
  rose: '#f43f5e',
  grid: 'rgba(255,255,255,0.06)',
  text: '#94a3b8',
};

function renderParamsChart() {
  const ctx = document.getElementById('params-chart');
  if (!ctx) return;
  
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Bigram', '+ Self-Attn', '+ Multi-Head', '+ FFN', 'Full GPT'],
      datasets: [{
        label: 'Parameters',
        data: [4225, 9000, 9000, 10000, 10800000],
        backgroundColor: [
          CHART_COLORS.emerald,
          CHART_COLORS.blue,
          CHART_COLORS.violet,
          CHART_COLORS.amber,
          CHART_COLORS.cyan,
        ],
        borderColor: 'transparent',
        borderRadius: 6,
        borderSkipped: false,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#1a1f2e',
          titleColor: '#f1f5f9',
          bodyColor: '#94a3b8',
          borderColor: 'rgba(255,255,255,0.1)',
          borderWidth: 1,
          cornerRadius: 8,
          padding: 12,
          callbacks: {
            label: (ctx) => {
              const v = ctx.raw;
              return v >= 1000000 ? `${(v/1e6).toFixed(1)}M params` : `${v.toLocaleString()} params`;
            }
          }
        }
      },
      scales: {
        y: {
          type: 'linear',
          grid: { color: CHART_COLORS.grid },
          ticks: {
            color: CHART_COLORS.text,
            font: { family: 'Inter', size: 11 },
            callback: (v) => v >= 1000000 ? `${v/1e6}M` : v >= 1000 ? `${v/1e3}K` : v,
          },
        },
        x: {
          grid: { display: false },
          ticks: {
            color: CHART_COLORS.text,
            font: { family: 'Inter', size: 11 },
          },
        }
      }
    }
  });
}

// ============================================================
// Chart.js — Component Stack (stacked horizontal bar)
// ============================================================

function renderComponentsChart() {
  const ctx = document.getElementById('components-chart');
  if (!ctx) return;
  
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Bigram', '+ Self-Attn', '+ Multi-Head', '+ FFN', 'Full GPT'],
      datasets: [
        {
          label: 'Embedding',
          data: [1, 1, 1, 1, 1],
          backgroundColor: CHART_COLORS.emerald,
          borderRadius: 4,
        },
        {
          label: 'Pos Embedding',
          data: [0, 1, 1, 1, 1],
          backgroundColor: CHART_COLORS.blue,
          borderRadius: 4,
        },
        {
          label: 'Self-Attention',
          data: [0, 1, 1, 1, 1],
          backgroundColor: CHART_COLORS.violet,
          borderRadius: 4,
        },
        {
          label: 'Multi-Head',
          data: [0, 0, 1, 1, 1],
          backgroundColor: CHART_COLORS.cyan,
          borderRadius: 4,
        },
        {
          label: 'Feed-Forward',
          data: [0, 0, 0, 1, 1],
          backgroundColor: CHART_COLORS.amber,
          borderRadius: 4,
        },
        {
          label: 'LayerNorm',
          data: [0, 0, 0, 0, 1],
          backgroundColor: CHART_COLORS.rose,
          borderRadius: 4,
        },
        {
          label: 'Residual',
          data: [0, 0, 0, 0, 1],
          backgroundColor: '#a78bfa',
          borderRadius: 4,
        },
      ]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: 'bottom',
          labels: {
            color: CHART_COLORS.text,
            font: { family: 'Inter', size: 10 },
            boxWidth: 12,
            padding: 8,
          }
        },
        tooltip: {
          backgroundColor: '#1a1f2e',
          titleColor: '#f1f5f9',
          bodyColor: '#94a3b8',
          borderColor: 'rgba(255,255,255,0.1)',
          borderWidth: 1,
          cornerRadius: 8,
        }
      },
      scales: {
        x: {
          stacked: true,
          grid: { color: CHART_COLORS.grid },
          ticks: {
            color: CHART_COLORS.text,
            font: { family: 'Inter', size: 11 },
            stepSize: 1,
            callback: (v) => v + ' layers',
          },
          max: 7,
        },
        y: {
          stacked: true,
          grid: { display: false },
          ticks: {
            color: CHART_COLORS.text,
            font: { family: 'Inter', size: 11 },
          },
        }
      }
    }
  });
}

// ============================================================
// Render all charts (called from app.js)
// ============================================================

function renderAllCharts() {
  renderAllDiagrams();
  renderParamsChart();
  renderComponentsChart();
}

// Also handle mermaid blocks inside topic markdown content
function renderMermaidInContent() {
  document.querySelectorAll('.topic-content pre code.language-mermaid').forEach(async (block) => {
    const definition = block.textContent;
    const pre = block.parentElement;
    const container = document.createElement('div');
    container.className = 'mermaid-container';
    pre.replaceWith(container);
    
    try {
      const id = 'mermaid-inline-' + Date.now() + Math.random().toString(36).slice(2);
      const { svg } = await mermaid.render(id, definition);
      container.innerHTML = svg;
      const svgEl = container.querySelector('svg');
      if (svgEl) {
        svgEl.style.maxWidth = '100%';
        svgEl.style.height = 'auto';
      }
    } catch (e) {
      container.innerHTML = `<pre style="color:var(--text-muted);">${definition}</pre>`;
    }
  });
}
