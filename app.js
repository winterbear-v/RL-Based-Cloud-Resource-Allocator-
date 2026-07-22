/**
 * app.js — Main application controller for the RL Dashboard
 */

document.addEventListener('DOMContentLoaded', () => {

  // ── Generate all data ────────────────────────────────────────────────
  const SIM = Simulation.generate();

  // ── Topology animation ───────────────────────────────────────────────
  initTopology(SIM);

  // ── Metric cards (animated count-up) ────────────────────────────────
  initMetricCards(SIM.eval);

  // ── Charts ───────────────────────────────────────────────────────────
  initCharts(SIM);

  // ── Q-value heatmap ──────────────────────────────────────────────────
  initHeatmap(SIM.qHeatmap);

  // ── Comparison table ─────────────────────────────────────────────────
  initTable(SIM.eval);

  // ── Animate on scroll ────────────────────────────────────────────────
  initScrollAnimation();

  console.log('%c 🚀 RL Cloud Dashboard loaded', 'color:#60a5fa;font-weight:700;font-size:14px');
});

// ============================================================
//  TOPOLOGY ANIMATION
// ============================================================
function initTopology(sim) {
  const vmsContainer = document.getElementById('vm-nodes');
  if (!vmsContainer) return;

  let activeVMs = 5;
  const maxVMs = 8; // show max 8 VM nodes for layout

  function renderVMs(count) {
    vmsContainer.innerHTML = '';
    const display = Math.min(count, maxVMs);
    const radius = 75;
    const cx = 100, cy = 100;

    for (let i = 0; i < display; i++) {
      const angle = (i / display) * 2 * Math.PI - Math.PI / 2;
      const x = cx + radius * Math.cos(angle);
      const y = cy + radius * Math.sin(angle);

      const node = document.createElement('div');
      node.className = 'cloud-node vm active';
      node.style.cssText = `left:${x - 36}px; top:${y - 30}px; animation-delay:${i * 0.2}s`;
      node.innerHTML = `<span class="icon">🖥️</span><span>VM-${i + 1}</span>`;
      vmsContainer.appendChild(node);
    }

    const vmCountEl = document.getElementById('live-vm-count');
    if (vmCountEl) animateNumber(vmCountEl, count);
  }

  renderVMs(activeVMs);

  // Simulate scaling decisions over time
  let step = 0;
  const evalVMs = sim.eval.ppo.vms;
  setInterval(() => {
    const target = evalVMs[step % evalVMs.length];
    if (target !== activeVMs) {
      activeVMs = target;
      renderVMs(activeVMs);
    }
    step += 2;

    // Update live traffic display
    const trafficEl = document.getElementById('live-traffic');
    if (trafficEl) {
      trafficEl.textContent = Math.round(sim.eval.ppo.traffic[step % sim.eval.ppo.traffic.length]);
    }
  }, 1200);
}

// ============================================================
//  METRIC CARDS
// ============================================================
function initMetricCards(evalData) {
  const metrics = {
    'metric-dqn-violations':  evalData.dqn.violations,
    'metric-ppo-violations':  evalData.ppo.violations,
    'metric-rule-violations': evalData.rule.violations,
    'metric-dqn-cost':        evalData.dqn.metrics.totalCost,
    'metric-ppo-cost':        evalData.ppo.metrics.totalCost,
    'metric-rule-cost':       evalData.rule.metrics.totalCost,
    'metric-dqn-eff':         evalData.dqn.metrics.efficiencyScore,
    'metric-ppo-eff':         evalData.ppo.metrics.efficiencyScore,
    'metric-rule-eff':        evalData.rule.metrics.efficiencyScore,
    'metric-dqn-cpu':         evalData.dqn.metrics.avgCpu,
    'metric-ppo-cpu':         evalData.ppo.metrics.avgCpu,
    'metric-rule-cpu':        evalData.rule.metrics.avgCpu,
  };

  Object.entries(metrics).forEach(([id, val]) => {
    const el = document.getElementById(id);
    if (el) {
      setTimeout(() => {
        animateNumber(el, parseFloat(val), val.toString().includes('.') ? 1 : 0);
      }, 300);
    }
  });
}

// ============================================================
//  CHARTS
// ============================================================
function initCharts(sim) {
  // 1. Training rewards
  const rewardCtx = document.getElementById('chart-rewards');
  if (rewardCtx) Charts.createRewardChart(rewardCtx, sim.training);

  // 2. Epsilon decay
  const epsCtx = document.getElementById('chart-epsilon');
  if (epsCtx) Charts.createEpsilonChart(epsCtx, sim.training);

  // 3. VM scaling comparison
  const vmCtx = document.getElementById('chart-vms');
  if (vmCtx) Charts.createVMScalingChart(vmCtx, sim.eval);

  // 4. CPU utilisation
  const cpuCtx = document.getElementById('chart-cpu');
  if (cpuCtx) Charts.createCPUChart(cpuCtx, sim.eval);

  // 5. Action donuts
  const donutDQN = document.getElementById('chart-donut-dqn');
  if (donutDQN) Charts.createActionDonut(donutDQN, sim.actionDist.dqn, 'DQN');

  const donutPPO = document.getElementById('chart-donut-ppo');
  if (donutPPO) Charts.createActionDonut(donutPPO, sim.actionDist.ppo, 'PPO');

  const donutRule = document.getElementById('chart-donut-rule');
  if (donutRule) Charts.createActionDonut(donutRule, sim.actionDist.rule, 'Heuristic');

  // 6. Efficiency bars
  const effCtx = document.getElementById('chart-efficiency');
  if (effCtx) Charts.createEfficiencyChart(effCtx, sim.eval);
}

// ============================================================
//  Q-VALUE HEATMAP
// ============================================================
function initHeatmap(qData) {
  const container = document.getElementById('qvalue-heatmap');
  if (!container) return;

  const actions = Object.keys(qData.data);
  let currentAction = 0;

  // Tab buttons
  document.querySelectorAll('.heatmap-tab').forEach((tab, idx) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.heatmap-tab').forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      currentAction = idx;
      renderHeatmap(actions[currentAction]);
    });
  });

  function renderHeatmap(actionKey) {
    const matrix = qData.data[actionKey];
    const allVals = matrix.flat();
    const minVal = Math.min(...allVals);
    const maxVal = Math.max(...allVals);
    const range = maxVal - minVal || 1;

    const cols = qData.vmBins.length;
    container.style.gridTemplateColumns = `auto repeat(${cols}, 1fr)`;
    container.innerHTML = '';

    // Corner cell
    const corner = document.createElement('div');
    corner.className = 'heatmap-axis-label';
    corner.style.cssText = 'font-size:0.58rem; color:#475569; padding:2px;';
    corner.textContent = 'Traffic↓ VMs→';
    container.appendChild(corner);

    // Column headers (VMs)
    qData.vmBins.forEach(v => {
      const lbl = document.createElement('div');
      lbl.className = 'heatmap-axis-label';
      lbl.textContent = `VM${v}`;
      container.appendChild(lbl);
    });

    // Rows (traffic)
    matrix.forEach((row, ti) => {
      // Row header
      const rowLbl = document.createElement('div');
      rowLbl.className = 'heatmap-axis-label';
      rowLbl.style.display = 'flex';
      rowLbl.style.alignItems = 'center';
      rowLbl.style.paddingRight = '4px';
      rowLbl.textContent = `T${qData.trafficBins[ti]}`;
      container.appendChild(rowLbl);

      row.forEach(val => {
        const norm = (val - minVal) / range;
        const cell = document.createElement('div');
        cell.className = 'heatmap-cell';
        cell.title = `Q-value: ${val}`;

        // Colour: negative → red, zero → dark, positive → blue/green
        let r, g, b;
        if (val < 0) {
          r = Math.round(120 + 135 * (1 - norm));
          g = Math.round(30 * norm);
          b = Math.round(30 * norm);
        } else {
          r = Math.round(20 * (1 - norm));
          g = Math.round(100 + 122 * norm);
          b = Math.round(150 + 100 * norm);
        }

        cell.style.cssText = `
          background: rgba(${r},${g},${b},0.85);
          color: ${norm > 0.5 ? '#fff' : '#94a3b8'};
        `;
        cell.textContent = val.toFixed(1);
        container.appendChild(cell);
      });
    });
  }

  renderHeatmap(actions[0]);
}

// ============================================================
//  COMPARISON TABLE
// ============================================================
function initTable(evalData) {
  const tbody = document.getElementById('table-body');
  if (!tbody) return;

  const agents = [
    { name: 'Rule-Based', cls: 'rule', icon: '📏', data: evalData.rule },
    { name: 'DQN Agent',  cls: 'dqn',  icon: '🧠', data: evalData.dqn },
    { name: 'PPO Agent',  cls: 'ppo',  icon: '🎯', data: evalData.ppo },
  ];

  const maxEff = Math.max(...agents.map(a => parseFloat(a.data.metrics.efficiencyScore)));

  agents.forEach(agent => {
    const m = agent.data.metrics;
    const effPct = (parseFloat(m.efficiencyScore) / maxEff * 100).toFixed(1);
    const barClass = { rule: 'amber', dqn: 'blue', ppo: 'green' }[agent.cls];

    const row = document.createElement('tr');
    row.innerHTML = `
      <td>
        <span class="agent-pill ${agent.cls}">${agent.icon} ${agent.name}</span>
      </td>
      <td style="font-family:var(--font-mono);font-size:0.85rem;">
        ${agent.data.violations}
        <span style="color:#64748b;font-size:0.72rem;"> (${m.slaViolationRate}%)</span>
      </td>
      <td style="font-family:var(--font-mono);font-size:0.85rem;">$${m.totalCost}</td>
      <td style="font-family:var(--font-mono);font-size:0.85rem;">${m.avgCpu}%</td>
      <td style="font-family:var(--font-mono);font-size:0.85rem;">${m.avgVms}</td>
      <td>
        <div class="score-bar-wrap">
          <span style="font-family:var(--font-mono);font-size:0.8rem;min-width:38px;">${m.efficiencyScore}</span>
          <div class="score-bar">
            <div class="score-bar-fill ${barClass}" style="width:0%" data-target="${effPct}"></div>
          </div>
        </div>
      </td>
    `;
    tbody.appendChild(row);
  });

  // Animate score bars
  setTimeout(() => {
    document.querySelectorAll('.score-bar-fill[data-target]').forEach(el => {
      el.style.width = el.dataset.target + '%';
    });
  }, 500);
}

// ============================================================
//  SCROLL ANIMATIONS (IntersectionObserver)
// ============================================================
function initScrollAnimation() {
  const observer = new IntersectionObserver(
    entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.style.opacity = '1';
          entry.target.style.transform = 'translateY(0)';
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.1, rootMargin: '0px 0px -40px 0px' }
  );

  document.querySelectorAll('.card, .metric-card').forEach(el => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(24px)';
    el.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
    observer.observe(el);
  });
}

// ============================================================
//  UTILITIES
// ============================================================
function animateNumber(el, target, decimals = 0) {
  const start = 0;
  const duration = 1200;
  const startTime = performance.now();

  function update(now) {
    const elapsed = now - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    const current = start + (target - start) * eased;
    el.textContent = current.toFixed(decimals);
    if (progress < 1) requestAnimationFrame(update);
    else el.textContent = target.toFixed(decimals);
  }

  requestAnimationFrame(update);
}
