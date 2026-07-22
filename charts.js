/**
 * charts.js — Chart.js configurations for the RL Dashboard
 */

const Charts = (() => {

  // ── Global Chart.js defaults ──────────────────────────────────────────
  Chart.defaults.color = '#94a3b8';
  Chart.defaults.font.family = "'Inter', system-ui, sans-serif";
  Chart.defaults.font.size = 11;

  const COLORS = {
    dqn:    '#3b82f6',
    dqnAvg: '#60a5fa',
    ppo:    '#4ade80',
    ppoAvg: '#86efac',
    rule:   '#fbbf24',
    traffic:'#67e8f9',
    purple: '#a855f7',
    red:    '#f87171',
  };

  const gridOpts = {
    color: 'rgba(255,255,255,0.05)',
    drawBorder: false,
  };

  const tickOpts = {
    color: '#64748b',
    padding: 6,
  };

  function tooltipPlugin() {
    return {
      backgroundColor: 'rgba(8,13,42,0.95)',
      borderColor: 'rgba(59,130,246,0.3)',
      borderWidth: 1,
      titleColor: '#f1f5f9',
      bodyColor: '#94a3b8',
      cornerRadius: 10,
      padding: 10,
    };
  }

  // ── 1. Training Reward Curve ──────────────────────────────────────────
  function createRewardChart(ctx, data) {
    return new Chart(ctx, {
      type: 'line',
      data: {
        labels: data.episodes,
        datasets: [
          {
            label: 'DQN (raw)',
            data: data.dqn.raw,
            borderColor: COLORS.dqn,
            backgroundColor: 'rgba(59,130,246,0.05)',
            borderWidth: 1,
            pointRadius: 0,
            tension: 0.3,
            fill: true,
            order: 4,
          },
          {
            label: 'DQN (avg)',
            data: data.dqn.avg,
            borderColor: COLORS.dqnAvg,
            backgroundColor: 'transparent',
            borderWidth: 2.5,
            pointRadius: 0,
            tension: 0.5,
            order: 2,
          },
          {
            label: 'PPO (raw)',
            data: data.ppo.raw,
            borderColor: COLORS.ppo,
            backgroundColor: 'rgba(74,222,128,0.05)',
            borderWidth: 1,
            pointRadius: 0,
            tension: 0.3,
            fill: true,
            order: 3,
          },
          {
            label: 'PPO (avg)',
            data: data.ppo.avg,
            borderColor: COLORS.ppoAvg,
            backgroundColor: 'transparent',
            borderWidth: 2.5,
            pointRadius: 0,
            tension: 0.5,
            order: 1,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 1200, easing: 'easeInOutQuart' },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipPlugin(),
            callbacks: {
              label: ctx => ` ${ctx.dataset.label}: ${Math.round(ctx.raw)}`,
            },
          },
        },
        scales: {
          x: {
            grid: gridOpts,
            ticks: { ...tickOpts, maxTicksLimit: 10 },
            title: { display: true, text: 'Episode', color: '#64748b', font: { size: 11 } },
          },
          y: {
            grid: gridOpts,
            ticks: tickOpts,
            title: { display: true, text: 'Total Reward', color: '#64748b', font: { size: 11 } },
          },
        },
      },
    });
  }

  // ── 2. Epsilon Decay ─────────────────────────────────────────────────
  function createEpsilonChart(ctx, data) {
    return new Chart(ctx, {
      type: 'line',
      data: {
        labels: data.episodes,
        datasets: [{
          label: 'ε (Epsilon)',
          data: data.epsilon,
          borderColor: COLORS.purple,
          backgroundColor: 'rgba(168,85,247,0.1)',
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.3,
          fill: true,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 1000 },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipPlugin(),
            callbacks: { label: ctx => ` ε = ${ctx.raw.toFixed(3)}` },
          },
        },
        scales: {
          x: { grid: gridOpts, ticks: { ...tickOpts, maxTicksLimit: 8 } },
          y: {
            grid: gridOpts,
            ticks: tickOpts,
            min: 0, max: 1.05,
            title: { display: true, text: 'Epsilon', color: '#64748b', font: { size: 11 } },
          },
        },
      },
    });
  }

  // ── 3. VM Scaling Comparison ──────────────────────────────────────────
  function createVMScalingChart(ctx, evalData) {
    const labels = Array.from({ length: evalData.dqn.vms.length }, (_, i) => i + 1);
    return new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'Traffic (÷10)',
            data: evalData.dqn.traffic.map(t => t / 10),
            borderColor: 'rgba(103,232,249,0.5)',
            backgroundColor: 'rgba(103,232,249,0.06)',
            borderWidth: 1.5,
            pointRadius: 0,
            tension: 0.4,
            fill: true,
            yAxisID: 'yTraffic',
            order: 4,
          },
          {
            label: 'PPO VMs',
            data: evalData.ppo.vms,
            borderColor: COLORS.ppo,
            backgroundColor: 'transparent',
            borderWidth: 2.5,
            pointRadius: 0,
            tension: 0.3,
            yAxisID: 'yVMs',
            order: 1,
          },
          {
            label: 'DQN VMs',
            data: evalData.dqn.vms,
            borderColor: COLORS.dqn,
            backgroundColor: 'transparent',
            borderWidth: 2,
            borderDash: [5, 3],
            pointRadius: 0,
            tension: 0.3,
            yAxisID: 'yVMs',
            order: 2,
          },
          {
            label: 'Heuristic VMs',
            data: evalData.rule.vms,
            borderColor: COLORS.rule,
            backgroundColor: 'transparent',
            borderWidth: 1.5,
            borderDash: [3, 4],
            pointRadius: 0,
            tension: 0.3,
            yAxisID: 'yVMs',
            order: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 1500, easing: 'easeInOutQuart' },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipPlugin(),
            callbacks: {
              label: ctx => {
                if (ctx.datasetIndex === 0) return ` Traffic: ${(ctx.raw * 10).toFixed(0)} req/s`;
                return ` ${ctx.dataset.label}: ${ctx.raw} VMs`;
              },
            },
          },
        },
        scales: {
          x: {
            grid: gridOpts,
            ticks: { ...tickOpts, maxTicksLimit: 12 },
            title: { display: true, text: 'Time Step', color: '#64748b', font: { size: 11 } },
          },
          yVMs: {
            type: 'linear',
            position: 'left',
            grid: gridOpts,
            ticks: { ...tickOpts, stepSize: 2 },
            title: { display: true, text: 'Active VMs', color: '#64748b', font: { size: 11 } },
            min: 0, max: 22,
          },
          yTraffic: {
            type: 'linear',
            position: 'right',
            grid: { display: false },
            ticks: { ...tickOpts, callback: v => `${v * 10}` },
            title: { display: true, text: 'Traffic', color: '#64748b', font: { size: 11 } },
          },
        },
      },
    });
  }

  // ── 4. CPU Utilisation (area chart) ───────────────────────────────────
  function createCPUChart(ctx, evalData) {
    const labels = Array.from({ length: evalData.dqn.cpu.length }, (_, i) => i + 1);
    return new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'DQN CPU',
            data: evalData.dqn.cpu.map(v => (v * 100).toFixed(1)),
            borderColor: COLORS.dqn,
            backgroundColor: 'rgba(59,130,246,0.15)',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.4,
            fill: true,
          },
          {
            label: 'PPO CPU',
            data: evalData.ppo.cpu.map(v => (v * 100).toFixed(1)),
            borderColor: COLORS.ppo,
            backgroundColor: 'rgba(74,222,128,0.1)',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.4,
            fill: true,
          },
          {
            label: 'SLA Upper (85%)',
            data: Array(labels.length).fill(85),
            borderColor: 'rgba(248,113,113,0.6)',
            borderWidth: 1.5,
            borderDash: [6, 4],
            pointRadius: 0,
            fill: false,
          },
          {
            label: 'SLA Lower (30%)',
            data: Array(labels.length).fill(30),
            borderColor: 'rgba(251,191,36,0.5)',
            borderWidth: 1.5,
            borderDash: [6, 4],
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 1200 },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipPlugin(),
            callbacks: { label: ctx => ` ${ctx.dataset.label}: ${ctx.raw}%` },
          },
        },
        scales: {
          x: { grid: gridOpts, ticks: { ...tickOpts, maxTicksLimit: 12 } },
          y: {
            grid: gridOpts,
            ticks: { ...tickOpts, callback: v => `${v}%` },
            min: 0, max: 120,
            title: { display: true, text: 'CPU Utilisation', color: '#64748b', font: { size: 11 } },
          },
        },
      },
    });
  }

  // ── 5. Action Distribution (Donut) ───────────────────────────────────
  function createActionDonut(ctx, actions, agentLabel) {
    return new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: ['Scale Down', 'Hold', 'Scale Up'],
        datasets: [{
          data: actions,
          backgroundColor: [
            'rgba(248,113,113,0.8)',
            'rgba(251,191,36,0.8)',
            'rgba(74,222,128,0.8)',
          ],
          borderColor: 'rgba(8,13,42,0.5)',
          borderWidth: 2,
          hoverOffset: 6,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '68%',
        animation: { animateRotate: true, duration: 1000 },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipPlugin(),
            callbacks: {
              label: ctx => {
                const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
                return ` ${ctx.label}: ${((ctx.raw / total) * 100).toFixed(1)}%`;
              },
            },
          },
        },
      },
    });
  }

  // ── 6. Efficiency Bar Chart ───────────────────────────────────────────
  function createEfficiencyChart(ctx, metrics) {
    return new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ['Rule-Based', 'DQN Agent', 'PPO Agent'],
        datasets: [{
          label: 'Efficiency Score',
          data: [
            parseFloat(metrics.rule.metrics.efficiencyScore),
            parseFloat(metrics.dqn.metrics.efficiencyScore),
            parseFloat(metrics.ppo.metrics.efficiencyScore),
          ],
          backgroundColor: [
            'rgba(251,191,36,0.7)',
            'rgba(59,130,246,0.7)',
            'rgba(74,222,128,0.7)',
          ],
          borderColor: [COLORS.rule, COLORS.dqn, COLORS.ppo],
          borderWidth: 1.5,
          borderRadius: 8,
          borderSkipped: false,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 1200, easing: 'easeOutBounce' },
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipPlugin(),
            callbacks: { label: ctx => ` Score: ${ctx.raw.toFixed(1)} / 100` },
          },
        },
        scales: {
          x: { grid: { display: false }, ticks: tickOpts },
          y: {
            grid: gridOpts,
            ticks: tickOpts,
            min: 0, max: 105,
            title: { display: true, text: 'Score / 100', color: '#64748b', font: { size: 11 } },
          },
        },
      },
    });
  }

  return {
    createRewardChart,
    createEpsilonChart,
    createVMScalingChart,
    createCPUChart,
    createActionDonut,
    createEfficiencyChart,
  };
})();
