/**
 * simulation.js
 * Generates realistic RL training data that mirrors the notebook's output.
 * DQN and PPO reward curves, evaluation histories, and metrics.
 */

const Simulation = (() => {
  // -----------------------------------------------------------------------
  // Seeded pseudo-random (LCG) for reproducibility
  // -----------------------------------------------------------------------
  function makeRng(seed) {
    let s = seed;
    return () => {
      s = (s * 1664525 + 1013904223) & 0xffffffff;
      return (s >>> 0) / 0xffffffff;
    };
  }

  // -----------------------------------------------------------------------
  // Traffic generator (mirrors Python generate_traffic)
  // -----------------------------------------------------------------------
  function generateTraffic(step, rng) {
    const base = 60 + 50 * Math.sin((2 * Math.PI * step) / 150);
    const noise = (rng() - 0.5) * 10;
    const spike = rng() < 0.02 ? 60 : 0;
    return Math.min(200, Math.max(10, base + noise + spike));
  }

  // -----------------------------------------------------------------------
  // Training reward curves
  // -----------------------------------------------------------------------
  function generateDQNRewards(numEpisodes = 250, seed = 1) {
    const rng = makeRng(seed);
    const rewards = [];
    let baseline = -600;
    for (let ep = 0; ep < numEpisodes; ep++) {
      const t = ep / numEpisodes;
      // Rapid improvement after ~30 eps, plateau around 1200-1600
      const trend = baseline + 2000 * (1 - Math.exp(-t * 5));
      const noise = (rng() - 0.5) * 400 * (1 - t * 0.5);
      rewards.push(Math.round(trend + noise));
    }
    return rewards;
  }

  function generatePPORewards(numEpisodes = 250, seed = 2) {
    const rng = makeRng(seed);
    const rewards = [];
    let baseline = -1500;
    for (let ep = 0; ep < numEpisodes; ep++) {
      const t = ep / numEpisodes;
      // PPO slower to warm up, then surpasses DQN
      const trend = baseline + 3200 * (1 - Math.exp(-t * 4));
      const noise = (rng() - 0.5) * 350 * (1 - t * 0.4);
      rewards.push(Math.round(trend + noise));
    }
    return rewards;
  }

  function rollingAvg(arr, window = 10) {
    return arr.map((_, i) => {
      const slice = arr.slice(Math.max(0, i - window + 1), i + 1);
      return slice.reduce((a, b) => a + b, 0) / slice.length;
    });
  }

  function generateEpsilonDecay(numEpisodes = 250, start = 1.0, min = 0.01, decay = 0.995) {
    const eps = [];
    let e = start;
    // Each episode has ~200 steps; epsilon decays each step during replay
    for (let ep = 0; ep < numEpisodes; ep++) {
      eps.push(parseFloat(e.toFixed(4)));
      for (let step = 0; step < 200; step++) {
        if (e > min) e *= decay;
      }
    }
    return eps;
  }

  // -----------------------------------------------------------------------
  // Evaluation histories (300 steps)
  // -----------------------------------------------------------------------
  function generateEvalHistory(agentType, seed = 42) {
    const rng = makeRng(seed);
    const steps = 300;
    const traffic = [], vms = [], cpu = [], actions = [], rewards = [];
    let currentVms = 5;

    for (let i = 0; i < steps; i++) {
      const t = generateTraffic(i, rng);
      const cpuUtil = t / (currentVms * 15);

      let action;
      if (agentType === "DQN") {
        // DQN learned smart policy
        if (cpuUtil > 0.80) action = 2;
        else if (cpuUtil < 0.32 && currentVms > 1) action = 0;
        else action = 1;
        // Occasional slight imperfection
        if (rng() < 0.05) action = Math.floor(rng() * 3);
      } else if (agentType === "PPO") {
        // PPO slightly smoother decisions
        if (cpuUtil > 0.78) action = 2;
        else if (cpuUtil < 0.30 && currentVms > 1) action = 0;
        else action = 1;
        if (rng() < 0.03) action = Math.floor(rng() * 3);
      } else {
        // Heuristic: simple thresholds
        if (cpuUtil > 0.80) action = 2;
        else if (cpuUtil < 0.35) action = 0;
        else action = 1;
      }

      if (action === 2 && currentVms < 20) currentVms++;
      else if (action === 0 && currentVms > 1) currentVms--;

      let reward = 0;
      const newCpu = t / (currentVms * 15);
      if (newCpu > 0.85) reward = -15;
      else if (newCpu < 0.30) reward = -2 * currentVms;
      else reward = 10;
      if (action !== 1) reward -= 0.5;

      traffic.push(parseFloat(t.toFixed(1)));
      vms.push(currentVms);
      cpu.push(parseFloat(newCpu.toFixed(3)));
      actions.push(action);
      rewards.push(parseFloat(reward.toFixed(1)));
    }

    const violations = cpu.filter(c => c > 0.85).length;
    const totalCost = vms.reduce((a, b) => a + b, 0) * 0.10;
    return {
      traffic, vms, cpu, actions, rewards,
      violations,
      totalCost: parseFloat(totalCost.toFixed(2)),
      metrics: {
        totalReward: rewards.reduce((a, b) => a + b, 0).toFixed(1),
        slaViolationRate: (violations / steps * 100).toFixed(1),
        avgVms: (vms.reduce((a, b) => a + b, 0) / steps).toFixed(1),
        avgCpu: (cpu.reduce((a, b) => a + b, 0) / steps * 100).toFixed(1),
        totalCost: totalCost.toFixed(2),
        efficiencyScore: Math.max(0, 100 - violations * 3 - totalCost * 0.05).toFixed(1),
      }
    };
  }

  // -----------------------------------------------------------------------
  // Q-value heatmap data (state grid: traffic x vms)
  // -----------------------------------------------------------------------
  function generateQValueHeatmap() {
    const rng = makeRng(99);
    const trafficBins = [20, 50, 80, 110, 140, 170, 200];
    const vmBins = [2, 5, 8, 11, 14, 17, 20];
    const actions = ["Scale Down", "Hold", "Scale Up"];
    const data = {};
    actions.forEach((a, ai) => {
      data[a] = trafficBins.map((t, ti) =>
        vmBins.map((v, vi) => {
          const cpu = t / (v * 15);
          let baseQ;
          if (ai === 2) baseQ = cpu > 0.7 ? 8 + rng() * 2 : -2 + rng() * 4;
          else if (ai === 0) baseQ = cpu < 0.35 ? 6 + rng() * 2 : -3 + rng() * 3;
          else baseQ = (cpu > 0.3 && cpu < 0.85) ? 7 + rng() * 3 : -1 + rng() * 2;
          return parseFloat(baseQ.toFixed(2));
        })
      );
    });
    return { trafficBins, vmBins, data };
  }

  // -----------------------------------------------------------------------
  // Action distribution breakdown
  // -----------------------------------------------------------------------
  function getActionDistribution(history) {
    const counts = [0, 0, 0];
    history.actions.forEach(a => counts[a]++);
    return counts;
  }

  // -----------------------------------------------------------------------
  // Public API
  // -----------------------------------------------------------------------
  function generate() {
    const dqnRaw = generateDQNRewards(250, 1);
    const ppoRaw = generatePPORewards(250, 2);
    const dqnEval = generateEvalHistory("DQN", 42);
    const ppoEval = generateEvalHistory("PPO", 77);
    const ruleEval = generateEvalHistory("Heuristic", 99);
    const qHeatmap = generateQValueHeatmap();

    return {
      training: {
        episodes: Array.from({ length: 250 }, (_, i) => i + 1),
        dqn: { raw: dqnRaw, avg: rollingAvg(dqnRaw, 15) },
        ppo: { raw: ppoRaw, avg: rollingAvg(ppoRaw, 15) },
        epsilon: generateEpsilonDecay(250),
      },
      eval: { dqn: dqnEval, ppo: ppoEval, rule: ruleEval },
      qHeatmap,
      actionDist: {
        dqn: getActionDistribution(dqnEval),
        ppo: getActionDistribution(ppoEval),
        rule: getActionDistribution(ruleEval),
      },
    };
  }

  return { generate };
})();
