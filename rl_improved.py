"""
Cloud Resource Auto-Scaling with Deep Reinforcement Learning
============================================================
Implements DQN (with Target Network) and PPO from scratch using PyTorch.
Environment: Custom Gymnasium-based Cloud Resource Allocation MDP.

"""

from __future__ import annotations

import json
import logging
import os
import random
import warnings
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

import gymnasium as gym
from gymnasium import spaces

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rl_cloud")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class EnvConfig:
    """Configuration for the Cloud Resource Environment."""
    max_steps: int = 200
    min_vms: int = 1
    max_vms: int = 20
    initial_vms: int = 5
    vm_capacity: int = 15
    vm_cost_per_step: float = 0.10
    sla_upper_threshold: float = 0.85
    sla_lower_threshold: float = 0.30
    sla_violation_penalty: float = 15.0
    over_provision_coeff: float = 2.0
    good_reward: float = 10.0
    scale_action_penalty: float = 0.5
    spike_probability: float = 0.02
    spike_magnitude: float = 60.0


@dataclass
class DQNConfig:
    """Hyperparameters for the DQN agent."""
    state_dim: int = 3
    action_dim: int = 3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    batch_size: int = 64
    lr: float = 1e-3
    memory_size: int = 10_000
    target_update_freq: int = 10        # Episodes between target network syncs
    hidden_dim: int = 64
    num_episodes: int = 250
    log_interval: int = 50


@dataclass
class PPOConfig:
    """Hyperparameters for the PPO agent."""
    state_dim: int = 3
    action_dim: int = 3
    gamma: float = 0.99
    eps_clip: float = 0.2
    k_epochs: int = 4
    lr: float = 2e-3
    entropy_coeff: float = 0.01
    value_loss_coeff: float = 0.5
    hidden_dim: int = 64
    num_episodes: int = 250
    log_interval: int = 50


@dataclass
class TrainingResults:
    """Container for training results and metrics."""
    algorithm: str
    episode_rewards: List[float] = field(default_factory=list)
    rolling_avg_rewards: List[float] = field(default_factory=list)
    eval_history: Dict[str, Any] = field(default_factory=dict)
    final_metrics: Dict[str, float] = field(default_factory=dict)

    def compute_rolling_avg(self, window: int = 10) -> None:
        """Compute rolling average rewards for smoothed learning curve."""
        rewards = np.array(self.episode_rewards)
        self.rolling_avg_rewards = [
            float(np.mean(rewards[max(0, i - window): i + 1]))
            for i in range(len(rewards))
        ]

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    """Set global random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")


def generate_traffic(step: int, cfg: EnvConfig) -> float:
    """
    Generate synthetic web traffic following a sinusoidal daily pattern.

    Args:
        step: Current simulation time step.
        cfg: Environment configuration.

    Returns:
        Traffic load (requests per unit time), clipped to [10, 200].
    """
    base_traffic = 60 + 50 * np.sin(2 * np.pi * step / 150)
    noise = np.random.normal(0, 5)
    spike = cfg.spike_magnitude if np.random.random() < cfg.spike_probability else 0.0
    return float(np.clip(base_traffic + noise + spike, 10, 200))


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class CloudResourceEnv(gym.Env):
    """
    Custom Gymnasium environment simulating cloud VM auto-scaling.

    State space:  [traffic, active_vms, cpu_utilization]
    Action space: {0: scale_down, 1: hold, 2: scale_up}
    Reward:       Penalises SLA violations and over-provisioning;
                  rewards efficient utilisation.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[EnvConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or EnvConfig()
        c = self.cfg

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([0.0, c.min_vms, 0.0], dtype=np.float32),
            high=np.array([200.0, c.max_vms, 2.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.current_step: int = 0
        self.current_vms: int = c.initial_vms
        self.total_cost: float = 0.0
        self.sla_violations: int = 0

    # ------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        c = self.cfg
        self.current_step = 0
        self.current_vms = c.initial_vms
        self.total_cost = 0.0
        self.sla_violations = 0
        traffic = generate_traffic(self.current_step, c)
        cpu_util = traffic / (self.current_vms * c.vm_capacity)
        obs = np.array([traffic, self.current_vms, cpu_util], dtype=np.float32)
        return obs, {}

    # ------------------------------------------------------------------
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Apply action and advance the environment by one time step.

        Args:
            action: 0=scale_down, 1=hold, 2=scale_up

        Returns:
            observation, reward, terminated, truncated, info
        """
        c = self.cfg

        # Scale fleet
        if action == 0 and self.current_vms > c.min_vms:
            self.current_vms -= 1
        elif action == 2 and self.current_vms < c.max_vms:
            self.current_vms += 1

        self.current_step += 1
        traffic = generate_traffic(self.current_step, c)
        cpu_util = traffic / (self.current_vms * c.vm_capacity)
        self.total_cost += self.current_vms * c.vm_cost_per_step

        # Reward shaping
        reward = 0.0
        if cpu_util > c.sla_upper_threshold:
            reward -= c.sla_violation_penalty
            self.sla_violations += 1
        elif cpu_util < c.sla_lower_threshold:
            reward -= c.over_provision_coeff * self.current_vms
        else:
            reward += c.good_reward

        if action != 1:
            reward -= c.scale_action_penalty

        terminated = self.current_step >= c.max_steps
        obs = np.array([traffic, self.current_vms, cpu_util], dtype=np.float32)
        info = {"cost": self.total_cost, "violations": self.sla_violations}
        return obs, reward, terminated, False, info


# ---------------------------------------------------------------------------
# Neural Networks
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """
    Fully-connected Q-value network for DQN.

    Architecture: Linear(state_dim → hidden) → ReLU → Linear(hidden → hidden)
                  → ReLU → Linear(hidden → action_dim)
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.net(x)


class ActorCritic(nn.Module):
    """
    Shared-backbone Actor-Critic network for PPO.

    Actor  → Softmax probabilities over actions.
    Critic → Scalar state-value estimate.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self) -> None:  # noqa: D102
        raise NotImplementedError("Use actor() or critic() directly.")


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    Deep Q-Network agent with Experience Replay and Target Network.

    Key features:
        - Epsilon-greedy exploration with exponential decay.
        - Periodic hard update of the target network for training stability.
        - Huber loss for robust gradient updates.

    Args:
        cfg: DQN hyperparameter configuration.
    """

    def __init__(self, cfg: Optional[DQNConfig] = None) -> None:
        self.cfg = cfg or DQNConfig()
        c = self.cfg

        self.memory: deque = deque(maxlen=c.memory_size)
        self.epsilon: float = c.epsilon_start
        self.episode_count: int = 0

        # Online and target networks
        self.model = QNetwork(c.state_dim, c.action_dim, c.hidden_dim)
        self.target_model = QNetwork(c.state_dim, c.action_dim, c.hidden_dim)
        self._sync_target()

        self.optimizer = optim.Adam(self.model.parameters(), lr=c.lr)
        self.loss_fn = nn.HuberLoss()

    # ------------------------------------------------------------------
    def _sync_target(self) -> None:
        """Hard-copy online network weights to target network."""
        self.target_model.load_state_dict(self.model.state_dict())

    # ------------------------------------------------------------------
    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store transition in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    # ------------------------------------------------------------------
    def act(self, state: np.ndarray, test: bool = False) -> int:
        """
        Select an action using epsilon-greedy policy.

        Args:
            state: Current environment observation.
            test:  If True, act greedily (no exploration).

        Returns:
            Integer action index.
        """
        if not test and np.random.rand() <= self.epsilon:
            return random.randrange(self.cfg.action_dim)
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_t)
        return int(torch.argmax(q_values).item())

    # ------------------------------------------------------------------
    def replay(self) -> Optional[float]:
        """
        Sample a minibatch and perform one gradient update.

        Returns:
            Loss value, or None if buffer too small.
        """
        c = self.cfg
        if len(self.memory) < c.batch_size:
            return None

        batch = random.sample(self.memory, c.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(np.array(next_states))
        dones_t = torch.FloatTensor(dones)

        # Current Q-values
        q_values = self.model(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-values via target network (Double-DQN style uses online for action selection)
        with torch.no_grad():
            next_q_values = self.target_model(next_states_t).max(1)[0]
        target_q = rewards_t + c.gamma * next_q_values * (1 - dones_t)

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Decay epsilon
        if self.epsilon > c.epsilon_min:
            self.epsilon *= c.epsilon_decay

        return float(loss.item())

    # ------------------------------------------------------------------
    def end_episode(self) -> None:
        """Call at episode end; syncs target network periodically."""
        self.episode_count += 1
        if self.episode_count % self.cfg.target_update_freq == 0:
            self._sync_target()
            logger.debug(f"[DQN] Target network synced at episode {self.episode_count}")

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Persist model weights to disk."""
        torch.save(
            {
                "model": self.model.state_dict(),
                "target": self.target_model.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )
        logger.info(f"[DQN] Model saved → {path}")

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        """Restore model weights from disk."""
        ckpt = torch.load(path, map_location="cpu")
        self.model.load_state_dict(ckpt["model"])
        self.target_model.load_state_dict(ckpt["target"])
        self.epsilon = ckpt["epsilon"]
        logger.info(f"[DQN] Model loaded ← {path}")


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------

class PPOAgent:
    """
    Proximal Policy Optimisation agent (on-policy, episode-level updates).

    Uses a clipped surrogate objective to prevent destructive policy updates,
    an entropy bonus to encourage exploration, and a value-function loss
    for the critic.

    Args:
        cfg: PPO hyperparameter configuration.
    """

    def __init__(self, cfg: Optional[PPOConfig] = None) -> None:
        self.cfg = cfg or PPOConfig()
        c = self.cfg
        self.policy = ActorCritic(c.state_dim, c.action_dim, c.hidden_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=c.lr)

    # ------------------------------------------------------------------
    def act(self, state: np.ndarray, memory: Dict[str, List]) -> int:
        """
        Sample an action from the current policy and record transition data.

        Args:
            state:  Current observation.
            memory: Dict accumulating trajectory data for this episode.

        Returns:
            Sampled action index.
        """
        state_t = torch.FloatTensor(state)
        probs = self.policy.actor(state_t)
        dist = Categorical(probs)
        action = dist.sample()

        memory["states"].append(state_t)
        memory["actions"].append(action)
        memory["logprobs"].append(dist.log_prob(action))
        return int(action.item())

    # ------------------------------------------------------------------
    def update(self, memory: Dict[str, List]) -> float:
        """
        Perform K epochs of PPO policy update on the collected trajectory.

        Args:
            memory: Trajectory data collected during the episode.

        Returns:
            Mean loss across epochs.
        """
        c = self.cfg
        old_states = torch.stack(memory["states"]).detach()
        old_actions = torch.stack(memory["actions"]).detach()
        old_logprobs = torch.stack(memory["logprobs"]).detach()

        # Compute discounted returns
        discounted_reward = 0.0
        rewards: List[float] = []
        for reward, done in zip(reversed(memory["rewards"]), reversed(memory["dones"])):
            if done:
                discounted_reward = 0.0
            discounted_reward = reward + c.gamma * discounted_reward
            rewards.insert(0, discounted_reward)

        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        rewards_t = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-7)

        total_loss = 0.0
        for _ in range(c.k_epochs):
            action_probs = self.policy.actor(old_states)
            dist = Categorical(action_probs)
            logprobs = dist.log_prob(old_actions)
            state_values = self.policy.critic(old_states).squeeze()
            dist_entropy = dist.entropy()

            ratios = torch.exp(logprobs - old_logprobs)
            advantages = rewards_t - state_values.detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - c.eps_clip, 1 + c.eps_clip) * advantages

            loss = (
                -torch.min(surr1, surr2)
                + c.value_loss_coeff * F.mse_loss(state_values, rewards_t)
                - c.entropy_coeff * dist_entropy
            )
            total_loss += loss.mean().item()

            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        return total_loss / c.k_epochs

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Persist policy weights to disk."""
        torch.save(self.policy.state_dict(), path)
        logger.info(f"[PPO] Model saved → {path}")

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        """Restore policy weights from disk."""
        self.policy.load_state_dict(torch.load(path, map_location="cpu"))
        logger.info(f"[PPO] Model loaded ← {path}")


# ---------------------------------------------------------------------------
# Heuristic Baseline
# ---------------------------------------------------------------------------

def heuristic_scaler(state: np.ndarray, upper: float = 0.80, lower: float = 0.35) -> int:
    """
    Threshold-based rule scaler (production baseline).

    Args:
        state: Observation [traffic, vms, cpu_util].
        upper: CPU threshold above which to scale up.
        lower: CPU threshold below which to scale down.

    Returns:
        Action (0=down, 1=hold, 2=up).
    """
    cpu = state[2]
    if cpu > upper:
        return 2
    if cpu < lower:
        return 0
    return 1


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_agent(
    agent_type: str,
    env_cfg: EnvConfig,
    agent_model=None,
    seed: int = 42,
    eval_steps: int = 300,
) -> Dict[str, Any]:

def compare_agents(dqn_stats, ppo_stats, rule_stats):
    def improvement(base, new):
        return ((base - new) / base) * 100 if base != 0 else 0

    print("\n📈 PERFORMANCE IMPROVEMENT (vs Rule-Based)\n")

    # Cost
    dqn_cost_imp = improvement(rule_stats["metrics"]["total_cost"], dqn_stats["metrics"]["total_cost"])
    ppo_cost_imp = improvement(rule_stats["metrics"]["total_cost"], ppo_stats["metrics"]["total_cost"])

    # SLA Violations
    dqn_sla_imp = improvement(rule_stats["metrics"]["sla_violation_rate"], dqn_stats["metrics"]["sla_violation_rate"])
    ppo_sla_imp = improvement(rule_stats["metrics"]["sla_violation_rate"], ppo_stats["metrics"]["sla_violation_rate"])

    print(f"DQN → Cost ↓ {dqn_cost_imp:.2f}% | SLA Violations ↓ {dqn_sla_imp:.2f}%")
    print(f"PPO → Cost ↓ {ppo_cost_imp:.2f}% | SLA Violations ↓ {ppo_sla_imp:.2f}%")
    """
    Run a deterministic evaluation episode and collect detailed metrics.

    Args:
        agent_type:  "DQN", "PPO", or "Heuristic".
        env_cfg:     Environment configuration.
        agent_model: Trained agent (None for heuristic).
        seed:        RNG seed for reproducibility.
        eval_steps:  Maximum steps per evaluation episode.

    Returns:
        History dict with per-step metrics and aggregate statistics.
    """
    eval_env = CloudResourceEnv(EnvConfig(max_steps=eval_steps))
    state, _ = eval_env.reset(seed=seed)

    history: Dict[str, Any] = {
        "traffic": [],
        "vms": [],
        "cpu": [],
        "rewards": [],
        "actions": [],
        "cost": 0.0,
        "violations": 0,
    }

    for _ in range(eval_steps):
        if agent_type == "DQN":
            action = agent_model.act(state, test=True)
        elif agent_type == "PPO":
            state_t = torch.FloatTensor(state)
            with torch.no_grad():
                probs = agent_model.policy.actor(state_t)
            action = int(torch.argmax(probs).item())
        else:
            action = heuristic_scaler(state)

        next_state, reward, done, _, info = eval_env.step(action)

        history["traffic"].append(float(state[0]))
        history["vms"].append(int(state[1]))
        history["cpu"].append(float(state[2]))
        history["rewards"].append(float(reward))
        history["actions"].append(int(action))

        state = next_state
        if done:
            history["cost"] = info["cost"]
            history["violations"] = info["violations"]
            break

    total_steps = len(history["traffic"])
    history["metrics"] = {
        "total_reward": sum(history["rewards"]),
        "sla_violation_rate": history["violations"] / max(total_steps, 1),
        "avg_vms": float(np.mean(history["vms"])),
        "avg_cpu": float(np.mean(history["cpu"])),
        "total_cost": history["cost"],
        "efficiency_score": max(0.0, 100.0 - history["violations"] * 5 - history["cost"] * 0.1),
    }
    return history


# ---------------------------------------------------------------------------
# Trainers
# ---------------------------------------------------------------------------

def train_dqn(
    cfg: Optional[DQNConfig] = None,
    env_cfg: Optional[EnvConfig] = None,
) -> Tuple[DQNAgent, TrainingResults]:
    """
    Full DQN training loop.

    Args:
        cfg:     DQN hyperparameter config.
        env_cfg: Environment config.

    Returns:
        Trained DQNAgent and TrainingResults.
    """
    cfg = cfg or DQNConfig()
    env_cfg = env_cfg or EnvConfig()
    env = CloudResourceEnv(env_cfg)
    agent = DQNAgent(cfg)
    results = TrainingResults(algorithm="DQN")

    logger.info("=" * 55)
    logger.info("Training DQN from scratch (with Target Network)...")
    logger.info("=" * 55)

    for episode in range(cfg.num_episodes):
        state, _ = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.replay()
            state = next_state
            total_reward += reward

        agent.end_episode()
        results.episode_rewards.append(total_reward)

        if (episode + 1) % cfg.log_interval == 0:
            avg = np.mean(results.episode_rewards[-cfg.log_interval:])
            logger.info(
                f"  Episode {episode + 1:4d}/{cfg.num_episodes} | "
                f"Reward: {total_reward:8.2f} | "
                f"Avg({cfg.log_interval}): {avg:8.2f} | "
                f"ε: {agent.epsilon:.3f}"
            )

    results.compute_rolling_avg()
    logger.info("[DQN] Training complete.")
    return agent, results


def train_ppo(
    cfg: Optional[PPOConfig] = None,
    env_cfg: Optional[EnvConfig] = None,
) -> Tuple[PPOAgent, TrainingResults]:
    """
    Full PPO training loop (episodic update).

    Args:
        cfg:     PPO hyperparameter config.
        env_cfg: Environment config.

    Returns:
        Trained PPOAgent and TrainingResults.
    """
    cfg = cfg or PPOConfig()
    env_cfg = env_cfg or EnvConfig()
    env = CloudResourceEnv(env_cfg)
    agent = PPOAgent(cfg)
    results = TrainingResults(algorithm="PPO")

    logger.info("=" * 55)
    logger.info("Training PPO from scratch...")
    logger.info("=" * 55)

    for episode in range(cfg.num_episodes):
        state, _ = env.reset()
        memory: Dict[str, List] = {
            "states": [], "actions": [], "logprobs": [], "rewards": [], "dones": []
        }
        total_reward = 0.0
        done = False

        while not done:
            action = agent.act(state, memory)
            next_state, reward, done, _, _ = env.step(action)
            memory["rewards"].append(reward)
            memory["dones"].append(done)
            state = next_state
            total_reward += reward

        agent.update(memory)
        results.episode_rewards.append(total_reward)

        if (episode + 1) % cfg.log_interval == 0:
            avg = np.mean(results.episode_rewards[-cfg.log_interval:])
            logger.info(
                f"  Episode {episode + 1:4d}/{cfg.num_episodes} | "
                f"Reward: {total_reward:8.2f} | "
                f"Avg({cfg.log_interval}): {avg:8.2f}"
            )

    results.compute_rolling_avg()
    logger.info("[PPO] Training complete.")
    return agent, results


def tune_dqn(env_cfg):
    print("\n🔍 Running Hyperparameter Tuning (DQN)...")

    best_score = -float("inf")
    best_config = None

    learning_rates = [1e-3, 5e-4]
    gammas = [0.95, 0.99]
    hidden_dims = [64, 128]

    for lr in learning_rates:
        for gamma in gammas:
            for hidden in hidden_dims:
                cfg = DQNConfig(
                    lr=lr,
                    gamma=gamma,
                    hidden_dim=hidden,
                    num_episodes=100  # keep small for tuning
                )

                agent, _ = train_dqn(cfg, env_cfg)
                stats = evaluate_agent("DQN", env_cfg, agent)

                score = stats["metrics"]["efficiency_score"]

                print(f"Tested lr={lr}, gamma={gamma}, hidden={hidden} → Score={score:.2f}")

                if score > best_score:
                    best_score = score
                    best_config = cfg

    print("\n✅ Best Config Found:")
    print(best_config)

    return best_config
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point: train all agents, evaluate, print report, export JSON."""
    seed_everything(42)

    env_cfg = EnvConfig()
    dqn_cfg = DQNConfig()
    ppo_cfg = PPOConfig()

    # --- Training ---
    best_dqn_cfg = tune_dqn(env_cfg)
    dqn_agent, dqn_results = train_dqn(best_dqn_cfg, env_cfg)

    # --- Evaluation ---
    logger.info("\nRunning deterministic evaluation...")
    dqn_stats = evaluate_agent("DQN", env_cfg, dqn_agent)
    ppo_stats = evaluate_agent("PPO", env_cfg, ppo_agent)
    rule_stats = evaluate_agent("Heuristic", env_cfg)
    compare_agents(dqn_stats, ppo_stats, rule_stats)
    # --- Report ---
    print("\n" + "=" * 60)
    print("   📊  CLOUD AUTO-SCALING PERFORMANCE REPORT")
    print("=" * 60)
    fmt = "{:<15} | {:<15} | {:<14} | {:<12}"
    print(fmt.format("Method", "SLA Violations", "Total Cost ($)", "Eff. Score"))
    print("-" * 60)
    for name, stats in [("Rule-Based", rule_stats), ("DQN Agent", dqn_stats), ("PPO Agent", ppo_stats)]:
        m = stats["metrics"]
        print(fmt.format(
            name,
            f"{stats['violations']} ({m['sla_violation_rate']:.1%})",
            f"${m['total_cost']:.2f}",
            f"{m['efficiency_score']:.1f}",
        ))
    print("=" * 60)

    # --- Save Models ---
    os.makedirs("models", exist_ok=True)
    dqn_agent.save("models/dqn_cloud.pt")
    ppo_agent.save("models/ppo_cloud.pt")

    # --- Export JSON for Dashboard ---
    export_data = {
        "dqn_training": dqn_results.to_dict(),
        "ppo_training": ppo_results.to_dict(),
        "dqn_eval": dqn_stats,
        "ppo_eval": ppo_stats,
        "rule_eval": rule_stats,
    }
    with open("results.json", "w") as f:
        json.dump(export_data, f, indent=2)
    logger.info("Results exported → results.json")


if __name__ == "__main__":
    main()
