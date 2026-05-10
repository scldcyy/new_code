import copy
import os
import random
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from torch.distributions import Categorical
from tqdm import tqdm
from ride_hailing.config import CONFIG
from ride_hailing.simulation.env import RideHailingEnv


def _set_global_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(ActorCritic, self).__init__()
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def act(self, state, action_mask):
        action_logits = self.actor(state)
        action_logits = action_logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=action_logits)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        return action.detach(), action_logprob.detach()

    def evaluate(self, state, action, action_mask):
        action_logits = self.actor(state)
        action_logits = action_logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=action_logits)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        return action_logprobs, state_values, dist_entropy


class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.dones = []
        self.masks = []
        self.active_flags = []

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.masks.clear()
        self.active_flags.clear()


class SharedPPOAgent:
    def __init__(self, state_dim, action_dim, **hyperparameters):
        self.policy = ActorCritic(state_dim, action_dim, hyperparameters['HIDDEN_DIM'])
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': hyperparameters['LR_ACTOR']},
            {'params': self.policy.critic.parameters(), 'lr': hyperparameters.get('LR_CRITIC', 1e-3)}
        ])
        self.policy_old = ActorCritic(state_dim, action_dim, hyperparameters['HIDDEN_DIM'])
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer = RolloutBuffer()

        self.ValueLoss = nn.SmoothL1Loss()

        self.gamma = hyperparameters['GAMMA']
        self.gae_lambda = hyperparameters['GAE_LAMBDA']
        self.ppo_epochs = hyperparameters['PPO_EPOCHS']
        self.batch_size = hyperparameters['BATCH_SIZE']
        self.eps_clip = hyperparameters['EPS_CLIP']
        self.entropy_coef = hyperparameters['ENTROPY_COEF']
        self.max_grad_norm = hyperparameters['MAX_GRAD_NORM']

    def select_actions(self, states, action_masks):
        with torch.no_grad():
            states_tensor = torch.FloatTensor(states)
            masks_tensor = torch.BoolTensor(action_masks)
            actions, logprobs = self.policy_old.act(states_tensor, masks_tensor)

        self.buffer.states.append(states_tensor)
        self.buffer.actions.append(actions)
        self.buffer.logprobs.append(logprobs)
        self.buffer.masks.append(masks_tensor)
        return actions.numpy()

    def predict_actions(self, states, action_masks, deterministic=False, use_old_policy=False):
        with torch.no_grad():
            states_tensor = torch.FloatTensor(states)
            masks_tensor = torch.BoolTensor(action_masks)
            policy = self.policy_old if use_old_policy else self.policy
            logits = policy.actor(states_tensor)
            logits = logits.masked_fill(~masks_tensor, -1e9)
            if deterministic:
                actions = torch.argmax(logits, dim=-1)
            else:
                actions = Categorical(logits=logits).sample()
        return actions.cpu().numpy()

    def update(self):
        if len(self.buffer.states) == 0: return

        old_states = torch.stack(self.buffer.states)
        old_actions = torch.stack(self.buffer.actions)
        old_logprobs = torch.stack(self.buffer.logprobs)
        old_masks = torch.stack(self.buffer.masks)

        rewards = torch.tensor(np.array(self.buffer.rewards), dtype=torch.float32)
        active_flags = torch.tensor(np.array(self.buffer.active_flags), dtype=torch.float32)

        T, N, _ = old_states.shape

        with torch.no_grad():
            flat_states = old_states.view(-1, CONFIG['STATE_DIM'])
            # 先计算所有的 Value，后续我们只提取 Active 的部分
            values = self.policy_old.critic(flat_states).view(T, N)

        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        # ---------------- 核心修复：基于 SMDP 的按司机轨迹重构与时间跳跃折现 ----------------
        for i in range(N):
            # 提取当前司机所有有决策权（Active）的时间步索引
            active_steps = torch.nonzero(active_flags[:, i]).squeeze(-1).tolist()
            if isinstance(active_steps, int):
                active_steps = [active_steps]
            if not active_steps:
                continue

            last_gae_lam = 0.0
            # 仅在有效的决策点之间进行反向遍历回溯
            for k in reversed(range(len(active_steps))):
                curr_t = active_steps[k]

                if k == len(active_steps) - 1:
                    next_value = 0.0
                    delta_t = 1
                else:
                    next_t = active_steps[k + 1]
                    next_value = values[next_t, i]
                    # 计算两个决策点之间跨越了多少个环境时间步
                    delta_t = next_t - curr_t

                # SMDP 的折现公式：gamma 需要根据跨越的时间步数进行指数级衰减
                gamma_smdp = self.gamma ** delta_t

                # 计算 TD 误差。此时的 rewards[curr_t, i] 正好包含了在 curr_t 做决策后拿到的所有收益（行程总费用）
                delta = rewards[curr_t, i] + gamma_smdp * next_value - values[curr_t, i]

                last_gae_lam = delta + gamma_smdp * self.gae_lambda * last_gae_lam
                advantages[curr_t, i] = last_gae_lam
                returns[curr_t, i] = advantages[curr_t, i] + values[curr_t, i]
        # -------------------------------------------------------------------------

        # 展平所有数据
        flat_active = active_flags.view(-1).bool()

        # ---------------- 过滤脏数据：Actor 和 Critic 都只看 Active 的状态 ----------------
        active_states = old_states.view(-1, CONFIG['STATE_DIM'])[flat_active]
        active_actions = old_actions.view(-1)[flat_active]
        active_logprobs = old_logprobs.view(-1)[flat_active]
        active_advantages = advantages.view(-1)[flat_active]
        active_returns = returns.view(-1)[flat_active]
        active_masks = old_masks.view(-1, CONFIG['ACTION_DIM'])[flat_active]

        if active_states.shape[0] == 0:
            self.buffer.clear()
            return

        # 优势值标准化 (仅基于有效数据)
        if active_advantages.shape[0] > 1:
            mean_adv = active_advantages.mean()
            std_adv = active_advantages.std() + 1e-7
            active_advantages = (active_advantages - mean_adv) / std_adv

        self.entropy_coef = max(0.001, self.entropy_coef * 0.99)
        dataset_size = active_states.shape[0]
        indices = np.arange(dataset_size)

        for _ in range(self.ppo_epochs):
            # 在 SMDP 重构且截断了时序污染后，我们可以安全地打乱 batch
            np.random.shuffle(indices)

            for start_idx in range(0, dataset_size, self.batch_size):
                end_idx = start_idx + self.batch_size
                mb_idx = indices[start_idx:end_idx]

                mb_states = active_states[mb_idx]
                mb_actions = active_actions[mb_idx]
                mb_old_logprobs = active_logprobs[mb_idx]
                mb_advantages = active_advantages[mb_idx]
                mb_returns = active_returns[mb_idx]
                mb_masks = active_masks[mb_idx]

                logprobs, state_values, dist_entropy = self.policy.evaluate(mb_states, mb_actions, mb_masks)
                state_values = state_values.squeeze(-1)

                ratios = torch.exp(logprobs - mb_old_logprobs)
                surr1 = ratios * mb_advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * mb_advantages

                actor_loss = -torch.min(surr1, surr2).mean()
                # Critic 现在的 Loss 也是百分百纯净的，不再拟合包含 0 奖励的忙碌期
                critic_loss = 0.5 * self.ValueLoss(state_values, mb_returns)

                loss = actor_loss + critic_loss - self.entropy_coef * dist_entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()


def calculate_gini(incomes):
    if len(incomes) == 0: return 0.0
    incomes = np.sort(np.clip(incomes, 0, None))
    n = len(incomes)
    index = np.arange(1, n + 1)
    total_income = np.sum(incomes)
    if total_income == 0: return 0.0
    return (2 * np.sum(index * incomes)) / (n * total_income) - (n + 1) / n


class Trainer:
    def __init__(
        self,
        simulator_path,
        seed: int = 7,
        persist_artifacts: bool = False,
        log_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
    ):
        self.simulator_path = simulator_path
        self.seed = int(seed)
        self.persist_artifacts = bool(persist_artifacts)
        self.log_path = log_path if log_path is not None else (
            os.path.join('artifacts', 'shared_ppo', 'training_log.csv') if self.persist_artifacts else None
        )
        self.checkpoint_path = checkpoint_path if checkpoint_path is not None else (
            os.path.join('artifacts', 'shared_ppo', 'ppo_agent_final.pth') if self.persist_artifacts else None
        )
        _set_global_seed(self.seed)
        self.env = RideHailingEnv(simulator_path)
        self.agent = SharedPPOAgent(CONFIG['STATE_DIM'], CONFIG['ACTION_DIM'], **CONFIG)
        self.last_train_metrics: Dict[str, Any] = {}
        self.save_base_weights()

    def save_base_weights(self):
        self.base_policy_state = copy.deepcopy(self.agent.policy.state_dict())
        self.base_policy_old_state = copy.deepcopy(self.agent.policy_old.state_dict())
        self.base_optimizer_state = copy.deepcopy(self.agent.optimizer.state_dict())

    def reset_to_base_weights(self, reset_optimizer=True):
        """重置底层 PPO 代理的权重，并清空经验池，避免历史污染"""
        self.agent.policy.load_state_dict(self.base_policy_state)
        self.agent.policy_old.load_state_dict(self.base_policy_old_state)
        if reset_optimizer:
            self.agent.optimizer.load_state_dict(self.base_optimizer_state)
        self.agent.buffer.clear()

    @staticmethod
    def _blend_state_dicts(base_state, transfer_state, blend):
        blend = float(np.clip(blend, 0.0, 1.0))
        if blend <= 0.0:
            return copy.deepcopy(base_state)
        if blend >= 1.0:
            return copy.deepcopy(transfer_state)

        blended = {}
        for key, base_val in base_state.items():
            transfer_val = transfer_state.get(key, base_val)
            if torch.is_tensor(base_val) and torch.is_tensor(transfer_val):
                if torch.is_floating_point(base_val) and torch.is_floating_point(transfer_val):
                    blended[key] = base_val * (1.0 - blend) + transfer_val * blend
                else:
                    blended[key] = transfer_val.clone() if blend >= 0.5 else base_val.clone()
            else:
                blended[key] = copy.deepcopy(transfer_val if blend >= 0.5 else base_val)
        return blended

    def get_policy_snapshot(self):
        return {
            'policy': copy.deepcopy(self.agent.policy.state_dict()),
            'policy_old': copy.deepcopy(self.agent.policy_old.state_dict()),
            'optimizer': copy.deepcopy(self.agent.optimizer.state_dict()),
        }

    def prepare_for_new_policy(self, snapshot=None, transfer_blend=1.0):
        self.reset_to_base_weights(reset_optimizer=True)
        if snapshot is None:
            return

        blend = float(np.clip(transfer_blend, 0.0, 1.0))
        if blend <= 0.0:
            return

        transfer_policy = snapshot.get('policy')
        transfer_policy_old = snapshot.get('policy_old', transfer_policy)
        if transfer_policy is None:
            return

        blended_policy = self._blend_state_dicts(self.base_policy_state, transfer_policy, blend)
        blended_policy_old = self._blend_state_dicts(self.base_policy_old_state, transfer_policy_old, blend)
        self.agent.policy.load_state_dict(blended_policy)
        self.agent.policy_old.load_state_dict(blended_policy_old)

        # Partial transfer keeps fresh optimizer moments to avoid stale momentum from mismatched weights.
        if blend >= 0.999 and 'optimizer' in snapshot:
            self.agent.optimizer.load_state_dict(snapshot['optimizer'])
        else:
            self.agent.optimizer.load_state_dict(self.base_optimizer_state)
        self.agent.buffer.clear()

    def _sync_state_with_platform(self, platform_params):
        surge, subsidy = self.env.compile(platform_params)
        return self.env._get_state_and_mask(surge, subsidy)

    def _critic_estimator_batch(self, d_ids, dest_idxs):
        if not d_ids:
            return np.array([])
        proxy_states = [self.env.get_proxy_state(d, dest) for d, dest in zip(d_ids, dest_idxs)]
        state_tensor = torch.FloatTensor(np.array(proxy_states))
        with torch.no_grad():
            return self.agent.policy_old.critic(state_tensor).squeeze(-1).numpy()

    def _append_training_log(self, episode_idx: int, profit: float, completion_rate: float, avg_wait_time: float, gini_index: float) -> None:
        if not self.log_path:
            return
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", encoding='utf-8') as f:
                f.write("Episode,Profit,CompletionRate,WaitTime,Gini\n")
        with open(self.log_path, "a", encoding='utf-8') as f:
            f.write(f"{episode_idx},{profit:.2f},{completion_rate:.4f},{avg_wait_time:.2f},{gini_index:.4f}\n")

    @staticmethod
    def _step_to_clock(step: int) -> str:
        total_minutes = int(step) * int(CONFIG['TIME_STEP_MINUTES'])
        hour = (total_minutes // 60) % 24
        minute = total_minutes % 60
        return f"{hour:02d}:{minute:02d}"

    def _resolve_morning_peak_step(self, morning_window: Tuple[int, int]) -> int:
        start_step, end_step = int(morning_window[0]), int(morning_window[1])
        demand_by_step = {step: 0.0 for step in range(start_step, end_step + 1)}
        scaling = float(getattr(self.env.simulator, 'scaling_factor', 1.0))
        for key, lam in getattr(self.env.simulator, 'demand_model', {}).items():
            if not isinstance(key, tuple) or len(key) != 2:
                continue
            step = int(key[0])
            if start_step <= step <= end_step:
                demand_by_step[step] += float(lam) * scaling
        if not demand_by_step:
            return start_step
        return max(demand_by_step.items(), key=lambda item: (item[1], -item[0]))[0]

    def _capture_zone_snapshot(self, step: int, zone_metrics: Dict[str, np.ndarray], surge: np.ndarray, subsidy: np.ndarray) -> Dict[str, Any]:
        return {
            'step': int(step),
            'clock_time': self._step_to_clock(step),
            'time_norm': float(zone_metrics['t']),
            'order_counts': np.asarray(zone_metrics['order_counts'], dtype=float).copy(),
            'idle_driver_counts': np.asarray(zone_metrics['idle_driver_counts'], dtype=float).copy(),
            'sd_ratio': np.asarray(zone_metrics['sd_ratio'], dtype=float).copy(),
            'surge': np.asarray(surge, dtype=float).copy(),
            'subsidy': np.asarray(subsidy, dtype=float).copy(),
        }

    def _run_policy_episode(self, platform_params, deterministic=False, capture_steps: Optional[Sequence[int]] = None):
        state, action_mask = self.env.reset()
        state, action_mask = self._sync_state_with_platform(platform_params)
        capture_targets = set(int(step) for step in capture_steps or [])
        snapshots = []
        ep_total_profit = 0.0

        while True:
            current_step = int(self.env.time)
            zone_metrics = self.env.current_zone_metrics()
            surge, subsidy = self.env.compile(platform_params, zone_metrics=zone_metrics)
            if current_step in capture_targets:
                snapshots.append(self._capture_zone_snapshot(current_step, zone_metrics, surge, subsidy))

            current_active_flags = (self.env.driver_status == 0)
            if deterministic:
                actions = self.agent.predict_actions(state, action_mask, deterministic=True, use_old_policy=False)
            else:
                actions = self.agent.select_actions(state, action_mask)

            next_state, rewards, done, info = self.env.step(
                actions,
                platform_params,
                value_estimator=self._critic_estimator_batch,
            )

            if not deterministic:
                self.agent.buffer.rewards.append(rewards)
                self.agent.buffer.active_flags.append(current_active_flags)

            ep_total_profit += float(info['step_profit'])
            state = next_state
            action_mask = info['action_mask']

            if done:
                total_demand = float(info['total_generated']) + 1e-6
                completion_rate = float(info['total_served']) / total_demand
                avg_wait_time = float(info['avg_wait_time'])
                gini_index = float(calculate_gini(info['driver_income']))
                return {
                    'profit': float(ep_total_profit),
                    'completion_rate': completion_rate,
                    'avg_wait_time': avg_wait_time,
                    'gini': gini_index,
                    'snapshots': snapshots,
                    'final_info': info,
                }

    def train_and_evaluate(self, platform_params, num_episodes=5, show_fig=False):
        ep_profits = []
        ep_completion_rates = []
        ep_wait_times = []
        ep_ginis = []

        progress = tqdm(range(num_episodes), disable=bool(num_episodes <= 1 and not show_fig))
        for ep in progress:
            episode_result = self._run_policy_episode(platform_params, deterministic=False)
            ep_profits.append(float(episode_result['profit']))
            ep_completion_rates.append(float(episode_result['completion_rate']))
            ep_wait_times.append(-float(episode_result['avg_wait_time']))
            ep_ginis.append(-float(episode_result['gini']))
            self._append_training_log(
                ep,
                float(episode_result['profit']),
                float(episode_result['completion_rate']),
                float(episode_result['avg_wait_time']),
                float(episode_result['gini']),
            )
            self.agent.update()
        if self.checkpoint_path:
            self.save()
        if show_fig:
            self._plot_rewards({"profits": ep_profits, "wait_times": ep_wait_times, "ginis": ep_ginis,
                                "completion_rates": ep_completion_rates})
        k = min(5, len(ep_profits))
        self.last_train_metrics = {
            'profits': ep_profits,
            'completion_rates': ep_completion_rates,
            'wait_times': ep_wait_times,
            'ginis': ep_ginis,
        }
        return np.array([np.mean(ep_profits[-k:]), np.mean(ep_wait_times[-k:]), np.mean(ep_ginis[-k:])])

    def rollout_policy(self, platform_params, capture_interval=10, deterministic=True, morning_window=(72, 120)):
        capture_interval = max(1, int(capture_interval))
        morning_window = (int(morning_window[0]), int(morning_window[1]))
        morning_peak_step = self._resolve_morning_peak_step(morning_window)
        capture_steps = set(range(0, int(CONFIG['TIME_STEPS_PER_DAY']), capture_interval))
        capture_steps.add(morning_peak_step)
        episode_result = self._run_policy_episode(
            platform_params,
            deterministic=bool(deterministic),
            capture_steps=sorted(capture_steps),
        )
        return {
            'seed': self.seed,
            'simulator_path': self.simulator_path,
            'capture_interval': capture_interval,
            'morning_window': morning_window,
            'morning_peak_step': int(morning_peak_step),
            'hex_ids': [self.env.idx_to_hex[i] for i in range(self.env.n_zones)],
            'latitudes': self.env.hex_latlng_arr[:, 0].copy(),
            'longitudes': self.env.hex_latlng_arr[:, 1].copy(),
            'snapshots': episode_result['snapshots'],
            'metrics': {
                'profit': float(episode_result['profit']),
                'completion_rate': float(episode_result['completion_rate']),
                'avg_wait_time': float(episode_result['avg_wait_time']),
                'gini': float(episode_result['gini']),
            },
            'final_info': episode_result['final_info'],
        }

    def _plot_rewards(self, kpis):
        fig = plt.figure(figsize=(24, 6))
        axs = [fig.add_subplot(141), fig.add_subplot(142), fig.add_subplot(143), fig.add_subplot(144)]
        for idx, (title, kpi) in enumerate(kpis.items()):
            axs[idx].plot(kpi)
            axs[idx].grid(True, alpha=0.3)
            axs[idx].set_xlabel('Episode')
            axs[idx].set_ylabel(title)
        plt.tight_layout()
        plt.savefig(f"kpi_curve.png")
        plt.close()

    def save(self):
        if not self.checkpoint_path:
            return
        save_dir = os.path.dirname(self.checkpoint_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        print(f"Saving model weights to '{self.checkpoint_path}'...")
        torch.save(self.agent.policy.state_dict(), self.checkpoint_path)
        print("Model saved successfully.")


if __name__ == '__main__':
    _set_global_seed(42)

    platform_params = {
        'surge': lambda t, no, nd, sd: 1.0 + 1.2 * np.maximum(0, sd - 0.8) ** 1.2,
        'subsidy': lambda t, no, nd, sd: 3.0 * (
                    np.exp(-50 * (t - 0.30) ** 2) + np.exp(-40 * (t - 0.75) ** 2)) * np.maximum(0, sd - 0.5)
    }

    sim_path = 'generator/simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl'
    if not os.path.exists(sim_path):
        print(f"Error: Simulator file not found at {sim_path}")
    else:
        trainer = Trainer(simulator_path=sim_path, seed=42, persist_artifacts=True)
        rewards = trainer.train_and_evaluate(platform_params, num_episodes=40, show_fig=True)
