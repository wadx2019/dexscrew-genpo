# --------------------------------------------------------
# FlowPPO for dexscrew teacher training
# --------------------------------------------------------

import os
import time
import torch
import numpy as np

from dexscrew.algo.ppo.experience import ExperienceBuffer
from dexscrew.algo.models.models_flow import FlowActorCritic
from dexscrew.algo.models.running_mean_std import RunningMeanStd
from dexscrew.utils.misc import AverageScalarMeter
from tensorboardX import SummaryWriter


class FlowPPO(object):
    def __init__(self, env, output_dif, full_config):
        self.device = full_config["rl_device"]
        self.network_config = full_config.train.network
        self.ppo_config = full_config.train.ppo
        self.flow_config = full_config.train.flow
        self.env = env
        self.num_actors = self.ppo_config["num_actors"]
        action_space = self.env.action_space
        self.actions_num = action_space.shape[0]
        self.actions_low = torch.from_numpy(action_space.low.copy()).float().to(self.device)
        self.actions_high = torch.from_numpy(action_space.high.copy()).float().to(self.device)
        self.observation_space = self.env.observation_space
        self.obs_shape = self.observation_space.shape
        # ---- Priv Info ----
        self.priv_info_dim = self.env.priv_info_dim
        self.priv_info = self.ppo_config['priv_info'] 
        self.proprio_adapt = self.ppo_config['proprio_adapt'] 
        # ---- Point Cloud / Proprio Hist Info
        self.point_cloud_buffer_dim = self.env.point_cloud_buffer_dim
        self.proprio_len = self.ppo_config["proprio_len"]
        self.use_point_cloud_info = self.ppo_config["use_point_cloud_info"]

        self.output_dir = output_dif
        self.nn_dir = os.path.join(self.output_dir, "stage1_nn")
        self.tb_dif = os.path.join(self.output_dir, "stage1_tb")
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.tb_dif, exist_ok=True)

        net_config = {
            "actor_units": self.network_config.mlp.units,
            "critic_units": self.network_config.mlp.units,
            "priv_mlp_units": self.network_config.priv_mlp.units,
            "actions_num": self.actions_num,
            "input_shape": self.obs_shape,
            "priv_info": self.priv_info,
            "priv_info_dim": self.priv_info_dim,
            "point_mlp_units": self.network_config.point_mlp.units,
            "use_point_cloud_info": self.use_point_cloud_info,
            "flow_num_steps": self.flow_config.flow_num_steps,
            "mix_para": self.flow_config.mix_para,
            "time_dim": self.flow_config.time_dim,
            "time_hidden_dims": self.flow_config.time_hidden_dims,
            "device": self.device,
        }
        self.model = FlowActorCritic(net_config).to(self.device)

        self.running_mean_std = RunningMeanStd(self.obs_shape).to(self.device)
        self.priv_mean_std = RunningMeanStd(self.priv_info_dim).to(self.device)
        self.point_cloud_mean_std = RunningMeanStd(3,).to(self.device)
        self.value_mean_std = RunningMeanStd((1,)).to(self.device)

        self.last_lr = float(self.ppo_config["learning_rate"])
        self.weight_decay = self.ppo_config.get('weight_decay', 0.0)
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.last_lr, weight_decay=self.weight_decay)
        # ---- PPO Train Param ----
        self.e_clip = self.ppo_config["e_clip"]
        self.critic_coef = self.ppo_config["critic_coef"]
        self.gamma = self.ppo_config["gamma"]
        self.tau = self.ppo_config["tau"]
        self.grad_norm = self.ppo_config["grad_norm"]
        self.value_bootstrap = self.ppo_config["value_bootstrap"]
        self.normalize_input = self.ppo_config["normalize_input"]
        self.normalize_value = self.ppo_config["normalize_value"]
        self.normalize_priv = self.ppo_config["normalize_priv"]
        self.normalize_point_cloud = self.ppo_config["normalize_point_cloud"]
        self.horizon_length = self.ppo_config["horizon_length"]
        self.batch_size = self.horizon_length * self.num_actors
        self.minibatch_size = self.ppo_config["minibatch_size"]
        self.mini_epochs_num = self.ppo_config["mini_epochs"]
        self.kl_threshold = self.ppo_config["kl_threshold"]
        self.use_compress = self.flow_config.use_compress
        self.compress_coef = self.flow_config.compress_coef
        self.use_entropy = self.flow_config.use_entropy
        self.save_freq = self.ppo_config["save_frequency"]
        self.save_best_after = self.ppo_config["save_best_after"]
        self.writer = SummaryWriter(self.tb_dif)
        self.extra_info = {}

        self.episode_rewards = AverageScalarMeter(20000)
        self.episode_lengths = AverageScalarMeter(20000)
        self.obs = None
        self.epoch_num = 0
        self.storage = ExperienceBuffer(
            self.num_actors,
            self.horizon_length,
            self.batch_size,
            self.minibatch_size,
            self.obs_shape[0],
            self.actions_num * 2,
            self.priv_info_dim,
            self.point_cloud_buffer_dim,
            self.device,
            self.ppo_config["proprio_dim"],
            self.proprio_len,
        )

        self.current_rewards = torch.zeros((self.num_actors, 1), dtype=torch.float32, device=self.device)
        self.current_lengths = torch.zeros(self.num_actors, dtype=torch.float32, device=self.device)
        self.dones = torch.ones((self.num_actors,), dtype=torch.uint8, device=self.device)
        self.agent_steps = 0
        self.max_agent_steps = self.ppo_config["max_agent_steps"]
        self.best_rewards = -10000
        self.data_collect_time = 0
        self.rl_train_time = 0

    def _process_obs(self, obs_dict):
        processed_obs = self.running_mean_std(obs_dict["obs"])
        priv_info = self.priv_mean_std(obs_dict["priv_info"]) if self.normalize_priv else obs_dict["priv_info"]
        if self.normalize_point_cloud:
            point_cloud = self.point_cloud_mean_std(obs_dict["point_cloud_info"].reshape(-1, 3)).reshape(
                (processed_obs.shape[0], -1, 3)
            )
        else:
            point_cloud = obs_dict["point_cloud_info"]
        return {
            "obs": processed_obs,
            "priv_info": priv_info,
            "point_cloud_info": point_cloud,
            "proprio_hist": obs_dict["proprio_hist"],
        }

    def set_eval(self):
        self.model.eval()
        self.running_mean_std.eval()
        self.priv_mean_std.eval()
        self.point_cloud_mean_std.eval()
        self.value_mean_std.eval()

    def set_train(self):
        self.model.train()
        self.running_mean_std.train()
        self.priv_mean_std.train()
        self.point_cloud_mean_std.train()
        self.value_mean_std.train()

    def model_act(self, obs_dict):
        with torch.no_grad():
            input_dict = self._process_obs(obs_dict)
            res_dict = self.model.act(input_dict, jac=False)
        return res_dict

    def train(self):
        _t = time.time()
        _last_t = time.time()
        self.obs = self.env.reset()
        self.agent_steps = self.batch_size

        while self.agent_steps < self.max_agent_steps:
            self.epoch_num += 1
            a_losses, c_losses, entropies, kls, grad_norms, compress_losses = self.train_epoch()
            self.storage.data_dict = None
            all_fps = self.agent_steps / (time.time() - _t)
            last_fps = self.batch_size / (time.time() - _last_t)
            _last_t = time.time()
            print(
                f"Agent Steps: {int(self.agent_steps // 1e6):04}M | FPS: {all_fps:.1f} | "
                f"Last FPS: {last_fps:.1f} | Collect Time: {self.data_collect_time / 60:.1f} min | "
                f"Train RL Time: {self.rl_train_time / 60:.1f} min | Current Best: {self.best_rewards:.2f}"
            )
            self.write_stats(a_losses, c_losses, entropies, kls, grad_norms, compress_losses)
            mean_rewards = self.episode_rewards.get_mean()
            mean_lengths = self.episode_lengths.get_mean()
            print("mean_rewards: ", mean_rewards, "mean_lengths: ", mean_lengths)
            self.writer.add_scalar("episode_rewards/step", mean_rewards, self.agent_steps)
            self.writer.add_scalar("episode_lengths/step", mean_lengths, self.agent_steps)
            if self.save_freq > 0 and (self.epoch_num % self.save_freq == 0) and (mean_rewards <= self.best_rewards):
                self.save(os.path.join(self.nn_dir, f"ep_{self.epoch_num}"))
                self.save(os.path.join(self.nn_dir, "last"))
            if mean_rewards > self.best_rewards and self.agent_steps >= self.save_best_after:
                prev_best_ckpt = os.path.join(self.nn_dir, f"best_reward_{self.best_rewards:.2f}.pth")
                if os.path.exists(prev_best_ckpt):
                    os.remove(prev_best_ckpt)
                self.best_rewards = mean_rewards
                self.save(os.path.join(self.nn_dir, f"best_reward_{mean_rewards:.2f}"))

    def write_stats(self, a_losses, c_losses, entropies, kls, grad_norms, compress_losses):
        self.writer.add_scalar("performance/RLTrainFPS", self.agent_steps / max(self.rl_train_time, 1e-6), self.agent_steps)
        self.writer.add_scalar("performance/EnvStepFPS", self.agent_steps / max(self.data_collect_time, 1e-6), self.agent_steps)
        self.writer.add_scalar("losses/actor_loss", torch.mean(torch.stack(a_losses)).item(), self.agent_steps)
        self.writer.add_scalar("losses/critic_loss", torch.mean(torch.stack(c_losses)).item(), self.agent_steps)
        # self.writer.add_scalar("losses/entropy", torch.mean(torch.stack(entropies)).item(), self.agent_steps)
        self.writer.add_scalar("losses/compress", torch.mean(torch.stack(compress_losses)).item(), self.agent_steps)
        self.writer.add_scalar("info/last_lr", self.last_lr, self.agent_steps)
        self.writer.add_scalar("info/kl", torch.mean(torch.stack(kls)).item(), self.agent_steps)
        self.writer.add_scalar("info/grad_norms", torch.mean(torch.stack(grad_norms)).item(), self.agent_steps)

    def save(self, name):
        weights = {
            "model": self.model.state_dict(),
            "running_mean_std": self.running_mean_std.state_dict(),
            "priv_mean_std": self.priv_mean_std.state_dict(),
            "point_cloud_mean_std": self.point_cloud_mean_std.state_dict(),
            "value_mean_std": self.value_mean_std.state_dict(),
        }
        torch.save(weights, f"{name}.pth")

    def restore_train(self, fn):
        if not fn:
            return
        checkpoint = torch.load(fn)
        self.model.load_state_dict(checkpoint["model"])
        self.running_mean_std.load_state_dict(checkpoint["running_mean_std"])
        self.priv_mean_std.load_state_dict(checkpoint["priv_mean_std"])
        self.point_cloud_mean_std.load_state_dict(checkpoint["point_cloud_mean_std"])
        if "value_mean_std" in checkpoint:
            self.value_mean_std.load_state_dict(checkpoint["value_mean_std"])

    def train_epoch(self):
        _t = time.time()
        self.set_eval()
        self.play_steps()
        self.data_collect_time += time.time() - _t
        _t = time.time()
        self.set_train()
        a_losses, c_losses, entropies, kls, grad_norms, compress_losses = [], [], [], [], [], []
        for _ in range(self.mini_epochs_num):
            ep_kls = []
            self.storage.shuffle_data()
            for i in range(len(self.storage)):
                (
                    value_preds,
                    old_action_log_probs,
                    advantage,
                    old_mu,
                    old_sigma,
                    returns,
                    actions_aug,
                    obs,
                    priv_info,
                    point_cloud_info,
                    proprio_hist,
                ) = self.storage[i]

                point_cloud_info = self.point_cloud_mean_std(point_cloud_info.reshape(-1, 3)).reshape((obs.shape[0], -1, 3))
                batch_dict = {
                    "obs": self.running_mean_std(obs),
                    "priv_info": self.priv_mean_std(priv_info) if self.normalize_priv else priv_info,
                    "point_cloud_info": point_cloud_info,
                    "proprio_hist": proprio_hist,
                }
                log_probs = self.model.inverse_log_prob(batch_dict, actions_aug)
                values = self.model.evaluate(batch_dict)
                kl_hat = old_action_log_probs - log_probs
                ratio = torch.exp(-kl_hat)
                surr1 = advantage * ratio
                surr2 = advantage * torch.clamp(ratio, 1.0 - self.e_clip, 1.0 + self.e_clip)
                a_loss = torch.max(-surr1, -surr2).mean()

                value_pred_clipped = value_preds + (values - value_preds).clamp(-self.e_clip, self.e_clip)
                value_losses = (values - returns) ** 2
                value_losses_clipped = (value_pred_clipped - returns) ** 2
                c_loss = torch.max(value_losses, value_losses_clipped).mean()

                actions = 0.5 * actions_aug[..., :self.actions_num] + 0.5 * actions_aug[..., self.actions_num:]
                compress_loss = torch.zeros((), device=self.device)
                if self.use_compress:
                    fresh_actions_aug = self.model.actor.inference(self.model.actor_cond_mlp(self.model.encode_obs(batch_dict)[0]))
                    actions_left = fresh_actions_aug[..., :self.actions_num]
                    actions_right = fresh_actions_aug[..., self.actions_num:]
                    compress_loss = self.compress_coef * torch.norm(actions_left - actions_right, dim=1).mean()
                # entropy = -log_probs.mean()
                # entropy_term = self.flow_config.entropy_coef * entropy if self.use_entropy else torch.zeros_like(entropy)

                loss = a_loss + 0.5 * c_loss * self.critic_coef + compress_loss
                self.optimizer.zero_grad()
                loss.backward()
                grad_norms.append(torch.norm(torch.cat([p.reshape(-1) for p in self.model.parameters() if p.grad is not None])))
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    kl = kl_hat.mean()
                a_losses.append(a_loss)
                c_losses.append(c_loss)
                compress_losses.append(compress_loss)
                ep_kls.append(kl)

            av_kls = torch.mean(torch.stack(ep_kls))
            kls.append(av_kls)
            self.last_lr = self._update_lr(self.last_lr, av_kls.item())
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.last_lr
        self.rl_train_time += time.time() - _t
        return a_losses, c_losses, entropies, kls, grad_norms, compress_losses

    def _update_lr(self, current_lr, kl_dist):
        min_lr, max_lr = 1e-6, 1e-2
        lr = current_lr
        if kl_dist > (2.0 * self.kl_threshold):
            lr = max(current_lr / 1.5, min_lr)
        if kl_dist < (0.5 * self.kl_threshold):
            lr = min(current_lr * 1.5, max_lr)
        return lr

    def play_steps(self):
        for n in range(self.horizon_length):
            res_dict = self.model_act(self.obs)
            self.storage.update_data("obses", n, self.obs["obs"])
            self.storage.update_data("priv_info", n, self.obs["priv_info"])
            self.storage.update_data("point_cloud_info", n, self.obs["point_cloud_info"])
            self.storage.update_data("proprio_hist", n, self.obs["proprio_hist"])
            self.storage.update_data("actions", n, res_dict["actions_aug"])
            self.storage.update_data("neglogpacs", n, res_dict["neglogpacs"])
            self.storage.update_data("values", n, res_dict["values"])
            self.storage.update_data("mus", n, torch.zeros_like(res_dict["actions_aug"]))
            self.storage.update_data("sigmas", n, torch.ones_like(res_dict["actions_aug"]))

            actions = torch.clamp(res_dict["actions"], -1.0, 1.0)
            self.obs, rewards, self.dones, infos = self.env.step(actions)
            rewards = rewards.detach().unsqueeze(1).to(self.device)
            self.storage.update_data("dones", n, self.dones)
            shaped_rewards = 0.01 * rewards.clone()
            if self.value_bootstrap and "time_outs" in infos:
                shaped_rewards += self.gamma * res_dict["values"] * infos["time_outs"].unsqueeze(1).float()
            self.storage.update_data("rewards", n, shaped_rewards)

            self.current_rewards += rewards
            self.current_lengths += 1
            done_indices = self.dones.nonzero(as_tuple=False)
            self.episode_rewards.update(self.current_rewards[done_indices].detach())
            self.episode_lengths.update(self.current_lengths[done_indices].detach())
            self.extra_info = infos
            not_dones = (1.0 - self.dones.float()).to(self.device)
            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones

        res_dict = self.model_act(self.obs)
        last_values = res_dict["values"]
        self.agent_steps += self.batch_size
        self.storage.computer_return(last_values, self.gamma, self.tau)
        self.storage.prepare_training()
        returns = self.storage.data_dict["returns"]
        values = self.storage.data_dict["values"]
        if self.normalize_value:
            self.value_mean_std.train()
            values = self.value_mean_std(values)
            returns = self.value_mean_std(returns)
            self.value_mean_std.eval()
        self.storage.data_dict["values"] = values
        self.storage.data_dict["returns"] = returns
