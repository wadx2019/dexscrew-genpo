import torch
from dexscrew.algo.models.running_mean_std import RunningMeanStd


class DexScrewRslRlVecEnv:
    """Adapter that exposes the dexscrew Isaac Gym task with the rsl_rl VecEnv API."""

    def __init__(
        self,
        env,
        use_privileged_obs=True,
        actor_obs_keys=None,
        critic_obs_keys=None,
        normalize_input=True,
        normalize_priv=True,
        normalize_point_cloud=True,
        reward_scale=0.01,
    ):
        self.env = env
        self.device = torch.device(env.rl_device)
        self.use_privileged_obs = use_privileged_obs
        self.actor_obs_keys = actor_obs_keys or ["obs"]
        self.critic_obs_keys = critic_obs_keys or ["obs", "priv_info"]
        self.normalize_input = normalize_input
        self.normalize_priv = normalize_priv
        self.normalize_point_cloud = normalize_point_cloud
        self.reward_scale = reward_scale

        self.num_envs = env.num_envs
        self.num_actions = env.num_actions
        self.max_episode_length = env.max_episode_length

        self.obs_dict = {}
        init_obs_dict = self.env.reset()
        self.obs_shapes = {
            key: int(init_obs_dict[key][0].numel())
            for key in init_obs_dict
            if torch.is_tensor(init_obs_dict[key])
        }

        self.base_obs_dim = self.obs_shapes.get("obs", 0)
        self.priv_obs_dim = self.obs_shapes.get("priv_info", 0)
        self.point_cloud_sampled_dim = init_obs_dict["point_cloud_info"].shape[1] if "point_cloud_info" in init_obs_dict else 0
        self.num_obs = self._get_flat_dim(self.actor_obs_keys)
        self.num_privileged_obs = self._get_flat_dim(self.critic_obs_keys) if self.use_privileged_obs else None

        self.obs_rms = RunningMeanStd((self.base_obs_dim,)).to(self.device)
        self.priv_rms = RunningMeanStd(self.priv_obs_dim).to(self.device) if self.priv_obs_dim > 0 else None
        self.pc_rms = RunningMeanStd(3).to(self.device) if self.point_cloud_sampled_dim > 0 else None

        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float)
        if self.num_privileged_obs is not None:
            self.privileged_obs_buf = torch.zeros(
                (self.num_envs, self.num_privileged_obs), device=self.device, dtype=torch.float
            )
        else:
            self.privileged_obs_buf = None
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.extras = {}
        self._update_buffers(init_obs_dict)

    def _get_flat_dim(self, keys):
        return sum(self.obs_shapes[key] for key in keys)

    def _flatten_obs_keys(self, keys):
        flat_parts = []
        for key in keys:
            tensor = self.obs_dict[key]
            flat_parts.append(tensor.reshape(tensor.shape[0], -1))
        return torch.cat(flat_parts, dim=-1)

    def _preprocess_obs_dict(self):
        if "obs" in self.obs_dict and self.normalize_input:
            self.obs_dict["obs"] = self.obs_rms(self.obs_dict["obs"])
        if "priv_info" in self.obs_dict and self.normalize_priv and self.priv_rms is not None:
            self.obs_dict["priv_info"] = self.priv_rms(self.obs_dict["priv_info"])
        if "point_cloud_info" in self.obs_dict and self.normalize_point_cloud and self.pc_rms is not None:
            self.obs_dict["point_cloud_info"] = self.pc_rms(
                self.obs_dict["point_cloud_info"].reshape(-1, 3)
            ).reshape(-1, self.point_cloud_sampled_dim, 3)

    def _update_buffers(self, obs_dict, rewards=None, dones=None, infos=None):
        self.obs_dict = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in obs_dict.items()}
        self._preprocess_obs_dict()
        actor_obs = self._flatten_obs_keys(self.actor_obs_keys)
        self.obs_buf.copy_(actor_obs)

        if self.use_privileged_obs:
            critic_obs = self._flatten_obs_keys(self.critic_obs_keys)
            self.privileged_obs_buf.copy_(critic_obs)

        if rewards is not None:
            self.rew_buf.copy_((rewards * self.reward_scale).to(self.device))
        if dones is not None:
            self.reset_buf.copy_(dones.to(self.device))

        self.episode_length_buf.copy_(self.env.progress_buf.to(self.device))
        self.extras = infos if infos is not None else {}

    def get_observations(self):
        return self.obs_buf

    def get_observation_dict(self):
        return self.obs_dict

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def reset(self, env_ids=None):
        if env_ids is not None:
            raise NotImplementedError(
                "DexScrew handles per-env resets internally during step(); the rsl_rl adapter only supports full reset()."
            )
        obs_dict = self.env.reset()
        self._update_buffers(obs_dict)
        return self.obs_buf, self.privileged_obs_buf

    def step(self, actions):
        obs_dict, rewards, dones, infos = self.env.step(actions)
        self._update_buffers(obs_dict, rewards=rewards, dones=dones, infos=infos)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras
