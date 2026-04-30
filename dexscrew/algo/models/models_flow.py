# --------------------------------------------------------
# Flow policy for dexscrew teacher training
# --------------------------------------------------------

import torch
import torch.nn as nn

from .models import MLP
from .flow import Flow


class FlowActorCritic(nn.Module):
    def __init__(self, kwargs):
        super().__init__()
        self.obs_dim = kwargs.get("input_shape")[0]
        self.actions_num = kwargs.get("actions_num")
        self.actor_units = kwargs.get("actor_units")
        self.critic_units = kwargs.get("critic_units", self.actor_units)
        self.priv_mlp = kwargs.get("priv_mlp_units")
        self.point_mlp_units = kwargs.get("point_mlp_units")
        self.priv_info = kwargs["priv_info"]
        self.use_point_cloud_info = kwargs.get("use_point_cloud_info", True)
        self.flow_num_steps = kwargs.get("flow_num_steps", 5)
        self.mix_para = kwargs.get("mix_para", 0.95)
        self.time_dim = kwargs.get("time_dim", 64)
        self.time_hidden_dims = kwargs.get("time_hidden_dims", [256, 256])
        self.device = kwargs.get("device", "cpu")

        cond_dim = self.obs_dim
        if self.priv_info:
            cond_dim += self.priv_mlp[-1]
            self.env_mlp = MLP(units=self.priv_mlp, input_size=kwargs["priv_info_dim"], with_last_activation=False)
        if self.use_point_cloud_info:
            cond_dim += self.point_mlp_units[-1]
            self.point_mlp = MLP(units=self.point_mlp_units, input_size=3)

        self.actor_cond_mlp = MLP(units=self.actor_units, input_size=cond_dim, with_last_activation=True)
        actor_cond_dim = self.actor_units[-1]
        self.actor = Flow(
            input_dim=actor_cond_dim,
            a_dim=self.actions_num,
            actor_hidden_dim=self.actor_units,
            time_dim=self.time_dim,
            time_hidden_dim=self.time_hidden_dims,
            activation=nn.Mish(),
            steps=self.flow_num_steps,
            mix_para=self.mix_para,
            device=self.device,
        )

        self.critic_mlp = MLP(units=self.critic_units, input_size=cond_dim, with_last_activation=True)
        self.value = nn.Linear(self.critic_units[-1], 1)

        for m in self.modules():
            if isinstance(m, nn.Linear) and getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def encode_obs(self, obs_dict):
        obs = obs_dict["obs"]
        features = [obs]
        extrin = None
        if self.priv_info:
            extrin = self.env_mlp(obs_dict["priv_info"])
            extrin = torch.tanh(extrin)
            features.append(extrin)
        if self.use_point_cloud_info:
            pcs = self.point_mlp(obs_dict["point_cloud_info"])
            pcs = torch.max(pcs, 1)[0]
            features.append(pcs)
            extrin = pcs if extrin is None else torch.cat([extrin, pcs], dim=-1)
        cond = torch.cat(features, dim=-1)
        return cond, extrin

    def act(self, obs_dict, jac=True):
        cond, extrin = self.encode_obs(obs_dict)
        actor_cond = self.actor_cond_mlp(cond)
        action_aug, log_probs = self.actor(actor_cond, jac=jac)
        critic_feat = self.critic_mlp(cond)
        values = self.value(critic_feat)
        actions = 0.5 * action_aug[..., :self.actions_num] + 0.5 * action_aug[..., self.actions_num:]
        return {
            "neglogpacs": log_probs,
            "values": values,
            "actions": actions,
            "actions_aug": action_aug,
            "extrin": extrin,
            "mus": torch.zeros_like(action_aug),
            "sigmas": torch.ones_like(action_aug),
        }

    def act_inference(self, obs_dict):
        cond, extrin = self.encode_obs(obs_dict)
        actor_cond = self.actor_cond_mlp(cond)
        action_aug = self.actor.inference(actor_cond)
        actions = 0.5 * action_aug[..., :self.actions_num] + 0.5 * action_aug[..., self.actions_num:]
        return actions, action_aug, extrin

    def evaluate(self, obs_dict):
        cond, _ = self.encode_obs(obs_dict)
        critic_feat = self.critic_mlp(cond)
        return self.value(critic_feat)

    def inverse_log_prob(self, obs_dict, action_aug):
        cond, _ = self.encode_obs(obs_dict)
        actor_cond = self.actor_cond_mlp(cond)
        return self.actor.inverse(actor_cond, action_aug, jac=True)
