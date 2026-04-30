# --------------------------------------------------------
# Adapted from Unitree GenPO flow policy components
# --------------------------------------------------------

import math
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.func import jacrev, vmap


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class FlowMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, t_dim, activation):
        super().__init__()
        layers = [nn.Linear(input_dim + t_dim, hidden_dims[0], bias=True), activation]
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1], bias=True))
            layers.append(activation)
        layers.append(nn.Linear(hidden_dims[-1], output_dim, bias=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x_input, cond, t_embed):
        inputs = torch.cat([x_input, cond, t_embed], dim=1)
        return self.net(inputs)


class Flow(nn.Module):
    def __init__(self, input_dim, a_dim, actor_hidden_dim, time_dim, time_hidden_dim, activation, steps, mix_para, device):
        super().__init__()
        self.input_dim = input_dim
        self.a_dim = a_dim
        self.N = steps
        self.dt = 1.0 / steps
        self.p = mix_para
        self.device = device

        self.vec_field = FlowMLP(
            input_dim=self.input_dim + self.a_dim,
            hidden_dims=actor_hidden_dim,
            output_dim=self.a_dim,
            t_dim=time_dim,
            activation=activation,
        )
        self.dist = Normal(torch.zeros(self.a_dim * 2, device=device), torch.ones(self.a_dim * 2, device=device))

        layers = [SinusoidalPosEmb(time_dim)]
        in_dim = time_dim
        for hidden_dim in time_hidden_dim:
            layers.append(nn.Linear(in_dim, hidden_dim, bias=True))
            layers.append(activation)
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, time_dim))
        self.time_mlp = nn.Sequential(*layers)

    def _heun_forward(self, cond, x):
        cond = cond.unsqueeze(0) if cond.dim() == 1 else cond
        num_envs = cond.shape[0]
        z = x[..., :self.a_dim].unsqueeze(0) if x.dim() == 1 else x[..., :self.a_dim]
        y = x[..., self.a_dim:].unsqueeze(0) if x.dim() == 1 else x[..., self.a_dim:]

        for i in range(self.N):
            t = torch.ones((num_envs,), device=self.device) * i / self.N
            t_embed = self.time_mlp(t)
            z_transformed = self.vec_field(y, cond, t_embed)
            z_in = z + z_transformed * self.dt
            y_transformed = self.vec_field(z_in, cond, t_embed)
            y_in = y + y_transformed * self.dt
            z = self.p * z_in + (1 - self.p) * y_in
            y = self.p * y_in + (1 - self.p) * z
        return torch.cat([z, y], dim=-1).squeeze(0)

    def _heun_inverse(self, cond, x):
        cond = cond.unsqueeze(0) if cond.dim() == 1 else cond
        num_envs = cond.shape[0]
        z = x[..., :self.a_dim].unsqueeze(0) if x.dim() == 1 else x[..., :self.a_dim]
        y = x[..., self.a_dim:].unsqueeze(0) if x.dim() == 1 else x[..., self.a_dim:]

        for i in reversed(range(self.N)):
            t = torch.ones((num_envs,), device=self.device) * i / self.N
            t_embed = self.time_mlp(t)
            y_in = (y - (1 - self.p) * z) / self.p
            z_in = (z - (1 - self.p) * y_in) / self.p
            y_transformed = self.vec_field(z_in, cond, t_embed)
            y = y_in - y_transformed * self.dt
            z_transformed = self.vec_field(y, cond, t_embed)
            z = z_in - z_transformed * self.dt
        return torch.cat([z, y], dim=-1).squeeze(0)

    def forward(self, cond, jac=False):
        num_envs = cond.shape[0]
        base = torch.randn(num_envs, self.a_dim * 2, device=self.device)
        log_probs = self.dist.log_prob(base).sum(dim=-1)
        action_aug = self._heun_forward(cond, base)
        return action_aug, log_probs

    def inference(self, cond):
        num_envs = cond.shape[0]
        base = torch.randn(num_envs, self.a_dim * 2, device=self.device)
        return self._heun_forward(cond, base)

    def inverse(self, cond, action_aug, jac=False):
        base = self._heun_inverse(cond, action_aug)
        log_probs = self.dist.log_prob(base).sum(dim=-1)
        return log_probs
