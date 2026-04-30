import os
import sys
import datetime

import isaacgym
import hydra
from omegaconf import DictConfig, OmegaConf

from dexscrew.rsl_rl_compat import DexScrewRslRlVecEnv
from dexscrew.tasks import isaacgym_task_map
from dexscrew.utils.misc import set_np_formatting, set_seed
from dexscrew.utils.reformat import omegaconf_to_dict, print_dict


OmegaConf.register_new_resolver("eq", lambda x, y: x.lower() == y.lower())
OmegaConf.register_new_resolver("contains", lambda x, y: x.lower() in y.lower())
OmegaConf.register_new_resolver("if", lambda pred, a, b: a if pred else b)
OmegaConf.register_new_resolver("resolve_default", lambda default, arg: default if arg == "" else arg)


RSL_RL_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "unitree-genpo",
    "rsl_rl",
    "rsl_rl-1.0.2",
)
if RSL_RL_ROOT not in sys.path:
    sys.path.append(RSL_RL_ROOT)

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

@hydra.main(version_base=None, config_name="config_rsl_rl", config_path="configs")
def main(config: DictConfig):
    set_np_formatting()
    cfg_dict = omegaconf_to_dict(config)
    print_dict(cfg_dict)
    config.seed = set_seed(config.seed)

    env = isaacgym_task_map[config.task_name](
        config=omegaconf_to_dict(config.task),
        sim_device=config.sim_device,
        graphics_device_id=config.graphics_device_id,
        headless=config.headless,
    )
    vec_env = DexScrewRslRlVecEnv(
        env=env,
        use_privileged_obs=config.train_rsl_rl.use_privileged_obs,
        actor_obs_keys=list(config.train_rsl_rl.actor_obs_keys),
        critic_obs_keys=list(config.train_rsl_rl.critic_obs_keys),
        normalize_input=config.train_rsl_rl.normalize_input,
        normalize_priv=config.train_rsl_rl.normalize_priv,
        normalize_point_cloud=config.train_rsl_rl.normalize_point_cloud,
        reward_scale=config.train_rsl_rl.reward_scale,
    )

    log_root = os.path.abspath(config.train_rsl_rl.log_dir)
    os.makedirs(log_root, exist_ok=True)
    train_cfg = omegaconf_to_dict(config.train_rsl_rl)
    runner = OnPolicyRunner(
        env=vec_env,
        train_cfg=train_cfg,
        log_dir=os.path.join(
            log_root,
            datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        ),
        device=config.rl_device,
    )
    runner.learn(
        num_learning_iterations=config.train_rsl_rl.runner.max_iterations,
        init_at_random_ep_len=False,
    )


if __name__ == "__main__":
    main()
