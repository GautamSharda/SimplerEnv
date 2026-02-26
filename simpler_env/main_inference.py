import os

import numpy as np
import tensorflow as tf

from simpler_env.evaluation.argparse import get_args
from simpler_env.evaluation.maniskill2_evaluator import maniskill2_evaluator
from simpler_env.policies.octo.octo_server_model import OctoServerInference
from simpler_env.policies.rt1.rt1_model import RT1Inference

try:
    from simpler_env.policies.octo.octo_model import OctoInference
except ImportError as e:
    print("Octo is not correctly imported.")
    print(e)


if __name__ == "__main__":
    args = get_args()

    os.environ["DISPLAY"] = ""
    # prevent a single jax process from taking up all the GPU memory
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    gpus = tf.config.list_physical_devices("GPU")
    if len(gpus) > 0:
        # prevent a single tf process from taking up all the GPU memory
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=args.tf_memory_limit)],
        )

    # policy model creation; update this if you are using a new policy model
    if args.policy_model == "rt1":
        assert args.ckpt_path is not None
        model = RT1Inference(
            saved_model_path=args.ckpt_path,
            policy_setup=args.policy_setup,
            action_scale=args.action_scale,
        )
    elif "octo" in args.policy_model:
        if args.ckpt_path is None or args.ckpt_path == "None":
            args.ckpt_path = args.policy_model
        if "server" in args.policy_model:
            model = OctoServerInference(
                model_type=args.ckpt_path,
                policy_setup=args.policy_setup,
                action_scale=args.action_scale,
            )
        else:
            model = OctoInference(
                model_type=args.ckpt_path,
                policy_setup=args.policy_setup,
                init_rng=args.octo_init_rng,
                action_scale=args.action_scale,
            )
    elif args.policy_model == "1xwm":
        from simpler_env.policies.one_xwm.one_xwm_server_model import OneXWMServerInference

        model = OneXWMServerInference(
            server_url=args.wm_server_url,
            timeout_s=args.wm_server_timeout_s,
            retries=args.wm_server_retries,
            policy_setup=args.policy_setup,
            action_scale=args.action_scale,
        )
    elif args.policy_model in {"1xwm-local", "one_xwm"}:
        # Optional direct path if you intentionally install torch into simpler_env.
        from simpler_env.policies.one_xwm.one_xwm_model import OneXWMInference

        model = OneXWMInference(
            ckpt_path=args.ckpt_path,
            policy_setup=args.policy_setup,
            action_scale=args.action_scale,
            image_size=args.wm_image_size,
            history_len=args.wm_history_len,
            latent_dim=args.wm_latent_dim,
            depth_model_name=args.wm_depth_model_name,
            device=args.wm_device,
            cosmos_repo_root=args.wm_cosmos_repo_root,
            enable_cosmos=not args.wm_disable_cosmos,
        )
    else:
        raise NotImplementedError(f"Unsupported --policy-model: {args.policy_model}")

    # run real-to-sim evaluation
    success_arr = maniskill2_evaluator(model, args)
    print(args)
    print(" " * 10, "Average success", np.mean(success_arr))
