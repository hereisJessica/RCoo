import argparse


def get_config():

    parser = argparse.ArgumentParser()

    parser.add_argument("--algorithm_name", type=str,
                        default='maddpg')

    parser.add_argument("--seed", type=int, default=555, help="Random seed for numpy/torch")

    # env parameters
    parser.add_argument('--num_agents', type=int,
                        default=12, help="number of players")
    parser.add_argument('--cross_num', type=int,
                        default=12, help="number of cross")
    parser.add_argument("--scenario", type=str, default='3_4',choices=["class","3_4","4_4",], help="specify the name of roadnetwork")


    parser.add_argument("--episode_length", type=int,
                        default=100, help="Max length for any episode")
    parser.add_argument("--num_env_steps", type=int, default=3600,
                        help='Number of environment steps to train (default: 1800s)')

    parser.add_argument("--pre_run", type=bool, default=False)
    parser.add_argument("--C_when", type=bool, default=True)
    parser.add_argument("--pre_run_ep", type=int, default=100)
    parser.add_argument("--MIN_ACTION_TIME", type=int, default=10)

    #train parameters
    parser.add_argument("--use_obs_instead_of_state", action='store_true',
                        default=False, help="Whether to use global state or concatenated obs") # state:global  observation : local
    parser.add_argument("--GAMMA",type=int, default=0.9,help="GAMMA")

    parser.add_argument("--epsilon",type=int, default=1,help="epsilon")

    parser.add_argument("--lr",type=int, default=3e-5,help="learning rate")

    parser.add_argument("--MEMORY_CAPACITY",type=int, default=10000,help="MEMORY_CAPACITY")

    parser.add_argument("--TAU",type=int, default=0.01,help="soft replace")

    parser.add_argument("--unit_dim",type=int, default=64,help="unit dim")

    parser.add_argument("--weight_other_min",type=int, default=1e-7,help="others' weight min")

    parser.add_argument("--weight_other_max",type=float, default=1e-5,help="others' weight max")

    parser.add_argument("--other_biase", type=float, default=1e-7, help="soft replace")

    parser.add_argument("--weight_min", type=int, default=3e-3, help="own weight min")

    parser.add_argument("--weight_max", type=float, default=3e-1, help="own weight max")

    parser.add_argument("--biase", type=float, default=3e-1, help="own biase")

    parser.add_argument("--batch_size", type=int, default=15, help="batch_size")


    parser.add_argument("--MIN_W_STEP", type=int, default=15, help="MIN_W_STEP")
    parser.add_argument("--test", type=str, default='', help="MIN_W_STEP")


    # Noise parameters
    parser.add_argument("--noise_type", type=int, default=5, help="0: Gaussian, 1: Masking")
    parser.add_argument("--noise_level", type=int, default=0, help="0: State noise, 1: Masking")
    parser.add_argument("--noise_scale", type=float, default=10, help="Scale of Gaussian noise")
    parser.add_argument("--mask_prob", type=float, default=0.0, help="Probability of masking")





    #
    # parser.add_argument("--cuda", action='store_false', default=True, help="by default True, will use GPU to train; or else will use CPU;")
    # parser.add_argument("--cuda_deterministic",
    #                     action='store_false', default=True, help="by default, make sure random seed effective. if set, bypass such function.")
    # parser.add_argument("--n_training_threads", type=int,
    #                     default=1, help="Number of torch threads for training")
    #
    # parser.add_argument("--user_name", type=str, default='marl',help="[for wandb usage], to specify user's name for simply collecting training data.")
    # parser.add_argument("--use_wandb", action='store_false', default=True, help=" visualization [for wandb usage], by default True, will log date to wandb server. or else will use tensorboard to log data.  visualization")
    #
    #
    # # replay buffer parameters
    # # network parameters
    # parser.add_argument("--share_policy", action='store_false',
    #                     default=True, help='Whether agent share the same policy')
    #
    # parser.add_argument("--use_centralized_V", action='store_false',
    #                     default=True, help="Whether to use centralized V function")
    #
    #
    # parser.add_argument("--hidden_size", type=int, default=64,
    #                     help="Dimension of hidden layers for actor/critic networks")  # 演员/评论家网络中隐藏层的维数
    #
    # parser.add_argument("--layer_N", type=int, default=1,
    #                     help="Number of layers for actor/critic networks") #演员/评论家网络的层数
    # parser.add_argument("--use_ReLU", action='store_false',
    #                     default=True, help="Whether to use ReLU")
    # parser.add_argument("--use_popart", action='store_false', default=True, help="by default True, use running mean and std to normalize rewards.")
    # #默认情况下，使用running mean和std将奖励标准化
    # parser.add_argument("--use_feature_normalization", action='store_false',
    #                     default=True, help="Whether to apply layernorm to the inputs")
    #
    # # optimizer parameters
    # # parser.add_argument("--lr", type=float, default=5e-4,
    # #                     help='learning rate (default: 5e-4)')
    # parser.add_argument("--critic_lr", type=float, default=5e-4,
    #                     help='critic learning rate (default: 5e-4)')
    # parser.add_argument("--opti_eps", type=float, default=1e-5,
    #                     help='RMSprop optimizer epsilon (default: 1e-5)')
    # parser.add_argument("--weight_decay", type=float, default=0)
    #
    # # ppo parameters
    # parser.add_argument("--ppo_epoch", type=int, default=15,
    #                     help='number of ppo epochs (default: 15)')
    # parser.add_argument("--use_clipped_value_loss",
    #                     action='store_false', default=True, help="by default, clip loss value. If set, do not clip loss value.")
    # parser.add_argument("--clip_param", type=float, default=0.2,
    #                     help='ppo clip parameter (default: 0.2)')
    # parser.add_argument("--num_mini_batch", type=int, default=1,
    #                     help='number of batches for ppo (default: 1)')
    # parser.add_argument("--entropy_coef", type=float, default=0.01,
    #                     help='entropy term coefficient (default: 0.01)')
    # parser.add_argument("--value_loss_coef", type=float,
    #                     default=1, help='value loss coefficient (default: 0.5)')
    # parser.add_argument("--use_max_grad_norm",
    #                     action='store_false', default=True, help="by default, use max norm of gradients. If set, do not use.")
    # parser.add_argument("--max_grad_norm", type=float, default=10.0,
    #                     help='max norm of gradients (default: 0.5)')
    # parser.add_argument("--use_gae", action='store_false',
    #                     default=True, help='use generalized advantage estimation')
    # parser.add_argument("--gamma", type=float, default=0.99,
    #                     help='discount factor for rewards (default: 0.99)')
    # parser.add_argument("--gae_lambda", type=float, default=0.95,
    #                     help='gae lambda parameter (default: 0.95)')
    # parser.add_argument("--use_proper_time_limits", action='store_true',
    #                     default=False, help='compute returns taking into account time limits')
    # parser.add_argument("--use_huber_loss", action='store_false', default=True, help="by default, use huber loss. If set, do not use huber loss.")
    # parser.add_argument("--use_value_active_masks",
    #                     action='store_false', default=True, help="by default True, whether to mask useless data in value loss.")
    # parser.add_argument("--use_policy_active_masks",
    #                     action='store_false', default=True, help="by default True, whether to mask useless data in policy loss.")
    # parser.add_argument("--huber_delta", type=float, default=10.0, help=" coefficience of huber loss.")
    #
    # # run parameters
    # parser.add_argument("--use_linear_lr_decay", action='store_true',
    #                     default=False, help='use a linear schedule on the learning rate')
    # # save parameters
    # parser.add_argument("--save_interval", type=int, default=1, help="time duration between contiunous twice models saving.")
    #
    # # log parameters
    # parser.add_argument("--log_interval", type=int, default=5, help="time duration between contiunous twice log printing.")
    #
    # # eval parameters
    # parser.add_argument("--use_eval", action='store_true', default=False, help="by default, do not start evaluation. If set`, start evaluation alongside with training.")
    # parser.add_argument("--eval_interval", type=int, default=25, help="time duration between contiunous twice evaluation progress.")
    # parser.add_argument("--eval_episodes", type=int, default=32, help="number of episodes of a single evaluation.")
    #
    # # render parameters
    # parser.add_argument("--save_gifs", action='store_true', default=False, help="by default, do not save render video. If set, save video.")
    # parser.add_argument("--use_render", action='store_true', default=False, help="by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.")
    # parser.add_argument("--render_episodes", type=int, default=5, help="the number of episodes to render a given env")
    # parser.add_argument("--ifi", type=float, default=0.1, help="the play interval of each rendered image in saved video.")
    #
    # # pretrained parameters
    # parser.add_argument("--model_dir", type=str, default=None, help="by default None. set the path to pretrained model.")

    return parser
