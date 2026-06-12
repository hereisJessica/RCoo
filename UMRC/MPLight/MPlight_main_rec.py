
'''
MPLight主训练文件，包含训练循环、环境交互、Agent决策、DSI状态处理和模型训练等核心功能
'''
import os

# Force CPU to avoid GPU-related segfaults
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from datetime import datetime
from env import Cityflow
import numpy as np
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import time
import random

current_path = os.path.dirname(os.path.abspath(__file__))
up_levels_directory = os.path.abspath(os.path.join(current_path, './'))
if up_levels_directory not in sys.path:
    sys.path.insert(0, up_levels_directory)

from inferences.rl_dynamic_state_filling import Diffusion_Predictor
from utils.config import DMBP_config
from utils.batch_buffer import ReplayBuffer
from utility import parse_arguments, parse_roadnet, Logger
from each_agent import each_agent as cross
from dqn_agent import DQNAgent

from recover.dsi_utils import (
    store_mse_to_csv, store_state_comparison, setup_logger,
    store_env_metrics, log_episode, save_dsi_model, save_agents, log_endtime
)
from recover.build_neighbor import build_neighbor_map, build_lstm_input
from recover.model_fusion import LSTMStateFiller, FusionAttention
from recover.dsi_recover import add_noise_and_recover
from recover.train import (
    noise_switch_logic, build_context_dict, step_env_and_get_next_state,
    train_dsi, train_lstm, agent_learn
)


def get_all_agent_action(all_state, all_agent):
    """
    :param all_state:
    :param all_agent:
    :return: all_action
    """
    all_action = []
    all_action_p = []

    for i in range(len(all_agent)):
        each_state = all_state[i]
        state = np.reshape(each_state, [1, 4, 2])
        # Note: DQNAgent choose_action in MPLight expects state shape [1, 4, 2]
        a, a_p = all_agent[i].choose_action(state)
        all_action.append(a)
        all_action_p.append(a_p)
    return all_action, all_action_p


if __name__ == "__main__":

    current_time = datetime.now()
    START_TIME = current_time.strftime("%Y-%m-%d-%H-%M")
    start = datetime.now()

    # Logger
    current_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(current_dir, 'Logs')
    setup_logger(log_dir, START_TIME)

    args = parse_arguments()

    # ===== 参数默认值 =====
    if not hasattr(args, 'alg'):
        args.alg = "mplight"
    if not hasattr(args, 'use_fusion'):
        args.use_fusion = True
    if not hasattr(args, 'use_lstm'):
        args.use_lstm = True
    if not hasattr(args, 'use_diffusion'):
        args.use_diffusion = True
    if not hasattr(args, 'save_compare_csv'):
        args.save_compare_csv = True
    if not hasattr(args, 'save_mse_csv'):
        args.save_mse_csv = True

    # 如果禁用 LSTM，则自动禁用融合（融合依赖 LSTM）
    if not args.use_lstm:
        args.use_fusion = False

    # Handle DSI args defaults if not present
    if not hasattr(args, 'noise_type'):
        args.noise_type = 5  # Default mixed
    if not hasattr(args, 'noise_scale'):
        args.noise_scale = 0.5

    # DSI Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dmbp_config = DMBP_config

    state_dim = 8
    action_dim = 4
    inference_model = Diffusion_Predictor(state_dim, action_dim, device, dmbp_config)

    config = {}
    project_root = os.path.abspath(os.path.join(current_path, '..'))

    def resolve_data_dir(road_net_value):
        if os.path.isabs(road_net_value):
            return road_net_value
        candidate = os.path.join(project_root, road_net_value)
        if os.path.isdir(candidate):
            return candidate
        return os.path.join(project_root, 'Data', road_net_value)

    prefix_intersections = str(args.road_net)
    PATH_TO_DATA = resolve_data_dir(prefix_intersections)
    config_path = os.path.join(PATH_TO_DATA, "config.json")
    road_path = os.path.join(PATH_TO_DATA, "roadnet.json")
    env = Cityflow(config_path)
    lane_phase_info, intersection_road = parse_roadnet(road_path)
    intersection_id = list(lane_phase_info.keys())
    neighbor_map = build_neighbor_map(road_path)

    # Initialize DSI Data Storage
    # Store lists of (s, a, ns, r) for each agent
    MAX_DSI_BUFFER_SIZE = 50000
    dsi_data_storage = {inter_name: {
        's': deque(maxlen=MAX_DSI_BUFFER_SIZE),
        'a': deque(maxlen=MAX_DSI_BUFFER_SIZE),
        'ns': deque(maxlen=MAX_DSI_BUFFER_SIZE),
        'r': deque(maxlen=MAX_DSI_BUFFER_SIZE)
    } for inter_name in intersection_id}

    phase_list = []
    for i in range(len(intersection_road)):
        phase_list.append(0)

    #config['state_size'] = len(phase_list) * 12 * 2
    config['state_size'] = len(phase_list) * int(len(intersection_id)) * 2
    state_size = config['state_size']
    config['action_size'] = len(phase_list)
    config['lane_phase_info'] = lane_phase_info

    # Agents
    all_agent = []
    for i in range(len(intersection_id)):
        all_agent.append(DQNAgent(intersection_id[i], config, args))

    # Env init
    env.get_each_intersction_lane(intersection_road)
    a_cross = cross(intersection_id)
    all_cross = a_cross.each_cross()

    # State Context Buffer for DSI
    # Map inter_name -> Tensor queue of shape [4, 8]
    long_state_con_dict = {}
    history_len = 4
    for inter_name in intersection_id:
        long_state_con_dict[inter_name] = deque(maxlen=history_len)
        # Initialize with zeros
        for _ in range(history_len):
            long_state_con_dict[inter_name].append(np.zeros(8))

    # LSTM filler setup（受 use_lstm 控制）
    state_dim = 8
    max_neighbors = max(len(neighbor_map.get(name, [])) for name in intersection_id)

    if args.use_lstm:
        lstm_input_dim = state_dim * (1 + max_neighbors)
        lstm_hidden_dim = 64
        lstm_model = LSTMStateFiller(lstm_input_dim, lstm_hidden_dim, state_dim).to(device)
        lstm_optimizer = optim.Adam(lstm_model.parameters(), lr=1e-3)
        lstm_loss_fn = nn.MSELoss()
        lstm_buffer = deque(maxlen=20000)
    else:
        lstm_model = None
        lstm_optimizer = None
        lstm_loss_fn = None
        lstm_buffer = None

    # Fusion（仅在 use_fusion=True 时启用）
    if args.use_fusion:
        fusion_model = FusionAttention(state_dim=8, d_model=32, n_heads=4).to(device)
        fusion_optimizer = optim.Adam(fusion_model.parameters(), lr=1e-3)
        fusion_loss_fn = nn.MSELoss()
    else:
        fusion_model = None
        fusion_optimizer = None
        fusion_loss_fn = None

    for e in range(args.episodes):
        train_start_time = time.time()
        env.reset()
        current_time = env.eng.get_current_time()
        t = 0

        # Noise Logic State
        current_target_inters = []
        current_step_noise_type = args.noise_type
        next_noise_switch_time = 0
        WARMUP_STEPS = 600

        while t < args.num_step:

            # Noise Switch Logic
            current_target_inters, next_noise_switch_time, current_step_noise_type = noise_switch_logic(
                t, WARMUP_STEPS, next_noise_switch_time, args,
                intersection_id, current_target_inters, current_step_noise_type
            )

            # Get State
            past_state = env.get_state(intersection_road)
            each_intersection_past_state, _, _, _ = env.get_each_intersection_state(past_state)

            # Context dict
            current_context_dict = build_context_dict(intersection_id, long_state_con_dict, device)

            # Add Noise and Recover (DSI)
            if len(current_target_inters) > 0:
                each_intersection_past_state, mse_stats = add_noise_and_recover(
                    each_intersection_past_state, args, current_target_inters,
                    current_step_noise_type, all_agent, inference_model,
                    current_context_dict, device, lstm_model, neighbor_map, max_neighbors,
                    current_step=t, start_time_str=START_TIME,
                    fusion_model=fusion_model, fusion_optimizer=fusion_optimizer, fusion_loss_fn=fusion_loss_fn,
                    train_fusion=bool(args.use_fusion)
                )                

                # Log MSE
                avg_noise_mse = np.mean(mse_stats['noise'])
                avg_recover_mse = np.mean(mse_stats['recover'])
                store_mse_to_csv([[avg_noise_mse, avg_recover_mse]], args, START_TIME, label='dsi_train_')

            # Update History with CURRENT state (processed/recovered or clean)
            for i, inter_name in enumerate(intersection_id):
                long_state_con_dict[inter_name].append(each_intersection_past_state[i])

            # Action
            if t == 0:
                all_action = (np.ones(len(all_agent))).tolist()
                all_action_p = np.ones((len(all_agent), 4), dtype=np.int)
            else:
                all_action, all_action_p = get_all_agent_action(each_intersection_past_state, all_agent)

            for k in range(len(all_agent)):
                all_agent[k].action_store.extend([all_action[k]])
                all_agent[k].phase(all_action[k], current_time)

            # Step
            t, each_intersection_next_state, all_count, all_wait = step_env_and_get_next_state(
                env, intersection_road, all_agent, t, current_time
            )

            # Next Context
            current_context_dict_next = build_context_dict(intersection_id, long_state_con_dict, device)

            if len(current_target_inters) > 0:
                # Disable CSV logging for next_state recovery to avoid duplicate rows (start_time_str=None)
                each_intersection_next_state, _ = add_noise_and_recover(
                    each_intersection_next_state, args, current_target_inters,
                    current_step_noise_type, all_agent, inference_model,
                    current_context_dict_next, device, lstm_model, neighbor_map, max_neighbors,
                    current_step=t, start_time_str=None,
                    fusion_model=fusion_model, fusion_optimizer=fusion_optimizer, fusion_loss_fn=fusion_loss_fn,
                    train_fusion=False
                )

            # Reward & Store
            reward, reward_p, all_time = env.get_reward(intersection_road)
            store_env_metrics(env, all_count, all_wait, reward, all_time, args, START_TIME, label='dsi_train_')
            #store_mse_to_csv([[avg_noise_mse, avg_recover_mse]], args, START_TIME, label='dsi_train_', t=t)

            for i in range(len(all_agent)):
                all_agent[i].remember(each_intersection_past_state[i], all_action_p[i], reward_p[i],
                                      each_intersection_next_state[i],)
                all_agent[i].epsilon = np.max([all_agent[i].epsilon - 1e-4, 0.03])

            log_episode(e, args, t, all_action, reward)

            if t > 4 + 6:  # condition_length + non_markovian
                for i, agent in enumerate(all_agent):
                    inter_name = agent.name
                    if inter_name not in current_target_inters:
                        # This agent is clean
                        s_curr = each_intersection_past_state[i]
                        s_next = each_intersection_next_state[i]
                        r_curr = reward[i]

                        # Use One-Hot for DSI. MPLight actions [1-4] -> [0-3]
                        a_curr_onehot = np.eye(4)[int(all_action[i]) - 1]

                        dsi_data_storage[inter_name]['s'].append(s_curr)
                        dsi_data_storage[inter_name]['ns'].append(s_next)
                        dsi_data_storage[inter_name]['a'].append(a_curr_onehot)
                        dsi_data_storage[inter_name]['r'].append([r_curr])

            # Train DSI
            train_dsi(dsi_data_storage, all_agent, intersection_id, inference_model, device, dmbp_config, WARMUP_STEPS, t)

            # Agent learn
            if t != 0 and (t % 100) == 0:
                agent_learn(all_agent)

            # Online train LSTM with clean data（仅在 use_lstm=True 时）
            if args.use_lstm and t > WARMUP_STEPS:
                for i, inter_name in enumerate(intersection_id):
                    if inter_name not in current_target_inters:
                        x = build_lstm_input(inter_name, long_state_con_dict, neighbor_map, max_neighbors)
                        y = torch.tensor(each_intersection_past_state[i], dtype=torch.float32)
                        lstm_buffer.append((x.cpu().numpy()[0], y.numpy()))

            # buffer limit（仅在 use_lstm=True 时）
            if args.use_lstm:
                MAX_BUFFER = 50000
                if len(lstm_buffer) > MAX_BUFFER:
                    lstm_buffer.pop(0)

                # Train LSTM
                train_lstm(lstm_model, lstm_optimizer, lstm_loss_fn, lstm_buffer, device, t, WARMUP_STEPS)

        # Save DSI Model every 50 episodes
        if (e + 1) % 50 == 0:
            save_dsi_model(inference_model, START_TIME, e + 1)

    save_agents(all_agent, START_TIME)
    end = datetime.now()
    log_endtime(start, end)