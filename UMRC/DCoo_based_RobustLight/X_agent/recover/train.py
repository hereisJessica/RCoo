'''
训练模块，包含训练循环、噪声切换逻辑、状态处理、环境交互、Agent学习、DSI模型训练和LSTM训练等核心功能
'''

import numpy as np
import torch
import random
from diff_utils.batch_buffer import ReplayBuffer

def noise_switch_logic(t, WARMUP_STEPS, next_noise_switch_time, args, intersection_id, current_target_inters, current_step_noise_type):
    # Warm-up
    if t < WARMUP_STEPS:
        return [], WARMUP_STEPS, current_step_noise_type

    # Switch
    if t >= next_noise_switch_time:
        noise_label = (random.random() < 0.7)
        if noise_label:
            current_target_inters = random.sample(intersection_id, k=min(int((len(intersection_id))/4), len(intersection_id)))
            if args.noise_type == 5:
                current_step_noise_type = 0 if random.random() >= 0.5 else 1
            else:
                current_step_noise_type = args.noise_type
            
            print(f"[Noise] t={t} type={current_step_noise_type} inters={current_target_inters}")

            action_step_size = 10
            num_actions = random.randint(50, 80)
            current_duration = num_actions * action_step_size
            next_noise_switch_time = t + current_duration
        else:
            current_target_inters = []
            current_step_noise_type = -1
            action_step_size = 10
            quiet_actions = random.randint(20, 50)
            quiet_duration = quiet_actions * action_step_size
            next_noise_switch_time = t + quiet_duration

    return current_target_inters, next_noise_switch_time, current_step_noise_type

def get_long_state_tensor(current_state_deque, device):
    stack = np.array(list(current_state_deque))  # [4, 8]
    tensor = torch.tensor(stack, dtype=torch.float32).unsqueeze(0).to(device)
    return tensor

def build_context_dict(intersection_id, long_state_con_dict, device):
    context = {}
    for inter_name in intersection_id:
        context[inter_name] = get_long_state_tensor(long_state_con_dict[inter_name], device)
    return context

def step_env_and_get_next_state(env, intersection_road, all_agent, t, current_time):
    need_to_change_cross_dict = env.get_need_change_intersection(all_agent)
    t = env.take_action(need_to_change_cross_dict, t)
    next_state = env.get_state(intersection_road)
    each_intersection_next_state, _, all_count, all_wait = env.get_each_intersection_state(next_state)
    return t, each_intersection_next_state, all_count, all_wait

def agent_learn(all_agent):
    for agent in all_agent:
        agent.learn()

def train_dsi(dsi_data_storage, all_agent, intersection_id, inference_model, device, dmbp_config, WARMUP_STEPS, t):
    sample_key = intersection_id[0]
    current_dsi_len = len(dsi_data_storage[sample_key]['s'])

    if t > WARMUP_STEPS and (t % 1200) == 0 and current_dsi_len > 100: #1200步训练一次
        print(f"Time {t}: trainStep1200_Online Training DSI Model (Buffer Len: {current_dsi_len})...")

        dsi_s_list, dsi_a_list, dsi_ns_list, dsi_r_list = [], [], [], []

        for agent in all_agent:
            name = agent.name
            if len(dsi_data_storage[name]['s']) == current_dsi_len:
                dsi_s_list.append(np.array(dsi_data_storage[name]['s']))
                dsi_a_list.append(np.array(dsi_data_storage[name]['a']))
                dsi_ns_list.append(np.array(dsi_data_storage[name]['ns']))
                dsi_r_list.append(np.array(dsi_data_storage[name]['r']))

        if dsi_s_list:
            dsi_s_np = np.stack(dsi_s_list)
            dsi_a_np = np.stack(dsi_a_list)
            dsi_ns_np = np.stack(dsi_ns_list)
            dsi_r_np = np.stack(dsi_r_list)

            try:
                temp_buffer = ReplayBuffer((dsi_s_np, dsi_a_np, dsi_ns_np, dsi_r_np),
                                           trajectory_len=current_dsi_len,
                                           device=device)

                inference_model.train(temp_buffer,
                                      iterations=dmbp_config.get('dsi_training_iterations', 5),
                                      batch_size=dmbp_config.get('batch_size', 64))
            except Exception as dsi_err:
                print(f"DSI Train Error: {dsi_err}")

def train_lstm(lstm_model, lstm_optimizer, lstm_loss_fn, lstm_buffer, device, t, WARMUP_STEPS, batch_size=128):
    if t > WARMUP_STEPS and (t % 100) == 0 and len(lstm_buffer) > batch_size:
        batch = random.sample(lstm_buffer, k=batch_size)
        x_batch = torch.from_numpy(np.stack([b[0] for b in batch])).float().to(device)
        y_batch = torch.from_numpy(np.stack([b[1] for b in batch])).float().to(device)

        lstm_model.train()
        pred = lstm_model(x_batch)
        loss = lstm_loss_fn(pred, y_batch)

        lstm_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), 5)
        lstm_optimizer.step()

        if t % 1000 == 0:
            print("LSTM loss:", loss.item())