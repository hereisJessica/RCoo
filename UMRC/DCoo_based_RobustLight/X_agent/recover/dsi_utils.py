'''
DSI相关的工具函数，包括日志记录、CSV存储、模型保存等
'''
import os
import csv
import sys
from datetime import datetime

from utility import Logger

def setup_logger(log_dir, start_time):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_name = os.path.join(log_dir, 'MPLight_DSI_' + start_time + '.log')
    sys.stdout = Logger(log_name, sys.stdout)
    
def _get_run_save_dir(args, label, start_time_str):
    default_reward_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'reward')
    )
    reward_base_dir = getattr(args, 'reward_dir', None) or default_reward_dir
    scenario = getattr(args, 'scenario', 'unknown')
    test_tag = getattr(args, 'test', 'test')
    file_path = os.path.join(
        reward_base_dir,
        '{0}_{1}_{2}{3}'.format(scenario, test_tag, label, start_time_str)
    )
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    return file_path


def store_mse_to_csv(mse_records, args, current_time_str, label='dsi_train_'):
    if not getattr(args, "save_mse_csv", True):
        return

    File_Path = _get_run_save_dir(args, label, current_time_str)

    file_name = os.path.join(File_Path, 'dsi_mse_log.csv')
    file_exists = os.path.exists(file_name)
    
    with open(file_name, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Noise_MSE', 'Recover_MSE'])
        
        for record in mse_records:
            writer.writerow(record)

#仅仅保存一维数据
# def store_state_comparison(records, args, current_session_time, label='dsi_train_'):
#     if not getattr(args, "save_compare_csv", True):
#         return

#     File_Path = _get_run_save_dir(args, label, current_session_time)

#     file_name = os.path.join(File_Path, 'state_comparison.csv')
#     file_exists = os.path.exists(file_name)
    
#     with open(file_name, mode='a', newline='') as f:
#         writer = csv.writer(f)
#         if not file_exists:
#             writer.writerow(['Time', 'Agent', 'Type', 'Clean_0', 'Noisy_0', 'Diff_Rec_0', 'LSTM_Rec_0', 'Fused_0'])
        
#         def pick_first(val):
#             if val is None:
#                 return 0.0
#             return float(val[0])

#         def r2(x):
#             return round(float(x), 2)

#         for r in records:
#             row = [
#                 r[0], r[1], r[2],
#                 r2(pick_first(r[3])),  # Clean_0
#                 r2(pick_first(r[4])),  # Noisy_0
#                 r2(pick_first(r[5])),  # Diff_Rec_0
#                 r2(pick_first(r[6])),  # LSTM_Rec_0
#                 r2(pick_first(r[7]))   # Fused_0
#             ]
#             writer.writerow(row)

#保存完整8维数据
def store_state_comparison(records, args, current_session_time, label='dsi_train_'):
    if not getattr(args, "save_compare_csv", True):
        return

    File_Path = _get_run_save_dir(args, label, current_session_time)

    file_name = os.path.join(File_Path, 'state_comparison.csv')
    file_exists = os.path.exists(file_name)

    with open(file_name, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ['Time', 'Agent', 'Type']
            header += [f'Clean_{i}' for i in range(8)]
            header += [f'Noisy_{i}' for i in range(8)]
            header += [f'Diff_Rec_{i}' for i in range(8)]
            writer.writerow(header)

        def pick_vec(val, size=8):
            if val is None:
                return [0.0] * size
            try:
                vec = list(val)
            except TypeError:
                vec = [val]
            if len(vec) < size:
                vec = vec + [0.0] * (size - len(vec))
            return [float(v) for v in vec[:size]]

        def r2_list(values):
            return [round(float(x), 2) for x in values]

        for r in records:
            clean_vec = r2_list(pick_vec(r[3]))
            noisy_vec = r2_list(pick_vec(r[4]))
            diff_vec = r2_list(pick_vec(r[7]))
            row = [r[0], r[1], r[2]] + clean_vec + noisy_vec + diff_vec
            writer.writerow(row)

def store_env_metrics(env, all_count, all_wait, reward, all_time, args, start_time_str, label='dsi_train_'):
    save_dir = _get_run_save_dir(args, label, start_time_str)
    try:
        env.store_to_csv(
            all_count, all_wait, reward, all_time, args,
            label=label, road_net_n=args.scenario, save_dir=save_dir
        )
    except TypeError:
        env.store_to_csv(all_count, all_wait, reward, all_time, args)

def log_episode(e, args, t, all_action, reward):
    print("episode: {}/{}, time: {}, action: {}, reward: {}".format(
        e, args.episodes, t - 1, all_action, reward
    ))

def save_dsi_model(inference_model, start_time, episode_idx):
    dsi_save_dir = '/home/GM/myproject/robustlight/MPLight_3_4/DSI_MPLight'
    if not os.path.exists(dsi_save_dir):
        os.makedirs(dsi_save_dir)

    save_path = os.path.join(dsi_save_dir, 'dsi_model_ep{}_{}.pth'.format(episode_idx, start_time))
    if inference_model is not None:
        inference_model.save_model(save_path)
        print("Episode {}: Saved DSI model to {}".format(episode_idx, save_path))

def save_agents(all_agent, start_time):
    for ag in all_agent:
        ag.save(start_time)

def log_endtime(start, end):
    import time as _time
    localtime = _time.asctime(_time.localtime(_time.time()))
    print('save')
    print("ENDTIME:{0} Total_time:{1}".format(localtime, start - end))