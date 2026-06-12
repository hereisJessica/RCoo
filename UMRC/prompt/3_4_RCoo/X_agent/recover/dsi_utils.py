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
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
    if hasattr(args, 'reward_dir') and args.reward_dir:
        reward_base_dir = args.reward_dir
    else:
        alg_name = str(getattr(args, "alg", "")).lower()
        if alg_name == "qmix":
            reward_base_dir = os.path.join(repo_root, 'QMIX', 'QMIX_Network', 'reward')
        elif "dcoo" in alg_name:
            reward_base_dir = os.path.join(repo_root, '3_4_DCoo', 'X_agent', 'reward')
        else:
            reward_base_dir = os.path.join(repo_root, 'MPLight', 'reward')
    file_path = os.path.join(
        reward_base_dir,
        '{0}_{1}_{2}{3}'.format(args.alg, args.scenario, label, start_time_str)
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

def store_state_comparison(records, args, current_session_time, label='dsi_train_'):
    if not getattr(args, "save_compare_csv", True):
        return

    File_Path = _get_run_save_dir(args, label, current_session_time)

    file_name = os.path.join(File_Path, 'state_comparison.csv')
    file_exists = os.path.exists(file_name)
    
    with open(file_name, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Time', 'Agent', 'Type', 'Clean_0', 'Noisy_0', 'Diff_Rec_0', 'LSTM_Rec_0', 'Fused_0'])
        
        def pick_first(val):
            if val is None:
                return 0.0
            return float(val[0])

        def r2(x):
            return round(float(x), 2)

        for r in records:
            row = [
                r[0], r[1], r[2],
                r2(pick_first(r[3])),  # Clean_0
                r2(pick_first(r[4])),  # Noisy_0
                r2(pick_first(r[5])),  # Diff_Rec_0
                r2(pick_first(r[6])),  # LSTM_Rec_0
                r2(pick_first(r[7]))   # Fused_0
            ]
            writer.writerow(row)

def store_env_metrics(env, all_count, all_wait, reward, all_time, args, start_time_str, label='dsi_train_'):
    try:
        save_dir = _get_run_save_dir(args, label, start_time_str)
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