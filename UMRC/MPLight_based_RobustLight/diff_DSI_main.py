from env import Cityflow
import numpy as np
import sys
import os
import torch
from collections import deque
import csv
import time
from datetime import datetime
import random

# Add project root to path for imports
current_path = os.path.dirname(os.path.abspath(__file__))
up_levels_directory = os.path.abspath(os.path.join(current_path, '../'))
if up_levels_directory not in sys.path:
    sys.path.append(up_levels_directory)

from inferences.rl_dynamic_state_filling import Diffusion_Predictor
from utils.config import DMBP_config
from utils.batch_buffer import ReplayBuffer
from utility import parse_arguments, parse_roadnet, Logger
from each_agent import each_agent as cross
from dqn_agent import DQNAgent

def store_mse_to_csv(mse_records, args, current_time_str):
    """
    Store MSE metrics to CSV in the same reward folder structure.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    reward_base_dir = os.path.join(current_dir, 'reward')
    
    File_Path = os.path.join(reward_base_dir, '{0}_{1}_dsi_{2}'.format(args.alg, args.scenario, current_time_str))
        
    if not os.path.exists(File_Path):
        os.makedirs(File_Path)

    mse_file_name = os.path.join(File_Path, 'dsi_mse_log.csv')
    file_exists = os.path.exists(mse_file_name)
    
    with open(mse_file_name, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Noise_MSE', 'Recover_MSE'])
        
        for record in mse_records:
            writer.writerow(record)

def get_all_agent_action(all_state, all_agent):
    '''
    :param all_state:
    :param all_agent:
    :return: all_action
    '''
    all_action = []
    all_action_p = []

    for i in range(len(all_agent)):
        each_state=all_state[i]
        state = np.reshape(each_state, [1, 4, 2])
        # Note: DQNAgent choose_action in MPLight expects state shape [1, 4, 2]
        a,a_p = all_agent[i].choose_action(state)
        all_action.append(a)
        all_action_p.append(a_p)
    return all_action,all_action_p

def add_noise_and_recover(state_list, args, target_inter_names, current_noise_type, all_agents_list, inference_model, long_state_con_dict, device):
    """
    Applies noise to the state AND performs DSI recovery/robust selection.
    Compatible with MPLight list-based structure.
    """
    processed_states = []
    mse_stats = {'noise': [], 'recover': []} # Track errors
    
    # Check if model has a known max timestep
    if hasattr(inference_model, 'ema_model') and hasattr(inference_model.ema_model, 'n_timesteps'):
         max_t = int(inference_model.ema_model.n_timesteps) 
    else:
         max_t = 20

    for i in range(len(state_list)):
        s = np.array(state_list[i], dtype=np.float32)
        s_clean = s.copy() # Ground truth
        s_noisy_temp = s.copy() 
        
        inter_name = all_agents_list[i].name
        
        if inter_name in target_inter_names:
            
            # --- Type 0: Random Replacement (Uniform[0, 100]) ---
            if current_noise_type == 0:
                p = 0.5
                mask = np.random.rand(s.size) < p
                s_corrupted = s.copy()
                s_corrupted[mask] = np.random.uniform(0, 100, size=mask.sum())
                s = s_corrupted
                s_noisy_temp = s.copy()

                # DSI Recovery
                if inference_model is not None:
                     timestep = max(0, max_t - 1)
                     s_tensor = torch.tensor(s.reshape(1, -1), dtype=torch.float32).to(device)
                     if len(all_agents_list[i].action_store) > 0:
                        last_action_idx = all_agents_list[i].action_store[-1]
                        # MPLight uses 1-based actions, adjust to 0-based
                        action_index = int(last_action_idx) - 1
                     else:
                        action_index = 0 # Default to first action
                     
                     last_action_onehot = np.eye(4)[action_index]
                     action_tensor = torch.tensor(last_action_onehot.reshape(1, -1), dtype=torch.float32).to(device)
                     
                     long_state_tensor = long_state_con_dict[inter_name] # [1, 4, 8]
                     
                     s_recovered_tensor = inference_model.denoise_state(
                        s_tensor, 
                        action_tensor, 
                        long_state_tensor, 
                        timestep, 
                        method="mean"
                    )
                     
                     if isinstance(s_recovered_tensor, torch.Tensor):
                        s = s_recovered_tensor.cpu().numpy()
                     else:
                        s = s_recovered_tensor
                    
                     if s.ndim == 2 and s.shape[0] == 1:
                        s = s.flatten()

            # --- Type 1: Masking (Missing Data) ---
            elif current_noise_type == 1:
                 # Complete Missing
                 mask = np.zeros_like(s)
                 s_masked = np.zeros_like(s)
                 s = s_masked
                 s_noisy_temp = s.copy()
                 
                 # DSI Recovery (Inpainting)
                 if inference_model is not None:
                     # Mask tensor (1=Good, 0=Missing). Since complete missing, all 0.
                     mask_tensor = torch.tensor(mask.reshape(1, -1), dtype=torch.float32).to(device)
                     s_tensor = torch.tensor(s.reshape(1, -1), dtype=torch.float32).to(device)
                     
                     if len(all_agents_list[i].action_store) > 0:
                        last_action_idx = all_agents_list[i].action_store[-1]
                        # MPLight uses 1-based actions, adjust to 0-based
                        action_index = int(last_action_idx) - 1
                     else:
                        action_index = 0
                        
                     last_action_onehot = np.eye(4)[action_index]
                     action_tensor = torch.tensor(last_action_onehot.reshape(1, -1), dtype=torch.float32).to(device)
                     
                     long_state_tensor = long_state_con_dict[inter_name]
                     
                     s_recovered_tensor = inference_model.demask_state(
                        masked_next_state=s_tensor,
                        action=action_tensor,
                        states=long_state_tensor,
                        mask=mask_tensor,
                        reverse_step=1
                     )
                     
                     if isinstance(s_recovered_tensor, torch.Tensor):
                        s = s_recovered_tensor.cpu().numpy()
                     else:
                        s = s_recovered_tensor
                     
                     if s.ndim == 2 and s.shape[0] == 1:
                        s = s.flatten()

        processed_states.append(s)
        
        # Calculate MSE
        noise_mse = np.mean((s_clean - s_noisy_temp) ** 2)
        recover_mse = np.mean((s_clean - s) ** 2)
        mse_stats['noise'].append(noise_mse)
        mse_stats['recover'].append(recover_mse)
        
    return processed_states, mse_stats


if __name__ == "__main__":

    current_time = datetime.now()
    START_TIME = current_time.strftime("%Y-%m-%d-%H-%M")
    start=datetime.now()

    # Get the directory of the current script (MPLight)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(current_dir, 'Logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_name = os.path.join(log_dir, 'MPLight_DSI_' + START_TIME + '.log')
    sys.stdout = Logger(log_name, sys.stdout)

    args = parse_arguments()
    
    # Handle DSI args defaults if not present
    if not hasattr(args, 'noise_type'):
        args.noise_type = 5 # Default mixed
    if not hasattr(args, 'noise_scale'):
        args.noise_scale = 0.5
    
    # DSI Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    dmbp_config = DMBP_config
    inference_path = os.path.join(up_levels_directory, "inferences")
    checkpoint_path = os.path.join(inference_path, "checkpoints", "diff_model_700.pt")
    
    print("Initializing Diffusion Model for DSI (Online Training Enabled)...")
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

    # Initialize DSI Data Storage (Matches QMIX Logic)
    # Store lists of (s, a, ns, r) for each agent
    MAX_DSI_BUFFER_SIZE = 50000 
    dsi_data_storage = {inter_name: {
        's': deque(maxlen=MAX_DSI_BUFFER_SIZE), 
        'a': deque(maxlen=MAX_DSI_BUFFER_SIZE), 
        'ns': deque(maxlen=MAX_DSI_BUFFER_SIZE), 
        'r': deque(maxlen=MAX_DSI_BUFFER_SIZE)
    } for inter_name in intersection_id}
    
    phase_list =[]
    for i in range(len(intersection_road)):
        phase_list.append(0)

    config['state_size'] = len(phase_list) * 12 * 2
    state_size = config['state_size']
    config['action_size'] = len(phase_list)
    config['lane_phase_info']=lane_phase_info

    # Agents
    all_agent=[]
    for i in range(len(intersection_id)):
        all_agent.append(DQNAgent(intersection_id[i],config,args))

    # Env init
    env.get_each_intersction_lane(intersection_road)
    a_cross=cross(intersection_id)
    all_cross=a_cross.each_cross()
    
    # State Context Buffer for DSI
    # Map inter_name -> Tensor queue of shape [4, 8]
    long_state_con_dict = {}
    history_len = 4
    for inter_name in intersection_id:
        long_state_con_dict[inter_name] = deque(maxlen=history_len)
        # Initialize with zeros
        for _ in range(history_len):
            long_state_con_dict[inter_name].append(np.zeros(8))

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
            
            # 1. Warm-up Phase Check
            if t < WARMUP_STEPS:
                current_target_inters = []
                next_noise_switch_time = WARMUP_STEPS
            
            # 2. Noise Switch Logic
            elif t >= next_noise_switch_time:
                # 70%可能产生噪声
                noise_label = (random.random() < 0.7)

                if noise_label:
                    current_target_inters = random.sample(intersection_id, k=min(int(len(intersection_id)/4), len(intersection_id)))
                    if args.noise_type == 5:
                         rand_val = random.random()
                         if rand_val >= 0.2:
                             current_step_noise_type = 0
                         else:
                            current_step_noise_type = 1 
                    else:
                        current_step_noise_type = args.noise_type
                    
                    if current_target_inters:
                        print("Time {}: Switching noise targets to {} with type {}".format(t, current_target_inters, current_step_noise_type))
                    
                    action_step_size = 20 
                    num_actions = random.randint(50, 80)
                    current_duration = num_actions * action_step_size
                    next_noise_switch_time = t + current_duration
                    print("  -> This condition will last for {} seconds (until t={})".format(current_duration, next_noise_switch_time))
                
                else: 
                    # Quiet Period
                    current_target_inters = []
                    current_step_noise_type = -1
                    
                    action_step_size = 20
                    quiet_actions = random.randint(20, 50)
                    quiet_duration = quiet_actions * action_step_size
                    next_noise_switch_time = t + quiet_duration

               
            # 2. Get State
            past_state = env.get_state(intersection_road)
            each_intersection_past_state,_,_,_ = env.get_each_intersection_state(past_state) # List of arrays

            # 3. Prepare Long State Context Function
            def get_long_state_tensor(inter_name, current_state_deque, device):
                # Convert deque of numpy arrays to tensor [1, 4, 8]
                stack = np.array(list(current_state_deque)) # [4, 8]
                tensor = torch.tensor(stack, dtype=torch.float32).unsqueeze(0).to(device)
                return tensor

            # Prepare context dict for this step
            current_context_dict = {}
            for i, inter_name in enumerate(intersection_id):
                 current_context_dict[inter_name] = get_long_state_tensor(
                     inter_name, long_state_con_dict[inter_name], device
                 )

            # 4. Add Noise and Recover (DSI)
            if len(current_target_inters) > 0:
                each_intersection_past_state, mse_stats = add_noise_and_recover(
                    each_intersection_past_state, args, current_target_inters, 
                    current_step_noise_type, all_agent, inference_model, 
                    current_context_dict, device
                )
                
                # Log MSE
                avg_noise_mse = np.mean(mse_stats['noise'])
                avg_recover_mse = np.mean(mse_stats['recover'])
                store_mse_to_csv([[avg_noise_mse, avg_recover_mse]], args, START_TIME)

            # 5. Update History with CURRENT state (processed/recovered or clean)
            for i, inter_name in enumerate(intersection_id):
                long_state_con_dict[inter_name].append(each_intersection_past_state[i])

            # 6. Action
            if t == 0:
                all_action=(np.ones(len(all_agent))).tolist()
                all_action_p = np.ones((len(all_agent),4),dtype = np.int)
            else:
                all_action,all_action_p = get_all_agent_action(each_intersection_past_state, all_agent)

            for k in range(len(all_agent)):
                all_agent[k].action_store.extend([all_action[k]])
                all_agent[k].phase(all_action[k], current_time)

            # 7. Step
            need_to_change_cross_dict = env.get_need_change_intersection(all_agent)
            t = env.take_action(need_to_change_cross_dict, t)

            # 8. Next State
            next_state = env.get_state(intersection_road)
            each_intersection_next_state,_,all_count,all_wait = env.get_each_intersection_state(next_state)

            # 9. Noise/Recovery for Next State
            current_context_dict_next = {}
            for i, inter_name in enumerate(intersection_id):
                 current_context_dict_next[inter_name] = get_long_state_tensor(
                     inter_name, long_state_con_dict[inter_name], device
                 )
            
            if len(current_target_inters) > 0:
                each_intersection_next_state, _ = add_noise_and_recover(
                    each_intersection_next_state, args, current_target_inters,
                    current_step_noise_type, all_agent, inference_model,
                    current_context_dict_next, device
                )

            # 10. Reward & Store
            reward,reward_p,all_time = env.get_reward(intersection_road)
            env.store_to_csv(all_count, all_wait, reward,all_time,args,label='dsi_train_',road_net_n=args.scenario)

            for i in range(len(all_agent)):
                all_agent[i].remember(each_intersection_past_state[i], all_action_p[i], reward_p[i],
                                      each_intersection_next_state[i],)
                all_agent[i].epsilon = np.max([all_agent[i].epsilon - 1e-4, 0.03])

            print("episode: {}/{}, time: {}, action: {}, reward: {}".format(e, args.episodes, t - 1, all_action, reward))
            
            print("episode: {}/{}, time: {}, action: {}, reward: {}".format(e, args.episodes, t - 1, all_action, reward))
            
            
            if t > 4 + 6: # condition_length + non_markovian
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
            sample_key = intersection_id[0]
            current_dsi_len = len(dsi_data_storage[sample_key]['s'])
            
            if t > WARMUP_STEPS and (t % 1200) == 0 and current_dsi_len > 100:
                print(f"Time {t}: Online Training DSI Model (Buffer Len: {current_dsi_len})...")
                
                dsi_s_list = []
                dsi_a_list = []
                dsi_ns_list = []
                dsi_r_list = []
                
                for agent in all_agent:
                    name = agent.name
                    # Only add if we have enough data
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


            if t != 0 and (t % 100) == 0:
                for agent in all_agent:
                    agent.learn()
        
        # Save DSI Model every 50 episodes
        if (e + 1) % 50 == 0:
             dsi_save_dir = '/home/GM/myproject/robustlight/MPLight/DSI_MPLight'
             if not os.path.exists(dsi_save_dir):
                 os.makedirs(dsi_save_dir)
             
             save_path = os.path.join(dsi_save_dir, 'dsi_model_ep{}_{}.pth'.format(e+1, START_TIME))
             if inference_model is not None:
                inference_model.save_model(save_path)
                print("Episode {}: Saved DSI model to {}".format(e+1, save_path))

    for ag in all_agent:
        ag.save(START_TIME)

    print('save')
    localtime =time.asctime(time.localtime(time.time()))
    end=datetime.now()
    print("ENDTIME:{0} Total_time:{1}".format(localtime,start-end))
