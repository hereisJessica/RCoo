import os
import json

# Force CPU to avoid GPU-related segfaults
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from Ag_env import Cityflow
import numpy as np
from utility import parse_roadnet,parse_lanenet,get_loc,Logger
from each_agent import each_agent
from X_Agent_torch import X_Agent
from C_W3H import C_W3H
import time as TIME
import sys
from config import get_config
from all_critic import all_critic
from datetime import datetime
import multiprocessing as mp
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

current_path = os.path.dirname(os.path.abspath(__file__))
up_levels_directory = os.path.abspath(os.path.join(current_path, '../'))
if up_levels_directory not in sys.path:
    sys.path.insert(0, up_levels_directory)
repo_root = os.path.abspath(os.path.join(current_path, '..', '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from inferences.rl_dynamic_state_filling import Diffusion_Predictor
from diff_utils.config import DMBP_config
from diff_utils.batch_buffer import ReplayBuffer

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

import random

def phase(self, action, current_time,agent):
    init_time = 0
    self.phase = agent.action_set[int(action)]

    need_change_interstion = []
    if current_time == init_time:
        past_p = 0
    else:
        past_p = self.action_store[self.pointer - 1]

    if self.phase == past_p:
        self.need_to_change = False
    else:
        self.need_to_change = True

    self.pointer += 1



def  process_choose_act(agent,cross,s,o_s,i,cross_list,episode):
    # cross_copy = copy.deepcopy(cross)  # 在子进程中创建cross的副本
    # print('start_a')
    state=np.reshape(s, [1, 4, 2])
    other_state = np.reshape(o_s, [1, 4, 2])
    action,p = agent.choose_action( state, other_state,episode)

    cross.action = action
    cross.action_p = p
    # print(cross.action_p)
    # cross.other_state=other_state
    # print(cross.other_state)
    # print('{}：act {},p {}'.format(cross.name,cross.action,p))
    phase(cross,action,current_time,agent)
    cross.action_store.append(cross.action)
    cross.phase_store.append(cross.phase)

    cross_list.append(cross)
    # print('process')


def get_all_agent_action(att_comm_what,state, all_cross,current_time):
    '''

    :param att_comm_what:
    :param state:
    :param all_agent:
    :return:
    '''

    all_action={}
    all_phase={}
    all_action_p={}
    all_action_list=[]
    i = 0
    s_array=state
    s_o_array=att_comm_what
    cross= all_cross.X_intersection
    decision_start_time=TIME.time()

    manager = mp.Manager()
    processes = []
    cross_list = manager.list()
    for i in range(ALL_num):
        # print(i)
        p = mp.Process(target=process_choose_act, args=(
        X_Agent, cross[intersection_id[i]], s_array[intersection_id[i]], s_o_array[i], i, cross_list,episode))
        p.start()
        processes.append(p)
        # print('p')
        # TIME.sleep(0.003)

    for p in processes:
        p.join()
        # print('join')
        # p.terminate()
    i=0
    for c in cross_list:
        name = c.name
        all_action[name] = c.action
        all_action_p[name] = c.action_p
        all_phase[name] = c.phase
        all_action_list.append(c.action)
        i+=1
    decision_end_time = TIME.time()
    print('ep:{0},decision_time:{1}'.format(episode, decision_end_time - decision_start_time))

    return cross_list, all_action, all_action_p, all_phase, all_action_list

if __name__ == "__main__":
    current_time = datetime.now()
    START_TIME = current_time.strftime("%Y-%m-%d-%H-%M")

    default_log_dir = '/home/GM/myproject/robustlight/3_4_DCoo/X_agent/Logs'
    default_reward_dir = '/home/GM/myproject/robustlight/3_4_DCoo/X_agent/reward'
    os.makedirs(default_log_dir, exist_ok=True)
    os.makedirs(default_reward_dir, exist_ok=True)

    log_name = os.path.join(default_log_dir, 'DCoo_' + START_TIME + '.log')
    sys.stdout = Logger(log_name, stream=sys.stdout)

    print("starttime:", START_TIME)

    start=datetime.now()
    args=[]
    parser = get_config()
    args = parser.parse_known_args(args)[0]

    if not hasattr(args, 'road_net'):
        args.road_net = os.path.join(repo_root, 'Data', str(args.scenario))
    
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
    if not hasattr(args, 'log_dir') or not args.log_dir:
        args.log_dir = default_log_dir
    if not hasattr(args, 'reward_dir') or not args.reward_dir:
        args.reward_dir = default_reward_dir
        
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

    with open(config_path, 'r') as config_file:
        config_json = json.load(config_file)
    config_json["dir"] = ""
    config_json["roadnetFile"] = os.path.join(os.path.realpath(PATH_TO_DATA), "roadnet.json")
    config_json["flowFile"] = os.path.join(os.path.realpath(PATH_TO_DATA), "flow.json")

    runtime_config_path = os.path.join(PATH_TO_DATA, f"config_runtime_{START_TIME}.json")
    with open(runtime_config_path, 'w') as runtime_config_file:
        json.dump(config_json, runtime_config_file, indent=2)

    env = Cityflow(runtime_config_path)
    intersection_road = parse_roadnet(road_path)
    intersection_id = list(intersection_road.keys())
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

    config['state_size'] = len(phase_list) * 12 * 2
    state_size = config['state_size']
    config['action_size'] = len(phase_list)


    '''env '''
    intersection_road = parse_lanenet(intersection_road)
    ALL_num=len(intersection_road)

    loc_matrtix = get_loc(road_path,intersection_id)


    '''
    判断路口属于哪个智能体
    '''
    all_intersection=each_agent(intersection_id)
    L_intersection=all_intersection.L_intersection
    T_intersection=all_intersection.T_intersection
    X_intersection=all_intersection.X_intersection
    O_intersection=all_intersection.O_intersection
    all_inter={"T":T_intersection,'X':X_intersection}

    L_num=len(L_intersection)
    T_num=len(T_intersection)
    X_num=len(X_intersection)
    O_num=len(O_intersection)

    # ALL_num=[L_num,T_num,X_num,O_num]

    all_agents_list=[]
    Global_critic=all_critic('Global_Net',args)
    # T_Agent= T_Agent(name='T_Agent',reward_shape=1,state_shape=32,action_shape=1,other_num=3,args=args,Global_critic=Global_critic)  #4*8

    i=0
    # for inter in intersection_id:
    # Agent = X_Agent(name=inter,reward_shape=1,state_shape=8,action_shape=1,agent_num=12,index=i,args=args,Global_critic=Global_critic)
        # all_agents_list.append(Agent)
        # i+=1
    # #
    X_Agent = X_Agent(name='X_Agent',reward_shape=1,state_shape=8,action_shape=1,agent_num=ALL_num,args=args,Global_critic=Global_critic) #4*8

    # Map intersection order to cross objects for recovery
    all_agents_list = [all_intersection.X_intersection[inter_id] for inter_id in intersection_id]




    C_W3H=C_W3H(args,env,loc_matrtix)

    o_t_t = np.zeros((2,ALL_num, 8))  # record o_t-1 and o_t

    # ===== DSI Context Buffers =====
    long_state_con_dict = {}
    history_len = 4
    for inter_name in intersection_id:
        long_state_con_dict[inter_name] = deque(maxlen=history_len)
        for _ in range(history_len):
            long_state_con_dict[inter_name].append(np.zeros(8))

    # LSTM filler setup
    max_neighbors = max(len(neighbor_map.get(name, [])) for name in intersection_id) if len(intersection_id) > 0 else 0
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

    # Fusion setup
    if args.use_fusion:
        fusion_model = FusionAttention(state_dim=8, d_model=32, n_heads=4).to(device)
        fusion_optimizer = optim.Adam(fusion_model.parameters(), lr=1e-3)
        fusion_loss_fn = nn.MSELoss()
    else:
        fusion_model = None
        fusion_optimizer = None
        fusion_loss_fn = None

    # 如果type=5，则随机选择一种噪声类型
    if args.noise_type == 5:
        print("Mixed Noise Mode (Type 5) -> Randomly selecting noise type at each step.")
    WARMUP_STEPS = 600
    for episode in range(args.episode_length):
        start_ep_time = TIME.time()

        env.reset()
        current_time=env.eng.get_current_time()
        t = 0

        current_target_inters = []
        current_step_noise_type = args.noise_type

        noise_label = False
        next_noise_switch_time = 100
        while t < args.num_env_steps:

            noise_label = (random.random() < 0.7)
            if t >= next_noise_switch_time and noise_label:
                # 随机选择 3 个新的目标路口 (33% of 12 agents)
                current_target_inters = random.sample(intersection_id, k=min(int(len(intersection_id)/4), len(intersection_id)))
                if args.noise_type == 5:
                    rand_val = random.random()
                    if rand_val >= 0.5:
                        current_step_noise_type = 0  # Interference
                    else:
                        current_step_noise_type = 1  # Missing Data
                else:
                    current_step_noise_type = args.noise_type

                print("Time {}: Switching noise targets to {} with type {}".format(t, current_target_inters,
                                                                                   current_step_noise_type))
                action_step_size = 10
                num_actions = random.randint(50, 80)
                current_duration = num_actions * action_step_size
                next_noise_switch_time = t + current_duration
                print(
                    "  -> This condition will last for {} seconds ({} acctions)".format(current_duration, num_actions))

            '''-------------------------end Random--------------------------------------------'''

            past_state, intersection_road = env.get_state(intersection_road)
            each_intersection_past_state, all_state_past, _, _, s_array = env.get_each_intersection_state(past_state,all_intersection)  # 9*24  #9*24
            each_intersection_past_state_raw = np.array(each_intersection_past_state, copy=True)

            '''
            添加噪声并恢复（DSI）
            '''
            if noise_label and len(current_target_inters) > 0:
                current_context_dict = build_context_dict(intersection_id, long_state_con_dict, device)
                each_intersection_past_state, mse_stats = add_noise_and_recover(
                    each_intersection_past_state, args, current_target_inters,
                    current_step_noise_type, all_agents_list, inference_model,
                    current_context_dict, device, lstm_model, neighbor_map, max_neighbors,
                    current_step=t, start_time_str=START_TIME,
                    fusion_model=fusion_model, fusion_optimizer=fusion_optimizer, fusion_loss_fn=fusion_loss_fn,
                    train_fusion=bool(args.use_fusion)
                )
                avg_noise_mse = np.mean(mse_stats['noise'])
                avg_recover_mse = np.mean(mse_stats['recover'])
                store_mse_to_csv([[avg_noise_mse, avg_recover_mse]], args, START_TIME, label='dsi_train_')

            # Update history with current state 
            for i, inter_name in enumerate(intersection_id):
                long_state_con_dict[inter_name].append(each_intersection_past_state[i])

            '''---------------------------begin_time--------------------------------------------'''
            when_start_time = TIME.time()
            if t < args.pre_run_ep:
                each_when_flag=[0] * ALL_num
                if t == (args.pre_run_ep-10):
                    past_state, intersection_road = env.get_state(intersection_road)
                    each_intersection_past_state, all_state_past, _, _, s_array = env.get_each_intersection_state(past_state, all_intersection)
                    o_t_t[0]=each_intersection_past_state
            else:
                o_t_t[1]=each_intersection_past_state
                each_when_flag = C_W3H.C_When_fastdtw(o_t_t)
                o_t_t[0]=o_t_t[1]
            each_when_flag = np.array(each_when_flag).reshape(-1, 1)
            when_end_time = TIME.time()
            # print("ep: {0}, when_time: {1}".format(episode,when_end_time-when_start_time))
            '''---------------------------end_time--------------------------------------------'''

            '''--------------------------begin_whom------------------------------'''
            whom_start_time = TIME.time()
            if np.sum(each_when_flag) !=0:
                a=1
                whom_list=[0]*ALL_num
                for i in range(ALL_num):
                    o_i=each_intersection_past_state[i]
                    # whom_list[i] = all_agents_list[i].C_Who_control(obs=np.reshape(o_i, [1, 4 * 2]))
                    # whom_list[i]=all_agents_list[i].C_Who_control(obs=np.reshape(o_i, [1,4*2]))
                    whom_list[i] = X_Agent.C_Who_control(obs=np.reshape(o_i, [1, 4 * 2]))
                    whom_list[i]=X_Agent.C_Who_control(obs=np.reshape(o_i, [1,4*2]))
                    '''need store reuslt '''
                comm_nei_whom=C_W3H.process_comm_list(whom_list,loc_matrtix)

                whom_end_time = TIME.time()
                # print("ep: {0}, whom_time: {1}".format(episode, whom_end_time - whom_start_time))
                '''----------------------end_whom--------------------------------------------'''


                '''time&whom, final whom comm when t'''
                what_start_time = TIME.time()
                comm_when_whom=np.logical_and(comm_nei_whom ,each_when_flag).astype(np.int64)
                comm_what = C_W3H.get_comm_what(each_intersection_past_state, comm_when_whom) # comm_when_whom n*n*state_size
                what_end_time = TIME.time()
                # print("ep: {0}, what_time: {1}".format(episode, what_end_time - what_start_time))
                '''----------------------end_what--------------------------------------------'''
                how_start_time = TIME.time()
                # for i in range(ALL_num):
                # print(comm_what)
                att_comm_what = X_Agent.C_how_att(comm_what)
                # print(att_comm_what)
                how_end_time= TIME.time()
                # print("ep: {0}, how_time: {1}".format(episode, how_end_time - how_start_time))
                '''----------------------end_how--------------------------------------------'''
                print("ep:{}, when: {:.6f}，who: {:.6f}，what: {:.6f}，how_time: {:.6f}".format(episode,
                                                                                   (when_end_time - when_start_time),
                                                                                   whom_end_time - whom_start_time,
                                                                                   what_end_time - what_start_time,
                                                                                   how_end_time - how_start_time))

            else:
                comm_when_whom=None
                comm_nei_whom = np.zeros((ALL_num,ALL_num))
                att_comm_what = np.zeros((ALL_num,8))

            time = env.eng.get_current_time()
            cross_list, all_action, all_action_P, all_phase,all_action_list = get_all_agent_action(att_comm_what, s_array, all_intersection, time)
            need_to_change_cross_dict = env.get_need_change_intersection(cross_list)
            '''
            执行动作
            '''
            # print(need_to_change_cross_dict)
            t=env.take_action(need_to_change_cross_dict,t)

            '''
            更新状态
            '''
            next_state,intersection_road = env.get_state(intersection_road)
            each_intersection_next_state,all_state_next,all_count_,all_wait_,s_array_=env.get_each_intersection_state_(next_state,all_intersection,cross_list)
            if np.sum(each_when_flag) != 0:
                comm_what_ = C_W3H.get_comm_what(each_intersection_next_state,
                                                comm_when_whom)  # comm_when_whom n*n*state_size
                att_comm_what_ = X_Agent.C_how_att(comm_what_)
            else:
                att_comm_what_=att_comm_what

            '''
            添加噪声并恢复（Next state）
            '''
            if noise_label and len(current_target_inters) > 0:
                current_context_dict = build_context_dict(intersection_id, long_state_con_dict, device)
                each_intersection_next_state, _ = add_noise_and_recover(
                    each_intersection_next_state, args, current_target_inters,
                    current_step_noise_type, all_agents_list, inference_model,
                    current_context_dict, device, lstm_model, neighbor_map, max_neighbors,
                    current_step=t, start_time_str=START_TIME,
                    fusion_model=fusion_model, fusion_optimizer=fusion_optimizer, fusion_loss_fn=fusion_loss_fn,
                    train_fusion=False
                )

            '''
            REWARD
            '''
            reward,time,all_reward_list,all_reward_p_list = env.get_reward(intersection_road,all_intersection,cross_list)

            # ===== 存储 DSI 数据（仅干净路口） =====
            for i, inter_name in enumerate(intersection_id):
                if inter_name not in current_target_inters:
                    s_curr = each_intersection_past_state[i]
                    s_next = each_intersection_next_state[i]
                    r_curr = all_reward_list[i]
                    a_curr_onehot = np.eye(4)[int(all_action_list[i])]
                    dsi_data_storage[inter_name]['s'].append(s_curr)
                    dsi_data_storage[inter_name]['ns'].append(s_next)
                    dsi_data_storage[inter_name]['a'].append(a_curr_onehot)
                    dsi_data_storage[inter_name]['r'].append([r_curr])

            # ===== 训练 DSI =====
            train_dsi(dsi_data_storage, all_agents_list, intersection_id, inference_model, device, dmbp_config, WARMUP_STEPS, t)

            # ===== 在线训练 LSTM =====
            if args.use_lstm and t > WARMUP_STEPS:
                for i, inter_name in enumerate(intersection_id):
                    if inter_name not in current_target_inters:
                        x = build_lstm_input(inter_name, long_state_con_dict, neighbor_map, max_neighbors)
                        y = torch.tensor(each_intersection_past_state_raw[i], dtype=torch.float32)
                        lstm_buffer.append((x.cpu().numpy()[0], y.numpy()))
                if len(lstm_buffer) > 50000:
                    lstm_buffer.pop(0)
                train_lstm(lstm_model, lstm_optimizer, lstm_loss_fn, lstm_buffer, device, t, WARMUP_STEPS)

            '''
            存储             画图用的值
            '''
            store_file_path=env.store_to_csv(all_count_,all_wait_,all_reward_list,time,args)
            C_W3H.store_w3h_info(each_when_flag,comm_nei_whom,comm_when_whom,t,store_file_path)
            store_env_metrics(env, all_count_, all_wait_, all_reward_list, time, args, START_TIME, label='dsi_train_')

            i=0
            # for agent in all_agents_list:
            #     agent.store_transition(cross_list,each_intersection_past_state,each_intersection_next_state,all_reward_p_list,att_comm_what_,i)
            #     agent.epsilon = np.max([agent.epsilon - 1e-4, 0.03])
            #     i+=1
            X_Agent.store_transition(all_intersection.X_intersection,att_comm_what_,all_action_P,all_reward_list,att_comm_what)
            X_Agent.epsilon = np.max([X_Agent.epsilon - 1e-4, 0.03])
            Global_critic.store_transition(all_reward_list)
            print("episode: {}/{}, time: {}, acton: {}, reward: {}"
                  .format(episode, args.episode_length, t, all_action_list, all_reward_list))

            # Global_critic.epsilon = np.max([Global_critic.epsilon - 1e-4, 0.02])

            if (t) % 300 == 0:
                learn_start_time=TIME.time()
                print('----------learn')
                Global_critic.learn(X_Agent)
                # print('t_loss_{0} x_loss_{1}'.format(T_c_l,X_c_l))
                learn_end_time=TIME.time()
                print('ep:{0},learn_time:{1}'.format(episode,learn_end_time-learn_start_time))





        end_ep_time = TIME.time()

        one_ep_time = end_ep_time - start_ep_time

        print('ep_time: {0} time: {1}'.format(episode,one_ep_time))


    X_Agent.save(START_TIME)
    print('save')

    localtime =TIME.asctime(TIME.localtime(TIME.time()))
    end=datetime.now()

    print("ENDTIME:{0} Total_time:{1}".format(localtime,start-end))


    sys.stdout.write("ENDTIME:{0} Total_time:{1}".format(localtime,end-start))