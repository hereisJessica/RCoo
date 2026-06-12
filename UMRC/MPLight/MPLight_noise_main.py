from env import Cityflow
import numpy as np
from utility import parse_arguments
from utility import parse_roadnet,Logger
from MARDDPG_2 import MARDDPG
import time
from each_agent import each_agent as cross
import os,sys
from dqn_agent import DQNAgent
from datetime import datetime
import random

rewardlist=[]
# env=Cityflow()
#
# env.get_state()

args = parse_arguments()
def get_all_agent_action(all_state, all_agent):
    '''

    :param all_state:
    :param all_agent:
    :return: all_action
    '''
    all_action = []
    all_action_p = []

    shuaijian=0.8

    for i in range(len(all_agent)):
        each_state=all_state[i]
        state = np.reshape(each_state, [1, 4, 2])
        a,a_p = all_agent[i].choose_action(state)
        all_action.append(a)
        all_action_p.append(a_p)
    return all_action,all_action_p

def add_noise_to_state(state_list, args, target_inter_names, current_noise_type, all_agents_list):
    """
    Add noise to the state list.
    state_list: List of state arrays for each intersection (MPLight structure is list of arrays)
    target_inter_names: List of intersection IDs to apply noise to
    current_noise_type: The type of noise to apply
    all_agents_list: List of agent objects (MPLight uses list, not dict)
    """
    noisy_states = []
    
    for i in range(len(state_list)):
        s = np.array(state_list[i], dtype=np.float32)
        inter_name = all_agents_list[i].name
        
        # Only apply noise to the selected intersections
        if inter_name in target_inter_names:
            if current_noise_type == 0: #  A) 替换型扰动
                p = 0.5
                mask = np.random.rand(s.size) < p
                xA = s.copy()
                xA[mask] = np.random.uniform(0, 100, size=mask.sum())
                s=xA
            else: # Masking (Missing Data)
                 s = np.zeros(len(s), dtype=float)  
        
        noisy_states.append(s)
        
    return noisy_states


if __name__ == "__main__":

    current_time = datetime.now()
    START_TIME = current_time.strftime("%Y-%m-%d-%H-%M")
    start=datetime.now()

    # Get the directory of the current script (MPLight)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    log_dir = os.path.join(current_dir, 'Logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_name = os.path.join(log_dir, 'MPLight_Noise_' + START_TIME + '.log')
    sys.stdout = Logger(log_name, sys.stdout)


    # init_start_time = time.time()
    config={}

    '''环境路径 '''
    prefix_intersections = str(args.road_net)
    candidate_paths = []
    if os.path.isabs(prefix_intersections):
        candidate_paths.append(prefix_intersections)
    candidate_paths.append(os.path.join(project_root, prefix_intersections))
    candidate_paths.append(os.path.join(project_root, "Data", prefix_intersections))
    if hasattr(args, "scenario"):
        candidate_paths.append(os.path.join(project_root, "Data", str(args.scenario)))

    PATH_TO_DATA = None
    for path in candidate_paths:
        if os.path.exists(os.path.join(path, "config.json")):
            PATH_TO_DATA = path
            break
    if PATH_TO_DATA is None:
        PATH_TO_DATA = os.path.join(project_root, "Data", prefix_intersections)

    config_path=os.path.join(PATH_TO_DATA,"config.json")
    road_path=os.path.join(PATH_TO_DATA,"roadnet.json")
    env = Cityflow(config_path)
    lane_phase_info, intersection_road = parse_roadnet(road_path)
    intersection_id = list(lane_phase_info.keys())

    phase_list =[]
    for i in range(len(intersection_road)):
        phase_list.append(0)


    config['state_size'] = len(phase_list) * 12 * 2
    state_size = config['state_size']  #
    config['action_size'] = len(phase_list)
    config['lane_phase_info']=lane_phase_info
    phase_list = []
    for i in range(len(intersection_road)):
        phase_list.append(0)

    '''
    all_agent
    '''
    all_agent=[]
    for i in range(len(intersection_id)):
        all_agent.append(DQNAgent(intersection_id[i],config,args))
    
    # 每个路口按相位分类,初始化路网
    env.get_each_intersction_lane(intersection_road)
    a_cross=cross(intersection_id)
    all_cross=a_cross.each_cross()

    # 添加噪声相关参数
    if not hasattr(args, 'noise_type'):
        args.noise_type = 5 
        args.noise_scale = 0.5 

    for e in range(args.episodes):
        # reset initially at each episode
        train_start_time = time.time()
        env.reset()

        current_time = env.eng.get_current_time()
        t = 0
        
     
        current_target_inters = []
        current_step_noise_type = args.noise_type
        next_noise_switch_time = 100
        
        while t < args.num_step:

            # 70%可能产生噪声
            noise_label = (random.random() < 0.7)
            if t >= next_noise_switch_time and noise_label:
                # Randomly select up to 3 intersections
                current_target_inters = random.sample(intersection_id, k=min(int(len(intersection_id)/4), len(intersection_id)))
                
                if args.noise_type == 5:
                     rand_val = random.random()
                     if rand_val >= 0.2:
                         current_step_noise_type = 0 # Interference
                     else:
                        current_step_noise_type = 1  # Missing Data
                else:
                     current_step_noise_type = args.noise_type
                
                action_step_size = 20  # MPLight env uses 20 for MIN_ACTION_TIME
                num_actions = random.randint(50, 80)
                current_duration = num_actions * action_step_size
                
                next_noise_switch_time = t + current_duration
                print("Time {}: Switching noise targets to {} with type {}".format(t, current_target_inters, current_step_noise_type))
                print("  -> This condition will last for {} seconds ({} actions)".format(current_duration, num_actions))

            '''
            1.获取all_state
            '''
            past_state = env.get_state(intersection_road)
            each_intersection_past_state,all_state_past,_,_ = env.get_each_intersection_state(past_state)  # 9*8 

            '''
            添加噪声 (Add Noise to Past State)
            '''
            if noise_label:
                # each_intersection_past_state is a list of arrays in MPLight
                each_intersection_past_state = add_noise_to_state(each_intersection_past_state, args, current_target_inters, current_step_noise_type, all_agent)
                
            '''
            1.get_action
            '''
            if t == 0:
                all_action=(np.ones(len(all_agent))).tolist()
                all_action_p = np.ones((len(all_agent),4),dtype = np.int)
            else:
                all_action,all_action_p = get_all_agent_action(each_intersection_past_state, all_agent)

            for k in range(len(all_agent)):
                all_agent[k].action_store.extend([all_action[k]])
                all_agent[k].phase(all_action[k], current_time)


            need_to_change_cross_dict = env.get_need_change_intersection(all_agent)
            '''
            执行动作
            '''
            t = env.take_action(need_to_change_cross_dict, t)
            '''
            更新状态
            '''
            next_state = env.get_state(intersection_road)
            each_intersection_next_state,all_state_next,all_count,all_wait = env.get_each_intersection_state(next_state)  # 9*24

            '''
            添加噪声 (Add Noise to Next State)
            '''
            if noise_label:
                each_intersection_next_state = add_noise_to_state(each_intersection_next_state, args, current_target_inters, current_step_noise_type, all_agent)

            '''
            REWARD
            '''
            reward,reward_p,all_time = env.get_reward(intersection_road)
            
            env.store_to_csv(all_count, all_wait, reward,all_time,args,label='noise_train_',road_net_n=args.scenario)

            '''
            STORE
            '''
            for i in range(len(all_agent)):
                all_agent[i].remember(each_intersection_past_state[i], all_action_p[i], reward_p[i],
                                      each_intersection_next_state[i],)
                all_agent[i].epsilon = np.max([all_agent[i].epsilon - 1e-4, 0.03])

            print("episode: {}/{}, time: {}, acton: {}, reward: {}"
                  .format(e, args.episodes, t - 1, all_action, reward))
            """learn"""
            if t != 0:
                if (t % 100) == 0:
                    print("------------------learn--------------------")
                    for agent in all_agent:
                        agent.learn()
                        # agent.save()

    for ag in all_agent:
        ag.save(START_TIME)

    print('save')

    localtime =time.asctime(time.localtime(time.time()))
    end=datetime.now()

    print("ENDTIME:{0} Total_time:{1}".format(localtime,start-end))
    sys.stdout.write("ENDTIME:{0} Total_time:{1}".format(localtime, end - start))
