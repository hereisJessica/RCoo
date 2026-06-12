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
import os
episode=0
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
    action,p = agent.test_action( state, other_state,episode)

    cross.action = action
    cross.action_p = p
    # print(cross.action_p)
    cross.other_state=other_state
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

    log_name='./Logs/2E_test_'+START_TIME+'.log'
    sys.stdout = Logger(log_name, sys.stdout)

    print("starttime:", START_TIME)

    start=datetime.now()
    args=[]
    parser = get_config()
    args = parser.parse_known_args(args)[0]

    roadnet_dir='../env/{}/roadnet.json'.format(args.scenario)#路网
    config_dir='../env/{}/config.json'.format(args.scenario)

    '''env '''
    intersection_road=parse_roadnet(roadnet_dir)
    intersection_id = list(intersection_road.keys())
    intersection_road=parse_lanenet(intersection_road)
    ALL_num=len(intersection_road)

    loc_matrtix = get_loc(roadnet_dir,intersection_id)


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

    '''模型路径'''
    model_di = './model/2E_model_2023-10-16-08-45_X_Agent'
    # names = os.listdir(model_di)
    X_Agent = X_Agent(name='X_Agent',reward_shape=1,state_shape=8,action_shape=1,agent_num=ALL_num,args=args,Global_critic=Global_critic) #4*8
    X_Agent.load(X_Agent,model_di)


    '''初始化环境'''
    env = Cityflow(config_dir)

    ''''''

    C_W3H=C_W3H(args,env,loc_matrtix)

    o_t_t = np.zeros((2,ALL_num, 8))  # record o_t-1 and o_t

    start_ep_time = TIME.time()

    env.reset()
    current_time=env.eng.get_current_time()
    t = 0

    while t < args.num_env_steps:

        past_state, intersection_road = env.get_state(intersection_road)
        each_intersection_past_state, all_state_past, _, _, s_array = env.get_each_intersection_state(past_state,
                                                                                                      all_intersection)  # 9*24  #9*24

        '''---------------------------begin_time--------------------------------------------'''
        when_start_time = TIME.time()
        if t < args.pre_run_ep:
            each_when_flag = [0] * ALL_num
            if t == (args.pre_run_ep - 10):
                past_state, intersection_road = env.get_state(intersection_road)
                each_intersection_past_state, all_state_past, _, _, s_array = env.get_each_intersection_state(
                    past_state, all_intersection)
                o_t_t[0] = each_intersection_past_state
        else:
            o_t_t[1] = each_intersection_past_state
            each_when_flag = C_W3H.C_When_fastdtw(o_t_t)
            o_t_t[0] = o_t_t[1]
        each_when_flag = np.array(each_when_flag).reshape(-1, 1)
        when_end_time = TIME.time()
        # print("ep: {0}, when_time: {1}".format(episode,when_end_time-when_start_time))
        '''---------------------------end_time--------------------------------------------'''

        '''--------------------------begin_whom------------------------------'''
        whom_start_time = TIME.time()
        if np.sum(each_when_flag) != 0:
            whom_list = [0] * ALL_num
            for i in range(ALL_num):
                o_i = each_intersection_past_state[i]
                # whom_list[i] = all_agents_list[i].C_Who_control(obs=np.reshape(o_i, [1, 4 * 2]))
                # whom_list[i]=all_agents_list[i].C_Who_control(obs=np.reshape(o_i, [1,4*2]))
                whom_list[i] = X_Agent.C_Who_control(obs=np.reshape(o_i, [1, 4 * 2]))
                whom_list[i] = X_Agent.C_Who_control(obs=np.reshape(o_i, [1, 4 * 2]))
                '''need store reuslt '''
            comm_nei_whom = C_W3H.process_comm_list(whom_list, loc_matrtix)

            whom_end_time = TIME.time()
            # print("ep: {0}, whom_time: {1}".format(episode, whom_end_time - whom_start_time))
            '''----------------------end_whom--------------------------------------------'''

            '''time&whom, final whom comm when t'''
            what_start_time = TIME.time()
            comm_when_whom = np.logical_and(comm_nei_whom, each_when_flag).astype(np.int64)
            comm_what = C_W3H.get_comm_what(each_intersection_past_state,
                                            comm_when_whom)  # comm_when_whom n*n*state_size
            what_end_time = TIME.time()
            # print("ep: {0}, what_time: {1}".format(episode, what_end_time - what_start_time))
            '''----------------------end_what--------------------------------------------'''
            how_start_time = TIME.time()
            # for agent in all_agents_list:
            att_comm_what = X_Agent.C_how_att(comm_what)
            how_end_time = TIME.time()
            # print("ep: {0}, how_time: {1}".format(episode, how_end_time - how_start_time))
            '''----------------------end_how--------------------------------------------'''
            print("ep:{}, when: {:.6f}，who: {:.6f}，what: {:.6f}，how_time: {:.6f}".format(episode,
                                                                                         (
                                                                                                     when_end_time - when_start_time),
                                                                                         whom_end_time - whom_start_time,
                                                                                         what_end_time - what_start_time,
                                                                                         how_end_time - how_start_time))

        else:
            comm_when_whom = None
            comm_nei_whom = np.zeros((ALL_num, ALL_num))
            att_comm_what = np.zeros((ALL_num, 8))

        time = env.eng.get_current_time()
        cross_list, all_action, all_action_P, all_phase, all_action_list = get_all_agent_action(att_comm_what,
                                                                                                s_array,
                                                                                                all_intersection,
                                                                                                time)
        need_to_change_cross_dict = env.get_need_change_intersection(cross_list)
        '''
        执行动作
        '''
        # print(need_to_change_cross_dict)
        t = env.take_action(need_to_change_cross_dict, t)

        '''
        更新状态
        '''
        next_state, intersection_road = env.get_state(intersection_road)
        each_intersection_next_state, all_state_next, all_count_, all_wait_, s_array_ = env.get_each_intersection_state_(
            next_state, all_intersection, cross_list)
        if np.sum(each_when_flag) != 0:
            comm_what_ = C_W3H.get_comm_what(each_intersection_next_state,
                                             comm_when_whom)  # comm_when_whom n*n*state_size
            for agent in all_agents_list:
                att_comm_what_ = agent.C_how_att(comm_what_)
        else:
            att_comm_what_ = att_comm_what

        '''
        REWARD
        '''
        reward, time, all_reward_list, all_reward_p_list = env.get_reward(intersection_road, all_intersection,
                                                                          cross_list)

        '''
        存储             画图用的值
        '''
        store_file_path = env.store_to_csv(all_count_, all_wait_, all_reward_list, time, args)
        C_W3H.store_w3h_info(each_when_flag, comm_nei_whom, comm_when_whom, t, store_file_path)


        print("episode: {}/{}, time: {}, acton: {}, reward: {}"
              .format(episode, args.episode_length, t, all_action_list, all_reward_list))


