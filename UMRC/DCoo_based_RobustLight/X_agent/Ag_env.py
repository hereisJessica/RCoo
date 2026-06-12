import os
import sys
import cityflow

current_path = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_path, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from utility import parse_arguments
import numpy as np
import pandas as pd
import os
import time
import csv

intersection_num=12
MIN_ACTION_TIME=10
yellow_time=5
t_loss_list=[]
x_loss_list=[]
each_reward_list=[]
each_count_list=[]
each_wait_list=[]
each_wait_time_list=[]


average_each_reward_list=[]
average_each_count_list=[]
average_each_wait_list=[]
average_each_wait_time_list=[]

class Cityflow():

    def __init__(self,config):
        self.eng = cityflow.Engine(config)
        a=self.eng.get_lane_vehicle_count()
        self.t=time.strftime("%Y_%m_%d-%H_%M", time.localtime())

        self.phase_log = []

    def step(self, next_phase):
        '''

        '''

        if self.current_phase == next_phase:
            self.current_phase_time += 1
        else:
            self.current_phase = next_phase
            self.current_phase_time = 1


        '''
        phase 
        '''

        self.eng.set_tl_phase(self.intersection_id, self.current_phase)
        self.eng.next_step()
        self.phase_log.append(self.current_phase)




    def reset(self):
        self.eng.reset()
        '''
        pre run 10s
        '''
        # for i in range(10):
        #     self.eng.next_step()
        self.phase_log = []




    def get_state(self,intersection_road):
        lane_counts = self.eng.get_lane_vehicle_count()
        lane_waits = self.eng.get_lane_waiting_vehicle_count()
        for intersection,road in intersection_road.items():
            for phase,lanes in road.items():
                if (phase != 'others') and (phase != 'other_value')and (phase!= 'other_value_'):
                    for lane,state in lanes.items():
                        # a = intersection_road[intersection][road][lane]['count']
                        b = lane_counts.get(lane, 0)
                        c = lane_waits.get(lane, 0)
                        state = {'count': b, 'waitting': c}
                        intersection_road[intersection][phase][lane]=state
        state=intersection_road
        return state,intersection_road

    # def get_each_intersection_state(self,state,ALL_num,all_intersection):
    #
    #     all_count=[]
    #     all_wait=[]
    #
    #     L_each_count=[]
    #     L_each_wait=[]
    #     L_all_state_array=[]
    #
    #     O_each_count=[]
    #     O_each_wait=[]
    #     O_all_state_array=[]
    #
    #     T_each_count=[]
    #     T_each_wait=[]
    #     T_all_state_array=[]
    #
    #     X_each_count=[]
    #     X_each_wait=[]
    #     X_all_state_array=[]
    #
    #     each_count={}
    #     each_wait={}
    #     X_all_state_array = []
    #     state_arrary={}
    #     # for i in range (intersection_num):
    #     for inter, roads in state.items():
    #         each_state = []
    #         if "L" in inter:
    #             for lane,value in roads.items():
    #                 if (lane != 'others') and (lane != 'other_value')and (lane!= 'other_value_'):
    #                     each_state = np.concatenate((each_state, np.array(list(state[inter][lane].values()))), axis=None)
    #                     L_all_state_array = np.concatenate((L_all_state_array, np.array(list(state[inter][lane].values()))), axis=None)
    #                     L_each_wait = np.concatenate((L_each_wait, state[inter][lane]['count']), axis=None)
    #                     L_each_count = np.concatenate((L_each_count, state[inter][lane]['waitting']), axis=None)
    #                 each_count[inter]=int(sum(L_each_count))
    #                 each_wait[inter]=int(sum(L_each_wait))
    #                 state_arrary[inter] = each_state
    #                 all_intersection.L_intersection[inter].state=each_state
    #
    #         if "O" in inter:
    #             for lane,value in roads.items():
    #                 if (lane != 'others') and (lane != 'other_value')and (lane!= 'other_value_'):
    #                     each_state = np.concatenate((each_state, np.array(list(state[inter][lane].values()))), axis=None)
    #                     O_all_state_array = np.concatenate((O_all_state_array, np.array(list(state[inter][lane].values()))), axis=None)
    #                     O_each_wait = np.concatenate((O_each_wait, state[inter][lane]['count']), axis=None)
    #                     O_each_count = np.concatenate((O_each_count, state[inter][lane]['waitting']), axis=None)
    #                 state_arrary[inter] = each_state
    #                 # each_count[inter]=int(sum(O_each_count))
    #                 # each_wait[inter]=int(sum(O_each_wait))
    #         if "T" in inter:
    #             for phase, lanes in roads.items():
    #                 if (phase != 'others') and (phase != 'other_value')and (phase!= 'other_value_'):
    #                     for lane, s in lanes.items():
    #                         each_state= np.concatenate((each_state,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         T_all_state_array=np.concatenate((T_all_state_array,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         T_each_wait=np.concatenate((T_each_wait, state[inter][phase][lane]['count']),axis=None)
    #                         T_each_count=np.concatenate((T_each_count,state[inter][phase][lane]['waitting']),axis=None)
    #             each_count[inter]=int(sum(T_each_count))
    #             each_wait[inter]=int(sum(T_each_wait))
    #
    #             each_state = np.reshape(each_state, [1, 3, 8])
    #             each_state = np.pad(each_state, ((0, 0), (0, 1), (0, 0)), 'constant', constant_values=(0, 0))  # 4*8
    #             state_arrary[inter]=each_state
    #             all_intersection.T_intersection[inter].state = each_state
    #         if "X" in inter:
    #             for phase, lanes in roads.items():
    #                 if (phase != 'others') and (phase != 'other_value')and (phase!= 'other_value_'):
    #                     for lane, s in lanes.items():
    #                         each_state =np.concatenate((each_state,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         X_all_state_array=np.concatenate((X_all_state_array,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         X_each_wait=np.concatenate((X_each_wait, state[inter][phase][lane]['count']),axis=None)
    #                         X_each_count=np.concatenate((X_each_count,state[inter][phase][lane]['waitting']),axis=None)
    #             each_count[inter]=int(sum(X_each_count))
    #             each_wait[inter]=int(sum(X_each_wait))
    #
    #             each_state = np.reshape(each_state, [1, 4, 4])
    #             each_state = np.pad(each_state, ((0, 0), (0, 0), (0, 4)), 'constant', constant_values=(0, 0))  # 4*8
    #             state_arrary[inter] = each_state
    #             all_intersection.X_intersection[inter].state = each_state
    #
    #
    #     return each_count,each_wait,state_arrary
    #
    # def get_each_intersection_state_(self,state,ALL_num,all_intersection):
    #
    #     all_count=[]
    #     all_wait=[]
    #
    #     L_each_count=[]
    #     L_each_wait=[]
    #     L_all_state_array=[]
    #
    #     O_each_count=[]
    #     O_each_wait=[]
    #     O_all_state_array=[]
    #
    #     T_each_count=[]
    #     T_each_wait=[]
    #     T_all_state_array=[]
    #
    #     X_each_count=[]
    #     X_each_wait=[]
    #     X_all_state_array=[]
    #
    #     each_count={}
    #     each_wait={}
    #     X_all_state_array = []
    #     state_arrary={}
    #     # for i in range (intersection_num):
    #     for inter, roads in state.items():
    #         each_state = []
    #         if "L" in inter:
    #             for lane,value in roads.items():
    #                 if (lane != 'others') and (lane != 'other_value')and (lane!= 'other_value_'):
    #                     each_state = np.concatenate((each_state, np.array(list(state[inter][lane].values()))), axis=None)
    #                     L_all_state_array = np.concatenate((L_all_state_array, np.array(list(state[inter][lane].values()))), axis=None)
    #                     L_each_wait = np.concatenate((L_each_wait, state[inter][lane]['count']), axis=None)
    #                     L_each_count = np.concatenate((L_each_count, state[inter][lane]['waitting']), axis=None)
    #                 each_count[inter]=int(sum(L_each_count))
    #                 each_wait[inter]=int(sum(L_each_wait))
    #                 state_arrary[inter] = each_state
    #                 all_intersection.L_intersection[inter].state_=each_state
    #
    #         if "O" in inter:
    #             for lane,value in roads.items():
    #                 if (lane != 'others') and (lane != 'other_value')and (lane!= 'other_value_'):
    #                     each_state = np.concatenate((each_state, np.array(list(state[inter][lane].values()))), axis=None)
    #                     O_all_state_array = np.concatenate((O_all_state_array, np.array(list(state[inter][lane].values()))), axis=None)
    #                     O_each_wait = np.concatenate((O_each_wait, state[inter][lane]['count']), axis=None)
    #                     O_each_count = np.concatenate((O_each_count, state[inter][lane]['waitting']), axis=None)
    #                 state_arrary[inter] = each_state
    #                 # each_count[inter]=int(sum(O_each_count))
    #                 # each_wait[inter]=int(sum(O_each_wait))
    #         if "T" in inter:
    #             for phase, lanes in roads.items():
    #                 if (phase != 'others') and (phase != 'other_value')and (phase!= 'other_value_'):
    #                     for lane, s in lanes.items():
    #                         each_state= np.concatenate((each_state,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         T_all_state_array=np.concatenate((T_all_state_array,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         T_each_wait=np.concatenate((T_each_wait, state[inter][phase][lane]['count']),axis=None)
    #                         T_each_count=np.concatenate((T_each_count,state[inter][phase][lane]['waitting']),axis=None)
    #             each_count[inter]=int(sum(T_each_count))
    #             each_wait[inter]=int(sum(T_each_wait))
    #
    #             each_state = np.reshape(each_state, [1, 3, 8])
    #             each_state = np.pad(each_state, ((0, 0), (0, 1), (0, 0)), 'constant', constant_values=(0, 0))  # 4*8
    #             state_arrary[inter]=each_state
    #             all_intersection.T_intersection[inter].state_ = each_state
    #         if "X" in inter:
    #             for phase, lanes in roads.items():
    #                 if (phase != 'others') and (phase != 'other_value')and (phase!= 'other_value_'):
    #                     for lane, s in lanes.items():
    #                         each_state =np.concatenate((each_state,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         X_all_state_array=np.concatenate((X_all_state_array,np.array(list(state[inter][phase][lane].values()))), axis=None)
    #                         X_each_wait=np.concatenate((X_each_wait, state[inter][phase][lane]['count']),axis=None)
    #                         X_each_count=np.concatenate((X_each_count,state[inter][phase][lane]['waitting']),axis=None)
    #             each_count[inter]=int(sum(X_each_count))
    #             each_wait[inter]=int(sum(X_each_wait))
    #
    #             each_state = np.reshape(each_state, [1, 4, 4])
    #             each_state = np.pad(each_state, ((0, 0), (0, 0), (0, 4)), 'constant', constant_values=(0, 0))  # 4*8
    #             state_arrary[inter] = each_state
    #             all_intersection.X_intersection[inter].state_ = each_state
    #
    #
    #     return each_count,each_wait,state_arrary


    def get_each_intersection_state(self,state,all_inter):

        each_count=[]
        each_wait=[]
        all_state_array=[]
        state_arrary={}

        # for i in range (intersection_num):
        for inter, roads in state.items():
            each_state = []
            for road, lanes in roads.items():
                if road == 'others':
                    continue
                if road == 'other_value':
                    continue
                phase_state=[]
                a=[]

                for lane, s in lanes.items():


                    phase_state=np.concatenate((phase_state,np.array(list(state[inter][road][lane].values()))), axis=None)
                    # each_wait=np.concatenate((each_wait, state[inter][road][lane]['count']),axis=None)
                    # each_count=np.concatenate((each_count,state[inter][road][lane]['waitting']),axis=None)
                if road =='PA' or road =='PC':
                    phase_state=phase_state.reshape(4,2)
                if road =='PB' or road =='PD':
                    phase_state = phase_state.reshape(2, 2)

                phase_state=phase_state.sum(axis=0)
                each_state=np.concatenate((each_state,phase_state),axis=None)
                all_state_array = np.concatenate((all_state_array, phase_state),
                                                 axis=None)
                each_wait =np.concatenate((each_wait , phase_state[0]),
                                                 axis=None)
                each_count =np.concatenate((each_count , phase_state[1]),
                                                 axis=None)

            all_inter.X_intersection[inter].state = each_state.reshape(4,2)
            state_arrary[inter] = each_state
        all_state=all_state_array
        all_state_array = all_state_array.reshape(12, 8)

        all_count=np.sum(each_count.reshape(12,4),axis=1)
        all_wait=np.sum(each_wait.reshape(12,4),axis=1)


        return all_state_array,all_state,all_count,all_wait,state_arrary

    def get_each_intersection_state_(self,state,all_inter,cross_list):

        each_count=[]
        each_wait=[]
        all_state_array=[]
        state_arrary_={}

        # for i in range (intersection_num):
        i=0
        for inter, roads in state.items():
            each_state = []
            for road, lanes in roads.items():
                if road == 'others':
                    continue
                if road == 'other_value':
                    continue
                phase_state=[]
                for lane, s in lanes.items():
                    phase_state=np.concatenate((phase_state,np.array(list(state[inter][road][lane].values()))), axis=None)
                    # each_wait=np.concatenate((each_wait, state[inter][road][lane]['count']),axis=None)
                    # each_count=np.concatenate((each_count,state[inter][road][lane]['waitting']),axis=None)
                if road =='PA' or road =='PC':
                    phase_state=phase_state.reshape(4,2)
                if road =='PB' or road =='PD':
                    phase_state = phase_state.reshape(2, 2)

                phase_state=phase_state.sum(axis=0)
                each_state=np.concatenate((each_state,phase_state),axis=None)
                all_state_array = np.concatenate((all_state_array, phase_state),
                                                 axis=None)
                each_wait =np.concatenate((each_wait , phase_state[0]),
                                                 axis=None)
                each_count =np.concatenate((each_count , phase_state[1]),
                                                 axis=None)
            # a=each_state.reshape(4,2)
            # print('cross{}'.format(i))
            # cross_list[i].state_ = a
            # print( cross_list[i].state_)
            all_inter.X_intersection[inter].state_ = each_state.reshape(4,2)
            state_arrary_[inter] = each_state
            i += 1
        all_state_=all_state_array
        all_state_array_ = all_state_array.reshape(12, 8)

        all_count_=np.sum(each_count.reshape(12,4),axis=1)
        all_wait_=np.sum(each_wait.reshape(12,4),axis=1)


        return all_state_array_,all_state_,all_count_,all_wait_,state_arrary_

    def get_need_change_intersection(self,all_cross_list):
        need_to_change_cross_dict = {}
        for cross in all_cross_list:
            if cross.need_to_change:
                name=cross.name
                need_to_change_cross_dict[name]=int(cross.phase)
        return need_to_change_cross_dict



    def take_action(self,need_to_change_cross_dict,t):
        '''

        :param need_to_change_cross_dict:
        :return:
        '''


        for i in range(MIN_ACTION_TIME):
            use = False if i == 0 else True
            if len(need_to_change_cross_dict)==0:
                self.eng.next_step()
            else:
                self.phase_run(use,need_to_change_cross_dict)
                # print('111')
            t+=1
        return t


    def phase_run(self,use,need_to_change_cross_dict):
        '''
        k:intersection
        p:phase
        USE:是否执行过黄灯
        '''
        if use == False:
            for k, p in need_to_change_cross_dict.items():
                self.eng.set_tl_phase(k, int(p))
            self.eng.next_step()
        else:
            self.eng.next_step()




    def get_reward(self,intersection_road,all_intersection,cross_list):
        '''

        :param intersection_road:
        :param all_intersection:  用来存储到每个路口的字典里
        :return: 每个路口一个reward
        '''

        all_reward={}
        all_reward_list=[]
        all_reward_p_list= []
        i=0
        for inter, roads in intersection_road.items():
            reward = 0
            phase_r = []
            for phase, value in roads.items():
                if (phase != 'others') and (phase != 'other_value') and (phase != 'other_value_'):
                    for lane, s in value.items():
                        lane_waiting_vehicle_count = self.eng.get_lane_waiting_vehicle_count()[lane]
                        reward += -1 * lane_waiting_vehicle_count
                    phase_r.append(reward)
            cross_list[i].reward = reward
            cross_list[i].phase_reward = phase_r
            all_intersection.X_intersection[inter].reward = reward
            all_intersection.X_intersection[inter].phase_reward = phase_r
            all_reward[inter] = reward
            all_reward_list.append(reward)
            all_reward_p_list.append(phase_r)
            i+=1
            # all_reward = np.concatenate((all_reward, reward), axis=None)
            # all_reward = all_reward.reshape(1, 10)
            # all_reward_sum=np.sum(all_reward,axis=1) #每一行相加

        t_time = self.eng.get_average_travel_time()

        return all_reward, t_time, all_reward_list,all_reward_p_list


    def store_to_csv(self,all_count,all_wait,all_reward,wait_time,args):

        '''

        :param state:
        :param all_reward: list each_agent reward
        :return:
        '''



        args.test='test'
        base_reward_dir = getattr(args, 'reward_dir', os.path.join(current_path, 'reward'))
        File_Path = os.path.join(base_reward_dir, '{0}_{1}_{2}'.format(args.scenario, args.test, self.t))
        if not os.path.exists(File_Path):
            os.makedirs(File_Path)

        '''
        1.store reward
        '''

        reward_file_name = os.path.join(File_Path, 'each_reward_file.csv')
        count_file_name = os.path.join(File_Path, 'each_count_file.csv')
        time_file_name = os.path.join(File_Path, 'each_time_file.csv')
        wait_file_name = os.path.join(File_Path, 'each_wait_file.csv')

        # reward_data = np.array(when).reshape(1,-1)
        with open (reward_file_name, mode = 'a' ) as r_file:
            reward_writer = csv.writer(r_file)
            reward_writer.writerow(all_reward)
            r_file.flush()
            os.fsync(r_file.fileno())
        with open (count_file_name, mode = 'a' ) as c_file:
            count_writer = csv.writer(c_file)
            count_writer.writerow(all_count)
            c_file.flush()
            os.fsync(c_file.fileno())
        with open (time_file_name, mode = 'a' ) as t_file:
            time_writer = csv.writer(t_file)
            wait_time = np.array(wait_time).reshape(1,-1)
            time_writer.writerow(wait_time)
            t_file.flush()
            os.fsync(t_file.fileno())
        with open (wait_file_name, mode = 'a' ) as w_file:
            wait_writer = csv.writer(w_file)
            wait_writer.writerow(all_wait)
            w_file.flush()
            os.fsync(w_file.fileno())
        return File_Path
        # each_reward_list.append(all_reward)
        # each_count_list.append(all_count)
        # each_wait_list.append(all_wait)
        # each_wait_time_list.append(wait_time)

        # if len(each_reward_list) % 360 == 0:
            # average_reward=np.average(each_reward_list)
            # average_each_reward_list.append(average_reward)

        # each_reward_file=pd.DataFrame(each_reward_list)
        # each_reward_file.to_csv('{0}{1}'.format(File_Path,'each_reward_file.csv'))

        '''
        2.store count 
        '''
        # average_count=np.average(each_count_list)
        # average_each_count_list.append(average_count)
        # each_count_file=pd.DataFrame(each_count_list)
        # each_count_file.to_csv('{0}{1}'.format(File_Path,'each_count_file.csv'))
        '''
        2.store waiting
        '''
        # average_wait=np.average(each_wait_list)
        # average_each_wait_list.append(average_wait)
        # each_wait_file=pd.DataFrame(each_wait_list)
        # each_wait_file.to_csv('{0}{1}'.format(File_Path, 'each_wait_file.csv'))

        '''
        time
        '''
        # average_wait_time=np.average(each_wait_time_list)
        # average_each_wait_time_list.append(average_wait_time)

        # each_time_file=pd.DataFrame(each_wait_time_list)
        # each_time_file.to_csv('{0}{1}'.format(File_Path, 'each_time_file.csv'))


        # return File_Path




    def store_loss(self,t_loss,x_loss,args):

        '''

        :param state:
        :param all_reward: list each_agent reward
        :return:
        '''



        File_Path ='reward/{0}_{1}/'.format(args.scenario,self.t)  # 获取到当前文件的目录，并检查是否有report文件夹，如果不存在则自动新建report文件
        # File_Path = 'reward/{0}/'.format(args.scenario)
        if not os.path.exists(File_Path):
            os.makedirs(File_Path)

        '''
        1.store loss
        '''
        t_loss_list.append(t_loss)
        t_loss_file=pd.DataFrame(t_loss_list)
        t_loss_file.to_csv('{0}{1}'.format(File_Path,'t_loss.csv'))

        x_loss_list.append(x_loss)
        x_loss_file=pd.DataFrame(x_loss_list)
        x_loss_file.to_csv('{0}{1}'.format(File_Path,'x_loss.csv'))




















#
# for i in range (100):
#     eng.next_step()
#     i+=1
