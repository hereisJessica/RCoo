import numpy as np

class each_agent(object):
    def __init__(self,intersection_id):
        self.intersection=intersection_id
        self.L_intersection={}
        self.T_intersection={}
        self.X_intersection={}
        self.O_intersection={}

        for id in (intersection_id):
            self.X_intersection[id] = cross(id)
            # if 'L' in id:
            #     self.L_intersection[id]=cross(id)
            # if 'T' in id:
            #     self.T_intersection[id]=cross(id)
            # if 'X' in id:
            #     self.X_intersection[id]=cross(id)
            # if 'O' in id:
            #     self.O_intersection[id]=cross(id)


        self.state_up=False
        self.pause=False
        self.begin=False
        self.pointer=0
        self.phase_num=None
        self.other_state = []
        self.other_state_=[]
        self.all_inter=[self.T_intersection,self.X_intersection]
    # def list_all_member(self):
    #     for name,value in vars(self.all_inter).items():
    #         a=value
    #     return a

    def get_other_state(self,past_state,state_array):

        '''
        1.获得每个路口的other
        2.[L,T，X]

        '''
        other_all=[0,0,0]
        for inter,value in past_state.items():
            each_other={}
            a = 0
            b = 0
            c = 0
            # if 'T' in inter:
            #     for other in value['others']:
            #         if 'L' in other:
            #             a+=(np.sum(state_array[other]))
            #             other_all[0]=a
            #         if 'T' in other:
            #             b+=(np.sum(state_array[other]))
            #             other_all[1]=b
            #         if 'X' in other:
            #             c+=(np.sum(state_array[other]))
            #             other_all[2]=c
            #     # each_other[other] = other_all
            #     value['other_value']=other_all
            #     self.T_intersection[inter].other_state = other_all

            # if 'X' in inter:
            for other in value['others']:
                if 'L' in other:
                    a+=(np.sum(state_array[other]))
                    other_all[0]=a
                if 'T' in other:
                    b+=(np.sum(state_array[other]))
                    other_all[1]=b
                if 'X' in other:
                    c+=(np.sum(state_array[other]))
                    other_all[2]=c
            # each_other[other] = other_all
            value['other_value']=other_all
            self.X_intersection[inter].other_state = other_all

        return past_state

    def get_other_state_(self,next_state,state_array):

        '''
        1.获得每个路口的other
        2.[L,T，X]

        '''
        other_all=[0,0,0]
        for inter,value in next_state.items():
            each_other={}
            a = 0
            b = 0
            c = 0
            i=0
        #     if 'T' in inter:
        #         for other in value['others']:
        #             if 'L' in other:
        #                 a+=(np.sum(state_array[other],axis=0))
        #                 other_all[0]=a
        #             if 'T' in other:
        #                 b+=(np.sum(state_array[other],axis=0))
        #                 other_all[1]=b
        #             if 'X' in other:
        #                 c+=(np.sum(state_array[other],axis=0))
        #                 other_all[2]=c
        #         # each_other[other] = other_all
        #         value['other_value_']=other_all
        #         self.T_intersection[inter].other_state_ = other_all

            for other in value['others']:
                # if 'L' in other:
                #     a+=(np.sum(state_array[other],axis=0))
                #     other_all[0]=a
                # if 'T' in other:
                #     b+=(np.sum(state_array[other],axis=0))
                #     other_all[1]=b
                # if 'X' in other:
                i+=1
                c+=(np.sum(state_array[other],axis=0))
            other_all[2]=c/i
            # each_other[other] = other_all
            value['other_value']=other_all
            self.X_intersection[inter].other_state_ = other_all


        return next_state

    def get_other_action(self,intersection_road,action):

        '''
        1.获得每个路口的other
        2.

        '''
        action=action[0]
        for inter,value in self.T_intersection.items():
            other_T_action=[]
            for other in intersection_road[inter]['others']:
                other_T_action.append(int(action[other]))
            self.T_intersection[inter].other_action=other_T_action
        for inter,value in self.X_intersection.items():
            other_X_action=[]
            for other in intersection_road[inter]['others']:
                if "O" in other:
                    other_X_action.append(0)
                else:
                    other_X_action.append(int(action[other]))
            self.X_intersection[inter].other_action=other_X_action

    def s_norm(self,name,state):
        if 'X' in name:
            '''
            state nomorlize
            '''
            each_state = np.reshape(state[name], [1, 3, 8])
            each_state = np.pad(each_state, ((0, 0), (0, 1), (0, 0)), 'constant', constant_values=(0, 0))  # 4*8






class cross(object):
    def __init__(self,name):
        self.name=name
        self.done=False

        #放网络里用的state
        self.state=None
        self.state_=None

        self.state_dict=None

        self.state_next=None

        self.reward=None
        self.phase_reward=[]

        self.action=None

        #存储其他agent的actin
        self.other_action=[]
        #存储其他agent的rewardc1_o_r
        self.other_reward=None
        #存储标记
        self.store=False
        self.loss_store=[]
        self.train=False
        self.pointer=0
        self.phase_pointer=0
        self.action=None
        self.phase=None
        self.action_p=None
        self.need_to_change=False
        self.action_store=[]
        self.phase_store=[]
        self.other_state = []
        self.other_state_=[]



        #cross1_action_p,cross1_other_action_input,c1_o_r


