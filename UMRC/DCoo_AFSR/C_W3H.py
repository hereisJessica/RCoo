import copy

import tensorflow as tf
import numpy as np
from fastdtw import fastdtw
import pandas as pd
import os
import csv
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

from torch.nn import Parameter

'''
conform c time

input: o_i
process: sigmoid

'''
when_data=[]
whom_data=[]

class C_W3H():
    def __init__(self,args,env,loc_matrtix):
        self.args=args
        self.env=env
        self.whom_list=[[] for _ in range(self.args.cross_num)]

        self.nei_martix, self.one_hop_martix = self.get_nei_matrix(loc_matrtix)
        self.two_martix, self.two_hop_martix = self.get_two_hop_martix(self.nei_martix)

    def per_run(self, intersection_road,all_intersection, t):
        '''
        为了获取到obs t-1
        :param env:
        :param t:
        :return:  t-1时刻的obs
        '''
        if t <= self.args.pre_run_ep:

            '''only record min_act_time at last time'''
            for i in range(self.args.MIN_ACTION_TIME):
                t += 1
                self.env.eng.next_step()
        past_state, intersection_road = self.env.get_state(intersection_road)
        each_intersection_init_state, all_state_init, _, _, s_array = self.env.get_each_intersection_state(past_state,all_intersection)  # 9*24  #9*24

        return t, each_intersection_init_state

    def nor_min_max(self,X):
        X_MIN = np.min(X)
        X_Max = np.max(X)
        mm = (  X_Max - X_MIN if X_Max - X_MIN != 0 else 1e-9 )
        X_nor = [(x - X_MIN) / mm for x in X]
        return X_nor

    def C_When_fastdtw(self,o_t_t):
        '''
        :param o_t_t: 2*N*state_dim
        :return:
        '''
        try:
            from fastdtw import fastdtw as _fastdtw
        except Exception as exc:
            raise ImportError("fastdtw is required for C_When_fastdtw") from exc
        obs_t=o_t_t[0]
        obs=o_t_t[1]
        all_inter=len(o_t_t[1])
        each_when_flag=[False] * all_inter
        for i in range (all_inter):
            nor_obs_t=self.nor_min_max(obs_t[i])
            nor_obs=self.nor_min_max(obs[i])
            dis_m, path_m = _fastdtw(nor_obs_t,nor_obs)
            if dis_m > 1-dis_m:
                c_when_flag = 1
            else:
                c_when_flag = 0
            each_when_flag[i]=c_when_flag
        return each_when_flag

    def get_nei_matrix(self, loc_martix):
        '''1. get distance'''

        num_rows, num_cols = loc_martix.shape
        diff = loc_martix[:, np.newaxis, :] - loc_martix[np.newaxis, :, :]#距离

        '''因为x,y距离不相等,分别获取其最小值'''
        diff_x=np.abs(diff[:,:,0])
        diff_y=np.abs(diff[:,:,1])
        min_x=np.min(diff_x[diff_x!=0])
        min_y = np.min(diff_y[diff_y != 0])

        min_z= np.sqrt(min_x**2+min_y**2)
        dis = np.sqrt(np.sum(np.square(diff), axis=-1))  # 获取欧式距离
        nei_martix_no_incline= np.zeros_like(dis)
        nei_martix_no_incline[(dis==min_z)]=1


        '''获取每个矩阵中X,Y分别对应的最小值'''
        nei_matrix_x = np.zeros((num_rows,num_rows))
        nei_matrix_y = np.zeros((num_rows, num_rows))
        nei_matrix_x[(diff_x >=0)&(diff_x <= min_x)]=1
        nei_matrix_y[(diff_y >=0)&(diff_y <= min_y)]=1

        '''取x 和 y的交集,确定最终one-hop对象'''
        nei_matrix= np.where(np.logical_and(nei_matrix_x , nei_matrix_y),1,0)
        no_incline_nei_martix=np.where(nei_matrix == nei_martix_no_incline,0,nei_matrix)

        real_nei_matrix=np.triu(no_incline_nei_martix)
        return no_incline_nei_martix,real_nei_matrix

    def get_two_hop_martix(self,nei_martix):

        # upper_nei_martix=np.tril(nei_martix)
        two_hop_martix = np.zeros_like(nei_martix)
        np.fill_diagonal(nei_martix,0)

        num_rows, num_cols=nei_martix.shape #12,12
        # nei_index_list=[]

        for row in range(num_rows):
            each_nei=np.where(nei_martix[row,:]==1)[0]
            now_array=np.zeros((len(each_nei),num_cols))
            i=0
            for each in each_nei:
                past= nei_martix[row,:]
                need= nei_martix[each,:]
                now=past|need
                now_array[i]=now
                i+=1
            two_hop_martix[row,:]=np.any(now_array,axis=0)
            # nei_index_list.append(each_nei)
        real_two_hop_martix=np.triu(two_hop_martix)


        return two_hop_martix,real_two_hop_martix


    def process_comm_list(self,whom_list,loc_matrtix):

        '''1. get nei martix'''
        comm_nei=np.zeros((len(whom_list),len(whom_list)))

        one_hop_martix = copy.deepcopy(self.one_hop_martix)
        two_hop_martix = copy.deepcopy(self.two_hop_martix)

        for index,label in enumerate(whom_list):
            if label == 1: #one-hop, need nei obs
                comm_nei[index,:] = one_hop_martix[index,:]
            elif label == 2: # two-hop, need nei_nei_obs
                comm_nei[index, :] = two_hop_martix[index, :]
        np.fill_diagonal(comm_nei,0)
        return comm_nei

    def get_comm_what(self,state,comm_when_whom):
        if not hasattr(state, "shape"):
            state = np.array(state)
        agent_num,state_size=state.shape
        comm_what=np.zeros((agent_num,agent_num,state_size))

        if comm_when_whom is None:
            return state
        else:
            for index,each_comm in enumerate(comm_when_whom):
                if np.sum(each_comm) !=0 :
                    c=np.array(each_comm).reshape(-1,1)
                    s=state.astype(np.int64)
                    comm_what[index,:]= c * s

        # print('shape comm_what',comm_what.shape)
        return comm_what

    def store_w3h_info(self,when,whom,when_and_whom,t,store_file_path):
        '''

        :param when: 1*n, 0-1 list
        :param whom: n*n, 0-1 matrix
        :param when_and_whom: n*n 0-1 matrix
        :param store_file_path: reward file path
        :return:
        '''

        nums,_=when.shape

        '''创建'''
        W3H_File_Path=os.path.join(store_file_path, 'w3h')
        if not os.path.exists(W3H_File_Path):
            os.makedirs(W3H_File_Path)
        ''''''
        when_file_name = os.path.join(W3H_File_Path, 'when.csv')

        when_data = np.array(when).reshape(1,-1)
        with open (when_file_name, mode = 'a' ) as file:
            when_writer = csv.writer(file)
            when_writer.writerow(when_data[0])


        # when_data.append(when[0])
        # each_when=pd.DataFrame(when_data)
        # each_when.to_csv('{0}{1}'.format(W3H_File_Path,'/when.csv'))

        for i in range(nums):
            file_name='inter_'+str(i)+'_Whom.csv'
            each_whom = whom[i]
            each_whom_file_time = W3H_File_Path + '/'+file_name

            with open(each_whom_file_time, mode = 'a', newline='') as each_whom_file:
                each_whom_writer = csv.writer(each_whom_file)
                each_whom_writer.writerow(each_whom)


            # self.whom_list[i].append(each_whom)
            # each_whom=pd.DataFrame(self.whom_list[i])#n*1
            # each_whom.to_csv('{0}{1}{2}'.format(W3H_File_Path,'/',file_name))

def xavier_init(layer):
    torch.nn.init.xavier_uniform_(layer.weight)
    torch.nn.init.constant_(layer.bias, 0)
    return layer

class AttentionLayer(torch.nn.Module):
    def __init__(self, inputs):
        super(AttentionLayer, self).__init__()

        inputs_shape_list=inputs
        '''不考虑bt'''

        inputs_shape = inputs_shape_list[:1] +[inputs_shape_list[2]]+[inputs_shape_list[2]] #12*8
        self.init_w_s_m = tf.keras.initializers.glorot_uniform()

        # self.Q = xavier_init(nn.Linear(self.in_dim, weight_dim))
        # self.K = xavier_init(nn.Linear(self.in_dim, weight_dim))
        # self.V = xavier_init(nn.Linear(self.in_dim, weight_dim))

        self.w_q = init.xavier_uniform_(torch.empty(inputs_shape))
        self.w_k = init.xavier_uniform_(torch.empty(inputs_shape))
        self.w_v = init.xavier_uniform_(torch.empty(inputs_shape))

        self.w_q.requires_grad = True  # 设置为可训练
        self.w_k.requires_grad = True  # 设置为可训练
        self.w_v.requires_grad = True  # 设置为可训练
        # self.feature_dim = weight_dim

    def forward(self, inputs):
        '''

        '''

        inputs = torch.tensor(inputs,dtype=torch.float32)
        q = torch.matmul(inputs, self.w_q)
        k = torch.matmul(inputs, self.w_k)
        v = torch.matmul(inputs, self.w_v)
        q=q[0]
        k=k[0]
        v=v[0]
        dim_k = k.shape[-1]
        # z = softmax(Q,K)*V
        attention_score=torch.bmm(q, k.permute(0, 2, 1)/dim_k)
        attention_weight =F.softmax(attention_score)

        attention_output = torch.bmm(attention_weight, v)
        attention_outputs=F.relu(attention_output)

        final_comm=torch.sum(attention_outputs, dim=1)  # 12*1
        # print(final_comm)

        return final_comm.tolist()


# class attention_layer(tf.keras.layers.Layer):
#     def __init__(self,inputs):
#         super(attention_layer, self).__init__()
#         inputs_shape_list=inputs.shape.as_list()
#         '''不考虑bt'''
#
#         # inputs_shape = inputs_shape_list[:1] +[inputs_shape_list[2]]+[inputs_shape_list[2]] #12*8*1
#         # self.init_w_s_m = tf.keras.initializers.glorot_uniform()
#         # self.w_q = tf.get_variable('w_q', inputs_shape, initializer=self.init_w_s_m, trainable=True)
#         # self.w_v = tf.get_variable('w_v', inputs_shape, initializer=self.init_w_s_m, trainable=True)
#         # self.w_k = tf.get_variable('w_k', inputs_shape, initializer=self.init_w_s_m, trainable=True)
#
#
#         '''考虑bt'''
#
#         inputs_shape =inputs_shape_list[1:2] +[inputs_shape_list[3]]+[inputs_shape_list[3]] #None,12*8*1
#         self.init_w_s_m = tf.keras.initializers.glorot_uniform()
#         self.w_q = tf.get_variable('w_q', inputs_shape, initializer=self.init_w_s_m, trainable=True)
#         self.w_v = tf.get_variable('w_v', inputs_shape, initializer=self.init_w_s_m, trainable=True)
#         self.w_k = tf.get_variable('w_k', inputs_shape, initializer=self.init_w_s_m, trainable=True)
#
#
#
#
#     def call(self, inputs, **kwargs):
#
#         '''
#         input size num*num*state_size
#         output size num*1
#         '''
#
#         q = tf.matmul(inputs, self.w_q)
#         k = tf.matmul(inputs, self.w_k)
#         v = tf.matmul(inputs, self.w_v)
#         dim_k=k.shape.as_list()[1]
#         # z = softmax(Q,K)*V
#         attention_score=tf.matmul(q,k/(dim_k**(1/2)),transpose_b=True)
#         attention_weight = tf.nn.softmax(attention_score)
#
#         attention_output = tf.matmul(attention_weight, v)
#         attention_outputs=tf.nn.relu(attention_output)
#
#         final_comm = tf.reduce_sum(attention_outputs, axis=1)  # 12*1
#
#         return final_comm
#



class C_Who_control_net(torch.nn.Module):
    def __init__(self, dim_in, h_obs, args):
        super(C_Who_control_net, self).__init__()

        self.rnn_units = 32

        # self.bidirectional_lstm = nn.GRU(8, rnn_units, batch_first=True)
        self.GRU=nn.GRU(dim_in, self.rnn_units)
        # Define fully connected layers
        self.fc1 = nn.Linear( 32,2* self.rnn_units) #前后两个方向
        self.fc2 = nn.Linear(2* self.rnn_units, 2)


    def forward(self, inputs,h_obs_):

        if h_obs_ is None:
            h_obs_ =np.zeros([1,1,self.rnn_units])
        h_obs_=torch.tensor(h_obs_,dtype=torch.float32)
        inputs=torch.tensor(inputs,dtype=torch.float32)
        expand_input = torch.unsqueeze(inputs, dim=0)
        # expand_input_2 = torch.cat([expand_input, expand_input], dim=2)

        # who_BidGRU, _ = self.bidirectional_lstm(expand_input)
        who_GRU, h_obs = self.GRU(expand_input,h_obs_)
        n, m, k = who_GRU.shape
        whom = who_GRU.view(-1, m * k)
        fc1_out = F.relu(self.fc1(whom))
        outputs = F.softmax(self.fc2(fc1_out), dim=1)

        return outputs,h_obs




class actor_net(nn.Module):
    def __init__(self,phase_state,phase_num,seed,args):
        super(actor_net,self).__init__()
        self.phase_state=phase_state
        self.n_l1 = 16
        self.args=args
        self.seed=seed
        torch.manual_seed(self.seed)

        self.hyper_network=HyperNetwork(phase_num, self.n_l1,phase_state)
        init_tensor=torch.empty(self.n_l1,phase_num)
        init_w_s=torch.nn.init.uniform_(init_tensor,a=self.args.weight_min,b=self.args.weight_max)
        self.w_s_act = self.hyper_network(init_w_s)  # 输出size为[self.phase_state, n_l1]
        init_w_s_=torch.nn.init.uniform_(init_tensor,a=self.args.weight_other_min,b=self.args.weight_other_max)
        self.w_other_s_act = self.hyper_network(init_w_s_)

        self.w_s_act=self.w_s_act.permute(1, 0)

        self.w_other_s_act=self.w_other_s_act.permute(1, 0)

        self.dense_layer=nn.Linear(self.n_l1*2,1)
        init.uniform_(self.dense_layer.weight, a=0.1, b=1)

    def forward(self,state,other_state):

        state=torch.tensor(state,dtype=torch.float32)
        other_state=torch.tensor(other_state,dtype=torch.float32)

        s = torch.matmul(state, self.w_s_act)
        each_other_state = torch.matmul(other_state, self.w_other_s_act)
        s = torch.cat([s, each_other_state], dim=2)
        a = F.relu(self.dense_layer(s))  # 使用 PyTorch 中的 relu 激活函数
        return a

    def to_device(self, device):
        self.to(device)

class HyperNetwork(nn.Module):
    def __init__(self, input_size, hidden_dim, output_size):
        super(HyperNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_size)
        init.uniform_(self.fc3.weight, a=0.1, b=1)
        self.relu = nn.ReLU()


    def forward(self, feature):
        x = self.fc1(feature)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.relu(x)
        return x



class CriticNetwork(nn.Module):
    def __init__(self,args):
        super(CriticNetwork, self).__init__()
        self.args=args
        self.w_o_min = self.args.weight_other_min
        self.w_o_max = self.args.weight_other_max
        self.o_b = self.args.other_biase
        self.net_min = self.args.weight_min
        self.net_max = self.args.weight_max

        # 初始化权重和偏置
        init_w_s_o = torch.nn.init.normal_(torch.Tensor(2, 4), mean=0, std=1)
        init_b_s_o = torch.Tensor(4, 1).fill_(self.args.other_biase)

        self.w1_s_o = nn.Parameter(init_w_s_o)
        self.b1_o = nn.Parameter(init_b_s_o)

    def forward(self, state, action_input, other_state):
        state=torch.tensor(state,dtype=torch.float32)
        action_input=torch.tensor(action_input,dtype=torch.float32)
        other_state=torch.tensor(other_state,dtype=torch.float32)

        s_other = F.relu(torch.matmul(other_state, self.w1_s_o) + self.b1_o)
        state_action = torch.cat([state, action_input, s_other], dim=2)
        critic_input_1 = nn.Linear(state_action.size(-1), 200)(state_action)
        critic_input_2 = torch.relu(critic_input_1)

        q = nn.Linear(200, 1)(critic_input_2)
        q = F.relu(q)

        return q
