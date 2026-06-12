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
import ollama
from difflib import get_close_matches
import time
import re
from torch.nn import Parameter
import logging

'''
conform c time

input: o_i
process: sigmoid

'''
when_data=[]
whom_data=[]


# 精简且高效的解析正则：抓 [id] :或= 值；值支持科学计数，值后可带少量“尾巴”
_FAST_ID_VAL_PATTERN = re.compile(
    r'\[([^\]]+)\]\s*[:=]\s*'  # [id] : 或 =
    r'(?:\[*\s*)?'  # 可选左 [
    r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)',  # 数值
    flags=re.MULTILINE
)

ROBUST_ID_VAL_PATTERN = re.compile(
    r'\[([^\]]+)\]\s*[:=]\s*'
    r'(?:\[*\s*)?'
    r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
    r'(?:[^\]\n]*)'
    r'\]*',
    flags=re.MULTILINE
)






class C_W3H():
    def __init__(self,args,env,loc_matrtix,START_TIME,obs_dim=8):
        self.args=args
        self.env=env
        self.whom_list=[[] for _ in range(self.args.cross_num)]

        self.nei_martix, self.one_hop_martix = self.get_nei_matrix(loc_matrtix)
        self.two_martix, self.two_hop_martix = self.get_two_hop_martix(self.nei_martix)

        self.comm_info_model = MARLAttention()
        self.intersection_id = self.args.intersection_id


        self.prompt_init = True

        self.current_path = os.path.dirname(os.path.abspath(__file__))
        self.prompt_dir = '{}/Logs/{}{}'.format(self.current_path,'llms_',START_TIME)
        self.quality_score_model = QualityAwareScoringNetwork(obs_dim)
        self.coop_weight_records =[]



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


    
    
    def store_coo_info(self,store_file_path,data,noiselabel,epsilon,all_inter,noise_type,nei_inter_index,all_comm_att_weight,all_comm_score,all_final_weight):


        
        coo_file_path = os.path.join(store_file_path, "Coo")
        os.makedirs(coo_file_path, exist_ok=True)

        num_intersections = len(all_inter)
        noise_type = np.asarray(noise_type, dtype=np.float32)

        if noise_type.shape[0] != num_intersections:
            raise ValueError(
                f"noise_type shape {noise_type.shape} does not match "
                f"num_intersections {num_intersections}."
            )

        if not (
            len(nei_inter_index) == len(all_comm_att_weight) ==
            len(all_comm_score) == len(all_final_weight) ==
            num_intersections
        ):
            raise ValueError(
                "Input list lengths must match num_intersections. "
                f"num_intersections={num_intersections}, "
                f"len(nei_inter_index)={len(nei_inter_index)}, "
                f"len(all_comm_att_weight)={len(all_comm_att_weight)}, "
                f"len(all_comm_score)={len(all_comm_score)}, "
                f"len(all_final_weight)={len(all_final_weight)}"
            )

        header = [
            "epsilon",
            "current_intersection",
            "current_index",
            "current_noise_code",
            "current_noise_label",
            "neighbor_index",
            "neighbor_intersection",
            "neighbor_noise_code",
            "neighbor_noise_label",
            "att_weight",
            "quality_score",
            "final_weight",
        ]

        for inter_idx, inter_id in enumerate(all_inter):

            current_noise_code = noise_type[inter_idx]
            current_noise_label = noise_code_to_label(current_noise_code)

            neighbor_indices = list(nei_inter_index[inter_idx])

            att_weights = to_numpy_1d(all_comm_att_weight[inter_idx])
            quality_scores = to_numpy_1d(all_comm_score[inter_idx])
            final_weights = to_numpy_1d(all_final_weight[inter_idx])

            num_neighbors = len(neighbor_indices)

            if len(att_weights) != num_neighbors:
                raise ValueError(
                    f"[{inter_id}] att_weights length {len(att_weights)} "
                    f"does not match num_neighbors {num_neighbors}."
                )

            if len(quality_scores) != num_neighbors:
                raise ValueError(
                    f"[{inter_id}] quality_scores length {len(quality_scores)} "
                    f"does not match num_neighbors {num_neighbors}."
                )

            if len(final_weights) != num_neighbors:
                raise ValueError(
                    f"[{inter_id}] final_weights length {len(final_weights)} "
                    f"does not match num_neighbors {num_neighbors}."
                )

            file_name = f"{safe_filename(inter_id)}_{data}_{noiselabel}.csv"
            file_path = os.path.join(coo_file_path, file_name)

            file_exists = os.path.exists(file_path)

            with open(file_path, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)

                if not file_exists:
                    writer.writerow(header)

                for k, neighbor_idx in enumerate(neighbor_indices):
                    neighbor_idx = int(neighbor_idx)

                    if neighbor_idx < 0 or neighbor_idx >= num_intersections:
                        raise ValueError(
                            f"[{inter_id}] Invalid neighbor_idx {neighbor_idx}. "
                            f"Valid range is [0, {num_intersections - 1}]."
                        )

                    neighbor_inter = all_inter[neighbor_idx]
                    neighbor_noise_code = noise_type[neighbor_idx]
                    neighbor_noise_label = noise_code_to_label(neighbor_noise_code)

                    writer.writerow([
                        int(epsilon),
                        inter_id,
                        int(inter_idx),
                        noise_code_to_str(current_noise_code),
                        current_noise_label,
                        int(neighbor_idx),
                        neighbor_inter,
                        noise_code_to_str(neighbor_noise_code),
                        neighbor_noise_label,
                        float(att_weights[k]),
                        float(quality_scores[k]),
                        float(final_weights[k]),
                    ])
            
    

    
    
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
        # when_file_name = os.path.join(W3H_File_Path, 'when.csv')

        # when_data = np.array(when).reshape(1,-1)
        # with open (when_file_name, mode = 'a' ) as file:
        #     when_writer = csv.writer(file)
        #     when_writer.writerow(when_data[0])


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







    def get_comm_what_noise(self, all_state, comm_whom, noise_martix):

         '''get each agent joint observation'''
         all_comm_info = []
         all_comm_att_weight = []
         '''Step 1 get each agent local observation  and neri observation'''
         agent_num, state_size = all_state.shape


         all_volum = np.sum(all_state[:, 1::2])


         all_comm_what=[]
         all_comm_att_weight=[]
         all_comm_score=[]
         all_final_weight=[]
         all_nei_index=[]
         for ag in range(agent_num):
            local_obs = all_state[ag].reshape(1,-1)
            local_noise_encoding = noise_martix[ag]

            nei_index_list = comm_whom[ag].reshape(-1, 1)
            self_nei_index = np.nonzero(nei_index_list)[0]
            self_nei_obs = all_state[self_nei_index]
            nei_noise_encoding = noise_martix[self_nei_index]

            all_nei_index.append(self_nei_index)

            '''attention'''
            att_comm_info, comm_att_weight = self.comm_info_model(local_obs, self_nei_obs)
            comm_att_weight = comm_att_weight.detach().numpy()

            all_comm_att_weight.append(comm_att_weight)
            '''score '''

            quality_scores = self.quality_score_model(local_obs,self_nei_obs,local_noise_encoding,nei_noise_encoding,comm_att_weight)
            all_comm_score.append(quality_scores)
            
            coo_weight = self.fuse_attention_and_quality(comm_att_weight, quality_scores)
            coo_weight=coo_weight.detach().numpy()

            all_final_weight.append(coo_weight)

            # 转为 float 数组
            comm_weight = np.array(coo_weight, dtype=float)
            comm_what = np.average(self_nei_obs * comm_weight, axis=0)


            all_comm_what.append(comm_what)

         return all_comm_what,all_comm_att_weight,all_comm_score,all_final_weight,all_nei_index


    def fuse_attention_and_quality(self, att_logits, quality_scores, gamma=1.0, eps=1e-6):
        """
        att_logits: [num_neighbors]
        quality_scores: [num_neighbors], values in [0, 1]
        """
        att_logits=torch.as_tensor(att_logits,dtype=torch.float32).reshape(-1,1)
        gated_logits = att_logits + gamma * torch.log(quality_scores + eps)
        weights = F.softmax(gated_logits, dim=0)

        return weights
    
def xavier_init(layer):
    torch.nn.init.xavier_uniform_(layer.weight)
    torch.nn.init.constant_(layer.bias, 0)
    return layer




class MARLAttention(nn.Module):

    def __init__(self, d_model=8, d_k=8, d_v=8, fuse_dim=16):
        super().__init__()

        self.attention = AttentionLayer(d_model, d_k, d_v)

        self.fuse_layer = nn.Sequential(

            nn.Linear(d_model + d_v, fuse_dim),

            nn.ReLU(),

            nn.Linear(fuse_dim, d_model)

        )


    def forward(self, self_obs, neighbors_obs):
        # 投影

        self_obs_tensor = self.to_float_tensor(self_obs)  # 或者不传 device
        neighbors_obs_tensor = self.to_float_tensor(neighbors_obs)

        # self_obs_tensor = torch.from_numpy(self_obs).float()
        # neighbors_obs_tensor = torch.from_numpy(neighbors_obs).float()
        context , attn_weights = self.attention(self_obs_tensor, neighbors_obs_tensor)

        # 计算注意力
        # scores = self.scaled_dot_product(Q, K, V)
        # attention_weights = torch.softmax(scores, dim=-1)
        # context = torch.matmul(attention_weights, V)

        # # 融合当前观测与上下文
        # fused = torch.cat([self_obs, context], dim=-1)  # (1, 8+8)
        # output = self.fuse_layer(fused)  # (1, 8)

        return context, attn_weights

    def scaled_dot_product(self,Q, K, V):
        scores = torch.matmul(Q, K.T)  # (1, n)

        scores = scores / (Q.shape[-1] ** 0.5)  # 缩放

        return scores

    def to_float_tensor(self,x, device=None):
        if isinstance(x, torch.Tensor):
            t = x
        elif isinstance(x, np.ndarray):
            t = torch.from_numpy(x)
        else:
            # 其它类型（list 等）统统丢给 as_tensor
            t = torch.as_tensor(x)

        t = t.float()
        if device is not None:
            t = t.to(device)
        return t

    def forward_Att_LLM(self, self_obs, neighbors_obs, llm_weight):
        # 投影

        Q, K, V = self.attention(self_obs, neighbors_obs)

        # 计算注意力

        scores = self.scaled_dot_product(Q, K, V)

        attention_weights = torch.softmax(scores, dim=-1)
        comm_weight = (attention_weights + llm_weight) / 2 # llm weight 和 att weight 均值
        context = torch.matmul(comm_weight, V)

        # # 融合当前观测与上下文
        # fused = torch.cat([self_obs, context], dim=-1)  # (1, 8+8)
        # output = self.fuse_layer(fused)  # (1, 8)

        return context



class AttentionLayer(nn.Module):

    def __init__(self, d_model=8, d_k=8, d_v=8):
        super().__init__()

        self.W_q = nn.Linear(d_model, d_k)  # 查询投影

        self.W_k = nn.Linear(d_model, d_k)  # 键投影

        self.W_v = nn.Linear(d_model, d_v)  # 值投影

    def forward(self, self_obs, neighbors_obs):
        # self_obs: (1, 8), neighbors_obs: (n, 8)

        Q = self.W_q(self_obs)  # (1, d_k)

        K = self.W_k(neighbors_obs)  # (n, d_k)

        V = self.W_v(neighbors_obs)  # (n, d_v)

        atten_scores = torch.matmul(Q, K.T) / (K.shape[-1] ** 0.5)  # (1, n)
        atten_weights = F.softmax(atten_scores, dim=-1)              # (1, n)
        output = torch.matmul(atten_weights, V)

        return output, atten_weights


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






    '''**************QualityAwareConsistencyScoringNetwork***************************'''



'''[0428] MARL Quality-aware Cooperation Scorer'''

class QualityAwareScoringNetwork(nn.Module):
    def __init__(self, obs_dim, hidden_dim=64):
        super(QualityAwareScoringNetwork, self).__init__()

        # input:
        # s_i, s_j, |s_i-s_j|, s_i*s_j => 4 * obs_dim
        # e_i, e_j => 2 * 3
        # attention score => 1
        input_dim = 4 * obs_dim + 6 + 1

        self.scorer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, s_i, s_j, e_i, e_j, att_score):
        """
        s_i: [B, obs_dim]
        s_j: [B, obs_dim]
        e_i: [B, 3]
        e_j: [B, 3]
        att_score: [B, 1]
        """





        k=s_j.shape[0]
        # s_i = np
        s_i =torch.tensor(s_i,dtype=torch.float32).expand(k,-1)
        s_j =torch.tensor(s_j,dtype=torch.float32)

        e_i =torch.tensor(e_i,dtype=torch.float32).expand(k,-1)
        e_j =torch.tensor(e_j,dtype=torch.float32)

        att_score =torch.tensor(att_score,dtype=torch.float32).transpose(0,1)





        diff = torch.abs(s_i - s_j)
        prod = s_i * s_j

        z = torch.cat([s_i, s_j, diff, prod, e_i, e_j, att_score], dim=-1)
        q_ij = self.scorer(z)

        return q_ij
    




def to_numpy_1d(x):
    """Convert Tensor / ndarray / list to a 1D numpy array."""
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float32)
    return x.reshape(-1)


def safe_filename(name):
    """Make a safe file name."""
    return str(name).replace("/", "_").replace("\\", "_").replace(" ", "_")


def noise_code_to_label(code):
    """
    Convert one-hot noise code to readable label.
    [1,0,0] -> none
    [0,1,0] -> interference
    [0,0,1] -> missing_data
    """
    code = np.asarray(code).reshape(-1)

    if len(code) < 3:
        return "unknown"

    idx = int(np.argmax(code))

    mapping = {
        0: "none",
        1: "interference",
        2: "missing_data",
    }

    return mapping.get(idx, "unknown")



def noise_code_to_str(code):
    """Save noise code as a compact string."""
    code = np.asarray(code).reshape(-1).astype(float)
    return "[" + ",".join([str(round(x, 4)) for x in code]) + "]"


