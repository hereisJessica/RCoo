import os.path
import torch
import torch.nn.functional as F
import torch.optim as optim
import tensorflow as tf
#import tensorflow.contrib as tc
import numpy as np
import pandas as pd
# import tensorflow.contrib as tc
import random
from collections import deque
from C_W3H import AttentionLayer,C_Who_control_net,actor_net,CriticNetwork
import time
''''''
file_a_q,file_c_l,=[],[] #存储数据
net_min=3e-8
net_max=3e-1
# tf.set_random_seed(123)

class X_Agent(torch.nn.Module):
    # partial obs + communication + obstacle(MSMTC observation includes obstacles)
    # each agent can choose multiple targets at the same time
    # def __init__(self,name,reward_shape,state_shape,action_shape,agent_num,index,args,Global_critic,device=torch.device('cpu')):
    def __init__(self, name, reward_shape, state_shape, action_shape, agent_num, args, Global_critic,
                     device=torch.device('cpu')):

        super(X_Agent, self).__init__()
        self.args = args
        # self.seed=self.args.seed+index
        self.seed = self.args.seed
        '''global para  '''
        self.name = name
        # self.index=index
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.reward_shape = reward_shape

        self.phase_num = 4
        self.phase_state = int(self.state_shape / self.phase_num)
        self.action_set=[1,2,3,4]
        self.pointer=0

        '''comm para'''
        self.agent_num = agent_num
        self.w_o_min = args.weight_other_min
        self.w_o_max = args.weight_other_max
        self.o_b = self.args.other_biase #other biase
        '''updata para'''

        self.MEMORY_CAPACITY = self.args.MEMORY_CAPACITY
        self.memory_length = state_shape * 2 + self.action_shape + self.reward_shape  # s,s',a,reward
        self.memory = deque(maxlen=self.args.MEMORY_CAPACITY)

        self.GAMMA = self.args.GAMMA
        self.epsilon = self.args.epsilon
        self.lr = self.args.lr # reward discount factor
        self.TAU = self.args.TAU #soft update

        self.w_min = self.args.weight_min #own weight min
        self.w_max = self.args.weight_max #own weight max
        self.b = self.args.biase # own biase

        self.other_w_wim=self.args.weight_other_min
        self.other_w_max=self.args.weight_other_max
        self.other_b=self.args.other_biase

        self.Global_critic = Global_critic

        '''whom'''
        self.obs_input_dim = self.phase_num * self.phase_state
        self.whom_output_dim=2
        self.control_whom_net = C_Who_control_net(self.obs_input_dim, self.whom_output_dim,self.args)
        self.whom_label = torch.tensor([0,0],dtype=torch.float32)
        self.h_obs=None
        '''how'''
        # self.comm_how_input =[self.agent_num, self.agent_num, self.phase_num * self.phase_state]
        # self.attention_layer = AttentionLayer(inputs=self.comm_how_input)

        self.attention_layer = AttentionLayer()
        
        self.a = actor_net(self.phase_state,self.phase_num,self.seed,self.args)
        self.a_= actor_net(self.phase_state,self.phase_num,self.seed,self.args)
        self.a.to_device(device)

        self.critic = CriticNetwork(args)
        self.critic_ = CriticNetwork(args)
        #
        # self.pull_ce_params_op = [l_p.assign(g_p) for l_p, g_p in
        #                           zip(self.l_g_ce_params, self.Global_critic.g_l_ce_params)]
        # self.pull_ct_params_op = [l_p.assign(g_p) for l_p, g_p in
        #                           zip(self.l_g_ct_params, self.Global_critic.g_l_ct_params)]

        self.train()
    def soft_update(self, target, source):
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_((1 - self.TAU) * target_param.data + self.TAU * source_param.data)


    def C_Who_control(self, obs):
        '''

        :param obs: local obs
        :return: 0:nei /1: two
        '''
        # print('obs',obs)

        self.P_who,h_obs = self.control_whom_net(obs,self.h_obs)
        self.h_obs = h_obs
        manner = torch.argmax(self.P_who[0])
        manner = manner.item()

        self.whom_label[manner]=1

        return manner + 1

    def C_how_att(self,com_martix):

        com_martix = np.array(com_martix)
        if com_martix.ndim == 2:
            num_agents = com_martix.shape[0]
            com_martix = np.repeat(com_martix[:, None, :], num_agents, axis=1)
        com_martix=np.expand_dims(com_martix,axis=0)
        final_comm=self.attention_layer(com_martix)
        # print('--------',final_comm)

        # print('final comm shape',np.array(final_comm).shape)
        return final_comm#12*8


    def choose_action(self, state,other_state,episode):

        # torch.manual_seed(self.seed)
        # random_number = torch.FloatTensor(1)
        # random_number.uniform_(0.1, 1.0)
        # random_num=random_number.item()
        # random_num=torch.rand(1).item()
        # print('agent{}{}'.format(self.name, random_num))
        # if  random_num <= self.epsilon:
            # a=random.randrange(self.action_size)
        if np.random.rand() <= self.epsilon:
            p_random=[0.01]*self.phase_num
            action=random.randrange(0,4)
            p_random[action]=0.6+p_random[action]
            p_random=np.array(p_random).reshape(1,-1)
            # print('random{}'.format(action))
            return action,p_random # 输出0-2
        else:
            p = self.a(state,other_state)
            action = torch.argmax(p[0], dim=0)
            # probility_=p[0].tolist()
            probility = np.array( p[0].tolist()).reshape(1,-1)
            act=action.item()
            # print('agent{}{}'.format(self.index,probility))
            return act,probility

    def test_action(self, state, other_state, episode):

        p = self.a(state, other_state)
        action = torch.argmax(p[0], dim=0)
        probility = np.array(p[0].tolist()).reshape(1, -1)
        act = action.item()
        return act, probility

    def get_q (self, state, action_input, other_state,state_):

        self.q = self.critic( state, action_input, other_state)

        self.q_=self.critic_(state_, action_input, other_state)

        return self.q, self.q_

    def loss_all (self,reward):

        # a_loss = torch.mean(self.q)
        # a_paras=self.a.parameters()
        # actor_optimizer = optim.Adam(a_paras,lr=self.lr)
        # a_loss.backward()
        # actor_optimizer.step()
        self.reward=torch.tensor(reward)
        self.q_target = self.reward + self.args.GAMMA * self.q_
        self.c_loss = F.mse_loss(self.q,self.q_target)
        self.critic_optimizer=optim.Adam(self.critic.parameters(),lr=self.lr)
        self.c_loss.backward()
        self.critic_optimizer.step()

        log_com_whom = torch.log(self.P_who)
        whom_label = self.whom_label.unsqueeze(0)
        self.who_loss = F.binary_cross_entropy_with_logits(log_com_whom, whom_label, reduction='sum')
        self.who_optimizer=optim.Adam(self.control_whom_net.parameters(),lr=self.lr)
        self.who_loss.backward(retain_graph=True)
        self.who_optimizer.step()

        self.soft_update(self.critic_,self.critic)
        self.soft_update(self.a_,self.a)

    def mix(self, t_q, x_q, scope):
        with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):

            w1 = tf.get_variable('w1', [4, 4], initializer=self.init_w_s_m)
            b1 = tf.get_variable('b1', [4, 2], initializer=self.init_b_s_m)

            all_agent_q = tf.concat((t_q, x_q), axis=2)  # 按lie合并

            # First layer
            mix_l1 = tf.nn.leaky_relu(tf.matmul(w1, all_agent_q) + b1)

            q_tot = tf.layers.dense(mix_l1, 1,
                                    activation=tf.nn.relu,
                                    kernel_initializer=tf.random_uniform_initializer(minval=1e-4, maxval=1e-1),
                                    bias_initializer=tf.random_uniform_initializer(minval=1e-4, maxval=1e-1),
                                    )

            return q_tot

    def store_transition(self,x_intersection_dict,o_s_,all_action_P,all_r,att_comm_what):  # each agent的 s ，s_ ，r ，a

        if self.pointer <= self.MEMORY_CAPACITY:
            i = 0
            for inter, value in x_intersection_dict.items():
                other_state_=o_s_[i]
                a=all_action_P[inter]
                o_s=att_comm_what[i]

                self.memory.append((value.state, value.state_, value.phase_reward, a,o_s,other_state_))
                i+=1
        else:
            i=0
            for inter, value in x_intersection_dict.items():
                self.memory.pop()
                other_state_=o_s_[i]
                a=all_action_P[inter]
                o_s=att_comm_what[i]

                self.memory.append((value.state, value.state_, value.phase_reward, a,o_s,other_state_))
                i+=1

        self.pointer += 1
    # def store_transition(self,cross_list,each_intersection_past_state,each_intersection_next_state,all_reward_p_list,att_comm_what_,index):  # each agent的 s ，s_ ，r ，a
    #     i = index
    #     if self.pointer <= self.MEMORY_CAPACITY:
    #         # for i in range(self.agent_num):
    #         value=cross_list[i]
    #         state=each_intersection_past_state[i]
    #         state_=each_intersection_next_state[i]
    #         p_r=all_reward_p_list[i]
    #         other_state_=att_comm_what_[i]
    #         a=value.action_p
    #         o_s_=value.other_state
    #         # print(value.action_p)
    #         self.memory.append((state, state_, p_r,a ,o_s_,other_state_))
    #     else:
    #         self.memory.pop()
    #         value = cross_list[i]
    #         state = each_intersection_past_state[i]
    #         state_ = each_intersection_next_state[i]
    #         p_r = all_reward_p_list[i]
    #         other_state_ = att_comm_what_[i]
    #         # print(value.action_p)
    #         self.memory.append((state, state_, p_r, value.action_p, value.other_state, other_state_))
    #
    #     self.pointer += 1

    def learn(self,Global_critic):

        self.sess.run(self.soft_replace)
        self.sess.run(Global_critic.soft_replace)

        n_bt = self.args.batch_size

        end = self.pointer
        start = end - 200

        indices = np.random.choice(range(start, end), size=n_bt)

        indices = indices % self.MEMORY_CAPACITY
        past_s, now_s, action, reward, other_state, other_state_ = self.getmemory(self.memory, indices)

        feed_dict = {
            self.state_input: past_s,  # fixed params
            self.a: action,
            self.a_: action,
            self.other_state: other_state,
            self.other_state_: other_state_,
            self.state_input_: now_s,  # newest params
        }

        self.sess.run(self.who_loss,feed_dict={self.phase_state})


        q, q_ = self.sess.run(
            [self.q, self.q_],
            feed_dict=feed_dict)

        q_target = reward + self.GAMMA * q_
        feed_dict_={
            self.state_input: past_s,  # fixed params
            self.other_state: other_state,
            self.other_state_: other_state_,
            self.q_target: q_target
        }

        self.update_global(feed_dict_)
        self.pull_global()
        c_l = self.sess.run([self.c_loss], feed_dict=feed_dict_)
        return c_l,q,q_

    def getmemory(self,memory_deque,index):

        s = []
        s_ = []
        a = []
        r = []
        other_s = []
        other_s_ = []
        for i in index:
            s.append(memory_deque[i][0])
            s_.append(memory_deque[i][1])
            r.append(memory_deque[i][2])
            a.append(memory_deque[i][3])
            other_s.append(memory_deque[i][4])
            other_s_.append(memory_deque[i][5])

        s = np.reshape(s, (len(index), self.phase_num, self.phase_state))
        s_ = np.reshape(s_, (len(index), self.phase_num, self.phase_state))
        a = np.reshape(a, (len(index), self.phase_num, self.action_shape))
        r = np.reshape(r, (len(index), self.phase_num, self.reward_shape))
        other_s = np.reshape(other_s, (len(index), self.phase_num, self.phase_state))
        other_s_ = np.reshape(other_s_, (len(index), self.phase_num, self.phase_state))

        # x_agent_feed_dict = {
        #     self.state_input: s,  # fixed params
        #     self.a: a,
        #     self.a_: a,
        #     self.reward: r,
        #     self.other_state: other_s,
        #     self.other_state_: other_s_,
        #     self.state_input_: s_,  # newest params
        # }
        return s,s_,a,r,other_s,other_s_
        # return s,s_,a,r,other_s,other_s_


    def save(self,t):
        current_path = os.path.dirname(os.path.abspath(__file__))
        model_path = 'model/2E_model_' + t + '_'+self.name+'/'

        save_path = os.path.join(current_path,model_path)
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        save_file_path=os.path.join(save_path, 'model.pth')

        torch.save(self.state_dict(),save_file_path)


    def load(self,agent,model_path):
        model_pth = 'model.pth'
        model_path = os.path.join(model_path,model_pth)
        checkpoint = torch.load(model_path)
        agent.load_state_dict(checkpoint)
        agent.eval()
























