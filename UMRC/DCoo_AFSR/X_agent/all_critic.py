import tensorflow as tf
import numpy as np
from collections import deque

# Enable TF2 behavior
tf.compat.v1.disable_v2_behavior()  # Keep TF1 style for compatibility
# Or use TF2 native approach - uncomment below line if you want pure TF2
# tf.compat.v1.enable_v2_behavior()

BATCH_SIZE=25
MEMORY_CAPACITY=2000
net_min=3e-3
net_max=3e-1
GLOBAL_NET_SCOPE = 'Global_Net'
tf.compat.v1.set_random_seed(123)
'''
glbal 只关心参数

把critic的参数传递下去
但是状态的数量不同 怎么解决？
'''
class all_critic():
    def __init__(self, scope,args):
        with tf.compat.v1.variable_scope(scope):
            self.R_dim=1
            self.state_dim=[None,4,2]
            self.a_dim=[None,4,1]
            self.q_dim=[None,4,2]
            self.args=args
            self.state_input = tf.compat.v1.placeholder(tf.float32,self.state_dim, 'S')
            self.state_input_ = tf.compat.v1.placeholder(tf.float32, self.state_dim, 'S_')
            self.r = tf.compat.v1.placeholder(tf.float32, self.a_dim, 'R')
            self.a=tf.compat.v1.placeholder(tf.float32,self.a_dim, 'A')
            self.a_=tf.compat.v1.placeholder(tf.float32, self.a_dim, 'A')
            self.s_other = tf.compat.v1.placeholder(tf.float32, self.state_dim, 'S_O')
            self.s_other_ = tf.compat.v1.placeholder(tf.float32,self.state_dim, 'S_O_')
            self.phase_num = 4
            self.phase_state = 2
            self.epsilon=self.args.epsilon
            self.agent_num=self.args.num_agents
            self.MEMORY_CAPACITY = self.args.MEMORY_CAPACITY
            self.memory = deque(maxlen=self.args.MEMORY_CAPACITY)

            self.w_o_min = args.weight_other_min
            self.w_o_max = args.weight_other_max
            self.o_b = args.other_biase
            self.args=args
            self.lr=self.args.lr

            self.TAU=0.1
            self.sess=tf.compat.v1.Session()

            self.t_q= tf.compat.v1.placeholder(shape=[None, 4, 1], dtype=tf.float32)
            self.x_q = tf.compat.v1.placeholder(shape=[None, 4, 1], dtype=tf.float32)

            self.t_q_= tf.compat.v1.placeholder(shape=[None, 4, 1], dtype=tf.float32)
            self.x_q_ = tf.compat.v1.placeholder(shape=[None, 4, 1], dtype=tf.float32)
            self.q_target = tf.compat.v1.placeholder(shape=[None, 4, 1], dtype=tf.float32)
            self.init_w_s_m = tf.random_uniform_initializer(1, 2)
            self.init_b_s_m = tf.random_uniform_initializer(0, 1)

            # self.all_q_values = tf.placeholder(shape=[None, self.agent_num, 4], dtype=tf.float32)
            # self.all_q_values_ = tf.placeholder(shape=[None, self.agent_num, 4], dtype=tf.float32)
            # self.R = tf.placeholder(shape=[None, self.agent_num, self.R_dim], dtype=tf.float32)
            self.all_q_values = tf.compat.v1.placeholder(shape=[None, self.phase_num, 1], dtype=tf.float32)
            self.all_q_values_ = tf.compat.v1.placeholder(shape=[None, self.phase_num, 1], dtype=tf.float32)
            self.R = tf.compat.v1.placeholder(shape=[None, self.phase_num, self.R_dim], dtype=tf.float32)
            self.gamma = 0.9


            unit_dim=self.args.unit_dim
            self.w_s_a = tf.compat.v1.get_variable('w_s_c', [self.phase_state, unit_dim])
            self.w_other_s_a = tf.compat.v1.get_variable('w_os_c', [self.phase_state, unit_dim])
            # self.w_s_a = tf.placeholder( shape=[None,self.phase_state, unit_dim], dtype=tf.float32)
            # self.w_other_s_a = tf.placeholder(shape=[None,self.phase_state, unit_dim], dtype=tf.float32)


            self.w_s_act = self.hyper_network(name='w_s_a', feature=self.w_s_a)  # 输出size为[self.phase_state, n_l1]
            self.w_other_s_act = self.hyper_network(name='w_os_a', feature=self.w_other_s_a)

            tf.compat.v1.set_random_seed(self.args.seed)
            # self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

            # V(s) instead of a bias for the last layers
            # self.V = nn.Sequential(nn.Linear(self.q_dim, self.embed_dim),
            #                        nn.ReLU(),
            #                        nn.Linear(self.embed_dim, 1))



            self.q=self._build_net(self.state_input,self.a,self.s_other,'Critic/eval',True)
            self.g_l_ce_params = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.GLOBAL_VARIABLES, scope=scope+'/Critic/eval')

            self.q_=self._build_net(self.state_input_,self.a_,self.s_other_,'Critic/target', False)
            self.g_l_ct_params = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.GLOBAL_VARIABLES, scope=scope+'/Critic/target')

            '''
            have state 
            '''
            # self.mix_q=self.mix_s(self.t_q,self.x_q,self.state_input,'mix')
            # self.mix_q_ = self.mix_s(self.t_q_, self.x_q_,self.state_input_ ,'mix')

            with tf.compat.v1.variable_scope('mix'):
                self.mix_q = self.mix(self.all_q_values, 'eval')
                self.mix_q_ = self.mix(self.all_q_values_, 'taraget')
                self.target_mix_q = self.R + self.gamma * self.mix_q_
                self.mix_loss = tf.reduce_mean(tf.square(tf.subtract(self.target_mix_q, self.mix_q)))
                self.train_mix_q = tf.compat.v1.train.AdamOptimizer(self.lr).minimize(self.mix_loss)

            self.soft_replace = [
                [ tf.compat.v1.assign(tc, (1 - self.TAU) * tc + self.TAU * ec)]
                for  tc, ec in zip( self.g_l_ce_params, self.g_l_ct_params)]
            self.sess.run(tf.compat.v1.global_variables_initializer())
    def hyper_network(self,name,feature):
        '''

        :param scope:
        :param w:  权重的shape为 []
        :return:
        '''
        # with tf.variable_scope(scope):

        # shape=feature.shape[0:2]
        hidden_dim=32
        # 1.FC
        w_fc=tf.compat.v1.layers.dense(feature,hidden_dim,name=name+'_fc')
        # 2.activate
        w_act=tf.nn.leaky_relu(w_fc,name=name+'_act')
        # 3.FC
        w_fc2=tf.compat.v1.layers.dense(w_act,units=4,name=name+'_fc2')

        return w_fc2

    def _build_net(self, state,action_input,other_state,scope,trainable):

        with tf.compat.v1.variable_scope(scope,reuse=tf.compat.v1.AUTO_REUSE):
            # past
            init_w_s_o = tf.random_normal_initializer(self.w_o_min, self.w_o_max)
            init_b_s_o = tf.constant_initializer(self.o_b)


            w1_s_o = tf.compat.v1.get_variable('w1_s_o', [2,4], initializer=init_w_s_o)
            b1_o = tf.compat.v1.get_variable('b1_o', [4,1], initializer=init_b_s_o)
            s_other = tf.nn.relu(tf.matmul(other_state,w1_s_o) + b1_o)

            state_action = tf.concat([state, action_input,s_other], axis=2)
            critic_input_1=tf.compat.v1.layers.dense(state_action,200,name='l1')
            critic_input_2= tf.nn.relu(critic_input_1)

            q = tf.compat.v1.layers.dense\
                (critic_input_2, 1,
                 activation=tf.nn.relu,
                 kernel_initializer=tf.random_uniform_initializer(minval=net_min, maxval=net_max),
                 bias_initializer=tf.random_uniform_initializer(minval=net_min, maxval=net_max),
                 trainable=trainable,
                 name='l2')
            q= tf.nn.relu(q)
            return q
        # with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        #     w_s=self.hyper_network(scope=scope,name='w_s_c',feature=self.w_s)
        #     w_other_s= self.hyper_network(scope=scope,name= 'w_os_c', feature=self.w_other_s)
        #     w_a = self.hyper_network(scope=scope, name='w_a_c', feature=self.w_a)
        #
        #     s=tf.matmul(state,w_s)
        #     s_o=tf.matmul(other_state,w_other_s)
        #     a=tf.matmul(action_input,w_a)
        #
        #     state_action_o = tf.concat([s,a,s_o], axis=2)
        #
        #     q = tf.layers.dense \
        #         (state_action_o, 1,
        #          activation=tf.nn.relu,
        #          kernel_initializer=tf.random_uniform_initializer(minval=net_min, maxval=net_max),
        #          bias_initializer=tf.random_uniform_initializer(minval=net_min, maxval=net_max),
        #          trainable=trainable,
        #          name= 'each_q')
        #
        #     return q


    def mix_s(self, t_q, x_q,s, scope):
        with tf.compat.v1.variable_scope(scope, reuse=tf.compat.v1.AUTO_REUSE):
            w1 = tf.compat.v1.get_variable('w1', [4, 4], initializer=self.init_w_s_m)
            b1 = tf.compat.v1.get_variable('b1', [4, 10], initializer=self.init_b_s_m)

            all_agent_q = tf.concat((t_q, x_q,s), axis=2)  # 按lie合并

            # First layer
            mix_l1 = tf.nn.relu(tf.matmul(w1, all_agent_q) + b1)

            # Second layer
            # mix_l2 = tf.layers.dense(mix_l1, 50)
            # mix_l3 = tf.nn.relu(mix_l2)

            # Compute final output
            q_tot = tf.compat.v1.layers.dense(mix_l1, 1,
                                    activation=tf.nn.relu,
                                    kernel_initializer=tf.random_uniform_initializer(minval=1e-4, maxval=1e-1),
                                    bias_initializer=tf.random_uniform_initializer(minval=1e-4, maxval=1e-1),
                                    )

            # Reshape and return
            # q_tot = y
            return q_tot

    def mix(self, q_values, scope):
        with tf.compat.v1.variable_scope(scope, reuse=tf.compat.v1.AUTO_REUSE):
            # w1 = tf.get_variable('w1', [self.phase_num,self.agent_num], initializer=self.init_w_s_m)
            # b1 = tf.get_variable('b1', [self.agent_num,1], initializer=self.init_b_s_m)
            w1 = tf.compat.v1.get_variable('w1', [1,self.agent_num], initializer=self.init_w_s_m)
            b1 = tf.compat.v1.get_variable('b1', [self.phase_num,self.agent_num], initializer=self.init_b_s_m)

            # First layer
            mix_l1 = tf.nn.sigmoid(tf.matmul(q_values, w1) + b1) #12,1

            q_tot = tf.compat.v1.layers.dense(mix_l1, 1,
                                    activation=tf.nn.relu,
                                    kernel_initializer=tf.random_uniform_initializer(minval=1e-4, maxval=1e-1),
                                    bias_initializer=tf.random_uniform_initializer(minval=1e-4, maxval=1e-1),
                                    )
        return q_tot

    def store_transition(self, r):

        r = np.reshape(r, [self.agent_num, self.R_dim])

        self.memory.append(r)

    def getmemory(self,memory_deque,index):
        r = []
        for i in index:
            r.append(memory_deque[i])
            # print(memory_deque[i])
            # print(memory_deque[i])
        r = np.reshape(r, (len(index), self.agent_num, self.R_dim))
        return  r




    def learn(self,X_agent):


        '''
        1. calculate each t_q, x_q
        2. calculate q_tot,q_tot_
        3. calculate y_tot = r+ gamma*q_tot_
        3. get the loss grad to update parameters
        '''


        '''
        get feed_dict
        '''
        n_bt = self.args.batch_size
        end = X_agent.pointer
        start = end - 30
        indices = np.random.randint(start, end, (n_bt))
        indices = indices % X_agent.MEMORY_CAPACITY
        X_agent_past_s, X_agent_now_s, X_agent_action, X_agent_reward, X_agent_other_state, X_agent_other_state_ = X_agent.getmemory(
            X_agent.memory, indices)

        # X_agent.pull_global()
        X_agent_q, X_agent_q_ = X_agent.get_q(X_agent_past_s, X_agent_action, X_agent_other_state,
                                              X_agent_now_s)
        X_agent.loss_all(X_agent_reward)
        X_agent_q = X_agent_q.detach().numpy()
        X_agent_q_ = X_agent_q_.detach().numpy()

        self.sess.run((self.target_mix_q),
                      feed_dict={self.R: X_agent_reward, self.all_q_values:  X_agent_q, self.all_q_values_: X_agent_q_})

        self.sess.run(self.soft_replace)