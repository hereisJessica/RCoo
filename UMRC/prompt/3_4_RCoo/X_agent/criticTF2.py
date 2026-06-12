# all_critic_tf2.py
import tensorflow as tf
import numpy as np
from collections import deque


class AllCriticTF2:
    """
    与原 TF1 版接口保持一致，方便外层无感切换：
        __init__(scope, args)
        store_transition(r)
        learn(X_agent)
    内部全部用 TF2 风格实现。
    """
    def __init__(self, scope, args):
        self.args = args
        self.scope = scope
        self.TAU = 0.1
        self.gamma = 0.9
        self.lr = args.lr
        self.batch_size = args.batch_size
        self.MEMORY_CAPACITY = args.MEMORY_CAPACITY
        self.memory = deque(maxlen=self.MEMORY_CAPACITY)

        # 网络超参
        self.phase_num = 4
        self.agent_num = args.num_agents
        self.unit_dim = args.unit_dim
        self.net_min = 3e-3
        self.net_max = 3e-1
        self.w_o_min, self.w_o_max, self.o_b = args.weight_other_min, args.weight_other_max, args.other_biase

        # 随机种子
        tf.random.set_seed(args.seed)
        np.random.seed(args.seed)

        # 1. 建立网络
        with tf.name_scope(scope):
            self._build_network()
            self._soft_update_init()

        # 2. 优化器
        self.optimizer = tf.keras.optimizers.Adam(self.lr)

    # ---------- 网络定义 ----------
    def _build_network(self):
        """eval + target 两份网络，用同一 build_fn 生成"""
        # Critic 网络
        self.critic_eval = self._build_critic(name='critic_eval')
        self.critic_target = self._build_critic(name='critic_target')
        # 让 target 初始权重 = eval
        self._hard_update(self.critic_eval, self.critic_target)

        # Mixing 网络
        self.mix_eval = self._build_mixing(name='mix_eval')
        self.mix_target = self._build_mixing(name='mix_target')
        self._hard_update(self.mix_eval, self.mix_target)

    def _build_critic(self, name):
        """返回一个 tf.keras.Model：输入 [state, action, other_state] -> q"""
        state_in = tf.keras.Input(shape=(4, 2), name='state')
        act_in = tf.keras.Input(shape=(4, 1), name='action')
        other_in = tf.keras.Input(shape=(4, 2), name='other_state')

        # other_state 映射
        x = tf.keras.layers.Dense(4, activation='relu',
                                  kernel_initializer=tf.keras.initializers.RandomNormal(self.w_o_min, self.w_o_max),
                                  bias_initializer=tf.keras.initializers.Constant(self.o_b),
                                  name=f'{name}_other_map')(other_in)   # (B,4,4)

        concat = tf.keras.layers.Concatenate(axis=-1)([state_in, act_in, x])  # (B,4,7)

        l1 = tf.keras.layers.Dense(200, activation='relu',
                                   kernel_initializer=tf.keras.initializers.RandomUniform(self.net_min, self.net_max),
                                   name=f'{name}_l1')(concat)
        q = tf.keras.layers.Dense(1, activation='relu',
                                  kernel_initializer=tf.keras.initializers.RandomUniform(self.net_min, self.net_max),
                                  bias_initializer=tf.keras.initializers.RandomUniform(self.net_min, self.net_max),
                                  name=f'{name}_q')(l1)                    # (B,4,1)
        return tf.keras.Model([state_in, act_in, other_in], q, name=name)

    def _build_mixing(self, name):
        """输入 shape=(B,4,1) 的个体 q，输出混合后 q_tot"""
        q_in = tf.keras.Input(shape=(4, 1), name='q_values')
        # 第一层：线性 + sigmoid
        w1 = tf.keras.layers.Dense(4, activation='sigmoid', use_bias=True,
                                   kernel_initializer=tf.keras.initializers.RandomUniform(1, 2),
                                   bias_initializer=tf.keras.initializers.RandomUniform(0, 1),
                                   name=f'{name}_w1')(q_in)
        q_tot = tf.keras.layers.Dense(1, activation='relu',
                                      kernel_initializer=tf.keras.initializers.RandomUniform(1e-4, 1e-1),
                                      bias_initializer=tf.keras.initializers.RandomUniform(1e-4, 1e-1),
                                      name=f'{name}_qtot')(w1)
        return tf.keras.Model(q_in, q_tot, name=name)

    # ---------- 软更新 ----------
    def _soft_update_init(self):
        """生成软更新权重列表"""
        self.soft_update_ops = []
        for eval_w, target_w in zip(self.critic_eval.weights, self.critic_target.weights):
            self.soft_update_ops.append(
                target_w.assign(self.TAU * eval_w + (1 - self.TAU) * target_w))
        for eval_w, target_w in zip(self.mix_eval.weights, self.mix_target.weights):
            self.soft_update_ops.append(
                target_w.assign(self.TAU * eval_w + (1 - self.TAU) * target_w))

    def _hard_update(self, source, target):
        """一次性把 source 权重拷给 target"""
        for s_w, t_w in zip(source.weights, target.weights):
            t_w.assign(s_w)

    @tf.function
    def _soft_update_step(self):
        """TF2 的软更新，一次 assign 所有张量"""
        for op in self.soft_update_ops:
            op

    # ---------- 对外接口 ----------
    def store_transition(self, r):
        """r: (agent_num,) 或 (agent_num,1)"""
        r = np.reshape(r, [self.agent_num, 1])
        self.memory.append(r)

    def learn(self, X_agent):
        """X_agent 需实现：
            get_q(past_s, action, other_s, now_s) -> q_eval, q_target  （均为 numpy，shape=(B,4,1)）
            getmemory(memory, indices) -> past_s, now_s, act, rew, other_s, other_s_
        """
        n_bt = self.batch_size
        end = X_agent.pointer
        start = max(0, end - 30)
        indices = np.random.randint(start, end, n_bt) % self.MEMORY_CAPACITY

        past_s, now_s, act, rew, other_s, other_s_ = X_agent.getmemory(X_agent.memory, indices)
        q_eval_np, q_target_np = X_agent.get_q(past_s, act, other_s, now_s)

        # 转 Tensor
        rew = tf.constant(rew, dtype=tf.float32)          # (B,4,1)
        # q_eval = tf.constant(q_eval_np, dtype=tf.float32)
        # q_target = tf.constant(q_target_np, dtype=tf.float32)

        # 修正
        q_eval = tf.constant(q_eval_np.detach().cpu().numpy(), dtype=tf.float32)
        q_target = tf.constant(q_target_np.detach().cpu().numpy(), dtype=tf.float32)

        # 计算混合 Q
        with tf.GradientTape() as tape:
            q_tot_eval = self.mix_eval(q_eval, training=True)
            q_tot_target = self.mix_target(q_target, training=False)
            y = rew + self.gamma * q_tot_target
            loss = tf.reduce_mean(tf.square(y - q_tot_eval))

        # 更新 mixing + critic
        grad = tape.gradient(loss, self.mix_eval.trainable_variables + self.critic_eval.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grad, self.mix_eval.trainable_variables + self.critic_eval.trainable_variables))

        # 软替换
        self._soft_update_step()