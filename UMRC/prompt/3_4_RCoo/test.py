# import cityflow
#
# con='/home/lll/program/class/class_VD_other_state/env/class/config.json'
# # con='/home/lll/桌面/class/class_VD/env/3_3/test.json'
# eng = cityflow.Engine(con)
#
#
# a=eng.get_lane_vehicle_count()
# b=eng.get_lane_vehicles()
# intersction='X1'
# # intersction='road_0_1_0'
# c=eng.get_vehicles(include_waiting=False)
# D=eng.get_vehicles(include_waiting=True)
# action_set=[0,2,4]
# #相位
# x=[]
# for i in range (100):
#     # eng.set_tl_phase(intersction,action_set[0])
#     eng.set_tl_phase('X0',0)
#     eng.set_tl_phase('X1',0)
#     eng.set_tl_phase('X2', 0)
#     eng.set_tl_phase('X3', 0)
#     eng.set_tl_phase('X4', 0)
#     eng.set_tl_phase('X5', 0)
#     eng.set_tl_phase('X6', 0)
#     eng.set_tl_phase('X7', 0)
    # eng.set_tl_phase('T0', 0)
    # eng.set_tl_phase('T1',0)
    # eng.set_tl_phase('T2', 0)
    # eng.set_tl_phase('T3', 0)
    # eng.set_tl_phase('T4', 0)
    # eng.set_tl_phase('T5', 0)
    # eng.set_tl_phase('T6', 0)


    # eng.next_step()
    # b = eng.get_lane_waiting_vehicle_count()['X2-X1_0']
    # x=eng.get_lane_vehicle_count()['X2-X1_0']
    # a = eng.get_lane_vehicle_count()['O7-X6_1']
    # print('t_{0}     x_{1}'.format(i,a))



#
# import tensorflow as tf
#
# a = tf.constant([10.0, 20.0, 40.0], name='a')
# b = tf.Variable(tf.random_uniform([3]), name='b')  # 从均匀分布中输出随机值,[3]代表张量尺寸
# output = tf.add_n([a, b], name='add')  # Add all input tensors element wise
#
# with tf.Session() as sess:
#     writer = tf.summary.FileWriter('/home/lll/program/class/class_VD/', sess.graph)
#
#     # tf.RunOptions.FULL_TRACE代表所有的信息
#     run_options = tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE)
#     # 运行时记录运行信息的proto，pb是用来序列化数据的
#     run_metadata = tf.RunMetadata()
#
#     sess.run(tf.global_variables_initializer())
#     f = sess.run(output, options=run_options, run_metadata=run_metadata)
#     print(f)
#
#     writer.add_run_metadata(run_metadata, 'metadata')
#     writer.close()
#     pass
#
import math

import tensorflow as tf
import numpy as np
# state_input = tf.placeholder(shape=[None, 3,8],
#                                   dtype=tf.float32)

# a=np.zeros(shape=(1,3,8))
# l_g_s =tf.pad(a, ((0,0),(0, 1),(0, 0)), 'constant', constant_values=(0, 0))  # 4*8
# a=l_g_s

# import torch
# a=torch.Tensor([[[1,2,3],[4,5,6]]])
# b=a.view(-1,1,3)
# print(a.view(-1,1,2))

# for i in range(5):
#     print(i)


# import numpy as np
# import matplotlib.mlab as mlab
# import matplotlib.pyplot as plt
#
#
# # def demo1():
# mu ,sigma = 1e-5, 1e-2
# sampleNo = 1000
# np.random.seed(0)
# s = np.random.uniform(mu, sigma,sampleNo)
#
# # s=tf.random_normal_initializer(mu, sigma)
# plt.hist(s, bins=100,density=True)
# plt.show()
# t_q=[[[0.14371522],  [0.07848436],  [0.0297358 ],  [0.44975853]],
#   [[0.1287409 ],  [0.23253915],  [0.14393677],  [0.3807618 ]],
# [[0.12876591],  [0.13526562],  [0.0297358 ],  [0.3807618 ]],
# [[0.22707157],  [0.14323448],  [0.0297358 ],  [0.55664235]],
# [[0.14371522],  [0.07848436],  [0.0297358 ],  [0.44975853]],
# [[0.24220784],  [0.1392525 ],  [0.0297358 ],  [0.45506734]],
# [[0.24220784],  [0.1392525 ],  [0.0297358 ],  [0.45506734]],
# [[0.25208962],  [0.17343925],  [0.11917998],  [0.5096053 ]],
# [[0.24220784],  [0.1392525 ],  [0.0297358 ],  [0.45506734]],
# [[0.14279032],  [0.23873088],  [0.17970948],  [0.3793704 ]],
# [[0.13602844],  [0.12455337],  [0.14394242],  [0.40942198]],
# [[0.21468484],  [0.24187523],  [0.1439346 ],  [0.6779869 ]],
# [[0.19268668],  [0.17948167],  [0.02986991],  [0.5449664 ]],
# [[0.19305886],  [0.14323448],  [0.0297358 ],  [0.55664235]],
# [[0.1929508 ],  [0.23480202],  [0.17970948],  [0.5096053 ]]]
#
# x_q=[[[0.01808743],  [0.01264069],  [0.01264069],  [0.0178546 ]],
#     [[0.02697079],  [0.01436205],  [0.02061342],  [0.02000071]],
# [[0.01535725],  [0.        ],  [0.01264069],  [0.02165059]],
# [[0.0142788 ],  [0.        ],  [0.01264069],  [0.02197577]],
# [[0.01398311],  [0.0169856 ],  [0.01264069],  [0.01666659]],
# [[0.02236629],  [0.01346556],  [0.01262382],  [0.0185474 ]],
# [[0.02236629],  [0.01346556],  [0.01262382],  [0.0185474 ]],
# [[0.0367613 ],  [0.0141065 ],  [0.02601224],  [0.01241706]],
# [[0.02236629],  [0.01346556],  [0.01262382],  [0.0185474 ]],
# [[0.        ],  [0.01824323],  [0.01264069],  [0.01760927]],
# [[0.01411061],  [0.        ],  [0.01264069],  [0.03122614]],
# [[0.02843283],  [0.00864199],  [0.01264069],  [0.01934068]],
# [[0.02638825],  [0.01430761],  [0.01259025],  [0.01861958]],
# [[0.01828489],  [0.0141065 ],  [0.        ],  [0.01799896]],
# [[0.01798102],  [0.01300876],  [0.01264069],  [0.01666659]]]
#
#
#
# init_w_s_o = tf.random_uniform_initializer(0.5, 1)
# init_b_s_o = tf.random_uniform_initializer(0.5, 1)
# w1 = tf.get_variable('w1', [4, 4], initializer=init_w_s_o)
# b1 = tf.get_variable('b1', [4, 2], initializer=init_b_s_o)
#
# all_agent_q = tf.concat((t_q, x_q), axis=2)  # 按lie合并
# l1=tf.matmul(w1, all_agent_q) + b1
# # First layer
# mix_l1 = tf.nn.relu(tf.matmul(w1, all_agent_q) + b1)
# # mix_l2 = tf.nn.relu(mix_l1,1)
# q_tot = tf.layers.dense(mix_l1, 1,
#                         activation=tf.nn.relu,
#                         kernel_initializer=tf.random_uniform_initializer(minval=1e-2, maxval=1e-1),
#                         bias_initializer=tf.random_uniform_initializer(minval=1e-2, maxval=1e-2),
#                         )
#
# with tf.Session() as sess:
#     # 变量运行前必须做初始化操作
#     sess.run(tf.global_variables_initializer())
#     sess.run(w1)
#     sess.run(b1)
#
#     print(sess.run(q_tot))


# import numpy as np
# from scipy.spatial.distance import euclidean
# from fastdtw import fastdtw
# import tensorflow as tf
# # 两个非线性时间序列
# A = np.array([1, 2, 3, 4, 5],dtype='float32')
# B = np.array([1, 2, 3, 4, 5],dtype='float32')
#
# C=tf.concat([A,B],axis=0)
#
# theta=tf.nn.sigmoid(C)
#
# with tf.Session() as sess:
#     print('Output:', sess.run(theta))
#     # sess.run(tf.global_variables_initializer())
#


# 定义距离函数（例如欧氏距离）
# def distance(x, y):
#     return euclidean(x, y)
#
# # 计算近似DTW相似度
# radius = 1  # 定义搜索半径，用于限制搜索空间
# distance, path = fastdtw(A, B, dist=distance, radius=radius)
#
# print("Approximate DTW Similarity:", distance)


import numpy as np
# from scipy.stats import spearmanr
#
#
# def pcc(X,Y):
#     # 计算均值
#     mean_X = np.mean(X)
#     mean_Y = np.mean(Y)
#
#     # 计算协方差
#     a=len(X)
#     b=(X - mean_X)
#     c=Y - mean_Y
#     covariance = np.sum((X - mean_X) * (Y - mean_Y)) / len(X)
#
#     # 计算标准差
#     std_X = np.std(X)
#     std_Y = np.std(Y)
#
#     # 计算Pearson相关系数
#     pearson_correlation = covariance / (std_X * std_Y)
#
#     print("Pearson Correlation Coefficient:", pearson_correlation)
#
# def sigmoid(X):
#     X=1 / (1 + np.exp(-X))
#     # X=np.average(X)
#     return X
#
#
#
#
# def spearman_correlation_matrix(matrix1,matrix2):
#     # 对矩阵的每一列进行秩次排名
#     rank_matrix_1 = np.apply_along_axis(lambda x: np.argsort(np.argsort(x)), axis=0, arr=matrix1)
#     rank_matrix_2 = np.apply_along_axis(lambda x: np.argsort(np.argsort(x)), axis=0, arr=matrix2)
#
#     correlation,_=spearmanr(rank_matrix_1,rank_matrix_2)
#     correlation=np.average(correlation)
#     print("Spearman Correlation Coefficient martrix1:", correlation)
#     return correlation
#
#
#
# # DTW距离计算使用欧氏距离作为度量函数
# def euclidean_distance(x, y):
#     return np.linalg.norm(x - y)
#
#
# def dtw_distance(sequence1, sequence2, distance_func):
#     m, n = len(sequence1), len(sequence2)
#     dtw = np.zeros((m+1, n+1))
#
#     for i in range(1, m+1):
#         for j in range(1, n+1):
#             cost = distance_func(sequence1[i-1], sequence2[j-1])
#             dtw[i, j] = cost + min(dtw[i-1, j], dtw[i, j-1], dtw[i-1, j-1])
#
#
#
#     return dtw[m, n]
#
#
#
# def chebyshev_distance(matrix1, matrix2):
#     # 计算每个矩阵中每一行的最大绝对差值
#     distance_matrix = np.max(np.abs(matrix1 - matrix2[:, np.newaxis]))
#     distance_matrix = np.average(distance_matrix)
#     return distance_matrix
#
#
# # def euclidean_distance(matrix1, matrix2):
# #     # 计算每个矩阵中每一行的欧氏距离
# #     distance_matrix = np.linalg.norm(matrix1 - matrix2[:, np.newaxis])
# #
# #     distance_matrix=np.average(distance_matrix)
# #
# #     return distance_matrix
#
#
#
# import numpy as np
#
# def euclidean_distance(matrix1, matrix2):
#     # 计算每个矩阵中每一行的欧氏距离
#     distance=np.sqrt(np.sum(matrix1-matrix2)**2)
#     # distance_matrix = np.linalg.norm(matrix1 - matrix2[:, np.newaxis])
#
#     # distance_matrix=np.average(distance_matrix)
#
#     return distance
#
#
# def manhattan_distance(matrix1, matrix2):
#     # 计算每个矩阵中每一行的曼哈顿距离
#     distance_matrix = np.sum(np.abs(matrix1 - matrix2[:, np.newaxis]))
#     distance_matrix = np.average(distance_matrix)
#
#     return distance_matrix
#
#
# def cosine_similarity(matrix1, matrix2):
#     # 计算每个矩阵中每一行的长度（模）
#     length_matrix1 = np.linalg.norm(matrix1)
#     length_matrix2 = np.linalg.norm(matrix2)
#
#     # 将长度为零的向量设置为一个小值，避免除以零
#     length_matrix1[length_matrix1 == 0] = 1e-9
#     length_matrix2[length_matrix2 == 0] = 1e-9
#
#     # 计算点积
#     dot_product = np.dot(matrix1, matrix2.T)
#
#     # 计算余弦相似度
#     similarity = dot_product / (np.outer(length_matrix1, length_matrix2))
#
#     similarity=np.average(similarity)
#
#     return similarity
#
# # #S_i
# # S=np.array([3., 0., 10., 0., 9, 0. ,0. ,0.])
# #
# #
# # #S_i
# # S_=np.array([4., 5, 11., 6, 8, 1. ,1,5])
#
#
# # [[20.  7. 18.  4.  1.  0.  2.  0.], [27. 20. 16.  7.  0.  0.  3.  0.], [43. 30. 18.  4.  1.  0.  2.  0.], [13.  6. 13.  0.  2.  2.  1.  0.], [11.  8. 12.  0.  0.  0.  2.  0.], [ 3.  1. 10.  0.  3.  3.  1.  0.], [ 8.  3. 12.  0.  3.  3.  5.  0.], [15. 14. 12.  1.  0.  0.  2.  1.], [11.  1. 24.  7.  4.  1.  2.  0.], [13.  9.  7.  0.  1.  0.  2.  0.], [10.  7. 21.  7.  0.  0.  1.  1.], [ 2.  0.  5.  1.  1.  0.  6.  3.]]
#
# # [[19.  8. 16.  1.  1.  0.  4.  2.], [27. 19. 16.  4.  0.  0.  3.  0.], [40. 27. 16.  1.  1.  0.  2.  0.], [10.  5. 14.  0.  2.  2.  1.  0.], [ 9.  8. 13.  4.  0.  0.  1.  0.], [ 4.  0. 10.  2.  3.  3.  1.  0.], [ 6.  2. 12.  0.  3.  2.  3.  0.], [15. 14. 1
# # #S
# # S=np.array([[0., 0., 0., 0., 0., 0. ,0. ,0.], [0. ,0., 0., 0., 0., 0., 0. ,0.], [0., 0., 0. ,0., 0. ,0., 0., 0.], [0., 0., 0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0., 0., 0.], [0., 0. ,0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0., 0., 0.],[0., 0., 0., 0., 0., 0., 0., 0.]])
# #
# #
# # #S_
# # S_=np.array([[11., 22., 2., 0., 1., 0., 0., 0.], [2., 12., 0., 0., 0., 0., 0., 0.], [2., 0., 1., 0., 0., 13., 0., 0.], [0., 0., 2., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0., 0., 0.], [0., 0., 1., 0., 0., 0., 0., 0.], [0., 0., 2., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0., 0., 0.], [0., 0., 1., 0., 0., 0., 0., 0.], [1., 0., 2., 0., 0., 0., 0., 0.]])
# #
#
# def min_max_nor(X):
#     X_MIN = np.min(X)
#     X_Max = np.max(X)
#     mm=X_Max-X_MIN
#     X_nor=[(x-X_MIN)/mm for x in X ]
#     return X_nor
#
# def z_score(X):
#     x_mean=np.mean(X)
#     x_std=np.std(X)
#     x_zs=[(x-x_mean)/ x_std for x in X]
#     return x_zs
#
# from fastdtw import fastdtw
#
# S=[19,  8, 16 , 1 , 1, 0,  4 , 2]
# S_=[32.,  15., 3. , 0 , 0, 3.,  0. , 1.]
#
#
# S_m=min_max_nor(S)
# S__m=min_max_nor(S_)
#
# # S_z=z_score(S)
# # S__z=z_score(S_)
#
# dis,path=fastdtw(S_m,S__m)
#
#
# dis_m,path_m=fastdtw(S_m,S__m)
#
# # S=np.array([19.,  8., 16. , 1. , 1. , 0.,  4. , 2.])
# # S_=np.array([32.,  15., 3. , 0 , 0, 3.,  0. , 1.])
#
# S_log=[math.log(x) for x in S]
# S__log=[math.log(y) for y in S_]
#
#
# dis,path=fastdtw(S_log,S__log)
#
# S_sig=sigmoid(S)
# S__sig=sigmoid(S_)
#
# dis,path=fastdtw(S_sig,S__sig)
#
# dis,path=fastdtw(S,S_)
# a=1
#
#
#
#
# SS= np.concatenate([[S],[S_]])
#
# # pcc(S,S_)
#
# correlation_coefficient = spearman_correlation_matrix(S, S_)
#
# print('sigmoid')
# print(sigmoid(SS))
#
# # 计算两个矩阵之间的DTW相似度
# dtw_similarity = dtw_distance(S,S_, euclidean_distance)
# print("DTW Similarity:", dtw_similarity)
#
#
# # 计算两个矩阵之间的切比雪夫距离
# distance_matrix = chebyshev_distance(S,S_)
# print("Chebyshev Distance Matrix:")
# print(distance_matrix)
#
# # 计算两个矩阵之间的曼哈顿距离
# distance_matrix = manhattan_distance(S,S_)
# print("Manhattan Distance Matrix:")
# print(distance_matrix)
#
#
#
# # 计算两个矩阵的余弦相似度
# similarity_matrix = cosine_similarity(S,S_)
# print("Cosine Similarity Matrix:")
# print(similarity_matrix)
#
#
# euclidean_dis=euclidean_distance(S,S_)
# print('euclidean_distance')
# print(euclidean_dis)
#
#
#
#
#
#
#
#
#
#

# numbers = np.arange(20)
# a=numbers[numbers>0].reshape(5,-1)
# c=1


# a=np.zeros(12,1)
# b=[100]*2
# b=np.reshape(b,(2,-1))
#
# c=[[   0.  ,        800.,         1600.   ,       400.    ,      894.427191,  1649.24225025 , 800.   ,      1131.3708499 , 1788.854382,   1200.,  1442.22051019, 2000.        ], [ 800.   ,         0.  ,        800.      ,    894.427191 ,   400.,   894.427191  , 1131.370849,1788.854382,   1200.,  1442.22051019, 2000.  ]]
#
# nei_martix = np.where((c<= b[:, np.newaxis] & (c != 0)), 1, 0)
# d=1

# matrix_A = np.array([[1, 0],
#                    [1, 0]])
#
# matrix_B = np.array([[0, 0],
#                    [1, 0],[1,1]])
#
# for cols in range(matrix_B.shape[1]):
#     a=np.where(matrix_B[:,cols]==1)[0]
#     if a.size>0:
#         print(a)
#
# C=matrix_B&matrix_A
# p=1
# Get the minimum value greater than 0 for each column
# num_rows,num_cols=matrix.shape
# d=[]
# for col_index in range(num_cols):
#     A=matrix[:,col_index]
#     c=np.min(A[A>0],axis=0)
#     d.append(c)
#
# d=np.reshape(d,(2,-1))
#
# res=np.zeros_like(matrix)
# res[(matrix[:,0] <= d[0]) & (matrix[:,1]<=d[1]) & (matrix > 0) ]=1
#
# e=1

# a=[1,2,3,4,5,62]
# f=np.array(a).reshape(-1,1)

# A=np.array([[1],[0],[1]])
# B=np.array([[0,3,0,5],[6,4,7,0],[7,0,5,0]])
#
# # c=np.logical_and(A,B).astype(np.int64)
#
# C=B|A
# D=A&B
# E=A * B
#
# for k,v in enumerate(a):
#     print(k)
#     print(v)


# A=[1,2,3]
# B=A[:1]+[A[2]]+[A[1]]
# C=1

# a=np.array([[1,2],[2,3],[3,4]])
# b=np.array([[0],[3],[5]])
# # e=a.T
# # c=b*a
# # d=1
# b=b.reshape(1,-1)
# c=b.tolist()
# c=1
#
# a=[]*12
# b=1

# a=[0.25]*4
# p_random=np.array([0.25]*4).reshape(4,1)
# b=1



# import sys
#
#
# class Logger(object):
#     def __init__(self, filename='default.log', add_flag=True, stream=sys.stdout):
#         self.terminal = stream
#         print("filename:", filename)
#         self.filename = filename
#         self.add_flag = add_flag
#         # self.log = open(filename, 'a+')
#
#     def write(self, message):
#         if self.add_flag:
#             with open(self.filename, 'a+') as log:
#                 self.terminal.write(message)
#                 log.write(message)
#         else:
#             with open(self.filename, 'w') as log:
#                 self.terminal.write(message)
#                 log.write(message)
#
#     def flush(self):
#         pass
#
#
# def main():
#     sys.stdout = Logger("b.log", sys.stdout)
#     # sys.stderr = Logger("a.log", sys.stderr)     # redirect std err, if necessary
#     # now it works
#     print('print something')
#     print("*" * 3)
#     # sys.stdout.write("???")
#     import time
#     time.sleep(10)
#     print("other things")

#
# if __name__ == '__main__':
#     main()

import torch
torch.manual_seed(123)
random1 = torch.rand(1).item()
print(random1)
torch.manual_seed(124)
random2 = torch.rand(1).item()
print(random2)