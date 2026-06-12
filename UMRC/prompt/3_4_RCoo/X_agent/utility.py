import json
import argparse
import os
import copy
from collections import Counter

import numpy as np

'''
参数解析
scenario:景
num_step:运行步数
'''
def parse_arguments():
    parser = argparse.ArgumentParser()
    dir = os.path.abspath('..')
    road_dir = os.path.join(dir, '3_4')
    parser.add_argument("--scenario", type=str, default="3_4")
    parser.add_argument("--num_step", type=int, default=3600)
    parser.add_argument("--road_net", type=str, default=road_dir)
    parser.add_argument("--episodes", type=int, default=110)

    return parser.parse_args()

'''
路网解析
'''

def parse_roadnet(roadnetFile):

    roadnet = json.load(open(roadnetFile))
    lane_phase_info_dict ={}

    '''
    获取到每个路口的车道的状态就可以了
   '''
    intersection_road={}
    road={}
    # many intersections exist in the roadnet and virtual intersection is controlled by signal


    for intersection in roadnet["intersections"]:
        phase={}
        i = intersection['id']
        if intersection['virtual']:
            continue
        "判断路口类型"
        '''
        all_x
        '''
        road_links = intersection["roadLinks"]
        road_ew = intersection['roads'][0:4:2]
        road_sn = intersection['roads'][1:4:2]
        road = road_ew + road_sn
        i = intersection['id']
        phase['PA'] = road_ew
        phase['PC'] = road_sn
        phase['PB'] = road_ew
        phase['PD'] = road_sn




        phase['others']=get_all_x_other(intersection,roadnet["intersections"])
        intersection_road[i] = phase


    return intersection_road


def get_all_x_other(interction,all_inter):
    '''

    :param interctions:
    :return:

    get each intersection x,y
    four direction: x- road_length x+road_length y-road_length y+road_length
    '''

    others = []
    x_road_length=800
    y_road_length = 600
    x=interction['point']['x']
    y=interction['point']['y']

    x1=x-x_road_length
    x2=x+x_road_length
    y1=y-y_road_length
    y2=y+y_road_length

    for inter in all_inter:
        if inter['virtual']:
            continue
        o_x=inter['point']['x']
        o_y = inter['point']['y']
        if (o_x==x1) and (o_y==y):
            others.append(inter['id'])
        if (o_x==x2) and (o_y==y):
            others.append(inter['id'])
        if (o_x==x) and (o_y==y1):
            others.append(inter['id'])
        if (o_x==x) and (o_y==y2):
            others.append(inter['id'])

    return others

def L_intersection(intersection):
    roads=intersection['roads']
    for road in intersection['roads'][:]:
        a=road[0]
        b=road[1]
        c=road[2]
        if intersection['id'] not in road[3:5]:
            intersection['roads'].remove(road)
    return intersection['roads']


def T_intersection(intersection):
    '''
    aim: define phase
    phase T1: turn left and turn right
          T2: go straight and turn left
          T3: go straight and turn right


    :return:
   '''
    phase={}
    T_phase1 = []
    T_phase2= []
    T_phase3=[]
    RIGHT=[]

    interstion_phase=copy.copy(intersection)
    roads=interstion_phase['roadLinks']
    key = None
    go_straight_start_road = None
    go_straight_end_road = None
    # for i in reversed(range(len(roads))):
    other=[]
    for i in range(len(roads)):

        roadlinks=roads[i]
        if roadlinks['type']=="go_straight":
            road=roadlinks['startRoad']
            T_phase1.append(road)
            other.append(road)
            # roads.pop(i)
        if roadlinks['type'] == "turn_right":
            road = roadlinks['startRoad']
            RIGHT.append(road)
            other.append(road)
            # roads.pop(i)

        if roadlinks['type']=="turn_left":
            road_left_start=roadlinks['startRoad']
            road_left_end=roadlinks['endRoad']
            # roads.pop(i)

            a,key=get_left(roads,road_left_start,road_left_end)
            if key == 2:
                T_phase2.append(road_left_start)
                T_phase2.append(a)
                other.append(road_left_start)
                other.append(a)
            if key == 3:
                T_phase3.append(road_left_start)
                T_phase3.append(a)
                other.append(road_left_start)
                other.append(a)



    T_phase1.extend(RIGHT)
    T_phase2.extend(RIGHT)
    T_phase3.extend(RIGHT)

    all_other=get_others(set(other),str(intersection['id']))

    phase['TP1']=T_phase1
    phase['TP2']=T_phase2
    phase['TP3']=T_phase3
    phase['others']=all_other

    return phase

def get_left(roads,start,end):
    t2 = []
    t3 = []
    for i in range(len(roads)):
        roadlinks = roads[i]
        if roadlinks['type'] == "go_straight":
            go_straight_start_road =  roadlinks['startRoad']
            go_straight_end_road = roadlinks['endRoad']
            if start== go_straight_start_road:
                '''t2'''
                # t2.append(value )
                # t2.append(go_straight_start_road)
                return go_straight_start_road,2
            if end==go_straight_end_road:
                # t3.append(go_straight_end_road)
                return go_straight_start_road,3


def X_intersection(intersection):
    phase = {}
    roads = intersection['roadLinks']
    stright=[]
    x=intersection['point']['x']
    y=intersection['point']['y']
    PA = []
    PB = []
    other = []
    '''先获取到直行路口的信息'''
    for roadslinks in roads:
        # roadslinks=roads[i]
        infor={}

        if roadslinks['type']=="go_straight":
            stright.append(roadslinks)
            road_x=roadslinks['laneLinks'][0]['points'][0]['x']
            road_y=roadslinks['laneLinks'][0]['points'][0]['y']
            if int(road_x-x) ^ int(road_y-y) >=0:
                PA.append(roadslinks['startRoad'])
                other.append(roadslinks['startRoad'])
            else:
                PB.append(roadslinks['startRoad'])
                other.append(roadslinks['startRoad'])

    PC=PA
    PD=PB
    phase['PA'] = PA
    phase['PB'] = PB
    phase['PC'] = PC
    phase['PD'] = PD

    others=get_others(other,cur_inter=str(intersection['id']))
    phase['others']= others
    return phase

def get_loc(roadnetFile,all_inter_id):
    roadnet = json.load(open(roadnetFile))
    loc_martix=np.zeros([len(all_inter_id),2])
    i=0
    for intersection in roadnet["intersections"]:
        if intersection['id'] in all_inter_id:
            inter_loc_x =intersection['point']['x']
            inter_loc_y =intersection['point']['y']
            loc_martix[i][0]=inter_loc_x
            loc_martix[i][1]=inter_loc_y
            i+=1

    return loc_martix

import sys
class Logger(object):
    def __init__(self, filename='default.log', add_flag=True, stream=sys.stdout):
        self.terminal = stream
        print("filename:", filename)
        self.filename = filename
        self.add_flag = add_flag
        # self.log = open(filename, 'a+')

    def write(self, message):
        if self.add_flag:
            with open(self.filename, 'a+') as log:
                self.terminal.write(message)
                log.write(message)
        else:
            with open(self.filename, 'w') as log:
                self.terminal.write(message)
                log.write(message)

    def flush(self):
        if hasattr(self.terminal, 'flush'):
            self.terminal.flush()

# def parse_lanenet(intersection_road):
#     #车道数量
#     lane_num=2
#     #
#     '''
#     L_direction = 2
#     T_direction = 3
#     X_direction = 4
#     '''
#     direction=4
#
#     #个路口的每个车道
#     for intersection,road in intersection_road.items():
#         lane = {}
#         if "T" in intersection:
#             for phase,phase_lane in road.items():
#                 if phase != 'others':
#                     each_lane_state = {}
#                     each_lane = {}
#                     num=Counter(phase_lane)
#                     for k,v in num.items():
#                         if v == 1:
#                             i=1
#                             a = str(k) + '_' + str(i)
#                             each_lane_state['count'] = 0
#                             each_lane_state['waitting'] = 0
#                             each_lane[a] = each_lane_state
#                         else:
#                             for i in range(v):
#                                 a = str(k) + '_' + str(i)
#                                 each_lane_state['count'] = 0
#                                 each_lane_state['waitting'] = 0
#                                 each_lane[a] = each_lane_state
#                     intersection_road[intersection][phase] = each_lane
#
#         if "X" in intersection:
#             for phase,phase_lane in road.items():
#                 if phase != 'others':
#                     each_lane_state = {}
#                     each_lane = {}
#                     if phase == 'PA'or phase == 'PB':
#                         i = 1
#                         for lane in phase_lane:
#                             a = str(lane) + '_' + str(i)
#                             each_lane_state['count'] = 0
#                             each_lane_state['waitting'] = 0
#                             each_lane[a] = each_lane_state
#
#                     if phase == 'PC' or phase == 'PD':
#                         i = 0
#                         for lane in phase_lane:
#                             a = str(lane) + '_' + str(i)
#                             each_lane_state['count'] = 0
#                             each_lane_state['waitting'] = 0
#                             each_lane[a] = each_lane_state
#                     intersection_road[intersection][phase] = each_lane
#
#         if 'L' in intersection:
#             for lane in road:
#                 each_lane_state = {}
#                 each_lane = {}
#                 for i in range(2):
#                     a = str(lane) + '_' + str(i)
#                     each_lane_state['count'] = 0
#                     each_lane_state['waitting'] = 0
#                     each_lane[a] = each_lane_state
#             intersection_road[intersection]=each_lane
#
#         if 'O' in intersection:
#             for lane in road:
#                 each_lane_state = {}
#                 each_lane = {}
#                 for i in range(2):
#                     a = str(lane) + '_' + str(i)
#                     each_lane_state['count'] = 0
#                     each_lane_state['waitting'] = 0
#                     each_lane[a] = each_lane_state
#             intersection_road[intersection]=each_lane
#
#
#
#
#     return intersection_road
#
#
#
#     #
#     #     for j in range(direction):
#     #         each_lane = {}
#     #         each_lane_state={}
#     #         for i in range (lane_num):
#     #             # a=intersection[j]
#     #             a=str(road[j])+'_'+str(i)
#     #             each_lane_state['count']=0
#     #             each_lane_state['waitting']=0
#     #             each_lane[a]=each_lane_state
#     #         lane[road[j]]=each_lane
#     #     intersection_road[intersection]=lane
#     #
#     #
#     #
#     #
#     # '''
#     #
#     # '''
#     #
#     #
#     # # 车道数量
#     # lane_num = 3
#     # #
#     # direction = 4
#     #
#     # # X个路口的每个车道
#     # for intersection, road in intersection_road.items():
#     #
#     #     phase = {}
#     #     for phase, v in road.items():
#     #         a = v
#     #         lane = {}
#     #         each_lane_state = {}
#     #         each_lane = {}
#     #         for road in range(len(v)):
#     #             if phase == 'PA':
#     #                 min = 1
#     #                 max = 3
#     #             if phase == 'PC':
#     #                 min = 1
#     #                 max = 3
#     #             if phase == 'PB':
#     #                 min = 0
#     #                 max = 1
#     #             if phase == 'PD':
#     #                 min = 0
#     #                 max = 1
#     #             for i in range(min, max):
#     #                 # a=intersection[j]
#     #                 a = str(v[road]) + '_' + str(i)
#     #                 each_lane_state['count'] = 0
#     #                 each_lane_state['waitting'] = 0
#     #                 each_lane[a] = each_lane_state
#     #
#     #         intersection_road[intersection][phase] = each_lane
#     #
#     #

def parse_lanenet(intersection_road):
    for intersection, road in intersection_road.items():

        phase = {}
        for phase, v in road.items():
            if phase == 'others':
                continue
            a = v
            lane = {}
            each_lane_state = {}
            each_lane = {}
            for road in range(len(v)):
                if phase == 'PA':
                    min = 1
                    max = 3
                if phase == 'PC':
                    min = 1
                    max = 3
                if phase == 'PB':
                    min = 0
                    max = 1
                if phase == 'PD':
                    min = 0
                    max = 1
                for i in range(min, max):
                    # a=intersection[j]
                    a = str(v[road]) + '_' + str(i)
                    each_lane_state['count'] = 0
                    each_lane_state['waitting'] = 0
                    each_lane[a] = each_lane_state

            intersection_road[intersection][phase] = each_lane
    return intersection_road



    #
    #     for j in range(direction):
    #         each_lane = {}
    #         each_lane_state={}
    #         for i in range (lane_num):
    #             # a=intersection[j]
    #             a=str(road[j])+'_'+str(i)
    #             each_lane_state['count']=0
    #             each_lane_state['waitting']=0
    #             each_lane[a]=each_lane_state
    #         lane[road[j]]=each_lane
    #     intersection_road[intersection]=lane
    #
    #
    #
    #
    # '''
    #
    # '''
    #
    #
    # # 车道数量
    # lane_num = 3
    # #
    # direction = 4
    #
    # # X个路口的每个车道
    # for intersection, road in intersection_road.items():
    #
    #     phase = {}
    #     for phase, v in road.items():
    #         a = v
    #         lane = {}
    #         each_lane_state = {}
    #         each_lane = {}
    #         for road in range(len(v)):
    #             if phase == 'PA':
    #                 min = 1
    #                 max = 3
    #             if phase == 'PC':
    #                 min = 1
    #                 max = 3
    #             if phase == 'PB':
    #                 min = 0
    #                 max = 1
    #             if phase == 'PD':
    #                 min = 0
    #                 max = 1
    #             for i in range(min, max):
    #                 # a=intersection[j]
    #                 a = str(v[road]) + '_' + str(i)
    #                 each_lane_state['count'] = 0
    #                 each_lane_state['waitting'] = 0
    #                 each_lane[a] = each_lane_state
    #
    #         intersection_road[intersection][phase] = each_lane
    #
    #

def get_others(all_other,cur_inter):


    others=[]
    for other in all_other:
        other = str(other)
        other = other.replace(str(cur_inter),'')
        other = other.strip('-')
        other = other[0:2]
        others.append(other)
    return others







