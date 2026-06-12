"""
包含了构建邻居关系图和生成LSTM输入的函数，主要用于处理交通网络中的交叉口和道路数据。
"""
import json
import numpy as np
import torch
from collections import deque

def build_neighbor_map(roadnet_path):
    with open(roadnet_path, 'r') as f:
        data = json.load(f)

    road_to_intersections = {}
    intersections = data.get('intersections', [])
    valid_intersections = set()

    for inter in intersections:
        if not inter.get('virtual', False):
            valid_intersections.add(inter['id'])
        
        for road_id in inter.get('roads', []):
            if road_id not in road_to_intersections:
                road_to_intersections[road_id] = []
            road_to_intersections[road_id].append(inter['id'])

    neighbors = {inter_id: set() for inter_id in valid_intersections}

    for road_id, connected_inters in road_to_intersections.items():
        if len(connected_inters) >= 2:
            for i in range(len(connected_inters)):
                for j in range(i + 1, len(connected_inters)):
                    u = connected_inters[i]
                    v = connected_inters[j]
                    if u in neighbors and v in neighbors:
                        neighbors[u].add(v)
                        neighbors[v].add(u)

    return neighbors


def build_lstm_input(inter_name, long_state_con_dict, neighbor_map, max_neighbors, device=None):
    def to_history_array(value):
        if isinstance(value, torch.Tensor):
            return value.squeeze(0).detach().cpu().numpy()
        if isinstance(value, deque):
            return np.array(list(value))
        if isinstance(value, list):
            return np.array(value)
        if isinstance(value, np.ndarray):
            return value
        raise TypeError(f"Unsupported history type: {type(value)}")

    self_hist = to_history_array(long_state_con_dict[inter_name])
    neighbor_hists = []

    if neighbor_map and inter_name in neighbor_map:
        for neighbor_id in sorted(neighbor_map[inter_name]):
            if neighbor_id in long_state_con_dict:
                neighbor_hists.append(to_history_array(long_state_con_dict[neighbor_id]))

    neighbor_hists = neighbor_hists[:max_neighbors]

    while len(neighbor_hists) < max_neighbors:
        neighbor_hists.append(np.zeros_like(self_hist))

    concat = np.concatenate([self_hist] + neighbor_hists, axis=1)
    tensor = torch.from_numpy(concat).float().unsqueeze(0)

    if device is not None:
        tensor = tensor.to(device)

    return tensor



def build_stformer_inputs(inter_name, long_state_con_dict, neighbor_map, max_neighbors, device=None):
    """
    为 STFormer 构建输入:
    - self_hist:  [1, T, 8]
    - neighbor_x: [1, K, T, 8]
    - neighbor_mask: [1, K]
    """
    def to_history_array(value):
        if isinstance(value, torch.Tensor):
            return value.squeeze(0).detach().cpu().numpy()
        if isinstance(value, deque):
            return np.array(list(value))
        if isinstance(value, list):
            return np.array(value)
        if isinstance(value, np.ndarray):
            return value
        raise TypeError(f"Unsupported history type: {type(value)}")

    self_hist = to_history_array(long_state_con_dict[inter_name])  # [T, 8]

    neighbor_hists = []
    neighbor_mask = []

    if neighbor_map and inter_name in neighbor_map:
        for neighbor_id in sorted(neighbor_map[inter_name]):
            if neighbor_id in long_state_con_dict:
                neighbor_hists.append(to_history_array(long_state_con_dict[neighbor_id]))
                neighbor_mask.append(1)

    neighbor_hists = neighbor_hists[:max_neighbors]
    neighbor_mask = neighbor_mask[:max_neighbors]

    while len(neighbor_hists) < max_neighbors:
        neighbor_hists.append(np.zeros_like(self_hist))
        neighbor_mask.append(0)

    self_hist_t = torch.from_numpy(self_hist).float().unsqueeze(0)                # [1, T, 8]
    neighbor_x_t = torch.from_numpy(np.stack(neighbor_hists)).float().unsqueeze(0) # [1, K, T, 8]
    neighbor_mask_t = torch.tensor(neighbor_mask, dtype=torch.float32).unsqueeze(0)

    if device is not None:
        self_hist_t = self_hist_t.to(device)
        neighbor_x_t = neighbor_x_t.to(device)
        neighbor_mask_t = neighbor_mask_t.to(device)

    return self_hist_t, neighbor_x_t, neighbor_mask_t