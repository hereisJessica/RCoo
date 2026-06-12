'''
DSI恢复模块，包含添加噪声、使用LSTM和Diffusion模型进行状态恢复，以及最终的融合
'''
import numpy as np
import torch
from recover.dsi_utils import store_state_comparison
from recover.build_neighbor import build_lstm_input

def add_noise_and_recover(
    state_list, args, target_inter_names, current_noise_type, all_agents_list,
    inference_model, long_state_con_dict, device, lstm_model=None, neighbor_map=None,
    max_neighbors=0, current_step=0, start_time_str=None,
    fusion_model=None, fusion_optimizer=None, fusion_loss_fn=None, train_fusion=False
):
    """
    type 0 and type 1  LSTM + Diffusion 
    """
    processed_states = []
    mse_stats = {'noise': [], 'recover': []}
    comparison_records = []
    
    if hasattr(inference_model, 'ema_model') and hasattr(inference_model.ema_model, 'n_timesteps'):
         max_t = int(inference_model.ema_model.n_timesteps) 
    else:
         max_t = 20

    use_lstm = getattr(args, "use_lstm", True)
    use_diffusion = getattr(args, "use_diffusion", True)
    use_fusion = getattr(args, "use_fusion", True)

    for i in range(len(state_list)):
        s = np.array(state_list[i], dtype=np.float32)
        s_clean = s.copy()
        s_noisy_temp = s.copy()
        
        s_diff_rec = None
        s_lstm_rec = None
        
        inter_name = all_agents_list[i].name
        
        if inter_name in target_inter_names:
            if current_noise_type == 0:
                p = 0.5
                mask = np.random.rand(s.size) < p
                s_corrupted = s.copy()
                s_corrupted[mask] = np.random.uniform(0, 100, size=mask.sum())
                s = s_corrupted
                s_noisy_temp = s.copy()

            elif current_noise_type == 1:
                 s_masked = np.zeros_like(s)
                 s = s_masked
                 s_noisy_temp = s.copy()

            if use_lstm and lstm_model is not None:
                lstm_model.eval()
                with torch.no_grad():
                    lstm_input = build_lstm_input(
                        inter_name, long_state_con_dict, neighbor_map, max_neighbors, device=device
                    )
                    s_pred = lstm_model(lstm_input).cpu().numpy().reshape(-1)
                    s_lstm_rec = s_pred
            else:
                #print(f"[Debug] Skipping LSTM recovery for {inter_name} at step {current_step}")
                s_lstm_rec = None

            if use_diffusion and inference_model is not None:
                if len(all_agents_list[i].action_store) > 0:
                    last_action_idx = int(all_agents_list[i].action_store[-1])
                    if 0 <= last_action_idx <= 3:
                        action_index = last_action_idx
                    elif 1 <= last_action_idx <= 4:
                        action_index = last_action_idx - 1
                    else:
                        action_index = max(0, min(3, last_action_idx))
                else:
                    last_action_idx = None
                    action_index = 0

                if current_step < 5 and i == 0 and inter_name in target_inter_names:
                    print(f"[Debug] step={current_step} raw_action={last_action_idx} mapped_action={action_index}")

                last_action_onehot = np.eye(4)[action_index]
                action_tensor = torch.tensor(last_action_onehot.reshape(1, -1), dtype=torch.float32).to(device)

                long_state_tensor = long_state_con_dict[inter_name]

                if current_noise_type == 0:
                    timestep = max(0, max_t - 1)
                    s_tensor = torch.tensor(s.reshape(1, -1), dtype=torch.float32).to(device)
                    s_recovered_tensor = inference_model.denoise_state(
                        s_tensor, action_tensor, long_state_tensor, timestep, method="mean"
                    )
                else:
                    mask_tensor = torch.zeros_like(torch.tensor(s.reshape(1, -1), dtype=torch.float32)).to(device)
                    s_tensor = torch.zeros_like(torch.tensor(s.reshape(1, -1), dtype=torch.float32)).to(device)
                    s_recovered_tensor = inference_model.demask_state(
                        masked_next_state=s_tensor,
                        action=action_tensor,
                        states=long_state_tensor,
                        mask=mask_tensor,
                        reverse_step=1,
                    )
            else:
                s_recovered_tensor = None

            if s_recovered_tensor is not None:
                if isinstance(s_recovered_tensor, torch.Tensor):
                    s_diff_rec = s_recovered_tensor.cpu().numpy()
                else:
                    s_diff_rec = s_recovered_tensor

                if s_diff_rec.ndim == 2 and s_diff_rec.shape[0] == 1:
                    s_diff_rec = s_diff_rec.flatten()
                
            # ===== Final fusion =====
            if use_fusion and s_lstm_rec is not None and s_diff_rec is not None and fusion_model is not None:
                fusion_model.train() if train_fusion else fusion_model.eval()
                lstm_t = torch.tensor(s_lstm_rec, dtype=torch.float32, device=device).unsqueeze(0)
                diff_t = torch.tensor(s_diff_rec, dtype=torch.float32, device=device).unsqueeze(0)

                if train_fusion and fusion_optimizer is not None and fusion_loss_fn is not None:
                    target = torch.tensor(s_clean, dtype=torch.float32, device=device).unsqueeze(0)
                    pred = fusion_model(lstm_t, diff_t)
                    loss = fusion_loss_fn(pred, target)

                    fusion_optimizer.zero_grad()
                    loss.backward()
                    fusion_optimizer.step()

                    s = pred.detach().squeeze(0).cpu().numpy()
                else:
                    with torch.no_grad():
                        s = fusion_model(lstm_t, diff_t).squeeze(0).cpu().numpy()
            else:
                if s_diff_rec is not None:
                    #print(f"[Debug] Using Diffusion recovery for {inter_name} at step {current_step}")
                    s = s_diff_rec
                elif s_lstm_rec is not None:
                    s = s_lstm_rec

            comparison_records.append([
                current_step, inter_name, current_noise_type,
                s_clean, s_noisy_temp, s_diff_rec, s_lstm_rec, s
            ])

        processed_states.append(s)
        
        noise_mse = np.mean((s_clean - s_noisy_temp) ** 2)
        recover_mse = np.mean((s_clean - s) ** 2)
        mse_stats['noise'].append(noise_mse)
        mse_stats['recover'].append(recover_mse)

    if start_time_str and comparison_records:
        store_state_comparison(comparison_records, args, start_time_str, label='dsi_train_')

    return processed_states, mse_stats