# Enhanced dataloader.py with flexible data_dir resolution and filename compatibility
import os
import numpy as np

def _resolve_data_dir_and_files(data_dir: str):
    """
    Resolve the actual directory containing train data and find compatible filenames.

    Supports:
    - data_dir directly contains standard files (trunk_coords.npy, outputs.npy, frames_outputs_channels.txt, obs_indices.npy)
    - data_dir/train_data contains the files
    - data_dir may contain prepare_data_from_odbs outputs with 'deeponet_' prefixes:
      deeponet_trunk_coords.npy, deeponet_outputs.npy, deeponet_outputs_channels.txt, deeponet_node_list.pkl, deeponet_loads_placeholder.npy
    Returns a tuple (resolved_dir, found_paths_dict).
    """
    candidates = [data_dir, os.path.join(data_dir, "train_data")]
    for cand in candidates:
        # Try to detect presence of trunk + outputs + channels (allow multiple name variants)
        trunk_names = ["trunk_coords.npy", "deeponet_trunk_coords.npy", "deeponet_trunk_coords.npy"]
        outputs_names = ["outputs.npy", "deeponet_outputs.npy", "deeponet_outputs.npy"]
        channels_names = ["frames_outputs_channels.txt", "frames_outputs_channels.txt", "deeponet_outputs_channels.txt", "deeponet_outputs_channels.txt", "frames_outputs_channels.txt"]
        obs_names = ["obs_indices.npy", "obs_indices.npy"]

        found = {}
        for n in trunk_names:
            p = os.path.join(cand, n)
            if os.path.exists(p):
                found['trunk'] = p
                break
        for n in outputs_names:
            p = os.path.join(cand, n)
            if os.path.exists(p):
                found['outputs'] = p
                break
        for n in channels_names:
            p = os.path.join(cand, n)
            if os.path.exists(p):
                found['channels'] = p
                break
        for n in obs_names:
            p = os.path.join(cand, n)
            if os.path.exists(p):
                found['obs'] = p
                break

        if 'trunk' in found and 'outputs' in found and 'channels' in found:
            return cand, found

    # If not found, raise informative error listing checks
    raise FileNotFoundError(
        f"Could not find required train data files in '{data_dir}' or '{os.path.join(data_dir,'train_data')}'.\n"
        "Expected one of trunk_coords.npy / deeponet_trunk_coords.npy and outputs.npy / deeponet_outputs.npy and frames_outputs_channels.txt / deeponet_outputs_channels.txt.\n"
        "If you used prepare_data_from_odbs.py, point --data_dir to the folder that contains the deeponet_*.npy / .txt files (e.g. data/)."
    )

def load_data_dir(data_dir: str):
    """
    Unified loader for train_data folder. Compatible with both:
     - standard layout (trunk_coords.npy, outputs.npy, frames_outputs_channels.txt, obs_indices.npy)
     - prepare_data_from_odbs export (deeponet_trunk_coords.npy, deeponet_outputs.npy, deeponet_outputs_channels.txt, deeponet_node_list.pkl, ...)

    Returns:
      trunk_coords (np.ndarray float32),
      outputs (np.memmap or ndarray),
      channels (list[str]),
      obs_idx (np.ndarray int),
      E_indices (list[int]),
      scaler (dict or None),
      frame_index_map (list tuples) or None
    """
    resolved_dir, found = _resolve_data_dir_and_files(data_dir)

    trunk_path = found['trunk']
    outputs_path = found['outputs']
    channels_path = found['channels']
    obs_path = found.get('obs', None)
    scaler_path = os.path.join(resolved_dir, "scaler.npz")
    fim_path = os.path.join(resolved_dir, "frame_index_map.pkl")

    # load trunk coords
    trunk_coords = np.load(trunk_path).astype(np.float32)
    outputs = np.load(outputs_path, mmap_mode='r')
    with open(channels_path, 'r', encoding='utf-8') as f:
        channels = [ln.strip() for ln in f if ln.strip()]

    # obs indices: if not provided, generate a default (first min(200,n_nodes) nodes) and save it for reproducibility
    if obs_path is None or not os.path.exists(obs_path):
        n_nodes = trunk_coords.shape[0]
        n_obs = min(200, n_nodes)
        obs_idx = np.arange(n_obs, dtype=np.int64)
        try:
            np.save(os.path.join(resolved_dir, "obs_indices.npy"), obs_idx)
            print(f"[dataloader] obs_indices.npy not found — generated default first {n_obs} indices and saved to {os.path.join(resolved_dir, 'obs_indices.npy')}")
        except Exception:
            print("[dataloader] Warning: failed to save generated obs_indices.npy (permission?)")
    else:
        obs_idx = np.load(obs_path).astype(np.int64)

    E_indices = [i for i, c in enumerate(channels) if c.startswith('E')]

    scaler = None
    if os.path.exists(scaler_path):
        try:
            s = np.load(scaler_path)
            scaler = {
                'branch_mean': s['branch_mean'],
                'branch_std': s['branch_std'],
                'target_mean': s['target_mean'],
                'target_std': s['target_std']
            }
        except Exception:
            print("[dataloader] Warning: failed to read scaler.npz; continuing with scaler=None")

    frame_index_map = None
    if os.path.exists(fim_path):
        try:
            import pickle
            with open(fim_path, "rb") as f:
                frame_index_map = pickle.load(f)
        except Exception:
            print("[dataloader] Warning: failed to read frame_index_map.pkl")

    return trunk_coords, outputs, channels, obs_idx, E_indices, scaler, frame_index_map