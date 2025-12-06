import os
import pickle
import numpy as np
import mne
from tqdm import tqdm

RAW_PATH = 'raw_sleepedf'
OUT_PATH = 'data/SleepEDF_graphs'
os.makedirs(OUT_PATH, exist_ok=True)

# Accept only NREM stages: N1, N2, N3 (binary: 0=N1, 1=N2/N3)
stage_map = {
    'Sleep stage 1': 0,
    'Sleep stage 2': 1,
    'Sleep stage 3': 1,
    'Sleep stage 4': 1  # Legacy deep sleep
}

# Standard channels for SleepEDF (feature_dim=3)
CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz', 'EOG horizontal']

def find_hypnogram(psg_filename):
    subj_id = psg_filename.split('-')[0][:6]
    for fname in os.listdir(RAW_PATH):
        if fname.startswith(subj_id) and fname.endswith('Hypnogram.edf'):
            return os.path.join(RAW_PATH, fname)
    return None

def extract_graphs(psg_file, hypnogram_file, n_nodes=100, feature_dim=3):
    try:
        raw = mne.io.read_raw_edf(psg_file, preload=True, verbose=False)
        annotations = mne.read_annotations(hypnogram_file)
        raw.set_annotations(annotations)
        
        # Pick specific channels; handle if not all available
        available_channels = [ch for ch in CHANNELS if ch in raw.ch_names]
        if len(available_channels) < feature_dim:
            print(f"⚠️ Only {len(available_channels)} channels available in {psg_file}; skipping.")
            return []
        raw.pick_channels(available_channels)
        raw.resample(100)  # 100Hz standard

        epochs = mne.make_fixed_length_epochs(raw, duration=30.0, preload=True, verbose=False)
        epoch_starts = epochs.events[:, 0] / raw.info['sfreq']

        labels = []
        for start_time in epoch_starts:
            label = -1
            for annot in raw.annotations:
                if annot['onset'] <= start_time < annot['onset'] + annot['duration']:
                    label = stage_map.get(annot['description'], -1)
                    break
            labels.append(label)

        graphs = []
        for i, segment in enumerate(epochs.get_data()):
            if labels[i] == -1:
                continue
            # segment shape: (n_chans=3, n_times=3000)
            signal = segment.T  # Transpose to (3000, 3)
            total_points = signal.shape[0]

            if total_points < n_nodes:
                print(f"⚠️ Skipping epoch {i}: too few samples ({total_points})")
                continue

            # Subsample to n_nodes (every 3000/100=30th point)
            reshaped = signal[::(total_points // n_nodes), :].astype(np.float32)  # (100, 3)
            if reshaped.shape[0] > n_nodes:
                reshaped = reshaped[:n_nodes]  # Trim if needed
            elif reshaped.shape[0] < n_nodes:
                # Pad with zeros if undersampled
                pad_shape = (n_nodes - reshaped.shape[0], feature_dim)
                reshaped = np.vstack([reshaped, np.zeros(pad_shape)])

            adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)  # Complete graph

            graphs.append({
                'adj': adj,
                'features': reshaped,
                'label': labels[i]
            })

        return graphs
    except Exception as e:
        print(f"❌ Error processing {psg_file}: {e}")
        return []

# Run extraction over all EDF files
graph_id = 0
edf_files = sorted([f for f in os.listdir(RAW_PATH) if f.endswith('PSG.edf')])

for f in tqdm(edf_files):
    print(f"\n🔍 Processing {f}")
    psg_path = os.path.join(RAW_PATH, f)
    hyp_path = find_hypnogram(f)

    if hyp_path is None:
        print(f"❌ Hypnogram not found for {f}")
        continue

    graphs = extract_graphs(psg_path, hyp_path)
    print(f"✅ Extracted {len(graphs)} graphs from {f}")

    for g in graphs:
        out_path = os.path.join(OUT_PATH, f'graph_{graph_id}.pkl')
        with open(out_path, 'wb') as out:
            pickle.dump(g, out)
        graph_id += 1

print(f"\n🎉 Done! {graph_id} labeled graph files created in '{OUT_PATH}'.")