import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sc
import pandas as pd
from scipy.signal import correlate, find_peaks, butter, filtfilt, iirnotch
from scipy.ndimage import median_filter
val = sc.loadmat("ecg_data/106.mat")
ecg = val['val']
ann = pd.read_csv(
    "ecg_data/106NV.txt",
    sep=r"\s+",
    header=None,
    names=["sample", "type"]
)
fs = 360
PRE, POST = 30, 70
PRE2, POST2 = 10, 110

def preprocess_ecg(signal, fs=360):
    window = 71
    baseline = median_filter(signal, size=window)
    signal = signal - baseline
    nyquist = 0.5 * fs
    b, a = butter(4, [0.5 / nyquist, 40.0 / nyquist], btype='band')
    signal = filtfilt(b, a, signal)
    b_n, a_n = iirnotch(60.0, 30.0, fs)
    signal = filtfilt(b_n, a_n, signal)
    return signal

def refine_r_peak(signal, index, window=15):
    start = max(0, index - window)
    end = min(len(signal), index + window)
    region = signal[start:end]
    if len(region) == 0:
        return index
    return start + np.argmax(np.abs(region))

def remove_outlier_beats(beats, threshold=2.0):
    if len(beats) <= 3:
        return beats
    mean = np.mean(beats, axis=0)
    correlations = np.array([
        np.dot(b, mean) / (np.linalg.norm(b) * np.linalg.norm(mean) + 1e-10)
        for b in beats
    ])
    mask = correlations > (correlations.mean() - threshold * correlations.std())
    filtered = [b for b, m in zip(beats, mask) if m]
    return filtered if filtered else beats

def create_templates(signal, annotations, pre=PRE, post=POST, num_templates=30):
    templates = {}
    for bt in ['N', 'V']:
        ann_samples = annotations[annotations["type"] == bt]["sample"].values
        beats = []
        for ann_idx in ann_samples[:num_templates]:
            r_ref = refine_r_peak(signal, int(ann_idx))
            start, end = r_ref - pre, r_ref + post
            if start < 0 or end > len(signal):
                continue
            seg = signal[start:end]
            if len(seg) == pre + post:
                seg = seg - np.mean(seg)
                if np.linalg.norm(seg) > 0:
                    seg = seg / np.linalg.norm(seg)
                beats.append(seg)
        beats = remove_outlier_beats(beats)
        template = np.mean(beats, axis=0)
        template = template - np.mean(template)
        template = template / np.linalg.norm(template)
        templates[bt] = template
    return templates

def create_templates_polarity_normalized(signal, annotations, pre=PRE2, post=POST2, num_templates=30):
    templates = {}
    for bt in ['N', 'V']:
        ann_samples = annotations[annotations["type"] == bt]["sample"].values
        polarities = []
        for ann_idx in ann_samples[:num_templates]:
            r_ref = refine_r_peak(signal, int(ann_idx))
            if 0 <= r_ref < len(signal):
                polarities.append(np.sign(signal[r_ref]))
        polarities = np.array(polarities)
        dominant_sign = 1 if np.sum(polarities > 0) >= np.sum(polarities < 0) else -1
        beats = []
        for ann_idx in ann_samples[:num_templates]:
            r_ref = refine_r_peak(signal, int(ann_idx))
            start, end = r_ref - pre, r_ref + post
            if start < 0 or end > len(signal):
                continue
            seg = signal[start:end].copy()
            current_sign = np.sign(signal[r_ref])
            if current_sign != 0 and current_sign != dominant_sign:
                seg = -seg
            seg = seg - np.mean(seg)
            if np.linalg.norm(seg) > 0:
                seg = seg / np.linalg.norm(seg)
            beats.append(seg)
        if len(beats) == 0:
            continue
        beats = remove_outlier_beats(beats)
        template = np.mean(beats, axis=0)
        template = template - np.mean(template)
        template = template / np.linalg.norm(template)
        if template[pre] < 0:
            template = -template
        templates[bt] = template
    return templates

def normalized_sliding_correlation(signal, template):
    tlen = len(template)
    n = len(signal) - tlen + 1
    if n <= 0:
        return np.array([]), np.array([])

    template_centered = template - np.mean(template)

    cumsum = np.cumsum(np.insert(signal, 0, 0))
    cumsum_sq = np.cumsum(np.insert(signal ** 2, 0, 0))
    window_sum = (cumsum[tlen:] - cumsum[:-tlen])[:n]
    window_sq = (cumsum_sq[tlen:] - cumsum_sq[:-tlen])[:n]
    window_mean = window_sum / tlen
    window_var = np.maximum(window_sq / tlen - window_mean ** 2, 1e-12)
    window_std = np.sqrt(window_var)

    raw_corr = correlate(signal, template_centered, mode='valid')
    correlation = raw_corr / (window_std * tlen *
                              (np.linalg.norm(template_centered) / np.sqrt(tlen)) + 1e-12)
    correlation = np.abs(correlation)
    return correlation, window_std

def detect_beats_channel2(signal, templates, pre, fs=360, min_rr_ms=400, threshold=0.6,
                          prominence=0.2, min_energy_ratio=0.3, amp_threshold=76.0):
    min_distance = int(min_rr_ms / 1000 * fs)
    global_std = np.std(signal)

    corrs = {}
    ref_std = None
    for bt, template in templates.items():
        corr, win_std = normalized_sliding_correlation(signal, template)
        corrs[bt] = corr
        if ref_std is None:
            ref_std = win_std

    combined = np.maximum(*corrs.values()) if len(corrs) == 2 else list(corrs.values())[0]
    energy_mask = ref_std >= (min_energy_ratio * global_std)
    masked_combined = np.where(energy_mask, combined, -1)
    peaks, _ = find_peaks(masked_combined, height=threshold, distance=min_distance,
                          prominence=prominence)

    detected = {'N': [], 'V': []}
    for pk in peaks:
        seg = signal[pk:pk + len(templates['N'])]
        if len(seg) != len(templates['N']):
            continue
        abs_amp = abs(seg[pre] if pre < len(seg) else seg[len(seg) // 2])
        label = 'V' if abs_amp > amp_threshold else 'N'
        detected[label].append(pk)

    return {bt: np.array(v) for bt, v in detected.items()}, corrs, peaks

def detect_beats(signal, templates, fs=360, min_rr_ms=400, threshold=0.6, prominence=0.2):
    min_distance = int(min_rr_ms / 1000 * fs)

    corrs = {}
    for bt, template in templates.items():
        c = correlate(signal, template, mode='valid')
        corrs[bt] = (c - c.min()) / (c.max() - c.min()) if c.max() > c.min() else np.zeros_like(c)

    combined = np.maximum(*corrs.values()) if len(corrs) == 2 else list(corrs.values())[0]
    peaks, _ = find_peaks(combined, height=threshold, distance=min_distance,
                          prominence=prominence)

    detected = {'N': [], 'V': []}
    bt_names = list(corrs.keys())
    for pk in peaks:
        scores = {bt: corrs[bt][pk] for bt in bt_names}
        best = max(scores, key=scores.get)
        detected[best].append(pk)

    return {bt: np.array(v) for bt, v in detected.items()}, corrs, peaks


def evaluate(detected, annotations, offset, tolerance=20):
    stats = {}
    for bt in ['N', 'V']:
        det_peaks = detected.get(bt, np.array([])) + offset
        true_peaks = annotations[annotations["type"] == bt]["sample"].values
        hits = sum(1 for ref in true_peaks
                   if len(det_peaks) > 0 and np.any(np.abs(det_peaks - ref) < tolerance))
        n_det, n_true = len(det_peaks), len(true_peaks)
        precision = hits / n_det if n_det > 0 else 0
        recall = hits / n_true if n_true > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        stats[bt] = {'detected': n_det, 'true': n_true, 'hits': hits,
                     'precision': precision, 'recall': recall, 'f1': f1}
    return stats


def visualize(signal, detected, templates, corrs, annotations, pre, fs=360,
              start_idx=56842, end_idx=60432, title=""):
    fig, axes = plt.subplots(3, 1, figsize=(16, 11))
    fig.suptitle(title, fontsize=13)

    t = np.arange(end_idx - start_idx) / fs

    axes[0].plot(t, signal[start_idx:end_idx], color='black', lw=1, label='Signal')
    for bt, color, marker in [('N', 'green', '^'), ('V', 'red', 'v')]:
        for pk in detected.get(bt, []):
            real_pk = pk + pre
            if start_idx <= real_pk < end_idx:
                axes[0].plot((real_pk - start_idx) / fs, signal[real_pk], marker,
                             color=color, markersize=9)
    for _, row in annotations.iterrows():
        if start_idx <= row["sample"] < end_idx:
            c = 'green' if row["type"] == 'N' else 'red'
            axes[0].axvline((row["sample"] - start_idx) / fs, color=c, alpha=0.15, ls='--')
    axes[0].set_title('Signal z detektiranimi utripi (^=N, v=V, črtkano=reference)')
    axes[0].set_ylabel('Amplituda')

    for bt, color in [('N', 'green'), ('V', 'red')]:
        if bt in corrs:
            seg_start = max(0, start_idx - pre)
            seg_end = end_idx - pre
            c_seg = corrs[bt][seg_start:seg_end]
            t_c = np.arange(len(c_seg)) / fs
            axes[1].plot(t_c, c_seg, color=color, alpha=0.7, lw=1, label=f'{bt} korelacija')
    axes[1].set_title('Normalizirane korelacije')
    axes[1].set_ylabel('Korelacija')
    axes[1].legend(fontsize=8)

    for bt, color in [('N', 'green'), ('V', 'red')]:
        if bt in templates:
            axes[2].plot(templates[bt], color=color, lw=2, label=f'{bt} template')
    axes[2].set_title('Normalizirani templati')
    axes[2].set_xlabel('Vzorci')
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    #plt.savefig(f"kanal_{title.split()[-1]}.png", dpi=120)
    plt.show()
    plt.close(fig)

THRESHOLD_CH1 = 0.519
THRESHOLD_CH2 = 0.778
AMP_THRESHOLD = 78.0

if __name__ == "__main__":
    all_results = {}

    for ch in range(2):
        signal_raw = ecg[ch].astype(float)
        signal_filt = preprocess_ecg(signal_raw, fs)
        print(f"\nKanal {ch + 1}")

        if ch == 0:
            templates = create_templates(signal_filt, ann, pre=PRE, post=POST)
            threshold = THRESHOLD_CH1
            detected, corrs, peaks = detect_beats(
                signal_filt, templates, fs,
                threshold=threshold, prominence=threshold * 0.3
            )
            offset = PRE
        else:
            templates = create_templates_polarity_normalized(signal_filt, ann, pre=PRE2, post=POST2)
            threshold = THRESHOLD_CH2
            detected, corrs, peaks = detect_beats_channel2(
                signal_filt, templates, PRE2, fs,
                threshold=threshold, prominence=threshold * 0.3,
                amp_threshold=AMP_THRESHOLD
            )
            offset = PRE2

        stats = evaluate(detected, ann, offset=offset)
        all_results[ch] = stats

        for bt in ['N', 'V']:
            s = stats[bt]
            print(f"  {bt}: detekt={s['detected']:4d}  res={s['true']:4d}  "
                  f"zadetki={s['hits']:4d}  P={s['precision']:.3f}  "
                  f"R={s['recall']:.3f}  F1={s['f1']:.3f}")

        visualize(signal_filt, detected, templates, corrs, ann, offset, fs,
                  title=f"Kanal {ch + 1}")
