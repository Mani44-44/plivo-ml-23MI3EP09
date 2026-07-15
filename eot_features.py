"""Feature extraction for end-of-turn (EOT) detection.

Design principles
------------------
1. CAUSALITY: every feature uses ONLY audio in [0, pause_start). We never
   touch pause_end (that is future information for a hold pause)[cite: 4].
2. LANGUAGE-AGNOSTIC: no ASR, no lexical/word features.
3. WHOLE-TURN CONTEXT: running statistics to normalize per-speaker levels[cite: 4].
"""
import numpy as np
import librosa

from starter_features import (
    load_wav, speech_before, frames, frame_energy_db, f0_contour, autocorr_f0,
    FRAME_MS, HOP_MS,
)

WINDOW_S = 1.5
MID_S = 0.5             # 500ms window for medium-range prosodic arc
FINAL_S = 0.2           # 200ms window for crisp final boundary dynamics
FINAL_VOICED_S = 0.3    # window for voicing-fraction-near-pause[cite: 4]


def _slope(y):
    """Least-squares slope of y over evenly spaced samples; 0 if <2 points[cite: 4]."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=np.float64)
    x = x - x.mean()
    denom = np.sum(x * x)
    if denom <= 0:
        return 0.0
    return float(np.sum(x * (y - y.mean())) / denom)


def _trailing_voiced_f0_slope(f0):
    """Computes F0 slope ONLY over the final contiguous voiced run."""
    run = []
    for v in f0[::-1]:
        if v > 0:
            run.append(v)
        else:
            break
    if len(run) < 2:
        return 0.0
    run.reverse()
    return _slope(run)


def _longest_voiced_run_s(f0, hop_ms=HOP_MS):
    """Length (s) of the longest contiguous voiced run in this f0 contour[cite: 4]."""
    voiced = f0 > 0
    best = cur = 0
    for v in voiced:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best * hop_ms / 1000.0


def _trailing_voiced_run_s(f0, hop_ms=HOP_MS):
    """Length (s) of the voiced run touching the END of the window[cite: 4]."""
    n = 0
    for v in f0[::-1] > 0:
        if v:
            n += 1
        else:
            break
    return n * hop_ms / 1000.0


class TurnState:
    """Accumulates causal, turn-level running statistics[cite: 4]."""

    def __init__(self):
        self.energies = []   
        self.f0s = []         
        self.voiced_runs = []  

    def energy_z(self, val):
        if len(self.energies) < 2:
            return 0.0
        m, s = np.mean(self.energies), np.std(self.energies) + 1e-6
        return float((val - m) / s)

    def f0_z(self, val):
        if len(self.f0s) < 2 or val == 0:
            return 0.0
        m, s = np.mean(self.f0s), np.std(self.f0s) + 1e-6
        return float((val - m) / s)

    def voiced_run_ratio(self, val):
        if not self.voiced_runs:
            return 1.0
        m = np.mean(self.voiced_runs) + 1e-6
        return float(val / m)

    def update(self, mean_energy, mean_f0, longest_voiced_run):
        self.energies.append(mean_energy)
        if mean_f0 > 0:
            self.f0s.append(mean_f0)
        self.voiced_runs.append(longest_voiced_run)


FEATURE_NAMES = [
    "energy_final_mean", "energy_mid_mean", "energy_final_slope", "energy_diff_mean", "energy_z",
    "f0_final_mean", "f0_trailing_slope", "f0_range", "f0_z",
    "voiced_frac_final", "voiced_frac_window",
    "trailing_voiced_run_s", "longest_voiced_run_s", "voiced_run_ratio",
    "zcr_mean", "zcr_final_mean", "mfcc_1", "mfcc_2", "mfcc_3", "rolloff_mean",
    "pause_index", "pause_start_s", "log_pause_start_s", "context_s",
]


def extract_features(x, sr, pause_start, pause_index, state: TurnState):
    """Compute the feature vector for ONE pause[cite: 4]."""
    seg = speech_before(x, sr, pause_start, window_s=WINDOW_S)
    context_s = len(seg) / sr

    if len(seg) < int(sr * 0.05):
        # essentially no audio context (e.g. pause at the very start)[cite: 4]
        feats = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        feats[FEATURE_NAMES.index("pause_index")] = pause_index
        feats[FEATURE_NAMES.index("pause_start_s")] = pause_start
        feats[FEATURE_NAMES.index("log_pause_start_s")] = np.log1p(pause_start)
        feats[FEATURE_NAMES.index("context_s")] = context_s
        state.update(0.0, 0.0, 0.0)
        return feats

    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)

    # Safely configure librosa spectral parameters for short audio clips
    n_fft = min(int(sr * 0.025), len(seg))
    hop_length = int(sr * 0.010)

    if n_fft > 0:
        zcr = librosa.feature.zero_crossing_rate(y=seg, frame_length=n_fft, hop_length=hop_length)[0]
        mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=3, n_fft=n_fft, hop_length=hop_length)
        rolloff = librosa.feature.spectral_rolloff(y=seg, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    else:
        zcr = np.zeros(1)
        mfcc = np.zeros((3, 1))
        rolloff = np.zeros(1)

    n_final_e = max(1, int(FINAL_S * 1000 / HOP_MS))
    n_mid_e = max(1, int(MID_S * 1000 / HOP_MS))
    
    e_final = e[-n_final_e:]
    e_mid = e[-n_mid_e:]
    
    energy_final_mean = float(e_final.mean()) if len(e_final) else 0.0
    energy_mid_mean = float(e_mid.mean()) if len(e_mid) else 0.0
    energy_final_slope = _slope(e_final)
    
    # Energy velocity (first derivative) over final window
    e_diff = np.diff(e_final) if len(e_final) > 1 else np.zeros(1)
    energy_diff_mean = float(np.mean(e_diff))

    n_final_v = max(1, int(FINAL_VOICED_S * 1000 / HOP_MS))
    f0_final = f0[-n_final_v:]
    voiced_final = f0_final[f0_final > 0]
    
    f0_final_mean = float(voiced_final.mean()) if len(voiced_final) else 0.0
    f0_trailing_slope = _trailing_voiced_f0_slope(f0)

    voiced_all = f0[f0 > 0]
    f0_range = float(voiced_all.max() - voiced_all.min()) if len(voiced_all) >= 2 else 0.0

    voiced_frac_final = float((f0_final > 0).mean()) if len(f0_final) else 0.0
    voiced_frac_window = float((f0 > 0).mean()) if len(f0) else 0.0

    trailing_run = _trailing_voiced_run_s(f0)
    longest_run = _longest_voiced_run_s(f0)

    zcr_mean = float(np.mean(zcr))
    zcr_final_mean = float(np.mean(zcr[-n_final_e:])) if len(zcr) >= n_final_e else zcr_mean
    mfcc_means = mfcc.mean(axis=1).tolist()
    rolloff_mean = float(np.mean(rolloff))

    energy_z = state.energy_z(energy_final_mean)
    f0_z = state.f0_z(f0_final_mean)
    voiced_run_ratio = state.voiced_run_ratio(trailing_run)

    feats = np.array([
        energy_final_mean, energy_mid_mean, energy_final_slope, energy_diff_mean, energy_z,
        f0_final_mean, f0_trailing_slope, f0_range, f0_z,
        voiced_frac_final, voiced_frac_window,
        trailing_run, longest_run, voiced_run_ratio,
        zcr_mean, zcr_final_mean, mfcc_means[0], mfcc_means[1], mfcc_means[2], rolloff_mean,
        float(pause_index), float(pause_start), float(np.log1p(pause_start)),
        float(context_s),
    ], dtype=np.float32)

    state.update(energy_final_mean, f0_final_mean, longest_run)
    return feats


def extract_all_for_turn(x, sr, pauses_sorted_by_index):
    """pauses_sorted_by_index: list of (pause_index, pause_start) for ONE
    turn, in increasing pause_index order. Returns list of feature vectors
    in the same order[cite: 4]."""
    state = TurnState()
    out = []
    for pidx, pstart in pauses_sorted_by_index:
        out.append(extract_features(x, sr, pstart, pidx, state))
    return out