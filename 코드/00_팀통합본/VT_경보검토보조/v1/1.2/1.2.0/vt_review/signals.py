"""경보 이후 샘플을 읽지 않는 구간 추출과 기술 품질 관찰."""
from pathlib import Path
import hashlib
import numpy as np
from .metadata import DataContractError

def bounds(fs, signal_length, alarm_seconds=300, window_seconds=10):
    if not np.isclose(fs, 250):
        raise DataContractError(f'예상 250 Hz와 다릅니다: {fs}')
    start = round((alarm_seconds-window_seconds)*fs)
    stop = round(alarm_seconds*fs)
    if not (0 <= start < stop <= signal_length):
        raise DataContractError(f'입력 길이 부족: [{start}, {stop}), 전체 {signal_length}')
    return start, stop

def select_channels(names, priority):
    normalized = [s.strip().upper() for s in names]
    ecg = []
    for candidate in priority:
        ecg.extend(i for i, name in enumerate(normalized) if name == candidate.upper() and i not in ecg)
    ecg = ecg[:2]
    ppg = next((i for i, name in enumerate(normalized) if name in {'PLETH', 'PPG'}), None)
    if len(ecg) < 2:
        raise DataContractError(f'지원하는 ECG 유도 2개를 찾지 못함: {names}. 임의로 다른 신호를 ECG로 사용하지 않습니다.')
    return ecg, ppg

def quality_stats(values, fs):
    x = np.asarray(values, dtype=float)
    finite = np.isfinite(x)
    y = x[finite]
    adjacent = finite[1:] & finite[:-1]
    equal = adjacent & (np.diff(x) == 0)
    longest, current = 0, 0
    for flag in equal:
        current = current+1 if flag else 0
        longest = max(longest, current)
    lo, hi = (float(y.min()), float(y.max())) if y.size else (None, None)
    repeated_extrema = float(np.mean((y==lo)|(y==hi))) if y.size else None
    stats = {'non_finite_ratio': float(1-finite.mean()),
             'flatline_pair_ratio': float(equal.mean()) if equal.size else 0.0,
             'longest_constant_seconds': (longest+1)/fs if longest else 0.0,
             'repeated_extrema_ratio': repeated_extrema,
             'minimum': lo, 'maximum': hi,
             'availability': int(y.size >= 2)}
    flags = []
    if not y.size: flags.append('유한한 샘플 없음')
    elif not finite.all(): flags.append('비유한값 포함')
    if stats['longest_constant_seconds'] >= 0.5: flags.append('동일값 0.5초 이상 지속')
    stats['flags'] = flags
    # 반복 극값 비율은 ADC 포화를 확정하는 지표가 아니다. 현재는 관찰값만 제공한다.
    return stats

def read_window(stem, config):
    import wfdb
    stem = Path(stem)
    header = wfdb.rdheader(str(stem))
    start, stop = bounds(header.fs, header.sig_len, config['alarm_seconds'], config['window_seconds'])
    ecg, ppg = select_channels(header.sig_name, config['ecg_priority'])
    indices = ecg + ([] if ppg is None else [ppg])
    record = wfdb.rdrecord(str(stem), sampfrom=start, sampto=stop, channels=indices, physical=True)
    if record.p_signal.shape != (stop-start, len(indices)):
        raise DataContractError(f'예상과 다른 입력 크기: {record.p_signal.shape}')
    channels, mask = [], []
    for j, original_index in enumerate(indices):
        values = record.p_signal[:, j]
        stats = quality_stats(values, header.fs)
        mask.append(stats['availability'])
        channels.append({'slot': 'ECG'+str(j+1) if j<2 else 'PPG',
                         'name': record.sig_name[j], 'unit': record.units[j],
                         'original_index': original_index, 'quality': stats,
                         'values': [float(v) if np.isfinite(v) else None for v in values]})
    if ppg is None:
        mask.append(0)
        channels.append({'slot': 'PPG', 'name': '미제공', 'unit': '', 'original_index': None,
                         'quality': {'availability': 0, 'flags': ['채널 미제공']}, 'values': []})
    source_files = [stem.with_suffix('.hea')]
    for name in sorted(set(header.file_name)):
        f = (stem.parent/name).resolve()
        if f.parent != stem.parent.resolve():
            raise DataContractError('헤더의 파형 경로가 기록 폴더 밖을 가리킵니다.')
        source_files.append(f)
    return {'sample_rate': header.fs, 'start_sample': start, 'stop_sample_exclusive': stop,
            'start_seconds': start/header.fs, 'stop_seconds_exclusive': stop/header.fs,
            'samples_per_channel': stop-start, 'mask': mask,
            'model_status': 'not_trained', 'prediction': None,
            'input_sha256': hashlib.sha256(np.asarray(record.p_signal,dtype='<f8').tobytes()).hexdigest(),
            'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
            'channels': channels}
