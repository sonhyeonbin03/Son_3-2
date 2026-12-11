"""Immutable, hash-checked official single-run Test data, never used for fitting."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import pandas as pd

REQUIRED_FILES = (
    'test_final_summary.json', 'test_final_manifest.json',
    'test_predictions.csv', 'test_policy_events.csv',
    'test_ablation_events.csv', 'test_channel_sensitivity.csv',
    'test_exclusions.csv', 'test_reviewed_fn.csv', 'test_unreviewed_fn.csv'
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition: bool, msg: str):
    if not condition:
        raise ValueError(msg)


@dataclass(frozen=True)
class TestBundle:
    root: Path
    summary: dict
    manifest: dict
    predictions: pd.DataFrame
    policy: pd.DataFrame
    ablation: pd.DataFrame
    sensitivity: pd.DataFrame
    exclusions: pd.DataFrame
    events: pd.DataFrame

    def event_row(self, event: str) -> dict:
        match = self.events.loc[self.events['event'] == event]
        if len(match) != 1:
            raise KeyError('Unknown event')
        return match.iloc[0].to_dict()

    def drop_rows(self, event: str) -> pd.DataFrame:
        return self.ablation.loc[self.ablation.event == event].copy()


def load_test_bundle(folder: Path) -> TestBundle:
    folder = Path(folder).resolve()
    for filename in REQUIRED_FILES:
        require((folder / filename).is_file(), f'공식 Test 파일 누락: {filename}')
    manifest = json.loads((folder / 'test_final_manifest.json').read_text('utf-8-sig'))
    summary = json.loads((folder / 'test_final_summary.json').read_text('utf-8-sig'))
    require(manifest.get('status') == 'COMPLETED_SINGLE_FROZEN_TEST', '동결 Test 실행기록 상태 불일치')
    require(summary.get('status') == 'FROZEN_FINAL_OFFICIAL_TEST_EVALUATED_ONCE', '최종 Test 요약 상태 불일치')
    require(manifest.get('test_evaluated') is True and manifest.get('test_rerun_for_model_tuning_allowed') is False,
            '공식 Test 동결 기록이 유효하지 않습니다')
    hashes = manifest.get('output_hashes', {})
    for filename in REQUIRED_FILES:
        if filename == 'test_final_manifest.json':
            continue
        require(filename in hashes, f'결과 SHA256 목록에 없음: {filename}')
        require(sha256(folder / filename) == hashes[filename], f'공식 결과 파일이 변경됨: {filename}')
    def csv(name):
        return pd.read_csv(folder / name, dtype={'event':str,'record':str,'original_mask':str,'mask':str})
    predictions = csv('test_predictions.csv')
    policy = csv('test_policy_events.csv')
    ablation = csv('test_ablation_events.csv')
    sensitivity = csv('test_channel_sensitivity.csv')
    exclusions = csv('test_exclusions.csv')
    n = int(summary['eligible'])
    require(n == 476 and int(summary['official_total_test']) == 482, '공식 Test 집합 크기가 다릅니다')
    require(len(predictions) == len(policy) == n, '평가 가능 경보 수가 서로 다릅니다')
    require(len(exclusions) == int(summary['excluded']) == 6, '전처리 제외 경보 수 불일치')
    require(int(summary['errors']) == 0, '전처리 오류 발생')
    for name, frame in [('predictions',predictions),('policy',policy),('exclusions',exclusions)]:
        require(frame.event.is_unique, f'{name}: 중복 이벤트')
    require(set(policy.event) == set(predictions.event), '예측과 정책 이벤트가 불일치')
    require(set(exclusions.event).isdisjoint(set(predictions.event)), '제외 경보가 평가 결과에 섞였습니다')
    require(len(ablation) == 3 * n, '채널 제거는 각 평가 가능 경보 3회여야 함')
    require((ablation.groupby('event').drop_channel.nunique() == 3).all(), '채널 제거 조합 중복·누락')
    require(set(ablation.event) == set(predictions.event), '채널 제거 이벤트 ID 불일치')
    pred = predictions.set_index('event')
    pol = policy.set_index('event')
    require((pred.label == pol.loc[pred.index,'label']).all(), '라벨 불일치')
    require((pred.record == pol.loc[pred.index,'record']).all(), '기록 ID 불일치')
    require((pred['mask'] == pol.loc[pred.index,'original_mask']).all(), '채널 마스크 불일치')
    require(((pred.score_mean - pol.loc[pred.index,'baseline_score']).abs() < 1e-5).all(), '앙상블 점수 불일치')
    require(((pred.score_mean >= 0.5).astype(int) == pred.pred_at_0_5).all(), '기본 예측·점수 불일치')
    y = pred.label.astype(int); yhat = pred.pred_at_0_5.astype(int)
    cm = {'tp':int(((y==1)&(yhat==1)).sum()), 'tn':int(((y==0)&(yhat==0)).sum()),
          'fp':int(((y==0)&(yhat==1)).sum()), 'fn':int(((y==1)&(yhat==0)).sum())}
    require(all(cm[k] == int(summary['classification'][k]) for k in cm), '혼동행렬·요약 불일치')
    require(int(pol.review_candidate.sum()) == int(summary['review_policy_metrics']['review_count']), '검토 후보 수 불일치')
    require(int(((pol.baseline_fn == 1) & (pol.review_candidate == 1)).sum()) == int(summary['review_policy_metrics']['fn_reviewed']), '검토 FN 수 불일치')
    require(int(((pol.baseline_fn == 1) & (pol.review_candidate == 0)).sum()) == int(summary['review_policy_metrics']['fn_unreviewed']), '미검토 FN 수 불일치')
    merged = policy.copy()
    merged['eligible'] = True
    merged['state'] = merged.apply(_state, axis=1)
    merged['reference_label'] = merged.label.map({0:'FALSE (비VT)',1:'TRUE (VT)'})
    exc = pd.DataFrame({'event':exclusions.event,'record':exclusions.record,
                        'label':exclusions.final_decision.astype(str).str.lower().map({'true':1,'false':0}),
                        'baseline_score':float('nan'),'baseline_pred':float('nan'),
                        'baseline_fn':0,'baseline_fp':0,'original_mask':'---',
                        'max_delta':float('nan'),'margin':float('nan'),
                        'any_flip':0,'unsupported':1,'review_candidate':0,
                        'action':'excluded_no_score','eligible':False,
                        'state':'전처리 제외', 'reference_label':'FALSE (비VT)'})
    require(exc.label.notna().all(), '제외 경보 레이블 정보 없음')
    events = pd.concat([merged,exc],ignore_index=True).sort_values('event').reset_index(drop=True)
    require(events.event.is_unique and len(events) == 482, '전체 Test 경보 수 불일치')
    return TestBundle(folder,summary,manifest,predictions,policy,ablation,sensitivity,exclusions,events)


def _state(row):
    if int(row.baseline_fn):return '미탐지 FN'
    if int(row.baseline_fp):return '거짓 양성 FP'
    if int(row.label)==1:return '정분류 TP'
    return '정분류 TN'
