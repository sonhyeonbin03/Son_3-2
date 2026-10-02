import time, json, re
import numpy as np, torch, torch.nn as nn

# 04b Notebook의 모델 정의를 그대로 가져온다(학습 데이터·결과 파일은 사용/변경하지 않는다).
nb = json.load(open(r"D:\홍성우\설계\3-2설계\04b_m0_baseline_data_integrity_v2.ipynb", encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
a = src.index("class Conv1DEncoder"); b = src.index("def set_all_seeds")
ns = {"nn": nn, "torch": torch}
exec(src[a:b], ns)
M0 = ns["M0Baseline"]
dev = torch.device("cuda")

# 1) 시간 규모 plausibility: 27 batch(batch 32) fp16 AMP 학습 step, 매 step loss.item()으로 동기화
torch.manual_seed(0)
m = M0(6, 54, num_classes=3).to(dev)
opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda", enabled=True)
crit = nn.CrossEntropyLoss()
xe = torch.randn(32, 6, 10000, device=dev); xi = torch.randn(32, 54, 1000, device=dev); y = torch.randint(0, 3, (32,), device=dev)
for _ in range(3):  # warmup
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.float16):
        l = crit(m(xe, xi)[0], y)
    scaler.scale(l).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(27):
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.float16):
        l = crit(m(xe, xi)[0], y)
    l.item()
    scaler.scale(l).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize(); dt = time.perf_counter() - t0
print("27 step(batch 32, AMP, 데이터 이동 제외) 소요: %.3f s = %.1f ms/step (참고: 기록된 train 시간은 epoch당 약 0.16 s = 학습 27 step + 검증 약 7 batch)" % (dt, dt / 27 * 1000))

# 2) GradScaler skip 의미 검증: inf gradient -> optimizer step 미수행 + scale 감소
torch.manual_seed(1)
m = M0(6, 54, num_classes=3).to(dev)
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda", enabled=True)
def one(inject_inf):
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.float16):
        l = crit(m(xe, xi)[0], y)
    scaler.scale(l).backward()
    if inject_inf:
        next(m.parameters()).grad.view(-1)[0] = float("inf")
    before = [p.detach().clone() for p in m.parameters()]
    sc0 = scaler.get_scale()
    scaler.step(opt); scaler.update()
    changed = any(not torch.equal(b_, p) for b_, p in zip(before, m.parameters()))
    return sc0, scaler.get_scale(), changed
print("정상 step   : (scale 전, 후, 파라미터 변경) =", one(False))
print("inf grad step: (scale 전, 후, 파라미터 변경) =", one(True))
print("정상 step   : (scale 전, 후, 파라미터 변경) =", one(False))
