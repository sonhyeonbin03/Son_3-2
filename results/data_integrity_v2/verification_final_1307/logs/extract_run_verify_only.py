import json, re, sys
# 04b Notebook의 코드 셀을 이어붙여 검증 전용 스크립트를 만든다.
# 학습 플래그 줄은 검증 전용 사본에서 항상 False로 만든다(Notebook 파일은 수정하지 않는다).
nb = json.load(open(r"D:\홍성우\설계\3-2설계\04b_m0_baseline_data_integrity_v2.ipynb", encoding="utf8"))
parts = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
src = "\n\n# ---CELL---\n\n".join(parts)
pat = re.compile(r"^RUN_FULL_M0_V2_TRAINING = (True|False)\s*$", re.M)
assert len(pat.findall(src)) == 1, "flag line count"
print("notebook flag value:", pat.findall(src)[0])
src = pat.sub("RUN_FULL_M0_V2_TRAINING = False", src)
out = r"C:\Users\KonYang\AppData\Local\Temp\claude\D---------3-2--\46728cf2-9dbb-43f3-88c5-7df1eab7f8f8\scratchpad\nb04b_verify_only.py"
open(out, "w", encoding="utf8").write(src)
print("written", len(src))
