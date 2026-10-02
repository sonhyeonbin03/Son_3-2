import json, re, sys
nb = json.load(open(r"D:\홍성우\설계\3-2설계\06_trimodal_gate_observation_pilot.ipynb", encoding="utf8"))
src = "\n\n# ---CELL---\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
pat = re.compile(r"^RUN_TRIMODAL_PILOT_TRAINING = (True|False)\s*$", re.M)
assert len(pat.findall(src)) == 1
print("notebook flag:", pat.findall(src)[0])
src = pat.sub("RUN_TRIMODAL_PILOT_TRAINING = False", src)   # 검증 전용 사본에서는 항상 False
open(r"C:\Users\KonYang\AppData\Local\Temp\claude\D---------3-2--\46728cf2-9dbb-43f3-88c5-7df1eab7f8f8\scratchpad\nb06_verify_only.py", "w", encoding="utf8").write(src)
print("written", len(src))
