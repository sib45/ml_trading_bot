import json, pathlib, shutil
from model import _save_meta, _load_meta, retrain_if_new_data, META_PATH

#Test 1: _save_meta writes JSON with correct keys
META_PATH.parent.mkdir(exist_ok=True)
_save_meta(49)
meta = json.loads(META_PATH.read_text())
assert "trained_at" in meta, "missing trained_at"
assert meta["sample_count"] == 49, f"wrong count: {meta}"
print(f"Test 1 PASS  _save_meta wrote: {meta}")

#Test 2: _load_meta reads it back
loaded = _load_meta()
assert loaded is not None, "_load_meta returned None"
assert loaded["sample_count"] == 49
print(f"Test 2 PASS  _load_meta returned: {loaded}")

#Test 3: retrain_if_new_data returns False when data unchanged
result = retrain_if_new_data()
assert result == False, "should not retrain when count unchanged"
print(f"Test 3 PASS  no retrain when data unchanged")

#Test 4: retrain_if_new_data returns True when meta says smaller count
_save_meta(5)   # lie: pretend we only trained on 5 samples
result2 = retrain_if_new_data()
assert result2 == True, "should retrain when data grew"
print(f"Test 4 PASS  retrain triggered when data grew")

#Test 5: after retrain, meta reflects new count
meta2 = _load_meta()
assert meta2 is not None, "_load_meta returned None after retrain"
assert meta2["sample_count"] >= 49, f"meta not updated after retrain: {meta2}"
print(f"Test 5 PASS  meta updated after retrain: {meta2}")

print()
print("Smoke tests: 5/5 PASSED")
