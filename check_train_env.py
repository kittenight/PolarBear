import importlib.util
import os
import site
import sys

print("python =", sys.executable)
print("ENABLE_USER_SITE =", site.ENABLE_USER_SITE)
print("user site in sys.path =", any("AppData\\Roaming" in p for p in sys.path))
print("PYTHONUTF8 =", os.environ.get("PYTHONUTF8"))
print("PYTHONPATH =", os.environ.get("PYTHONPATH"))

for name in ["torch", "transformers", "peft", "accelerate", "datasets", "bitsandbytes", "trl"]:
    spec = importlib.util.find_spec(name)
    print(f"{name:14} =", spec.origin if spec else None)
