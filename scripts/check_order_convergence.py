import warnings, time, numpy as np
warnings.filterwarnings("ignore")
from vqaudit.data import load
from vqaudit.strong_vqa import strong_vqa_strategy, order_invariance_error

p = load("sectores"); win = p.loc["2016-12-31":"2021-12-31"]
print(f"{'K ordenes':>10s} {'error L1':>10s} {'s/rebal':>9s}")
for k in (8, 16, 32, 64, 128):
    t0 = time.time()
    err = order_invariance_error(strong_vqa_strategy(n_orders=k, n_restarts=1),
                                 win, n_trials=5)
    dt = (time.time() - t0) / 5
    print(f"{k:10d} {err:10.4f} {dt:9.2f}")
