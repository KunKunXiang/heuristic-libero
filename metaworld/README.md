# Heuristic Learning on Meta-World MT10

Pure-code Heuristic Learning policies for **Meta-World MT10** (v3, `seed=42`, MuJoCo 3.3).

- Standard 39-dim observation vector ONLY (`obs[0:3]` TCP, `obs[3]` gripper, `obs[4:7]` object, `obs[36:39]` goal).
- Zero neural networks, zero runtime LLM calls, zero privileged simulator internals.

## Results (`policies/stage1_v4.py`, 10 Tasks × 50 = 500 Episodes)

| Task | `dev` (0–24) | `test` (25–49) | All 50 eps | Avg Steps |
| :--- | :---: | :---: | :---: | :---: |
| `reach-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 30.0 |
| `push-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 82.8 |
| `pick-place-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 102.3 |
| `door-open-v3` | 22/25 (88.0%) | 22/25 (88.0%) | **44/50 (88.0%)** | 141.1 |
| `drawer-open-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 117.3 |
| `drawer-close-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 37.2 |
| `button-press-topdown-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 74.0 |
| `peg-insert-side-v3` | 24/25 (96.0%) | 25/25 (100.0%) | **49/50 (98.0%)** | 156.2 |
| `window-open-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 69.8 |
| `window-close-v3` | 25/25 (100.0%) | 25/25 (100.0%) | **50/50 (100.0%)** | 73.4 |
| **Total** | **246/250 (98.40%)** | **247/250 (98.80%)** | **493/500 (98.60%)** | **88.4** |

## Iteration History

| Policy | `dev` (250) | `test` (250) | Key Change |
| :--- | :---: | :---: | :--- |
| `stage1_v1` | 221/250 (88.4%) | — | Initial 10-task FSM; 7/10 tasks at 100% immediately |
| `stage1_v2` | 203/250 (81.2%) | — | Tested slip-reset logic; found premature reset broke pull tasks |
| `stage1_v3` | 204/250 (81.6%) | 203/250 (81.2%) | Peg drop recovery hit 25/25 test |
| **`stage1_v4`** | **246/250 (98.4%)** | **247/250 (98.8%)** | Exact drawer handle offset `(0, -0.02, -0.02)` + clean door arc pull |

## Reproduce

```bash
PYTHONPATH=. conda run -n metaworld python eval_harness.py \
  --policy policies.stage1_v4 --split all --out_dir runs/repro_all500
```
