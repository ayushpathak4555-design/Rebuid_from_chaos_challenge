

import os
import torch
import pandas as pd
import numpy as np
import random


PIECES_DIR = "OPERATION-REBUILD_FROM_CHAOS/data/pieces"
CALIB_CSV  = "OPERATION-REBUILD_FROM_CHAOS/data/history_data.csv"
OUT_MODEL  = "final_model.pth"
OUT_CSV    = "submission.csv"
N_RESTARTS = 20
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


df = pd.read_csv(CALIB_CSV)
print(f"Loaded dataset: {df.shape}")

pixel_cols = [f"pixel_{i}" for i in range(28 * 28)]
logit_cols = [f"pred_logit_{i}" for i in range(10)]

X            = torch.tensor(df[pixel_cols].values, dtype=torch.float32)
target_logits = torch.tensor(df[logit_cols].values, dtype=torch.float32)
true_labels  = torch.tensor(df["true_label"].values, dtype=torch.long)

print(f"X shape: {X.shape} | target_logits shape: {target_logits.shape}")


files = sorted(
    [f for f in os.listdir(PIECES_DIR) if f.endswith(".pth")]
)

proj, last = None, None
win, wout   = [], []

for p in files:
    pth = torch.load(os.path.join(PIECES_DIR, p), map_location="cpu")
    shape = pth['weight'].shape

    if shape == torch.Size([16, 784]):
        proj = pth
    elif shape == torch.Size([10, 16]):
        last = pth
    elif shape == torch.Size([32, 16]):
        win.append(pth)
    elif shape == torch.Size([16, 32]):
        wout.append(pth)

print(f"proj: {proj['weight'].shape}")
print(f"last: {last['weight'].shape}")
print(f"win:  {len(win)} pieces")
print(f"wout: {len(wout)} pieces")


def evaluate_reconstruction(ordered_blocks):
    curr_x = X.clone()
    curr_x = curr_x @ proj['weight'].t() + proj['bias']
    for b in ordered_blocks:
        w_in,  b_in  = b['inp_weight'], b['inp_bias']
        w_out, b_out = b['out_weight'], b['out_bias']
        curr_x = curr_x + torch.relu(curr_x @ w_in.t() + b_in) @ w_out.t() + b_out
    logits = curr_x @ last['weight'].t() + last['bias']
    return torch.mean((logits - target_logits) ** 2).item()


print("\nPairing win with wout using MSE...")
used  = set()
pairs = []

for i, wi in enumerate(win):
    best_mse = float('inf')
    best_j   = None

    for j, wo in enumerate(wout):
        if j in used:
            continue
        candidate = [{
            'inp_weight': wi['weight'], 'inp_bias':   wi['bias'],
            'out_weight': wo['weight'], 'out_bias':   wo['bias'],
        }]
        mse = evaluate_reconstruction(candidate)
        if mse < best_mse:
            best_mse = mse
            best_j   = j

    used.add(best_j)
    pairs.append({
        'inp_weight': wi['weight'],   'inp_bias':   wi['bias'],
        'out_weight': wout[best_j]['weight'], 'out_bias': wout[best_j]['bias'],
    })
    print(f"  win {i} -> wout {best_j} | MSE: {best_mse:.4f}")


print("\nRefining pairs by swapping wouts...")
improved = True
while improved:
    improved = False
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            mse_before = (evaluate_reconstruction([pairs[i]]) +
                          evaluate_reconstruction([pairs[j]]))

            new_i = {'inp_weight': pairs[i]['inp_weight'], 'inp_bias': pairs[i]['inp_bias'],
                     'out_weight': pairs[j]['out_weight'], 'out_bias': pairs[j]['out_bias']}
            new_j = {'inp_weight': pairs[j]['inp_weight'], 'inp_bias': pairs[j]['inp_bias'],
                     'out_weight': pairs[i]['out_weight'], 'out_bias': pairs[i]['out_bias']}

            mse_after = (evaluate_reconstruction([new_i]) +
                         evaluate_reconstruction([new_j]))

            if mse_after < mse_before:
                pairs[i], pairs[j] = new_i, new_j
                improved = True
                print(f"  Swapped wouts {i}<->{j} | combined MSE: {mse_after:.4f}")


print("\nSearching for best block ordering...")
best_overall_mse   = float('inf')
best_overall_order = None

for restart in range(N_RESTARTS):
    current = pairs.copy()
    random.shuffle(current)
    current_mse = evaluate_reconstruction(current)

    improved = True
    while improved:
        improved = False
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                candidate = current.copy()
                candidate[i], candidate[j] = candidate[j], candidate[i]
                mse = evaluate_reconstruction(candidate)
                if mse < current_mse:
                    current_mse = mse
                    current     = candidate
                    improved    = True

    print(f"  Restart {restart + 1}/{N_RESTARTS} | MSE: {current_mse:.6f}")

    if current_mse < best_overall_mse:
        best_overall_mse   = current_mse
        best_overall_order = current

print(f"\nBest MSE found: {best_overall_mse:.6f}")


torch.save(best_overall_order, OUT_MODEL)
print(f"Saved model to {OUT_MODEL}")


rows = []
for pos, block in enumerate(best_overall_order):
    # find original piece indices
    inp_idx = next(i for i, w in enumerate(win)
                   if torch.equal(w['weight'], block['inp_weight']))
    out_idx = next(i for i, w in enumerate(wout)
                   if torch.equal(w['weight'], block['out_weight']))
    rows.append({
        'block_index': pos,
        'inp_piece':   files[[i for i,p in enumerate(files)
                               if torch.load(os.path.join(PIECES_DIR, p),
                               map_location='cpu')['weight'].shape == torch.Size([32,16])][inp_idx]],
        'out_piece':   files[[i for i,p in enumerate(files)
                               if torch.load(os.path.join(PIECES_DIR, p),
                               map_location='cpu')['weight'].shape == torch.Size([16,32])][out_idx]],
    })

submission = pd.DataFrame(rows)
submission.to_csv(OUT_CSV, index=False)
print(f"Saved submission to {OUT_CSV}")
print("\nDone! Files ready:")
print(f"  - {OUT_MODEL}")
print(f"  - {OUT_CSV}")
