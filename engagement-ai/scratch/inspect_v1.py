import torch

d = torch.load("checkpoints/video_temporal_transformer_daisee_v1.pt", map_location="cpu")
print("v1 keys:", list(d.keys()))
for k in ["versions", "hyperparameters", "epoch", "metrics", "loss_function"]:
    if k in d:
        print(f"{k}: {d[k]}")
