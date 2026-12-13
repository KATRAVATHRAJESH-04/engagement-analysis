import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import shutil
from pathlib import Path

# Set publication-quality typography and styles
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.edgecolor'] = '#222222'
plt.rcParams['axes.linewidth'] = 1.0

# Exact verified loss curves from:
# engagement-ai/reports/video_transformer_training_metrics.json
# engagement-ai/reports/video_temporal_transformer_training_report.md
epochs = [1, 2, 3, 4, 5, 6, 7]
train_loss = [1.3456, 1.2029, 1.1128, 1.0606, 1.0021, 0.9607, 0.9084]
val_loss = [1.1979, 1.0534, 1.0868, 0.9964, 1.0390, 1.0260, 1.1049]

fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)

# Colors
train_color = '#d95f02'     # Academic Terracotta / Dark Amber
val_color = '#1f77b4'       # Academic Navy Blue
grid_color = '#e2e2e2'

# Gridlines
ax.grid(True, linestyle='--', alpha=0.65, color=grid_color, zorder=0)

# Plot Training Loss Curve
line_train, = ax.plot(
    epochs, train_loss,
    color=train_color,
    linestyle='-',
    linewidth=2.4,
    marker='s',
    markersize=8.0,
    markerfacecolor=train_color,
    markeredgecolor='#8c3200',
    markeredgewidth=1.2,
    label='Training Loss',
    zorder=4
)

# Plot Validation Loss Curve
line_val, = ax.plot(
    epochs, val_loss,
    color=val_color,
    linestyle='-',
    linewidth=2.4,
    marker='o',
    markersize=8.0,
    markerfacecolor=val_color,
    markeredgecolor='#0d3b66',
    markeredgewidth=1.2,
    label='Validation Loss (Development Holdout)',
    zorder=4
)

# Precise non-overlapping annotations for Training Loss
train_offsets = {
    1: (0, 8, 'bottom'),
    2: (0, 8, 'bottom'),
    3: (0, 8, 'bottom'),
    4: (0, 8, 'bottom'),
    5: (0, -15, 'top'),
    6: (0, -15, 'top'),
    7: (0, -15, 'top'),
}
for ep, t_val in zip(epochs, train_loss):
    dx, dy, va = train_offsets[ep]
    ax.annotate(
        f"{t_val:.4f}",
        xy=(ep, t_val),
        xytext=(dx, dy),
        textcoords='offset points',
        ha='center', va=va,
        fontsize=9.2, fontweight='bold', color='#8c3200'
    )

# Precise non-overlapping annotations for Validation Loss
val_offsets = {
    1: (0, -15, 'top'),
    2: (-8, -13, 'top'),
    3: (0, -15, 'top'),
    4: (0, -15, 'top'),
    5: (0, 8, 'bottom'),
    6: (0, 8, 'bottom'),
    7: (10, 2, 'bottom'),
}
for ep, v_val in zip(epochs, val_loss):
    dx, dy, va = val_offsets[ep]
    ha = 'left' if ep == 7 else 'center'
    weight = 'bold' if ep == 2 else 'normal'
    color = '#0d3b66' if ep == 2 else '#1f4e79'
    ax.annotate(
        f"{v_val:.4f}",
        xy=(ep, v_val),
        xytext=(dx, dy),
        textcoords='offset points',
        ha=ha, va=va,
        fontsize=9.2, fontweight=weight, color=color
    )

# Highlight Best Epoch (Epoch 2: Optimal Checkpoint)
best_epoch = 2
ax.annotate(
    "Optimal Model Checkpoint (Epoch 2)\nTrain Loss: 1.2029 | Val Loss: 1.0534\n(Highest Dev Macro F1: 0.5052)",
    xy=(best_epoch, val_loss[best_epoch - 1]),
    xytext=(best_epoch + 0.15, 0.86),
    arrowprops=dict(
        arrowstyle='->',
        color='#0d3b66',
        lw=1.2,
        connectionstyle='arc3,rad=-0.12'
    ),
    fontsize=9.2,
    fontweight='bold',
    color='#0d3b66',
    bbox=dict(boxstyle='square,pad=0.45', facecolor='#f0f6fc', edgecolor='#b6d3f2', linewidth=0.8),
    zorder=6
)

# Annotate Early Stopping point
ax.annotate(
    "Early Stopping Triggered (Epoch 7)\nPatience = 5 epochs without Macro F1 gain",
    xy=(7, val_loss[-1]),
    xytext=(4.9, 1.24),
    arrowprops=dict(
        arrowstyle='->',
        color='#555555',
        lw=1.2,
        connectionstyle='arc3,rad=-0.15'
    ),
    fontsize=8.8,
    style='italic',
    color='#333333',
    bbox=dict(boxstyle='square,pad=0.4', facecolor='#fafafa', edgecolor='#d0d0d0', linewidth=0.7),
    zorder=6
)

# Axis Configuration
ax.set_xlim(0.5, 7.6)
ax.set_ylim(0.80, 1.45)

ax.set_xlabel('Epoch', fontsize=12.5, fontweight='bold', labelpad=9, color='#111111')
ax.set_ylabel('Loss (Cross-Entropy)', fontsize=12.5, fontweight='bold', labelpad=9, color='#111111')

ax.set_xticks(epochs)
ax.set_xticklabels([f"Epoch {e}" for e in epochs], fontsize=10.5, color='#222222')

y_ticks = np.arange(0.80, 1.46, 0.10)
ax.set_yticks(y_ticks)
ax.set_yticklabels([f"{y:.2f}" for y in y_ticks], fontsize=10.0, color='#222222')

ax.tick_params(axis='both', which='both', length=5, width=1.0)

# Legend
legend = ax.legend(loc='upper right', frameon=True, fontsize=10.5, framealpha=0.95, edgecolor='#cccccc')
legend.get_frame().set_linewidth(0.8)

# Figure Title
plt.title('Figure 4.5: Training and Validation Loss',
          fontsize=14.5, fontweight='bold', pad=18, color='#111111')

# Caption text
caption_text = "Figure 4.5: Training and validation loss of the VideoTemporalTransformer across training epochs."
plt.figtext(0.5, 0.095, caption_text, ha='center', fontsize=9.4, fontweight='bold', color='#111111')

# Note box at bottom explaining training dynamics
note_text = (
    "Scientific Experiment Notes:\n"
    "• Training loss converges steadily from 1.3456 (Epoch 1) down to 0.9084 (Epoch 7) under class-weighted Cross-Entropy optimization.\n"
    "• Validation loss reaches its optimal performance basin at Epoch 2 (1.0534, best Macro F1 = 0.5052) and minimum at Epoch 4 (0.9964).\n"
    "• Early stopping terminated training after Epoch 7 to prevent overfitting as validation loss began to diverge (1.1049)."
)
plt.figtext(0.5, 0.022, note_text, ha='center', fontsize=8.0, color='#333333',
            bbox=dict(boxstyle='square,pad=0.5', facecolor='#fafafa', edgecolor='#d0d0d0', linewidth=0.7))

plt.subplots_adjust(bottom=0.21, top=0.92, left=0.09, right=0.95)

out_path = r'c:\Users\ASUS\OneDrive\Desktop\major-project\Figure_4.5_Training_and_Validation_Loss.png'
plt.savefig(out_path, dpi=300, facecolor='white', edgecolor='none')
print('Figure 4.5 generated successfully at:', out_path)

# Copy to artifact folder
artifact_dir = Path(r'C:\Users\ASUS\.gemini\antigravity\brain\ff33f5d0-a8c5-41ee-8af2-38ceeb0bdb1b')
if artifact_dir.exists():
    artifact_path = artifact_dir / 'Figure_4.5_Training_and_Validation_Loss.png'
    shutil.copy2(out_path, artifact_path)
    print('Copied to artifact path:', artifact_path)
