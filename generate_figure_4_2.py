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

# Verified Data from YoomX Experiment Reports:
# engagement-ai/reports/video_temporal_transformer_training_report.md
# engagement-ai/reports/video_transformer_training_metrics.json
epochs = [1, 2, 3, 4, 5, 6, 7]
val_acc = [41.60, 53.65, 51.82, 52.38, 52.98, 52.32, 51.99]

# At Epoch 2 (Optimal / Saved Checkpoint):
# Post-training evaluation on full training split (16,280 sequences) = 53.84%
# Development holdout validation accuracy = 53.65%
best_epoch = 2
best_val_acc = 53.65
best_train_acc = 53.84

fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)

# Colors
val_color = '#1f77b4'       # Academic Navy Blue
train_color = '#d95f02'     # Academic Terracotta / Dark Amber
grid_color = '#e2e2e2'

# Gridlines
ax.grid(True, linestyle='--', alpha=0.65, color=grid_color, zorder=0)

# Plot Validation Accuracy Curve across all 7 epochs
line_val, = ax.plot(
    epochs, val_acc,
    color=val_color,
    linestyle='-',
    linewidth=2.4,
    marker='o',
    markersize=8.0,
    markerfacecolor=val_color,
    markeredgecolor='#0d3b66',
    markeredgewidth=1.2,
    label='Validation Accuracy (Development Holdout)',
    zorder=4
)

# Plot Training Accuracy (Verified point at Epoch 2 optimal checkpoint)
point_train = ax.scatter(
    [best_epoch], [best_train_acc],
    color=train_color,
    s=140,
    edgecolor='#8c3200',
    linewidth=1.8,
    marker='s',
    label='Training Accuracy (Verified at Best Epoch 2: 53.84%)',
    zorder=5
)

# Annotate each validation epoch point with its exact percentage
for ep, acc in zip(epochs, val_acc):
    offset_y = 7 if ep != 2 else 9
    weight = 'bold' if ep == 2 else 'normal'
    color = '#0d3b66' if ep == 2 else '#333333'
    ax.annotate(
        f"{acc:.2f}%",
        xy=(ep, acc),
        xytext=(0, offset_y),
        textcoords='offset points',
        ha='center', va='bottom',
        fontsize=9.5, fontweight=weight, color=color
    )

# Highlight Best Epoch (Epoch 2)
ax.annotate(
    f"Optimal Checkpoint (Epoch 2)\nVal Acc: {best_val_acc:.2f}% | Train Acc: {best_train_acc:.2f}%\n(Generalization Gap: 0.19%)",
    xy=(best_epoch, best_val_acc),
    xytext=(best_epoch + 0.35, best_val_acc - 14),
    arrowprops=dict(
        arrowstyle='->',
        color='#0d3b66',
        lw=1.2,
        connectionstyle='arc3,rad=-0.15'
    ),
    fontsize=9.2,
    fontweight='bold',
    color='#0d3b66',
    bbox=dict(boxstyle='square,pad=0.45', facecolor='#f0f6fc', edgecolor='#b6d3f2', linewidth=0.8),
    zorder=6
)

# Axis Configuration
ax.set_xlim(0.5, 7.5)
ax.set_ylim(0, 100)

ax.set_xlabel('Epoch', fontsize=12.5, fontweight='bold', labelpad=9, color='#111111')
ax.set_ylabel('Accuracy (%)', fontsize=12.5, fontweight='bold', labelpad=9, color='#111111')

ax.set_xticks(epochs)
ax.set_xticklabels([f"Epoch {e}" for e in epochs], fontsize=10.5, color='#222222')

y_ticks = np.arange(0, 101, 10)
ax.set_yticks(y_ticks)
ax.set_yticklabels([f"{y}%" for y in y_ticks], fontsize=10.0, color='#222222')

ax.tick_params(axis='both', which='both', length=5, width=1.0)

# Legend
legend = ax.legend(loc='lower right', frameon=True, fontsize=10.2, framealpha=0.95, edgecolor='#cccccc')
legend.get_frame().set_linewidth(0.8)

# Figure Title
plt.title('Figure 4.2: Training and Validation Accuracy',
          fontsize=14.5, fontweight='bold', pad=18, color='#111111')

# Caption text
caption_text = "Figure 4.2: Training and validation accuracy of the VideoTemporalTransformer across training epochs."
plt.figtext(0.5, 0.095, caption_text, ha='center', fontsize=9.4, fontweight='bold', color='#111111')

# Note box at bottom explaining scientific verification and unlogged intermediate train values
note_text = (
    "Scientific Experiment Notes:\n"
    "• Validation accuracy progressed from 41.60% (Epoch 1) to an optimal peak of 53.65% (Epoch 2), triggering early stopping at Epoch 7 (51.99%).\n"
    "• Evaluated on the optimal checkpoint (Epoch 2), the model achieves 53.84% Training Accuracy vs. 53.65% Validation Accuracy (gap = 0.19%).\n"
    "• In accordance with research integrity standards, intermediate training accuracies for Epochs 1 & 3–7 are not fabricated as they were unlogged during Phase 4."
)
plt.figtext(0.5, 0.022, note_text, ha='center', fontsize=8.0, color='#333333',
            bbox=dict(boxstyle='square,pad=0.5', facecolor='#fafafa', edgecolor='#d0d0d0', linewidth=0.7))

plt.subplots_adjust(bottom=0.21, top=0.92, left=0.09, right=0.95)

out_path = r'c:\Users\ASUS\OneDrive\Desktop\major-project\Figure_4.2_Training_and_Validation_Accuracy.png'
plt.savefig(out_path, dpi=300, facecolor='white', edgecolor='none')
print('Figure 4.2 generated successfully at:', out_path)

# Copy to artifact folder
artifact_dir = Path(r'C:\Users\ASUS\.gemini\antigravity\brain\ff33f5d0-a8c5-41ee-8af2-38ceeb0bdb1b')
if artifact_dir.exists():
    artifact_path = artifact_dir / 'Figure_4.2_Training_and_Validation_Accuracy.png'
    shutil.copy2(out_path, artifact_path)
    print('Copied to artifact path:', artifact_path)
