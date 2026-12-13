import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import shutil
from pathlib import Path

# Publication-grade typography and aesthetic styles
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.edgecolor'] = '#222222'
plt.rcParams['axes.linewidth'] = 1.0

# Data provided by user
labels = [
    'LRCN Baseline [1]\n(2016)',
    'DERN (Huang et al.)\n(2019)',
    'DFSTN (Liao et al.)\n(2021)',
    'ResNet + TCN [25]\n(2021)',
    'EfficientNetB7+LSTM\n(Selim et al., 2022)',
    'Vision Transformer\n(Mandia et al., 2022)',
    'EfficientNetV2-L\n(Shiri et al., 2024)',
    'Proposed YoomX\n(2026, 16 Landmarks)'
]

accuracies = [57.90, 60.00, 58.84, 63.90, 67.48, 63.90, 62.11, 59.54]

# Academic color palette: baseline models in classic academic steel blue, Proposed YoomX highlighted in rich navy/teal
colors = ['#4a7bb0'] * 7 + ['#1e466e']
edge_colors = ['#2c4f73'] * 7 + ['#0d2238']

fig, ax = plt.subplots(figsize=(14.5, 7.8), dpi=300)

x = np.arange(len(labels))
width = 0.52

bars = ax.bar(x, accuracies, width=width, color=colors, edgecolor=edge_colors, linewidth=1.4, zorder=3)

# Add subtle gridlines behind bars
ax.grid(axis='y', linestyle='--', alpha=0.5, color='#c8c8c8', zorder=0)

# Values on top of each bar
for i, (bar, acc) in enumerate(zip(bars, accuracies)):
    height = bar.get_height()
    font_weight = 'bold' if i == 7 else 'semibold'
    text_color = '#0d2238' if i == 7 else '#222222'
    ax.annotate(f'{acc:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 6),
                textcoords='offset points',
                ha='center', va='bottom',
                fontsize=11.0, fontweight=font_weight, color=text_color)

# Axis configuration
ax.set_ylim(0, 85)
ax.set_ylabel('4-Class Engagement Accuracy (%)', fontsize=13.0, fontweight='bold', labelpad=12, color='#111111')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.4, ha='center', color='#111111', linespacing=1.25)
ax.tick_params(axis='x', which='both', bottom=True, top=False, length=6, width=1.0)
ax.tick_params(axis='y', which='both', left=True, right=False, length=6, width=1.0, labelsize=10.5)

ax.set_yticks(np.arange(0, 86, 10))

# Title & Subtitle
plt.title('Comparison of Proposed YoomX with Recent Approaches on DAiSEE Dataset',
          fontsize=14.5, fontweight='bold', pad=22, color='#111111')

# Bottom academic comparison note
note_text = (
    "Note: Existing approaches utilize compute-heavy 2D/3D CNNs and Vision Transformers (50M–66M parameters) operating on raw RGB frames.\n"
    "In contrast, the Proposed YoomX utilizes a lightweight VideoTemporalTransformer (400K parameters) trained on 16 facial/head landmarks\n"
    "extracted via MediaPipe FaceMesh at 8 FPS, achieving 59.54% accuracy while operating with <40ms latency for live WebRTC conferencing."
)
plt.figtext(0.5, 0.015, note_text, ha='center', fontsize=8.6, style='italic', color='#333333',
            bbox=dict(boxstyle='square,pad=0.55', facecolor='#fbfbfb', edgecolor='#cccccc', linewidth=0.7))

plt.subplots_adjust(bottom=0.17, top=0.91, left=0.065, right=0.97)

out_path = Path(r'c:\Users\ASUS\OneDrive\Desktop\major-project\Figure_4.8_Comparison_Bar_Graph.png')
plt.savefig(out_path, dpi=300, facecolor='white', edgecolor='none')
print('Chart generated successfully at:', out_path)

# Copy to conversation artifact directory
artifact_dir = Path(r'C:\Users\ASUS\.gemini\antigravity-ide\brain\bda8a8c8-77df-45ee-8cdc-7e5dc3b11581')
if artifact_dir.exists():
    artifact_path = artifact_dir / 'Figure_4.8_Comparison_Bar_Graph.png'
    shutil.copy2(out_path, artifact_path)
    print('Copied to artifact path:', artifact_path)
