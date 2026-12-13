import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Configure matplotlib for academic publication quality
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.edgecolor'] = '#222222'
plt.rcParams['axes.linewidth'] = 1.0

# 8 models (7 literature baselines + YoomX Proposed)
models = [
    'Gupta et al. (2016)\n[LRCN Baseline]',
    'Huang et al. (2019)\n[DERN]',
    'Liao et al. (2021)\n[DFSTN]',
    'Abedi & Khan (2021)\n[ResNet + TCN]',
    'Selim et al. (2022)\n[EfficientNetB7+LSTM]',
    'Mandia et al. (2022)\n[Vision Transformer]',
    'Shiri et al. (2024)\n[EfficientNetV2-L]',
    'YoomX (Proposed)\n[VideoTransformer]'
]

# Verified reported accuracies on DAiSEE benchmark
accuracies = [57.90, 60.00, 58.84, 63.90, 67.48, 63.90, 62.11, 45.91]

# Single unified professional academic blue color for all bars
unified_blue = '#336699'
unified_edge = '#1d3f61'

fig, ax = plt.subplots(figsize=(14.2, 7.8), dpi=300)

x = np.arange(len(models))
width = 0.54

bars = ax.bar(x, accuracies, width=width, color=unified_blue, edgecolor=unified_edge, linewidth=1.3, zorder=3)

# Gridlines
ax.grid(axis='y', linestyle='--', alpha=0.45, color='#a0a0a0', zorder=0)

# Values on top of bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax.annotate(f'{acc:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 6),
                textcoords='offset points',
                ha='center', va='bottom',
                fontsize=11.2, fontweight='bold', color='#1a252c')

ax.set_ylim(0, 100)
ax.set_ylabel('Accuracy (%)', fontsize=13.5, fontweight='bold', labelpad=10, color='#111111')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=9.6, rotation=0, ha='center', color='#111111', linespacing=1.2)
ax.tick_params(axis='x', which='both', bottom=True, top=False, length=6, width=1.0)
ax.tick_params(axis='y', which='both', left=True, right=False, length=6, width=1.0, labelsize=10.5)

# Y-axis ticks every 10%
ax.set_yticks(np.arange(0, 101, 10))

# Title
plt.title('Figure 4.8: Comparison of the Proposed Framework with Recent Approaches',
          fontsize=15, fontweight='bold', pad=22, color='#111111')

# Bottom academic note
note_text = (
    "“Reported results are based on the evaluation protocols used by the respective studies; direct comparison should therefore be interpreted with caution.”\n"
    "Existing approaches process offline full RGB video frames with heavy backbones (>50–66M params). YoomX deploys a lightweight video-only\n"
    "pipeline (MediaPipe FaceMesh → 16 Visual Features → 32 Frames → VideoTemporalTransformer) designed for live edge inference (<40ms latency)."
)
plt.figtext(0.5, 0.015, note_text, ha='center', fontsize=8.4, style='italic', color='#333333',
            bbox=dict(boxstyle='square,pad=0.55', facecolor='#fafafa', edgecolor='#cccccc', linewidth=0.7))

plt.subplots_adjust(bottom=0.17, top=0.91, left=0.065, right=0.97)

out_path = r'c:\Users\ASUS\OneDrive\Desktop\major-project\Figure_4.8_Comparison_Bar_Graph.png'
plt.savefig(out_path, dpi=300, facecolor='white', edgecolor='none')
print('Single blue bar graph saved successfully to:', out_path)
