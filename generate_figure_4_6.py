import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import shutil
from pathlib import Path

# Configure publication-quality typography and styles
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.edgecolor'] = '#222222'
plt.rcParams['axes.linewidth'] = 1.0

# Exact verified results from Phase 4 & Phase 9D reports:
# engagement-ai/reports/phase9d_results.md
# engagement-ai/reports/phase9_model_analysis_and_improvement_report.md
models = [
    "Baseline v1\n(Active Model)",
    "Candidate A\n(CE Repro)",
    "Candidate B\n(Focal Loss)",
    "Candidate C\n(Label Smooth)",
    "Candidate D\n(Ordinal Aux Loss)"
]

loss_descriptions = [
    "CE + Class Weights (Phase 4)",
    "CE + Class Weights (Phase 9D)",
    "Focal Loss (γ=2) + Weights",
    "Label Smoothing (ε=0.1)",
    "CE + 0.5·MSE + Weights"
]

accuracy = [53.65, 57.91, 54.72, 2.32, 59.54]
macro_f1 = [50.52, 47.51, 47.02, 7.22, 50.63]
bal_acc  = [55.15, 47.86, 52.38, 23.81, 50.59]

x = np.arange(len(models))
width = 0.26

fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)

# Academic Color Palette
acc_color = '#1f77b4'       # Academic Blue (Accuracy)
f1_color  = '#2ca02c'       # Academic Forest Green (Macro F1)
bal_color = '#d95f02'       # Academic Terracotta / Amber (Balanced Acc)
grid_color = '#e2e2e2'

ax.grid(axis='y', linestyle='--', alpha=0.65, color=grid_color, zorder=0)

# Grouped Bars
bars_acc = ax.bar(x - width, accuracy, width, label='Development Accuracy (%)',
                  color=acc_color, edgecolor='#0d3b66', linewidth=1.2, zorder=3)
bars_f1  = ax.bar(x, macro_f1, width, label='Macro F1-Score (%) [Primary Metric]',
                  color=f1_color, edgecolor='#1b5e20', linewidth=1.2, zorder=3)
bars_bal = ax.bar(x + width, bal_acc, width, label='Balanced Accuracy (%)',
                  color=bal_color, edgecolor='#8c3200', linewidth=1.2, zorder=3)

# Annotations on top of bars
def annotate_bars(bars, color, offset=4):
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, offset),
                textcoords='offset points',
                ha='center', va='bottom',
                fontsize=8.5, fontweight='bold', color=color
            )

annotate_bars(bars_acc, '#0d3b66')
annotate_bars(bars_f1, '#1b5e20')
annotate_bars(bars_bal, '#8c3200')

# Highlight Candidate D Winner vs Baseline v1
ax.annotate(
    "Candidate D: Highest Dev Accuracy (59.54%)\n& Dev Macro F1 (50.63%)",
    xy=(4 - width/2, 59.54),
    xytext=(2.6, 68.0),
    arrowprops=dict(
        arrowstyle='->',
        color='#1b5e20',
        lw=1.2,
        connectionstyle='arc3,rad=-0.12'
    ),
    fontsize=8.8,
    fontweight='bold',
    color='#1b5e20',
    bbox=dict(boxstyle='square,pad=0.4', facecolor='#f0fdf4', edgecolor='#86efac', linewidth=0.8),
    zorder=6
)

# Highlight Baseline v1 Balanced Accuracy
ax.annotate(
    "Baseline v1: Highest Balanced Accuracy (55.15%)\n(Retained for Production Deployment)",
    xy=(0 + width, 55.15),
    xytext=(0.25, 74.0),
    arrowprops=dict(
        arrowstyle='->',
        color='#8c3200',
        lw=1.2,
        connectionstyle='arc3,rad=0.15'
    ),
    fontsize=8.8,
    fontweight='bold',
    color='#8c3200',
    bbox=dict(boxstyle='square,pad=0.4', facecolor='#fff7ed', edgecolor='#fdba74', linewidth=0.8),
    zorder=6
)

# Axis Configuration
ax.set_ylim(0, 85)
ax.set_ylabel('Performance Metric Score (%)', fontsize=12.5, fontweight='bold', labelpad=9, color='#111111')
ax.set_xlabel('Experimental Candidate Architecture / Loss Function', fontsize=12.5, fontweight='bold', labelpad=9, color='#111111')

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10.5, color='#111111')

y_ticks = np.arange(0, 86, 10)
ax.set_yticks(y_ticks)
ax.set_yticklabels([f"{y}%" for y in y_ticks], fontsize=10.0, color='#222222')

ax.tick_params(axis='both', which='both', length=5, width=1.0)

# Legend
legend = ax.legend(loc='upper right', frameon=True, fontsize=9.8, framealpha=0.95, edgecolor='#cccccc')
legend.get_frame().set_linewidth(0.8)

# Title
plt.title('Figure 4.6: Comparison of Experimental Models',
          fontsize=14.5, fontweight='bold', pad=18, color='#111111')

# Caption text
caption_text = "Figure 4.6: Performance comparison of experimental loss formulation models evaluated on the development holdout."
plt.figtext(0.5, 0.095, caption_text, ha='center', fontsize=9.4, fontweight='bold', color='#111111')

# Note box at bottom explaining scientific findings
note_text = (
    "Scientific Experiment Notes:\n"
    "• Candidate D achieved the highest raw Accuracy (59.54%) and Dev Macro F1 (50.63%) by penalizing distance across ordinal engagement levels.\n"
    "• Candidate C (Label Smoothing) experienced complete majority collapse (Accuracy = 2.32%) due to conflicts with extreme class skew.\n"
    "• Baseline v1 achieved superior minority class sensitivity (55.15% Balanced Accuracy, 66.7% Very Low Recall), justifying its retention as active production model."
)
plt.figtext(0.5, 0.022, note_text, ha='center', fontsize=8.0, color='#333333',
            bbox=dict(boxstyle='square,pad=0.5', facecolor='#fafafa', edgecolor='#d0d0d0', linewidth=0.7))

plt.subplots_adjust(bottom=0.21, top=0.92, left=0.08, right=0.95)

out_png = r'c:\Users\ASUS\OneDrive\Desktop\major-project\Figure_4.6_Comparison_of_Experimental_Models.png'
plt.savefig(out_png, dpi=300, facecolor='white', edgecolor='none')
print('Figure 4.6 generated successfully at:', out_png)

# Copy to artifact folder
artifact_dir = Path(r'C:\Users\ASUS\.gemini\antigravity\brain\ff33f5d0-a8c5-41ee-8af2-38ceeb0bdb1b')
if artifact_dir.exists():
    shutil.copy2(out_png, artifact_dir / 'Figure_4.6_Comparison_of_Experimental_Models.png')
    print('Copied to artifact path.')
