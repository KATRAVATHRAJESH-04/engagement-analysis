import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Configure matplotlib for academic publication quality
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.edgecolor'] = '#222222'
plt.rcParams['axes.linewidth'] = 1.0

# 4 DAiSEE engagement classes in order
classes = ['Very Low', 'Low', 'High', 'Very High']

# Exact verified counts from YoomX DAiSEE training dataset (Total = 3,618 clips)
counts = [27, 151, 1683, 1757]
total_clips = sum(counts)
percentages = [(c / total_clips) * 100 for c in counts]

# Single unified professional academic blue color
bar_color = '#336699'
edge_color = '#1d3f61'

fig, ax = plt.subplots(figsize=(10.2, 6.6), dpi=300)

x = np.arange(len(classes))
width = 0.52

bars = ax.bar(x, counts, width=width, color=bar_color, edgecolor=edge_color, linewidth=1.3, zorder=3)

# Gridlines
ax.grid(axis='y', linestyle='--', alpha=0.45, color='#a0a0a0', zorder=0)

# Values on top of bars: exact count and percentage
for bar, count, pct in zip(bars, counts, percentages):
    height = bar.get_height()
    # Format count with comma for thousands
    formatted_count = f"{count:,}"
    label_text = f"{formatted_count}\n({pct:.2f}%)"
    ax.annotate(label_text,
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 6),
                textcoords='offset points',
                ha='center', va='bottom',
                fontsize=11.0, fontweight='bold', color='#1a252c', linespacing=1.15)

# Axis configurations
ax.set_ylim(0, 2100)
ax.set_ylabel('Number of Samples', fontsize=13.0, fontweight='bold', labelpad=10, color='#111111')
ax.set_xlabel('Engagement Class', fontsize=13.0, fontweight='bold', labelpad=10, color='#111111')
ax.set_xticks(x)
ax.set_xticklabels(classes, fontsize=11.5, fontweight='normal', color='#111111')
ax.tick_params(axis='x', which='both', bottom=True, top=False, length=6, width=1.0)
ax.tick_params(axis='y', which='both', left=True, right=False, length=6, width=1.0, labelsize=10.5)

# Y-axis ticks
ax.set_yticks(np.arange(0, 2101, 250))

# Title
plt.title('Figure 4.1: Class Distribution Analysis of the DAiSEE Dataset',
          fontsize=14.5, fontweight='bold', pad=20, color='#111111')

# Note box at bottom
note_text = (
    '“The distribution illustrates the class imbalance present in the DAiSEE training data, which is considered during model training and evaluation.”\n'
    '(Total Training Clips: N = 3,618 | Sequences across 5 sliding windows: N = 18,090)'
)
plt.figtext(0.5, 0.015, note_text, ha='center', fontsize=8.6, style='italic', color='#333333',
            bbox=dict(boxstyle='square,pad=0.5', facecolor='#fafafa', edgecolor='#cccccc', linewidth=0.7))

plt.subplots_adjust(bottom=0.16, top=0.91, left=0.10, right=0.95)

out_path = r'c:\Users\ASUS\OneDrive\Desktop\major-project\Figure_4.1_Class_Distribution_DAiSEE.png'
plt.savefig(out_path, dpi=300, facecolor='white', edgecolor='none')
print('Figure 4.1 bar graph saved successfully to:', out_path)
