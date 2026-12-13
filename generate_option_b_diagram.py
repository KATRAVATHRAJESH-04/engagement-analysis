import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import shutil

# Set publication style typography
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'

fig = plt.figure(figsize=(19.5, 9.8), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.axis('off')

# Color palette matching user's diagram
c_blue = '#e3effb'      # Light Blue (Inputs)
c_orange = '#fdebd8'    # Light Orange/Peach (Preprocessing & MHA box)
c_green = '#e2f4df'     # Light Green (Video encoder, Add&Norm, Outputs)
c_purple = '#eedefa'    # Light Purple (Linear proj, MLP)
c_yellow = '#fdf4c7'    # Light Yellow (Token embeddings)
c_red = '#f9d2ce'       # Light Red/Coral (Audio model, MHA inner, Estimation head)
c_border = '#222222'

def draw_box(x, y, w, h, bg, text, title='', subtext='', radius=0.015, lw=1.2, font_size=10.5):
    # draw fancy rounded box
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.005,rounding_size={radius}",
        facecolor=bg, edgecolor=c_border, linewidth=lw, zorder=2
    )
    ax.add_patch(rect)
    
    # Text
    lines = []
    if title:
        lines.append(title)
        lines.append("") # spacer
    if text:
        lines.extend(text.split('\n'))
    if subtext:
        lines.append(subtext)
        
    full_text = "\n".join(lines)
    cx = x + w / 2.0
    cy = y + h / 2.0
    weight = 'bold' if title and not text else 'normal'
    ax.text(cx, cy, full_text, ha='center', va='center', fontsize=font_size, color='#111111', zorder=3, linespacing=1.22)
    return rect

def draw_arrow(x1, y1, x2, y2, color='#222222', lw=1.3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
                zorder=4)

# ==================== MAIN CONTAINER ====================
main_box = patches.Rectangle((0.01, 0.36), 0.98, 0.62, facecolor='#ffffff', edgecolor='#111111', linewidth=1.8, zorder=1)
ax.add_patch(main_box)

# Main Title
ax.text(0.025, 0.945, "Multimodal Transformer Architecture (YoomX Implementation)", fontsize=18, fontweight='bold', color='#111111')

# ----------------- VIDEO BRANCH -----------------
# 1. Video Input
draw_box(0.025, 0.73, 0.08, 0.12, c_blue, "Video Input\n(Frame sequence)\n$T \\times H \\times W \\times 3$", font_size=9.2)
draw_arrow(0.105, 0.79, 0.122, 0.79)

# 2. Frame Preprocessing
draw_box(0.122, 0.69, 0.11, 0.20, c_orange, "• 8 FPS Sampling\n• Face Detection\n• MediaPipe 478 pts\n• Resizing & Norm", title="Frame Preprocessing", font_size=8.8)
draw_arrow(0.232, 0.79, 0.252, 0.79)

# 3. Video Feature Encoder Container
vf_enc = patches.Rectangle((0.252, 0.66), 0.27, 0.25, facecolor=c_green, edgecolor='#2e7d32', linewidth=1.1, linestyle='--', zorder=1)
ax.add_patch(vf_enc)
ax.text(0.387, 0.885, "Video Feature Encoder", ha='center', fontsize=10.5, fontweight='bold', color='#1b5e20')

# Inside Video Encoder: MediaPipe Landmark Extractor
draw_box(0.262, 0.69, 0.115, 0.17, '#c8e6c9', "MediaPipe FaceMesh\n(16 Landmark\nBehavioral Features)\n$T \\times 16$", font_size=8.6)
draw_arrow(0.377, 0.775, 0.395, 0.775)

# Linear Projection
draw_box(0.395, 0.725, 0.052, 0.10, c_purple, "Linear\nProjection", font_size=8.5)
draw_arrow(0.447, 0.775, 0.462, 0.775)

# Video Token Embeddings
draw_box(0.462, 0.70, 0.052, 0.15, c_yellow, "Video Token\nEmbeddings\n$T \\times d_{model}$", font_size=8.2)
draw_arrow(0.514, 0.775, 0.536, 0.775)

# Video Positional Encoding (+)
ax.plot(0.543, 0.775, marker='o', markersize=14, markerfacecolor='#ffffff', markeredgecolor='#222222', markeredgewidth=1.3, zorder=5)
ax.text(0.543, 0.775, "+", ha='center', va='center', fontsize=12, fontweight='bold', zorder=6)
ax.text(0.543, 0.84, "Positional\nEncoding", ha='center', fontsize=8.0, style='italic', color='#333333')
draw_arrow(0.543, 0.825, 0.543, 0.79)
draw_arrow(0.551, 0.775, 0.575, 0.775)

# ----------------- AUDIO BRANCH -----------------
# 1. Audio Input
draw_box(0.025, 0.45, 0.08, 0.12, c_blue, "Audio Input\n(Webcam / Mic)\n$T_a \\times 1$", font_size=9.2)
draw_arrow(0.105, 0.51, 0.122, 0.51)

# 2. Audio Preprocessing
draw_box(0.122, 0.41, 0.11, 0.20, c_orange, "• Noise reduction\n• 16 kHz resample\n• Mel-spectrogram\n• Normalization", title="Audio Preprocessing", font_size=8.8)
draw_arrow(0.232, 0.51, 0.252, 0.51)

# 3. Audio Feature Encoder Container
af_enc = patches.Rectangle((0.252, 0.38), 0.27, 0.25, facecolor=c_green, edgecolor='#2e7d32', linewidth=1.1, linestyle='--', zorder=1)
ax.add_patch(af_enc)
ax.text(0.387, 0.605, "Audio Feature Encoder", ha='center', fontsize=10.5, fontweight='bold', color='#1b5e20')

# Pretrained Audio Model
draw_box(0.262, 0.41, 0.115, 0.17, c_red, "Pretrained Audio\n(Wav2Vec2 / Whisper\nAcoustic Prosody)\n$T_a \\times D_a$", font_size=8.5)
draw_arrow(0.377, 0.495, 0.395, 0.495)

# Linear Projection
draw_box(0.395, 0.445, 0.052, 0.10, c_purple, "Linear\nProjection", font_size=8.5)
draw_arrow(0.447, 0.495, 0.462, 0.495)

# Audio Token Embeddings
draw_box(0.462, 0.42, 0.052, 0.15, c_yellow, "Audio Token\nEmbeddings\n$T_a \\times d_{model}$", font_size=8.2)
draw_arrow(0.514, 0.495, 0.536, 0.495)

# Audio Positional Encoding (+)
ax.plot(0.543, 0.495, marker='o', markersize=14, markerfacecolor='#ffffff', markeredgecolor='#222222', markeredgewidth=1.3, zorder=5)
ax.text(0.543, 0.495, "+", ha='center', va='center', fontsize=12, fontweight='bold', zorder=6)
ax.text(0.543, 0.56, "Positional\nEncoding", ha='center', fontsize=8.0, style='italic', color='#333333')
draw_arrow(0.543, 0.545, 0.543, 0.51)
draw_arrow(0.551, 0.495, 0.575, 0.495)

# ----------------- MULTIMODAL TRANSFORMER ENCODER -----------------
mte_box = patches.Rectangle((0.575, 0.40), 0.19, 0.55, facecolor='#f0f7ff', edgecolor='#004085', linewidth=1.4, zorder=1)
ax.add_patch(mte_box)
ax.text(0.67, 0.925, "Multimodal Transformer Encoder", ha='center', fontsize=11.5, fontweight='bold', color='#004085')

# Inside MTE: N x Transformer Encoder Layer Box
tel_outer = patches.Rectangle((0.585, 0.43), 0.17, 0.46, facecolor='#ffffff', edgecolor='#004085', linewidth=1.1, linestyle='-', zorder=2)
ax.add_patch(tel_outer)
ax.text(0.67, 0.865, "$N \\times$ Transformer Encoder Layers ($N=3$)", ha='center', fontsize=9.2, fontweight='bold', color='#004085')

# Layer items
draw_box(0.595, 0.76, 0.15, 0.08, c_red, "Multi-Head Self-Attention\n(4 heads, key padding mask)", font_size=8.6)
draw_arrow(0.67, 0.76, 0.67, 0.72)

draw_box(0.595, 0.67, 0.15, 0.05, c_green, "Add & Layer Normalization", font_size=8.6)
draw_arrow(0.67, 0.67, 0.67, 0.63)

draw_box(0.595, 0.53, 0.15, 0.10, c_purple, "Feed Forward Network\n$d_{ff}=256$, ReLU, Dropout=0.1", font_size=8.6)
draw_arrow(0.67, 0.53, 0.67, 0.49)

draw_box(0.595, 0.44, 0.15, 0.05, c_green, "Add & Layer Normalization", font_size=8.6)

# Arrow from Encoder to Representation
draw_arrow(0.765, 0.675, 0.785, 0.675)

# Multimodal Representation (Pooled Output)
draw_box(0.785, 0.58, 0.065, 0.19, '#f8f9fa', "Multimodal\nRepresentation\n(Masked Temporal\nAverage Pooling)\n$1 \\times d_{model}$", font_size=8.2)
draw_arrow(0.850, 0.675, 0.868, 0.675)

# Engagement Estimation Head
draw_box(0.868, 0.59, 0.048, 0.17, c_red, "Engagement\nEstimation\nHead\nLinear(128,4)", font_size=8.2)

# Arrows from Head to Outputs
draw_arrow(0.916, 0.73, 0.932, 0.79)
draw_arrow(0.916, 0.675, 0.932, 0.675)
draw_arrow(0.916, 0.62, 0.932, 0.56)

# ----------------- OUTPUTS -----------------
out_container = patches.Rectangle((0.928, 0.46), 0.055, 0.45, facecolor='#fffde7', edgecolor='#f57f17', linewidth=1.1, linestyle='--', zorder=1)
ax.add_patch(out_container)
ax.text(0.955, 0.89, "Outputs", ha='center', fontsize=10.5, fontweight='bold', color='#b78103')

draw_box(0.932, 0.75, 0.047, 0.10, c_green, "4-Class Level\n(Very Low, Low,\nHigh, Very High)", font_size=7.5)
draw_box(0.932, 0.63, 0.047, 0.09, '#e1bee7', "Meeting Score\n(0 – 100%\nContinuous)", font_size=7.5)
draw_box(0.932, 0.50, 0.047, 0.10, c_red, "Participation &\nFocus Status\n(Real-Time)", font_size=7.5)


# ==================== DETAILED VIEW CONTAINER ====================
detail_box = patches.Rectangle((0.01, 0.02), 0.98, 0.32, facecolor='#ffffff', edgecolor='#111111', linewidth=1.8, zorder=1)
ax.add_patch(detail_box)

ax.text(0.025, 0.305, "Transformer Encoder Layer (Detailed View)", fontsize=14, fontweight='bold', color='#111111')

# 1. Input Tokens
draw_box(0.025, 0.08, 0.09, 0.16, c_blue, "Input Tokens\n(Video + Audio)\n$(T_v + T_a) \\times d_{model}$\n$d_{model}=128$", font_size=9.0)
draw_arrow(0.115, 0.16, 0.142, 0.16)

# 2. Multi-Head Attention Box
mha_box = patches.Rectangle((0.142, 0.05), 0.31, 0.22, facecolor=c_orange, edgecolor='#e65100', linewidth=1.1, zorder=2)
ax.add_patch(mha_box)
ax.text(0.297, 0.245, "Multi-Head Attention ($h=4$ heads)", ha='center', fontsize=10.5, fontweight='bold', color='#bf360c')

# Q, K, V box
qkv = patches.Rectangle((0.155, 0.09), 0.028, 0.12, facecolor='#ffffff', edgecolor='#222222', linewidth=0.9, zorder=3)
ax.add_patch(qkv)
ax.text(0.169, 0.18, "Q", ha='center', va='center', fontsize=10, fontweight='bold')
ax.text(0.169, 0.15, "K", ha='center', va='center', fontsize=10, fontweight='bold')
ax.text(0.169, 0.12, "V", ha='center', va='center', fontsize=10, fontweight='bold')
draw_arrow(0.183, 0.15, 0.205, 0.15)

# Scaled Dot-Product
draw_box(0.205, 0.085, 0.11, 0.13, c_red, "Scaled Dot-Product\nAttention\n$\\text{Softmax}(\\frac{QK^T}{\\sqrt{d_k}})V$", font_size=8.5)
draw_arrow(0.315, 0.15, 0.335, 0.15)

# Concat
draw_box(0.335, 0.10, 0.045, 0.10, c_purple, "Concat", font_size=8.8)
draw_arrow(0.380, 0.15, 0.395, 0.15)

# Linear
draw_box(0.395, 0.10, 0.045, 0.10, c_yellow, "Linear", font_size=8.8)
draw_arrow(0.452, 0.16, 0.472, 0.16)

# Residual +
ax.plot(0.482, 0.16, marker='o', markersize=16, markerfacecolor='#ffffff', markeredgecolor='#222222', markeredgewidth=1.3, zorder=5)
ax.text(0.482, 0.16, "+", ha='center', va='center', fontsize=13, fontweight='bold', zorder=6)
# Residual line skipping MHA
ax.plot([0.128, 0.128, 0.482, 0.482], [0.16, 0.28, 0.28, 0.18], color='#222222', lw=1.2, zorder=4)
draw_arrow(0.490, 0.16, 0.510, 0.16)

# Layer Normalization 1
draw_box(0.510, 0.10, 0.075, 0.12, c_green, "Layer\nNormalization", font_size=9.0)
draw_arrow(0.585, 0.16, 0.615, 0.16)

# 3. Feed Forward Network (MLP) Box
ffn_box = patches.Rectangle((0.615, 0.05), 0.21, 0.22, facecolor=c_orange, edgecolor='#e65100', linewidth=1.1, zorder=2)
ax.add_patch(ffn_box)
ax.text(0.72, 0.245, "Feed Forward Network (MLP)", ha='center', fontsize=10.5, fontweight='bold', color='#bf360c')

# Linear 1
draw_box(0.625, 0.09, 0.052, 0.12, c_purple, "Linear\n$d_{model} \\times d_{ff}$\n$(128 \\times 256)$", font_size=8.0)
draw_arrow(0.677, 0.15, 0.692, 0.15)

# ReLU
draw_box(0.692, 0.10, 0.042, 0.10, c_red, "ReLU", font_size=9.0)
draw_arrow(0.734, 0.15, 0.749, 0.15)

# Linear 2
draw_box(0.749, 0.09, 0.058, 0.12, c_purple, "Linear\n$d_{ff} \\times d_{model}$\n$(256 \\times 128)$", font_size=8.0)
draw_arrow(0.825, 0.16, 0.845, 0.16)

# Residual + 2
ax.plot(0.855, 0.16, marker='o', markersize=16, markerfacecolor='#ffffff', markeredgecolor='#222222', markeredgewidth=1.3, zorder=5)
ax.text(0.855, 0.16, "+", ha='center', va='center', fontsize=13, fontweight='bold', zorder=6)
# Residual line skipping FFN
ax.plot([0.598, 0.598, 0.855, 0.855], [0.16, 0.28, 0.28, 0.18], color='#222222', lw=1.2, zorder=4)
draw_arrow(0.863, 0.16, 0.880, 0.16)

# Layer Normalization 2
draw_box(0.880, 0.10, 0.048, 0.12, c_green, "Layer\nNorm", font_size=8.8)
draw_arrow(0.928, 0.16, 0.942, 0.16)

# Output Tokens
draw_box(0.942, 0.09, 0.045, 0.14, c_blue, "Output\nTokens\n$(T_v + T_a)$\n$\\times d_{model}$", font_size=7.8)

out_path = Path(r'c:\Users\ASUS\OneDrive\Desktop\major-project\Figure_Multimodal_Transformer_OptionB.png')
plt.savefig(out_path, dpi=300, facecolor='white', edgecolor='none')
print('Option B Figure saved successfully at:', out_path)

# Copy to conversation artifact directory
artifact_dir = Path(r'C:\Users\ASUS\.gemini\antigravity-ide\brain\bda8a8c8-77df-45ee-8cdc-7e5dc3b11581')
if artifact_dir.exists():
    artifact_path = artifact_dir / 'Figure_Multimodal_Transformer_OptionB.png'
    shutil.copy2(out_path, artifact_path)
    print('Copied to artifact path:', artifact_path)
