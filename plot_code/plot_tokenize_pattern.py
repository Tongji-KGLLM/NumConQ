import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import numpy as np

# 数据
digits = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
inconsistent_patterns = [1, 1, 2, 4, 7, 12, 21, 34, 47, 76]

# 创建图形和轴
fig, ax = plt.subplots(figsize=(10, 6))

# 绘制柱状图（深蓝色，带黑色外框）
# #CADBD4 #75809C
bars = ax.bar(digits, inconsistent_patterns, color='#8E9BAE', edgecolor='black', linewidth=1.5, alpha=0.8, label='Tokenization Patterns')

# 绘制折线图（红色，空心圈标记）
ax.plot(digits, inconsistent_patterns, color='#D3BBB7', marker='o', linestyle='-', linewidth=2, markersize=6)

# 添加背景虚线
ax.set_axisbelow(True)
ax.yaxis.grid(True, linestyle='--', alpha=0.7)

# 设置标题和标签
ax.set_title('Tokenization Patterns vs. Number of Digit', fontsize=16, pad=20)
ax.set_xlabel('Number of Digit', fontsize=14, labelpad=10)
ax.set_ylabel('Number of Patterns in 1000 Samples', fontsize=14, labelpad=10)

# 设置x轴刻度
ax.set_xticks(digits)

# 设置y轴范围（从0开始，稍微留一些空间）
ax.set_ylim(0, max(inconsistent_patterns) + 10)

# 添加数据标签（在柱状图上显示数值）
for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom', fontsize=10)

# 添加图例
ax.legend(loc='upper left', fontsize=12)

# 调整边框样式
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.5)

# 显示图形
plt.tight_layout()
plt.show()
plt.savefig('tokenize_pattern.png')
plt.savefig('tokenize_pattern.pdf', format='pdf', bbox_inches='tight')