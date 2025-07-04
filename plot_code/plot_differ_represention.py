import matplotlib.pyplot as plt
import numpy as np

# 数据
labels = ['1-digit', '2-digit', '3-digit', '4-digit', '5-digit', '6-digit', '7-digit', '8-digit', '9-digit', '10-digit']

# 原始数据
hybrid_p = [0.2034, 0.1647, 0.1547, 0.1638, 0.0617, 0.0861, 0.1507, 0.1576, 0.0733, 0.1665]
hybrid_r = [0.6233, 0.6587, 0.6810, 0.8260, 0.5152, 0.6355, 0.6126, 0.7174, 0.4508, 0.5856]
word_p = [0.1921, 0.1624, 0.1461, 0.1353, 0.0584, 0.0822, 0.1576, 0.1546, 0.0648, 0.1530]
word_r = [0.6148, 0.6548, 0.6543, 0.7317, 0.4860, 0.6073, 0.6279, 0.6675, 0.3918, 0.5470]
digital_p = [0.2178, 0.1787, 0.1573, 0.1678, 0.0570, 0.0828, 0.1347, 0.1335, 0.0668, 0.1466]
digital_r = [0.6513, 0.6897, 0.6917, 0.8369, 0.4634, 0.6084, 0.5497, 0.6155, 0.4421, 0.5175]

# 将 p 和 r 缩放到 0-100
hybrid_p = [p * 100 for p in hybrid_p]
hybrid_r = [r * 100 for r in hybrid_r]
word_p = [p * 100 for p in word_p]
word_r = [r * 100 for r in word_r]
digital_p = [p * 100 for p in digital_p]
digital_r = [r * 100 for r in digital_r]

x = np.arange(len(labels))  # 标签位置
width = 0.2  # 柱状图的宽度

fig, ax = plt.subplots(figsize=(14, 7))

# 绘制柱状图
rects1 = ax.bar(x - width, hybrid_p, width, label='Precision@10 of #Hybrid', color='skyblue', hatch='//')
rects2 = ax.bar(x - width, hybrid_r, width, label='Recall@10 of #Hybrid ', color='skyblue', alpha=0.5)

rects3 = ax.bar(x, word_p, width, label='Precision@10 of #Word', color='lightgreen', hatch='\\\\')
rects4 = ax.bar(x, word_r, width, label='Recall@10 of #Word', color='lightgreen', alpha=0.5)

rects5 = ax.bar(x + width, digital_p, width, label='Precision@10 of #Digital', color='salmon', hatch='||')
rects6 = ax.bar(x + width, digital_r, width, label='Recall@10 of #Digital', color='salmon', alpha=0.5)

# 添加标签、标题和自定义x轴刻度标签等
ax.set_xlabel('Number of Digits', fontsize=12)
ax.set_ylabel('Performance (%)', fontsize=12)
ax.set_title('Performance Comparison of Different Number Representations', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)

ax.legend(loc='upper right', fontsize=10, bbox_to_anchor=(1, 1))

# 添加背景网格线
ax.grid(True, linestyle='--', alpha=0.6)

# 自动调整布局
fig.tight_layout()

# 显示图表
plt.show()
plt.savefig('differ_representation.png')
plt.savefig('differ_representation.pdf', format='pdf', bbox_inches='tight')