import matplotlib.pyplot as plt
import numpy as np

# 数据
training_stages = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
precision = [17.5, 17.07, 17.76, 18.16, 17.9, 18.44, 18.40, 18.63, 18.46, 18.17, 17.9]
recall = [63.95, 62.6, 63.98, 65.41, 64.93, 66.0, 66.29, 66.95, 66.95, 66.15, 65.78]

# 创建画布和主 y 轴
fig, ax1 = plt.subplots(figsize=(10, 6))

# 绘制 Precision@10 折线（左侧 y 轴）
ax1.plot(training_stages, precision, marker='o', color='#1f77b4', label='Precision@10', linewidth=2)
ax1.set_xlabel('Training Stages (Fraction of Total Steps)', fontsize=12)
ax1.set_xticks(np.arange(0, 1.1, 0.1))
ax1.set_ylabel('Precision@10 (%)', fontsize=12, color='#1f77b4')
ax1.tick_params(axis='y', labelcolor='#1f77b4')

# 创建右侧 y 轴
ax2 = ax1.twinx()

# 绘制 Recall@10 折线（右侧 y 轴）
ax2.plot(training_stages, recall, marker='s', color='#ff7f0e', label='Recall@10', linewidth=2)
ax2.set_ylabel('Recall@10 (%)', fontsize=12, color='#ff7f0e')
ax2.tick_params(axis='y', labelcolor='#ff7f0e')

# # 标注每个点的数据值
# for i, (p, r) in enumerate(zip(precision, recall)):
#     if i == -1:
#         ax1.text(training_stages[i], 17.34, f'{p:.2f}', ha='center', va='bottom', fontsize=9, color='#1f77b4')
#         ax2.text(training_stages[i], 64, f'{r:.2f}', ha='center', va='bottom', fontsize=9, color='#ff7f0e')
#     else:
#         ax1.text(training_stages[i], p + 0.1, f'{p:.2f}', ha='center', va='top', fontsize=9, color='#1f77b4')
#         ax2.text(training_stages[i], r - 0.3, f'{r:.2f}', ha='center', va='bottom', fontsize=9, color='#ff7f0e')
# 添加标题

plt.title('Precision@10 and Recall@10 at Different Training Stages', fontsize=14)

# 添加背景网格线
ax1.grid(True, linestyle='--', alpha=0.6)

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=10)

# 自动调整布局
plt.tight_layout()

# 显示图表
plt.show()
plt.savefig('differ_train_stages.png')
plt.savefig('differ_train_stages.pdf', format='pdf', bbox_inches='tight')