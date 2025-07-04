import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=0.9)

# ------------ 数据准备 ------------
data = {
    "Model": ["Contriever"]*14 + ["NsContriever"]*14 + ["Contriever"]*14 + ["NsContriever"]*14,
    "Dataset": ["TestDataset"]*28 + ["TestDataset Unseen"]*28,
    "Metric": ["Precision"]*7 + ["Recall"]*7 + ["Precision"]*7 + ["Recall"]*7 + ["Precision"]*7 + ["Recall"]*7 + ["Precision"]*7 + ["Recall"]*7,
    "k": [1,3,5,10,20,50,100]*8,
    "Value": [
        # TestDataset - Contriever
        22.05,15.59,12.81,9.3,6.39,3.56,2.21,  # Precision
        12.76,22.96,28.88,37.4,46.92,60.51,70.33,  # Recall
        # TestDataset - NsContriever
        52.29,33.71,26.88,18.63,11.86,5.76,3.16,  # Precision
        31.37,47.15,55.7,66.95,77.16,87.07,92.11,  # Recall
        # TestDataset Unseen - Contriever
        8.79,5.52,4.31,2.92,2.21,1.31,0.87,  # Precision
        7.14,12.37,15.79,20.68,28.05,38.4,48.23,  # Recall
        # TestDataset Unseen - NsContriever
        13.78,9.35,7.39,5.14,3.64,2.08,1.28,  # Precision 
        8.03,15.21,18.86,24.47,33.45,47.46,58.85  # Recall
    ]
}

df = pd.DataFrame(data)

# ------------ 可视化设置 ------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), dpi=600)
plt.subplots_adjust(hspace=0.4, top=0.85)  # 增加垂直间距和顶部空间

# 公共参数配置
k_values = [1,3,5,10,20,50,100]
line_config = {
    'Precision': {'color': '#1f77b4', 'marker': 'o'},
    'Recall': {'color': '#ff7f0e', 'marker': 's'}
}

# ------------ 优化绘图函数 ------------
def plot_dataset(ax, dataset_name, title):
    data_subset = df[(df['Dataset'] == dataset_name)]
    
    for model, linestyle in zip(['Contriever', 'NsContriever'], ['-', '--']):
        for metric in ['Precision', 'Recall']:
            subset = data_subset[(data_subset['Model'] == model) & 
                                (data_subset['Metric'] == metric)]
            ax.plot(subset['k'], subset['Value'], 
                    linestyle=linestyle,
                    linewidth=1.8,
                    color=line_config[metric]['color'],
                    marker=line_config[metric]['marker'],
                    markersize=5,
                    markeredgewidth=0.8,
                    label=f"{model} {metric}")

    # 坐标轴优化
    ax.set_xscale('log')
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel('Retrieval Depth (k)', fontsize=10)
    ax.set_xlim(0.8, 110)  # 扩展x轴范围
    
    # 双轴设置优化
    ax_left = ax
    ax_right = ax.twinx()
    
    # Precision轴（左）
    ax_left.set_ylim(0, 65)  # 扩展上边界
    ax_left.set_ylabel('Precision (%)', color=line_config['Precision']['color'], fontsize=10)
    ax_left.tick_params(axis='y', colors=line_config['Precision']['color'])
    
    # Recall轴（右）
    ax_right.set_ylim(0, 105)  # 扩展上边界
    ax_right.set_ylabel('Recall (%)', color=line_config['Recall']['color'], fontsize=10)
    ax_right.tick_params(axis='y', colors=line_config['Recall']['color'])
    
    # 网格和标题优化
    ax.grid(True, linestyle=':', alpha=0.6, which='both')
    ax.set_title(title, fontsize=12, pad=12)

# ------------ 绘制图表 ------------
plot_dataset(ax1, 'TestDataset', 'Known Constraints (TestDataset)')
plot_dataset(ax2, 'TestDataset Unseen', 'Unseen Constraints (TestDataset Unseen)')

# ------------ 图例优化 ------------
handles, labels = [], []
for ax in [ax1, ax2]:
    h, l = ax.get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)

unique = {(h.get_label()): h for h, l in zip(handles, labels)}
fig.legend(unique.values(), unique.keys(),
           loc='upper center',
           bbox_to_anchor=(0.5, 1),
           ncol=2,  # 减少列数以节省空间
           fontsize=9,
           framealpha=0.9,
           borderpad=0.8)

# ------------ 最终布局调整 ------------
plt.tight_layout(rect=[0, 0, 1, 0.95])  # 保留顶部空间给图例
plt.show()
plt.savefig('test_unseen.png')
plt.savefig('test_unseen.pdf', format='pdf', bbox_inches='tight')