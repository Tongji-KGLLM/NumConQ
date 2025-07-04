import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.backends.backend_pdf import PdfPages

filenames = [
    "BGE-M3/bge-m3.csv",
    "Contriever/contriever.csv",
    "DPR/dpr_q.csv",
    "JinaAI/jinaai.csv",
    "TAS-B/tasb.csv"
]
x_order = ["1-digit", "2-digit","3-digit","4-digit","5-digit","6-digit","7-digit","8-digit","9-digit","10-digit"]
# 读取并合并多个 CSV
dfs = []
for fname in filenames:
    temp_df = pd.read_csv(fname)
    # 提取目录名作为模型名（如 "bge_m3"）
    model_name = os.path.basename(os.path.dirname(fname))
    temp_df["model"] = model_name
    dfs.append(temp_df)

all_data = pd.concat(dfs, ignore_index=True)

# 分别筛选维度为 type 和 numerical 的数据
type_data = all_data[all_data["dimension"] == "type"].copy()
numerical_data = all_data[all_data["dimension"] == "numerical"].copy()

# ======================
# 对 type_data 做特殊处理
# 1) 将 dot 改为 equal
# 2) 按指定顺序排列 label
# ======================
type_data["label"] = type_data["label"].replace({"dot": "equal"})
desired_order = ["equal", "less_than", "greater_than", "range"]
type_data["label"] = pd.Categorical(
    type_data["label"],
    categories=desired_order,
    ordered=True
)

# --------------------------------------------------
# 关键：获取所有的模型列表 & 定义统一的颜色配置
# --------------------------------------------------
model_list = sorted(all_data["model"].unique())  
# 比如 ["bge_m3", "contriever", "dpr_q", "jinaai", "tasb"]

# 使用更浅色调的 Set3 调色板
palette = sns.color_palette("Set3", n_colors=len(model_list))

# -------------------------------------------------------------------------------
# 1) dimension=type, 画 p 的柱形图 (纵坐标百分比 + 虚线网格)
# -------------------------------------------------------------------------------
plt.figure(figsize=(10, 6))
sns.barplot(
    data=type_data,
    x="label",
    y="p",
    hue="model",
    order=desired_order,
    hue_order=model_list,         # 确保模型顺序一致
    palette=palette               # 使用轻量配色
)

# plt.title("Precision@10 for different query type")
plt.xlabel("Query Type")
plt.ylabel("Precision@10")

# 设置 y 轴为百分比格式 (0.31 -> 31%)
plt.gca().yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, pos: f"{y * 100:.1f}%")
)
# 添加横向虚线网格
plt.grid(axis="y", linestyle="--", alpha=0.7)

# 调整图例位置为上边界上方，横向排列
plt.legend(bbox_to_anchor=(0.5, 1.15), loc="upper center", ncol=5, frameon=False)

plt.xticks(rotation=30)  # 旋转以便查看
plt.tight_layout()

# 保存为单独的 PDF
with PdfPages("type_p.pdf") as pdf:
    pdf.savefig()  # 保存当前图形到 PDF
    plt.close()

# -------------------------------------------------------------------------
# 2) dimension=type, 画 r 的柱形图 (纵坐标百分比 + 虚线网格)
# -------------------------------------------------------------------------
plt.figure(figsize=(10, 6))
sns.barplot(
    data=type_data,
    x="label",
    y="r",
    hue="model",
    order=desired_order,
    hue_order=model_list,         
    palette=palette
)

# plt.title("Recall@10 for different query type")
plt.xlabel("Query Type")
plt.ylabel("Recall@10")

plt.gca().yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, pos: f"{y * 100:.1f}%")
)
plt.grid(axis="y", linestyle="--", alpha=0.7)

# 调整图例位置为上边界上方，横向排列
plt.legend(bbox_to_anchor=(0.5, 1.15), loc="upper center", ncol=5, frameon=False)

plt.xticks(rotation=30)
plt.tight_layout()

# 保存为单独的 PDF
with PdfPages("type_r.pdf") as pdf:
    pdf.savefig()
    plt.close()

# -------------------------------------------------------------------------
# 3) dimension=numerical, 画 p 的柱形图 (纵坐标百分比 + 虚线网格)
# -------------------------------------------------------------------------
plt.figure(figsize=(12, 6))
sns.barplot(
    data=numerical_data,
    x="label",
    y="p",
    hue="model",
    order=x_order,
    hue_order=model_list,         
    palette=palette
)

# plt.title("Precision@10 for different number digits")
plt.xlabel("Number of digits")
plt.ylabel("Precision@10")

plt.gca().yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, pos: f"{y * 100:.1f}%")
)
plt.grid(axis="y", linestyle="--", alpha=0.7)

# 调整图例位置为上边界上方，横向排列
plt.legend(bbox_to_anchor=(0.5, 1.15), loc="upper center", ncol=5, frameon=False)

plt.xticks(rotation=45)
plt.tight_layout()

# 保存为单独的 PDF
with PdfPages("numerical_p.pdf") as pdf:
    pdf.savefig()
    plt.close()

# -------------------------------------------------------------------------
# 4) dimension=numerical, 画 r 的柱形图 (纵坐标百分比 + 虚线网格)
# -------------------------------------------------------------------------
plt.figure(figsize=(12, 6))
sns.barplot(
    data=numerical_data,
    x="label",
    y="r",
    hue="model",
    order=x_order,
    hue_order=model_list,         
    palette=palette
)

# plt.title("Recall@10 for different number digits")
plt.xlabel("Number of digits")
plt.ylabel("Recall@10")

plt.gca().yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda y, pos: f"{y * 100:.1f}%")
)
plt.grid(axis="y", linestyle="--", alpha=0.7)

# 调整图例位置为上边界上方，横向排列
plt.legend(bbox_to_anchor=(0.5, 1.15), loc="upper center", ncol=5, frameon=False)

plt.xticks(rotation=45)
plt.tight_layout()

# 保存为单独的 PDF
with PdfPages("numerical_r.pdf") as pdf:
    pdf.savefig()
    plt.close()
