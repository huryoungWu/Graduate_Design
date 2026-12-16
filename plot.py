import numpy as np
import matplotlib.pyplot as plt

# 中文字体设置（按本机环境任选其一）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 构造模拟数据
t = np.linspace(0, 10, 300)
obs = np.sin(t) + 0.25 * np.sin(3 * t) + 0.1 * np.cos(7 * t)

fig, axes = plt.subplots(2, 1, figsize=(9, 7))
fig.suptitle('工业时序数据驱动的预测与异常检测', fontsize=16, y=0.98)

# ---------- 右上：时序预测 ----------
ax1 = axes[0]
pred = obs.copy()
split_idx = int(len(t) * 0.72)
pred[split_idx:] = obs[split_idx:] + 0.12 * np.sin(np.linspace(0, 4, len(t)-split_idx))

ax1.plot(t, obs, color='#1f5f7a', lw=2.2, label='异常分数')
ax1.plot(t[split_idx:], pred[split_idx:], color='#e39b6b', lw=2, ls='--', label='预测数据')
ax1.axvline(t[split_idx], color='#d98f5c', ls=':', lw=1.5)
ax1.text(t[split_idx]+0.15, max(obs)*0.95, '预测区间', color='#b9703f', fontsize=11)

ax1.set_title('时序预测', fontsize=13)
ax1.set_xlabel('时间')
ax1.set_ylabel('数值', rotation=90)
ax1.set_xticks([]); ax1.set_yticks([])
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.legend(loc='lower right', frameon=False)

# ---------- 右下：异常检测 ----------
ax2 = axes[1]
anom_t = np.array([2.0, 4.8, 6.9, 8.7])
anom_v = np.array([1.55, -0.75, 1.45, -0.95])
threshold = 1.2

ax2.plot(t, obs, color='#1f5f7a', lw=2.2, label='异常分数')
ax2.axhline(threshold, color='#d9a441', ls='--', lw=1.5, label='检测阈值')
ax2.axhline(-threshold, color='#d9a441', ls='--', lw=1.5)
ax2.scatter(anom_t, anom_v, color='#c0392b', s=55, zorder=5, label='异常点')

ax2.set_title('异常检测', fontsize=13)
ax2.set_xlabel('时间')
ax2.set_ylabel('数值', rotation=90)
ax2.set_xticks([]); ax2.set_yticks([])
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.legend(loc='lower right', frameon=False, ncol=3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()