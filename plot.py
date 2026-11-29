import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

fonts = [f.name for f in font_manager.fontManager.ttflist]
candidates = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Arial Unicode MS']
font = next((f for f in candidates if f in fonts), 'DejaVu Sans')
plt.rcParams['font.family'] = font
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

# ---------- 1. 构造带异常的信号 ----------
n = 200
t = np.arange(n)
z = 1.0 + 0.3 * np.sin(t / 12) + 0.15 * np.random.randn(n)
# 注入几个异常点
anomaly_idx = [60, 95, 130, 165]
z[anomaly_idx] += np.array([2.2, 1.8, 2.5, 1.6])

# ---------- 2. 因果滚动分位数阈值 ----------
w = 30          # 窗口长度
p = 0.95        # 分位数
tau = np.full(n, np.nan)
for i in range(w, n):
    win = z[i - w:i]          # 只用过去，不含当前点
    tau[i] = np.quantile(win, p)

alerts = z > tau

# ---------- 3. 绘图 ----------
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=180)

ax.plot(t, z, color='#2b6cb0', lw=1.4, label='观测值 $z_t$')
ax.plot(t, tau, color='#c53030', lw=1.8, ls='--', label=r'因果滚动分位阈值 $\tau_t$')

# 高亮窗口区域（取一个时刻示意）
i_demo = 100
ax.axvspan(i_demo - w, i_demo, color='#f6ad55', alpha=0.18, label=f'滚动窗口 $w={w}$')

# 异常点
ax.scatter(t[alerts & ~np.isnan(tau)], z[alerts & ~np.isnan(tau)],
           color='#e53e3e', s=55, zorder=5, label=r'报警点 $z_t>\tau_t$')

# 标注公式
ax.text(0.02, 0.96,
        r'$\tau_t=\inf\{x:\ \frac{1}{w}\sum_{i=1}^{w}\mathbf{1}\{z_{t-i+1}\leq x\}\geq p\}$',
        transform=ax.transAxes, fontsize=13, va='top',
        bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='gray', alpha=0.9))

ax.set_xlabel('时间 $t$')
ax.set_ylabel('数值')
ax.set_title(f'因果滚动分位数阈值示意（$w={w}$, $p={p}$）')
ax.legend(loc='lower right', fontsize=9)
ax.grid(alpha=0.25)

plt.tight_layout()
path = 'causal_rolling_quantile_threshold.png'
fig.savefig(path, bbox_inches='tight')
plt.show()
print(path)