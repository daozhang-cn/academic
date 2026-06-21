# 因果推断与微观计量虚拟仿真实验室

重工业级微观计量准实验设计与前沿数据科学交互式研究平台。

**在线体验**：[causal-inference-lab.streamlit.app](https://causal-inference-lab.streamlit.app)

## 模块

| # | 模块 | 方法 |
|---|------|------|
| 1 | 数据探索 | 描述统计、分布诊断、相关性矩阵 |
| 2 | DID | 双重差分法（平行趋势检验、动态处理效应） |
| 3 | PSM | 倾向得分匹配（Logit/最近邻/核匹配、平衡性检验） |
| 4 | RDD | 断点回归（CCT 最优带宽、局部线性回归、McCrary 检验） |
| 5 | IV | 工具变量 2SLS/LIML（弱工具诊断、过度识别检验） |
| 6 | GMM | 系统 GMM 动态面板（AR(2) 检验、Hansen J） |
| 7 | DML | 双重机器学习（K 折交叉拟合、Neyman 正交得分） |

## 本地运行

```bash
pip install -r requirements.txt
streamlit run did_app.py
```

## 技术栈

Python · Streamlit · Statsmodels · Scikit-learn · Plotly · NumPy · SciPy

## 许可

仅供教学与学术研究使用。所有数据为本地模拟生成。

---

✦ Designed by 拾光
