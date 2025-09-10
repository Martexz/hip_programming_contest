# 全对最短路径 (APSP)

## 描述

在GPU上实现一个高效的**全对最短路径（APSP）**求解器。

给定一个带有**非负**边权的有向加权图，计算从每个顶点 $i$ 到每个顶点 $j$ 的最短路径距离。

## 要求

* 你可以选择**任何**算法来解决APSP问题。
* 你必须**自己**实现最短路径算法（不允许使用外部库）。
* 只允许**单GPU**实现（不允许多GPU）。

## 代码结构

```
.
├── main.cpp
├── main.h
├── Makefile
├── README.md
└── testcases   # 用于本地验证的样例测试用例
```

## 构建和运行

### 构建

```bash
make
```

将生成可执行文件：`apsp`。

### 运行

```bash
./apsp input.txt
```

---

## 测试用例

`testcases/` 文件夹包含 **10** 个样例输入文件及其对应的输出。

运行样例的方法：

```bash
./apsp testcases/1.in
```

评分时将使用隐藏的测试用例；请确保你的解决方案能处理边界情况和大规模图。

---

### 输入格式

* 图是带有非负边权的有向图。
* 所有值都是 **32位整数**（在C/C++中使用 `int`）。
* 前两个整数是顶点数和边数：$(V, E)$。
* 接下来是 $E$ 条边；每条边由三个整数给出：

$$
\mathrm{src}_i\ \ \mathrm{dst}_i\ \ \mathrm{w}_i \quad\text{对于 } i=0,1,\dots,E-1 。
$$

* 顶点ID为 $0,1,\dots,V-1$。

**示例**

```
2 1
0 1 5
```

**约束条件**

* $2 \le V \le 40{,}000$
* $0 \le E \le V \times (V-1)$
* $0 \le \mathrm{src}_i, \mathrm{dst}_i < V$
* $\mathrm{src}_i \ne \mathrm{dst}_i$（输入中没有自环）
* 如果 $\mathrm{src}_i=\mathrm{src}_j$ 则 $\mathrm{dst}_i \ne \mathrm{dst}_j$（没有相同起点和终点的重复边）
* $0 \le \mathrm{w}_i \le 1000$

---

### 输出格式

你必须向**标准输出**打印 $V^2$ 个整数，表示距离矩阵 $D$，其中：

$$
D[i,j] = d(i,j)
$$

是从顶点 $i$ 到顶点 $j$ 的最短路径距离。

* 距离必须按**源顶点的行优先顺序**打印：

$d(0,0),\, d(0,1),\, \ldots,\, d(0,V-1);\quad
d(1,0),\, \ldots,\, d(1,V-1);\quad \ldots;\quad
d(V-1,0),\, \ldots,\, d(V-1,V-1).$

* 对角线元素必须满足：

$$
d(i,i) = 0 \quad \forall\, i .
$$

* 如果从 $i$ 到 $j$ **没有路径**，输出：

$$
d(i,j) = 2^{30} - 1 = 1073741823 .
$$

**示例**

```
0 5
1073741823 0
```

---

## 提交

你提交的文件夹必须命名为 `apsp`：

包含所有必需的源文件（`main.cpp`、`main.h`、`Makefile`），以便可以直接使用以下命令构建：

```bash
make
```

评分系统将使用以下方式测试：

```bash
cd $HOME/hip_programming_contest/apsp
make
./apsp <hidden_testcase.txt>
```

确保你的程序按照指定方式读取输入，并按要求的顺序精确打印 $V^2$ 个整数。

---

## 提示：分块 Floyd-Warshall 算法
设 $B$ 为块大小。将 $V \times V$ 距离矩阵分成 $\lceil V/B \rceil \times \lceil V/B \rceil$ 个大小为 $B \times B$ 的方形块。

对于每个块索引 $k$（从 $0$ 到 $\lceil V/B \rceil - 1$）：

1. **更新枢轴块** $(k,k)$ — 计算枢轴块内部的最短路径，将块内顶点作为中间点。
2. **更新枢轴行和枢轴列块** — 使用新计算的枢轴距离更新与枢轴同行或同列的块中的距离。
3. **更新剩余块** $(i,j)$ — 对于所有 $i \ne k$ 和 $j \ne k$，更新：

$$
D_{i,j} \leftarrow \min\!\bigl(D_{i,j},\ D_{i,k} + D_{k,j}\bigr)
$$

这里的 $D_{i,k}$ 和 $D_{k,j}$ 来自更新后的枢轴行/列块。

这种分块方法通过在移动到下一个块之前多次重用子矩阵来减少缓存未命中，与朴素的 Floyd-Warshall 算法相比可以提高性能。
