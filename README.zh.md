# polymer_workflow：聚合物网络主流程的通用参考实现

[English](README.md) | **中文**

这是一个**与具体分子无关**的最小可运行代码包，把生产分析里的主流程按阶段拆开：

```
骨架采样（含hard-core/可选分层prior）
   ↓
侧链采样（固定键长/键角的freely-rotating SAW、链内排斥、末端中点）
   ↓
接触核 J（末端中点距离 ≤ r_c 的Monte-Carlo概率）
   ↓
骨架排斥 q（接触条件下侧链非锚点珠不撞骨架；n_contact=0→NaN）
   ↓
有效核 L=Jq（q为NaN时fallback1，即保留J）
   ↓
贝叶斯逐状态重加权 + 臂级DAG传播
```

本包是**流程/数学结构抽象**，不是化学生产模型。它不含具体元素、分子名、化学力场、分子专属拓扑或实测产率；这些在具体生产项目里作为参数/数据替换即可。包内的默认例子是纯合成玩具，运行的数值**不是**生产结果。

## 安装/运行

只依赖 NumPy（Python ≥3.9）。

```bash
# 不需要安装也可直接跑：让当前目录包含 polymer_workflow/
python examples/toy_pipeline.py

# 或安装为本地包
python -m pip install -e .
python -m unittest discover -s tests -v
```

`examples/toy_pipeline.py` 会生成 `examples/toy_results.npz`，包括J、q、L、n_contact/n_clear与首桥后验；日志`examples/toy_output.log`与测试`tests/test_output.log`是本包交付时的验证记录。

### 测试

包内附 **27项** 分阶段测试（说明见 [`tests/README.md`](tests/README.md)），覆盖几何/数据契约、核的范围与fallback语义、贝叶斯证据/ESS恒等式、DAG精确分支、质量守恒与可复现性：

```bash
python -m unittest discover -s tests -v
```

GitHub Actions在每次push时用Python 3.10与3.12运行同一套测试（`.github/workflows/tests.yml`）。

## 包结构

```
polymer_workflow/
  backbone.py    BackboneEnsemble; sample_freely_jointed_backbone; sample_uniform_backbone; stratified_backbone_prior
  sidechain.py   SidechainLibrary; sample_saw_chains; random_rotations; placed_sidechains
  contact.py     estimate_contact_matrix → J[p,n]
  repulsion.py   sequential_clearance_mask; estimate_clearance_q → q,n_contact,n_clear
  bayes.py       effective_L; posterior_after_bridge; state_rates
  dag.py         Event, Assignment, State, ReactionDAG, propagate
  pipeline.py    run_pipeline（串起全流程、两路独立RNG）
examples/toy_pipeline.py
tests/test_{backbone,sidechain,contact_repulsion,bayes_dag,pipeline}.py
tests/README.md
```

## 各阶段怎么用

### 1. 骨架采样 `backbone.py`

`BackboneEnsemble`是所有下游共用的数据接口：

- `coords`：`(N,B,3)`，N个独立骨架构象、B个骨架位点/原子坐标（nm）；
- `anchor_indices`：`(S,)`，哪些骨架位置是侧链接枝锚点；
- `.anchors`：`(N,S,3)`，锚点坐标；`.prior`：`(N,)`先验概率，归一化到1。

自带两个化学自由的示例采样器：

```python
rng = np.random.default_rng(seed)
anchors_at = np.array([0, 3, 6, 9])
bb = sample_uniform_backbone(n_conformers=140, n_beads=10,
                             anchor_indices=anchors_at, rng=rng,
                             bond_length=0.62, hard_core=0.30)
```

- `sample_freely_jointed_backbone`：固定键长的自由连接链；非键合（index差≥2）珠对距离小于`hard_core`即拒绝，是“local proposal × hard-core indicator”的通用替身。
- `stratified_backbone_prior(quotas, edges, ...)`：按指定锚点对的距离分箱，每箱保留固定配额；**prior是原始proposal在各箱的出现概率（seen/seen.sum）**，不是等量保留后的均匀权重。这对应生产里的分层采样加权。

生产替换点：把proposal换成任意局部构象生成器/局部转子模型，再保留同样的hard-core接受准则与`BackboneEnsemble`接口即可。

### 2. 侧链采样 `sidechain.py`

```python
lib = sample_saw_chains(n_chains=256, n_beads=5, rng=rng,
                        bond_length=0.36, turn_angle_deg=110.0, hard_core=0.28)
```

- `SidechainLibrary.local`：`(M,L,3)`，局部graft坐标系，**第0珠即锚点在原点**；每个侧链固定键长、固定turn angle、均匀扭转；链内非相邻珠（index差≥2）距离不得小于`hard_core`。
- `library.terminal_midpoints()`：最后两珠的中点`(M,3)`，供乙烯基类双键中点接触的通用定义。
- `random_rotations(n,rng)`：Haar均匀SO(3)旋转矩阵；`placed_sidechains(library,anchors,rng)`：抽库成员+随机旋转并放到锚点上。
- 本API里接触候选链对是**以各向同性随机旋转**放置的；如果保留接枝取向，替换为位点局部frame/取向权重即可，下游只吃放置后的坐标。

生产替换点：把`SidechainLibrary.local`直接换成真实SAW自由链库（2048条/种子等只是样本量设置，不是本包参数），保持`local`的形状/锚点约定。若用预先平均好的4D J表，则直接替换`estimate_contact_matrix`的输出，J形状`(P,N)`不变。

### 3. 接触核 J `contact.py`

```python
from polymer_workflow import estimate_contact_matrix
J = estimate_contact_matrix(backbone, library, site_pairs,
                            contact_radius=0.55, n_trials=256, rng=rng)
```

对每个位点对`(i,j)`、每个根构象n，独立抽`n_trials`对随机旋转的侧链，估计

\[
J_{p,n}=\Pr\!\left(\left\|\tfrac12(r_{i,L-1}+r_{i,L-2})-\tfrac12(r_{j,L-1}+r_{j,L-2})\right\|\le r_c\right).
\]

接口约定：`site_pairs`是有序整数对列表（P个）；返回`J`形状`(P,N)`，float64，范围[0,1]。位点对0可约定为首桥，后续候选对由DAG的assignment指定，不是写死的。

### 4. 骨架排斥 q `repulsion.py`

```python
from polymer_workflow import estimate_clearance_q
out = estimate_clearance_q(backbone, library, site_pairs,
                          contact_radius=0.55, scaffold_radius=0.30,
                          n_trials=320, rng=rng)
q = out["q"]             # (P,N), NaN = 本次未抽到contact
```

一次试验：抽两链、旋转、平移；先判末端中点距离≤r_c为接触；只有接触的试验才检查**非锚点侧链珠(索引1..L−1)**与骨架原子的距离；检查允许的原子对由`clearance_mask`决定（`sequential_clearance_mask`是通用链式骨架的拓扑豁免例子：距锚点图步数+侧链珠步数≥4才检查）。q=通过数/接触数；**若n_contact=0则q=NaN**。有contact但全阻挡时q=0，这两个不同。

生产替换点：把mask换成真实拓扑掩码、把scaffold_radius换成目标硬球半径、把n_trials换成T即可；NaN/0语义保持。

### 5. 贝叶斯权重和有效核 `bayes.py`

```python
from polymer_workflow import effective_L, posterior_after_bridge, state_rates
L = effective_L(J, q)                 # q有限→J*q；q=NaN→J（fallback1）
w, Z, ess = posterior_after_bridge(backbone.prior, L[0])
```

- 首桥后验：`Z=prior @ L[0]`，`w_i=prior_i L[0]_i/Z`，`ESS=(Σw)^2/(w⋅w)`。
- `effective_L`：`q`为NaN（没有抽到contact，不是q=0）时保持`L=J`；q=0时`L=0`。
- `state_rates(state,prior,L)`：对每个状态，把每条assignment的已形成桥乘积`w=prior∏L_formed`求和成block/证据`Z_s`；对每个出边事件e、每个assignment的候选对c：

\[
\text{rate}_{s,e}=
\frac{\sum_A\sum_n \text{prior}_n
\prod_{p\in formed(A)} L_{p,n}
\sum_{c\in candidates_e(A)}L_{c,n}}
{\sum_A\sum_n \text{prior}_n\prod_{p\in formed(A)}L_{p,n}},
\qquad
ESS_s=\frac{(\sum_n block_n)^2}{\sum_n block_n^2}.
\]

返回未归一化的事件率、ESS与证据`Z_s`；各事件的实际分支概率在`propagate`里按`rate/Σrates`给出。质量/量纲：prior、q、ESS无量纲；J、L、rates与Gauss/体积对应的概率同量纲；若用点接触密度作J则仅相对尺度可辨（本包默认J是概率）。

### 6. 臂级DAG传播 `dag.py`

```python
from polymer_workflow import Event, Assignment, State, ReactionDAG, propagate
dag = ReactionDAG(("closed", "extended"), [
    State(0, (Event("first", 1),), (Assignment((), ((0,),)),)),
    State(1, (Event("close", 2), Event("extend", 3)),
          (Assignment((0,), ((1,), (2,))),)),
    State(2, terminal_mass_fractions=(1.0, 0.0)),
    State(3, terminal_mass_fractions=(0.0, 1.0)),
])
out = propagate(dag, backbone.prior, L, ess_cut=30.0)
```

- `State.assignments`的每条`Assignment`：`formed`是已形成桥的site-pair索引；`candidates`是与`state.events`同长度、每个出边候选site-pair索引的tuple。
- `State.terminal_mass_fractions`不为None时是终态，其质量向量乘以到达该态的概率累加到`categories`；否则按归一化事件率沿`Event.child`推进。
- `ess_cut`：对多出边状态，若`ESS<ess_cut`把当前流量记入`unknown_probability`（质量守恒）；终态不受门控。`stalled_probability`是零总率/无出边的截留质量。
- `mass_fractions`是0–1；要百分数乘100。状态/类别、候选对完全由调用方定义，不包含任何具体分子。

### 7. 一键串联 `pipeline.py`

```python
out = run_pipeline(backbone, library, site_pairs, dag,
                  contact_radius=0.55, scaffold_radius=0.30,
                  n_contact_trials=256, n_clearance_trials=320,
                  seed=7101, first_pair_index=0, ess_cut=30.0)
```

`run_pipeline`用`SeedSequence(seed).spawn(2)`给J与q两路独立随机流；返回`J,q,L,n_contact,n_clear,first_bridge_posterior,first_bridge_evidence,first_bridge_posterior_ESS`以及传播的`mass_fractions, unknown_probability, stalled_probability, ess_by_state, rates_by_state`。

## 本包包含/不包含

包含：阶段化函数、数据约定、带明确数学意义的采样/贝叶斯/DAG实现、玩具端到端例子和27项分阶段测试（含CI）。  
不包含：真实分子化学、化学力场参数、真实SAW自由链的生产级生成器/原子坐标、预计算4D twist-average表、真实多臂位点对称群/assignments枚举、拟合到实验产率或本项目的具体数值。这些都属于“领域参数/数据”，不是主流程骨架。

需要换成生产规模时，建议只替换三处：①后验骨架profiles/proposal采样器；②侧链局部库与取向；③J/q估计器（可用预计算插值表或高统计T）。`BackboneEnsemble`、`SidechainLibrary`、`(P,N)`数组约定，以及`bayes.py`/`dag.py`的传播公式保持不变。
