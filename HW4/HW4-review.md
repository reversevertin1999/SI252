**HW4 全面检查报告（2026-10-28）**

检查对象：原始题目 `hw4.pdf`、答案 `HW-Template.tex`、答案编译结果 `build/HW-Template.pdf`，以及 `hw4/` 中的实现、`results/` 中的实验记录和 `figures/` 中的图。以下 PDF 页码均指包含封面的文件页码；答案正文的印刷页码少 1。

**结论：目前不宜直接提交。主体推导和数值计算大体正确，覆盖面完整，但有需要修正的数学断言、实验解释、伪代码和统计报告问题。尤其不能把当前 `HW4/hw4.pdf` 当作答案提交：它是 16 页题目；33 页答案在 `HW4/build/HW-Template.pdf`。**

本次只做审查和独立核验，没有修改答案源文件、实验源代码、原始结果或提交 PDF。下列行号对应审查时的源文件。

**提交前应修正的问题**

**1. 提交文件与附件要求。** 当前 [hw4.pdf](/home/jiangye/courses/SI252/HW4/hw4.pdf) 是题目文件，实际答案是 [build/HW-Template.pdf](/home/jiangye/courses/SI252/HW4/build/HW-Template.pdf)。题目最后的 Submission requirements 还要求可执行源代码、可复现实验说明和机器可读数值表，所以只上传答案 PDF 也不完整。建议最终使用明确区分题目与答案的文件名，例如 `HW4_2026133019.pdf`，并按课程平台方式附上代码和 CSV/JSON。没有依据要求覆盖原始题目 PDF。

**2. A.1：无偏不等于绝对误差期望为零。** [HW-Template.tex:223](/home/jiangye/courses/SI252/HW4/HW-Template.tex:223) 的 `E[R_+(D)]=0.4` 推导正确，但随后称绝对误差 `|mean(R_+)-0.4|` 对精确样本 “zero in expectation”，这是错误的。正确的是带符号估计误差的期望为零；有限独立样本的绝对误差期望为正，并随样本量增大趋于零。后面的 iid baseline 责任度误差约 0.0022 也与原句矛盾。

建议改为：`For exact iid samples, the empirical mean of R_+ is an unbiased estimator of 0.4; its absolute deviation remains positive at finite sample size and is calibrated by the iid baseline.`

**3. B.2：simple loss 中的第一步没有直接被删除。** [HW-Template.tex:365](/home/jiangye/courses/SI252/HW4/HW-Template.tex:365) 将与 ELBO 的区别写成 “drops the decoder term j=1”，但你的 simple loss 和训练实现仍然采样 `j=1,...,K`。应区分：完整 decoder likelihood 项不再按原形式优化，而 `j=1` 仍参与噪声 MSE。确定性的最后采样步骤也不能直接作为 decoder likelihood 退化或被删除的理由。前面的 `j>=2` KL 权重推导正确。

建议说明：`The simple objective replaces the weighted variational terms by noise-prediction MSE and still includes j=1; it does not retain the decoder likelihood in its original form.` Ho 等人的原文 §3.4 也区分了第一步的 decoder 项与后续的去权重处理：[Denoising Diffusion Probabilistic Models](https://arxiv.org/html/2006.11239v2)。

**4. B.3 / F.1：逐步误差和整体收敛阶数缺乏成立条件。** [HW-Template.tex:383](/home/jiangye/courses/SI252/HW4/HW-Template.tex:383)、[HW-Template.tex:682](/home/jiangye/courses/SI252/HW4/HW-Template.tex:682) 声称每一步为 `O(beta_j^2)`，相加即为整体 `O(1/K)`。这不是已证明的结果，且在靠近零时刻时，给出的方差差本身就不是一致的二阶量：

\[
\beta_j-\widetilde\beta_j
=\frac{\beta_j^2\bar\alpha_{j-1}}{1-\bar\alpha_j}.
\]

固定 `j=2` 并增加 `K`，当前调度给出 `beta_2 ~ 0.1/K`、`1-abar_2 ~ 0.2/K`，于是该差约为 `0.05/K`，即与 `beta_2` 同阶。独立计算如下：

| K | beta_2 | beta_2 - tilde beta_2 | 差 / beta_2 |
|---|---:|---:|---:|
| 1,000 | 1.298416e-4 | 7.030442e-5 | 0.541463 |
| 10,000 | 1.029845e-5 | 5.199432e-6 | 0.504875 |
| 100,000 | 1.002984e-6 | 5.019900e-7 | 0.500496 |

此外，“kernel error”没有指定距离或弱误差意义，局部误差也不能在没有稳定性估计时直接相加得到全局阶数。建议删除这两处未经证明的阶数，保留已证明的精确方差差和有限 K 不精确的结论，再把随 K 改善作为实验观察。若一定要保留阶数，需要单独处理小时间端点，并给出明确误差度量和传播估计。

**5. B.4、D.3、E.3：伪代码与正确实现不完全一致。**

在 [HW-Template.tex:408](/home/jiangye/courses/SI252/HW4/HW-Template.tex:408)，循环中学习网络接收的是物理时间 `t_j=j/K`，最后一步却写成 `hat epsilon(X_1,1)`。如果继续指学习网络，应是 `epsilon_theta(X_1,1/K)`；同时 `hat epsilon` 前面是数值变量，这里又被当作函数。建议在最后一步显式重新定义 oracle/learned 的预测值。实际 [samplers.py:82](/home/jiangye/courses/SI252/HW4/hw4/samplers.py:82) 已正确使用 `t[j]`，这是报告问题。

在 [HW-Template.tex:549](/home/jiangye/courses/SI252/HW4/HW-Template.tex:549) 的 VP 算法中，统一循环是 `N` 步，但 Heun 行又说 `N/2` 步；[HW-Template.tex:622](/home/jiangye/courses/SI252/HW4/HW-Template.tex:622) 的 FM 定义 `r_n=n/N`，随后给 Heun `h=2/N`，却仍然使用该网格的 `r_(n+1)`。应分别定义：Euler/SDE 用 N 步；Heun 用 `N/2` 步，FM 网格 `r_n=2n/N`，VP 网格 `t_n=1-2n(1-delta)/N`。并明确这些是分别运行的三个采样器。实际 Python 实现的步数和 NFE 是正确的。

**6. C.1：把 target 的二阶矩、Bayes loss floor 和梯度量级混在了一起。** [HW-Template.tex:441](/home/jiangye/courses/SI252/HW4/HW-Template.tex:441) 中，`1/sigma^2` 确实等于条件监督目标 `-Z/sigma` 的二阶矩，但不是整个不可约损失；后者还包含 `E[Var(Z|Y_sigma)]`，会随 sigma 改变。直接积分得到：

| sigma | E[(-Z/sigma)^2] | E[Var(Z|Y_sigma)] / sigma^2 |
|---|---:|---:|
| 10 | 0.01 | 0.000461607 |
| 0.05 | 400 | 399.270622 |

因此不能把 0.01 和 400 都称为不可约项的实际数值，也不能不考虑网络参数化和 Jacobian 就断言梯度同阶。建议用 target 二阶矩说明加权动机；保留已正确证明的“正的时间权重不改变无限函数类下的最优解”。

**7. G.2：field-swap 实验的时间方向写反，影响归因。** [HW-Template.tex:946](/home/jiangye/courses/SI252/HW4/HW-Template.tex:946) 说只在 `t>0.75` 使用学习场就得到 `W1=0.119`。实际 [partG.py:276](/home/jiangye/courses/SI252/HW4/hw4/partG.py:276) 的逻辑是 `1-t >= p_star` 后使用学习场，所以 `p_star=0.25` 对应 `t<=0.75` 使用学习场、`t>0.75` 使用 oracle。表 G.10 中的 0.1194 是这个实验，不能被解释成“仅早期学习场造成的误差”。

应把该句改成“将最早四分之一过程替换为 oracle 后，PF-ODE 的 W1 仍为 0.1194”。这些累计替换实验可用于观察敏感区间，但对某一时间段的独立贡献和“遗忘/放大”机制，宜使用“suggests / is consistent with”。若要证明原来的强断言，需要另做只在单独区间启用学习场的实验。

**8. G.2：时间分箱重复统计了边界样本。** [partG.py:225](/home/jiangye/courses/SI252/HW4/hw4/partG.py:225) 的掩码 `(cond > lo - 1e-12) & (cond <= hi + 1e-12)` 将离散 DDPM 时间的左边界也纳入了后一箱。表 G.6 的五箱样本数加起来是 40,150，实际只有 40,000 个样本，150 个被重复计数。

按报告写明的 `(lo,hi]` 互斥分箱，独立重算得到：

| 时间箱 | 正确 n | weighted field error，三模型 mean ± sd | irreducible loss |
|---|---:|---:|---:|
| (0, 0.01] | 392 | 0.005027624 ± 0.002042864 | 1.130852779 |
| (0.01, 0.1] | 3,627 | 0.002188974 ± 0.001008059 | 0.973525015 |
| (0.1, 0.25] | 5,920 | 0.002653744 ± 0.001312791 | 0.849494633 |
| (0.25, 0.5] | 9,967 | 0.001348072 ± 0.000563611 | 0.525012108 |
| (0.5, 1] | 20,094 | 0.000898102 ± 0.000088028 | 0.056885497 |

修正掩码后同步重算 CSV 与表 G.6。整体 `all` 的 field error 不受这处错误影响，无需因此重训模型或重跑全部采样实验。

**9. G.4：误差排序符号反了，且缺少部分标准差。** [HW-Template.tex:994](/home/jiangye/courses/SI252/HW4/HW-Template.tex:994) 写成 `tilde beta < beta < moment-matched in error`，但表 G.11 在 K=100 给的是 `0.0363 > 0.0238 > 0.0166`。应明确区分方差大小与误差大小，并将这句写成经验误差的反向排序；方差更接近也不自动推出任意采样距离都严格更优。

同表标题承诺 mean ± sd，但 learned 列只有均值。已保存的三模型数据可补出 K=100 的 `0.052281 ± 0.014459`、`0.058107 ± 0.017798`、`0.066643 ± 0.019709`。其他 K 也应补齐。正文 “statistically indistinguishable” 建议改成“目前三次训练的变异不足以支持稳定排序”，除非给出相应配对分析。

**10. Part I：参考行的随机样本、预算和来源不统一。** [HW-Template.tex:1085](/home/jiangye/courses/SI252/HW4/HW-Template.tex:1085) 和 [HW-Template.tex:1117](/home/jiangye/courses/SI252/HW4/HW-Template.tex:1117) 将 Euler-100 的 0.0407 与 Heun-1000 的 0.0667 直接比较，进而解释场误差。实际 [partI.py:162](/home/jiangye/courses/SI252/HW4/hw4/partI.py:162) 使用 `SeedSequence([5,nfe,rep])`，所以跨 NFE 会换初始样本，且 Euler 是三次采样、Heun 是一次。它们的差不能直接等同于积分器变化。

此外，表 I.2 的 oracle “Heun 1000 = 0.0283” 在已保存结果中可追溯到 `I1_path_statistics.csv` 中的 0.0283313：该计算用了 `SeedSequence([5,0,99])` 和默认 2,000 个 Heun 步，即 **4,000 NFE**；学习场的参考行则来自另一批样本的 1,000 NFE。`I1_nfe_curves.csv` 本身没有 oracle Heun 行。因此，现有代码和结果没有完整支持把这一行标成统一初值的 common-noise Heun-1000 对照。

我用已保存的 sorted 模型 seed 0、同一批 20,000 个初始样本 `SeedSequence([5,100,0])` 独立补查：

| 积分器 | W1 to data |
|---|---:|
| Euler，100 NFE | 0.041467398 |
| Heun，1,000 NFE | 0.041772545 |
| Heun，2,000 NFE | 0.041773072 |

Heun-1000 与 Heun-2000 的平均逐粒子绝对差约 `1.02e-6`；Euler-100 与 Heun-2000 约 `1.15e-3`。这支持**这个模型、这批样本**下主要是学习误差，而不是积分误差，但不支持把原先 0.0667 与 0.0407 的差全归因于积分器。应在三模型、三采样重复上采用同一初值，补足收敛检查，并统一表格的 NFE 与数值来源。无需为此重新训练。

**11. Part I：精确终点映射相同不保证学习模型在大 NFE 时同等准确。** [HW-Template.tex:1115](/home/jiangye/courses/SI252/HW4/HW-Template.tex:1115) 的 “parity should only be expected at still larger NFE” 推不出来。rank-conservation 证明适用于各自满足规定边缘分布的精确速度场；训练误差使学习 ODE 的终点分布不同，大 NFE 只能减小离散化误差。你前后已承认学习映射有偏差，应删除这一预期，明确 H1 中大预算相同的部分没有得到支持。

**12. 图中理论参考的含义需准确标注。** [figures_i.py:61](/home/jiangye/courses/SI252/HW4/hw4/figures_i.py:61) 为图 I.2 四个面板重复使用独立耦合的 `law_fm(r)` 灰度背景，但 quantile coupling 的中间密度并不是这个分布。可为每个面板画对应密度，或明确标注背景统一是 independent-coupling reference，避免让读者以为这些路径有相同中间边缘。

同样，[figures_g.py:285](/home/jiangye/courses/SI252/HW4/hw4/figures_g.py:285) 将 Gaussian ULA 的方差膨胀公式代入混合分布的总方差后，标成 “ULA equilibrium inflation”。这个虚线是高斯近似参照，并非双峰混合分布的精确 ULA 平衡方差。应在图例和图 G.7 图注注明 Gaussian proxy；C.2 的单高斯公式本身推导正确。

**逐题覆盖与正确性**

这里的“通过”表示未发现实质性推导或实现错误，不表示给出评分保证。“需修正”指上面具体问题，通常不需要重写整题。

| 小题 | 检查结论 | 依据或待修内容 |
|---|---|---|
| A.1 | 主体通过，需修正一句 | 均值 -0.4、方差 4.84、CDF、正半轴概率、responsibility、score、采样和图均正确；绝对误差无偏说法错误，见 2。 |
| A.2 | 通过 | 混合分布、稳定 logistic、两种条件均值、Tweedie 及 a=0 / b=0 边界处理齐全。 |
| A.3 | 证明通过，措辞需限定 | 正交分解、塔式法则与正权重结论正确；“training loss never goes to zero”应限定总体风险，不能推广到任意有限训练集。 |
| B.1 | 通过 | 前向边缘、Gaussian bridge、j=1 退化情况完整。 |
| B.2 | 主要公式通过，解释需修正 | epsilon 最优解、score 关系、反向均值、j>=2 的 KL 权重正确；第一步 decoder 的说明见 3。 |
| B.3 | 精确推导通过，误差阶数不通过 | 真反向两分量混合及均值/方差正确；未经证明的局部/整体阶数见 4。 |
| B.4 | 实现通过，伪代码需修正 | exact reverse 的最后一步保留随机性、Gaussian 最后一步确定性、初值区分正确；网络最后时间输入见 5。 |
| C.1 | 目标和最优解通过，量级解释需修正 | DSM 条件期望与 sigma² 权重正确；Bayes floor、target 二阶矩和梯度的混用见 6。 |
| C.2 | 通过 | Fokker–Planck 不变性、噪声系数、半漂移约定、25 层调度和独立 pilot 均已交代。 |
| C.3 | 主体通过，部分推断需限定 | 初值/末端平滑区别、posterior mean 不保分布的全方差证明正确；Gaussian 松弛时间只是混合分布的近似解释。 |
| D.1 | 通过 | 线性 SDE 解、精确离散转移、有限终点非标准高斯的证据正确。 |
| D.2 | 通过 | 正向反时间记号、SDE 与 ODE 的二倍 score 系数差、同边缘的必要假设和不同路径说明完整。 |
| D.3 | 公式及代码通过，算法描述需修正 | 加权 DSM、EM 漂移符号和噪声、截断与 cleanup、共享近似场的区别均正确；Heun 网格见 5。 |
| D.4 | 通过 | sigma=b/a、缩放后的密度/score、训练参数和采样机制的差别交代清楚。 |
| E.1 | 通过 | 独立线性路径的边缘分布、CFM 最优速度、条件损失与边缘损失相差常数的证明正确。 |
| E.2 | 通过 | 显式速度、两端极限、空间导数、直的条件路径与弯的边缘 ODE 路径解释正确。 |
| E.3 | 理论证明通过，数值网格需修正 | 弱连续性方程、边界消失、Lipschitz 与 push-forward 唯一性论证完整；Heun 网格见 5。 |
| E.4 | 通过 | 一般 affine 路径的 score-velocity 关系、线性路径与 reversed VP 代入正确，端点分母奇异性也有处理。 |
| F.1 | 数值通过，末句需修正 | Gaussian 步与精确混合的所有数值能复算；末句复用了错误的统一二阶断言，见 4。 |
| F.2 | 通过 | Langevin 一步与 posterior mean 的数值及区别正确。 |
| F.3 | 通过 | SDE 一步约 1.04849680、PF 一步约 1.00974762，漂移和随机项解释正确。 |
| F.4 | 通过 | u*(1,0.5) 约 1.89304461，Euler 一步约 1.01893045，与统一公式核验一致。 |
| G.0 | 基本通过 | 数据集大小、三训练种子、MLP 8,833 参数、训练和采样预算、初始化、NFE 计数与代码一致。 |
| G.1 | 通过 | exact reverse 归纳证明、多个中间时刻检查、oracle 预算曲线、实际与理想初值对照齐全。 |
| G.2 | 有具体问题 | 原始损失与模型可复现；分箱重复、field-swap 方向和因果解释需修正，见 7–8。 |
| G.3 | 大体满足，有展示缺口 | 精确 CDF 的 KS/W1、尾部、iid baseline 和主结果的训练/采样变异均有；部分辅助表缺 sd，图 G.2 用 CDF residual 替代了题目字面要求的 CDF 曲线。 |
| G.4 | 实验设计基本通过，结果说明需修正 | 两个受控消融和替代解释已提供；误差排序、sd、Gaussian proxy 标注见 9、12。 |
| H | 形式和内容通过，参考定义需同步 | 五个指定要素齐全，PDF 第 27 页以内完整容纳；“converged Heun reference”需与 I 的补充验证一致。 |
| I.1 | 通过 | 单调 quantile map、rank conservation、相同精确终点映射证明成立，oracle 使用已明确披露。 |
| I.2 | 主体通过 | 条件目标方差、loss floor、kinetic energy/curvature 分析合理；W2 下界适用于指定真实端点，不能要求有偏学习路径也服从同一下界。 |
| I.3 | 低 NFE 主要发现有支持，参考比较需修正 | 直路径 oracle 一步准确有理论依据；大预算比较、抽样不确定性、收敛参考来源与 parity 断言见 10–11。 |
| Conclusion | 覆盖六问，精确性条件需统一 | 六项清单完整；开头概括省略了精确反向核、积分/混合条件，与后面限定不完全一致。 |

题目自身在 Part G 开头注明该部分整体 optional，末尾又将 written report 表述为覆盖 A–H。你已经完成 G，因此此处歧义不影响覆盖判断。Part I 已清楚标成 optional，并说明新增实验；为严格贴合“research appendix”，可把该标题改为 Optional research appendix，但不是主要问题。

**语气、逻辑与证明完整度**

整体英文符合研究生课程作业的语气：第一人称用于描述自己的推导选择、实现和实验观察是自然的；正文有足够公式、条件、数值和失败分析，不需要统一改成无主语论文腔。没有发现大段只有结论而没有推导的主干题目。A.3、B.1/B.3、C.2、D.1/D.2、E.3/E.4 和 I.1 都给出了核心推理。

主要不足是把观察写成了证明，或把近似说成绝对结论。除前述问题，还建议修改以下表达：

| 位置 | 当前表达的问题 | 建议 |
|---|---|---|
| tex:263 | “I also like the following derivation”略口语，但并非错误 | 可写 `An alternative derivation does not require the mixture assumption.` |
| tex:278 | “the training loss never goes to zero”把总体最优风险推广到经验训练损失 | 改成总体 MSE 有正的 Bayes floor；有限数据的经验损失可能过拟合。 |
| tex:424 | 几何比写成 0.8017 | 正确约 0.80190653，可写 0.8019。 |
| tex:501 | Gaussian 近似松弛时间不能证明所有低噪声层 “cannot equilibrate at all” | 写成局部高斯尺度提示混合慢，并结合 G.4 证据；需考虑层间 warm start 和跨模式混合。 |
| tex:568 | 单步系数约 11h 不能推出误差 “harmless” | 说明单步系数有限，但总体影响取决于误差沿路径累积；用实验限定实际影响。 |
| tex:953、1130 | iid baseline 以下差异都 “meaningless”太绝对 | 写成在当前重复次数和观测变异下未能分辨；它不是所有统计方法都无法突破的硬下界。 |
| tex:1013 附近 | 方差滞后图引用 Figure G.6(right) | 实际对应 Figure G.7。 |
| tex:1117 | 高维“没有 quantile coupling”过于笼统 | 说明一维所用的唯一单调标量分位数构造和路径无关结论不能直接推广到高维。 |
| tex:1122 | 只给 exact fields + correct init 就概括所有方法准确 | 加上 exact kernel、exact integration、适当混合/步长极限及末端条件，或直接说这些方法旨在逼近同一目标。 |

无需为了显得学术而删掉诚实的失败分析。建议保留 H1 部分成立、部分不成立的报告方式，但让“为什么失败”的解释与真正做过的对照一致。

**版面与提交形式**

答案 33 页均经渲染后逐页视觉检查；未发现明显裁切、公式溢出、重叠、缺图或缺字。Part H 在一页内；题号、公式编号、参考文献和附录均存在。封面有姓名、学号和与题面一致的截止日期。

图 G.1、G.2、G.3、G.5、G.6 的多面板轴标和图例在正常页面尺寸下较小，放大 PDF 后可读。建议提高图中文字或拆分过宽面板。表 I.1 的说明在 PDF 第 28 页、表体在第 29 页，表 G.12 也跨页分开了说明和数据；不造成内容错误，但建议把说明和表体放在一起。整页页眉一直写 `Problem 1 (continued)` 是模板结构导致，若全篇确实置于一个 problem 环境不影响解答，但可改成 Part/作业标题更清楚。

G.3 字面要求目标 density **和 CDF** 与生成输出比较，目前图 G.2 下排画的是 `F_hat-F_data`。这是有用的诊断，但建议补上实际目标 CDF 与经验 CDF 叠图，保留 residual 为辅助图，以消除覆盖歧义。对于图 G.4，DDPM 画的是 epsilon 而非 score，已有明确标签及二者的关系；若按题目严格逐字检查，可以再附转换后的 score 图。

**本次实际验证了什么**

| 验证 | 结果 |
|---|---|
| 独立 LaTeX 构建 | `make BUILD_DIR=/tmp/si252-hw4-review/build` 成功；生成 33 页；提取文本与现有 `build/HW-Template.pdf` 一致。 |
| 编译日志 | 无 overfull、未定义引用或致命错误；只有附录文件列表附近一个 underfull hbox。 |
| A 的 20 项检查 | 与保存 CSV 完全一致；恒等式/有限差分最大残差约 7.06e-11。 |
| E 的 19 项检查 | 与保存 CSV 完全一致；端点、导数、连续性残差最大约 4.44e-10。 |
| F 的 30 个数值 | 重新计算与 `partF.csv` 完全一致，正文关键数值与之相符。 |
| 指标的独立算法检查 | 在 n=1、2、20 的测试样本上，W1 与分段数值积分最大差约 6.13e-10；KS 与 SciPy 完全一致。 |
| 已存 N=1000 的 14 组样本 | 每组 20,000 点；重新计算的目标/端点指标与对应 CSV 行一致。 |
| 12 个主实验模型 | 每个 8,833 参数；固定验证集上重新计算的 loss 与 checkpoint 记录一致。 |
| G.2 field error | 75 行可按原代码复现；另独立发现并量化 DDPM 分箱重复问题。 |
| DDPM 端点误差阶数 | 用 K=1,000、10,000、100,000 的调度验证了固定第二步的方差差是一阶量。 |
| Part I 同初值检查 | 对 sorted seed 0，20,000 点，补跑 Euler-100 / Heun-1000 / Heun-2000；结果见问题 10。 |
| PDF 视觉检查 | 全部 33 页均已查看。 |

没有从零重训所有模型，也没有重跑完整约 31 分钟的 `run_all.py`；已有模型和结果的一致性核验不能替代对每一次历史运行的独立复现。对保存样本的指标检查覆盖的是上述 N=1000 的 14 组，不声称重新执行了所有预算、全部种子的采样。

**提交包建议与最终判断**

修正报告和必要图表后，重新编译答案，再检查第一页是自己的姓名/学号而非题目封面。提交包应包括答案 PDF、`hw4/*.py`、`run_all.py`、`requirements.txt`、必要的 `results/*.csv` / 复现 JSON；若需要从源文件重建 PDF，再包括 `.tex`、`Makefile` 和 `figures/*.pdf`。模型 checkpoint 可作为便于快速核验的补充。不要把 `.venv/`、缓存、LaTeX 临时文件或本审查报告作为作业正文混入提交。

单命令实验入口已经存在：安装依赖后在 HW4 目录运行 `.venv/bin/python run_all.py`；`make` 构建答案 PDF。建议另放一份短 README，直接写安装、实验、编译、输出路径与实际运行耗时，方便助教使用。

这份作业已具备完整主体，不需要推倒重做。提交前优先处理数学错误、时间区间误读、分箱与 Heun 参考表，再同步修正措辞和图注。当前版本不能给出“已全部正确，可以直接提交”的判断；当前名为 `hw4.pdf` 的文件尤其不是答案。
