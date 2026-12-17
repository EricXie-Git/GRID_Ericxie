# 20261019 
## Hyperbolic decoder test on twitter dataset
### (1) origin (do nothing)

```bash
python main.py --dataset twitter --decoder_type none
```

result:
-------Final Results-------
 recall@50: 0.25304237
 recall@100: 0.29406357
 ndcg@50: 0.19308366
 ndcg@100: 0.20712100


### (2) euclidean (use euclidean distance)

```bash
python main.py --dataset twitter --decoder_type euclidean --decoder_dim 32 --decoder_weight 0.1
```

result:
-------Final Results-------
 recall@50: 0.04568880
 recall@100: 0.06938837
 ndcg@50: 0.01751610
 ndcg@100: 0.02400175


### (3) euclidean (use euclidean distance but weight 0)

```bash
python main.py --dataset twitter --decoder_type euclidean --decoder_dim 32 --decoder_weight 0
```

result:
-------Final Results-------
 recall@50: 0.24967876
 recall@100: 0.29867974
 ndcg@50: 0.19173884
 ndcg@100: 0.20740767



### (4) hyperbolic (use hyperbolic distance)

```bash
python main.py --dataset twitter --decoder_type hyperbolic --decoder_dim 32 --decoder_weight 0.1
```

result:
-------Final Results-------
 recall@50: 0.04568880
 recall@100: 0.06925987
 ndcg@50: 0.01752011
 ndcg@100: 0.02395583

本轮实验在 Twitter 数据集上，为 GRID 增加了欧氏/双曲距离评分分支，得到以下结论：
| 实验设置 | Recall@50 | NDCG@50 |
|---|---:|---:|
| 原 GRID | 0.25304 | 0.19308 |
| 欧氏分支，权重 0 | 0.24968 | 0.19174 |
| 欧氏分支，权重 0.1 | 0.04569 | 0.01752 |
| 双曲分支，权重 0.1 | 0.04569 | 0.01752 |


结果分析：
1. 直接加入距离评分并从头联合训练，效果显著下降。 欧氏与双曲分支退化程度相近，说明问题更可能位于共同的融合与训练机制，而非双曲几何特有的问题。
2. 零权重实验基本恢复基线水平。 新增模块的初始化和随机数变化，不足以解释严重退化；问题与分支实际参与评分和梯度更新有关。
3. 同一联合训练模型在推理时关闭分支，效果没有恢复，反而进一步下降。 欧氏实验最佳检查点的 Recall@50 从 0.04569 降至 0.02406。这说明问题不只是辅助分数直接破坏排序，也涉及联合训练过程或分支间的共同适应。
4. 延长早停耐心没有明显改善。 根据新增实验反馈，将双曲实验的 patience 从 5 增至 10 后效果仍差，因此训练时长不足和性能下降没有太大关系。
5. 损失配合不合理是重点怀疑的方向，但尚未证实。 原混合损失直接作用于融合分数，负距离分支可能通过整体降低分数来改善 BCE，却未改善正负用户排序。现有日志只记录总损失，无法确认具体原因。

后续应记录 BCE、BPR、CE 分项损失及正负例距离，并尝试从已训练的 GRID 出发，冻结主干、单独训练距离分支，以区分评分能力与联合优化问题。目前只能说明当前融合训练方案无效，不能据此否定双曲评分的可行性。



# 20261021
## 沿着上面思路做验证实验
### 冻结主干的诊断实验（同README中描述）

先保存基线，再只训练评分分支，比较两种损失。以下命令在 Linux 项目根目录执行：

```bash
# 1. 训练并保存基线
python main.py --dataset twitter --selection_split val \
  --deterministic_eval --early_stop_after_warmup \
  --save_checkpoint --ckpt_file checkpoint/twitter_base.pt

# 2. 冻结主干，使用原融合损失
python main.py --dataset twitter --decoder_type hyperbolic \
  --load_checkpoint checkpoint/twitter_base.pt --freeze_backbone \
  --decoder_objective fused --selection_split val --early_stop_after_warmup \
  --decoder_diagnostics --compare_decoder

# 3. 重复第 2 条命令，将 fused 改为 bpr，仅优化评分分支的 BPR
```

#### 1. 训练并保存基线结果：
    -------Final Results-------
    recall@50: 0.25636348
    recall@100: 0.29950184
    ndcg@50: 0.19440149
    ndcg@100: 0.20842667

#### 2. 冻结主干，使用原融合损失
    -------Final Results-------
    recall@50: 0.25937551
    recall@100: 0.30010951
    ndcg@50: 0.19537196
    ndcg@100: 0.20907128

#### 3. 冻结主干，使用原融合损失，将 fused 改为 bpr，仅优化评分分支的 BPR
    -------Final Results-------
    recall@50: 0.25967318
    recall@100: 0.30165228
    ndcg@50: 0.19601823
    ndcg@100: 0.20996214

#### 4. 冻结主干，使用原融合损失，仅优化评分分支的 BPR，但使用的是欧式
    -------Final Results-------
    recall@50: 0.25858086
    recall@100: 0.30193621
    ndcg@50: 0.19551910
    ndcg@100: 0.20967774


双曲 BPR 略优于欧氏 BPR，但目前没有表现出明显的优势。
| 设置 | Recall@50 | Recall@100 | NDCG@50 | NDCG@100 |
|---|---:|---:|---:|---:|
| GRID 基线 | 0.25636 | 0.29950 | 0.19440 | 0.20843 |
| 欧氏 BPR | 0.25858 | 0.30194 | 0.19552 | 0.20968 |
| 双曲 BPR | 0.25967 | 0.30165 | 0.19602 | 0.20996 |

主要结论：
1. 两种距离分支都能提供小幅收益。 因此，不能把双曲相对基线的全部提升归因于双曲几何，额外的投影和距离评分本身也有作用。
2. 双曲在前三项中的排序表现略好，但差距很小。 相比欧氏，Recall@50 高约 0.42%、NDCG@50 高约 0.26%（相对提升），Recall@100 则略低。更准确地说，是有一点靠前排名的优势，尚未体现明显优势。
3. 冻结主干解决严重退化，比更换空间带来的影响大得多。 结合此前结果，当前最有力的证据仍是：从头联合训练存在问题，而冻结后两种空间都能正常发挥辅助作用。

对现在的研究目标，初步结论：双曲评分方案可用，但仅把欧氏表示投影到双曲空间再计算距离，还不足以充分体现双曲结构的价值。 下一步更值得探索的是让分支利用群体层级、用户影响力等结构信息，并设置对应的欧氏对照；当前结果还不能说明这些结构已经被双曲分支学到了。


## 个人结论
当前“距离评分直接融合＋原损失从头联合训练”的设计存在严重问题，应该修改

其实从机制本身就存在重大的冲突：
- 我们希望距离分支学排序：正例近、负例远。
- 原 BCE 损失还要求校准绝对分数：大量负例的分数要低。
- 新增的负距离项恰好提供了一个整体压低分数的通道。即使正负例一起变远、排序没有改善，BCE 也可能下降。
- 联合训练时，这条优化路径还能改变主干表示，干扰原本应该学到的预测能力。
  
实验与这个解释是一致的：欧氏和双曲一起退化，说明共同的评分与优化设计有问题；冻结主干后，原融合损失也能正常工作，说明保护主干能避免这种破坏性影响。

下一步感觉可以考虑**改一下训练目标**试试？比如原 GRID 评分继续承担原损失，距离分支单独用 BPR，避免让距离分支通过整体压低融合分数来优化 BCE。 

可以再比较允许与阻断分支梯度回传主干的效果，判断是否还需要隔离梯度。




# 20261027
## 损失分开的实验
### 1. 欧氏分支：

运行命令：
```bash
python -u main.py --dataset twitter --decoder_type euclidean \
  --decoder_objective separate --decoder_loss_weight 0.1 --decoder_weight 0.1 \
  --decoder_detach_backbone --selection_split val --deterministic_eval \
  --early_stop_after_warmup --decoder_diagnostics --compare_decoder \
  2>&1 | tee result_record/twitter_separate_detach.log
```

结果：
-------Final Results-------
 recall@50: 0.25926033
 recall@100: 0.29954690
 ndcg@50: 0.19614133
 ndcg@100: 0.20963079

### 2. 双曲分支：

运行命令：
```bash
python -u main.py --dataset twitter --decoder_type hyperbolic \
  --decoder_objective separate --decoder_loss_weight 0.1 --decoder_weight 0.1 \
  --decoder_detach_backbone --selection_split val --deterministic_eval \
  --early_stop_after_warmup --decoder_diagnostics --compare_decoder \
  2>&1 | tee result_record/twitter_separate_detach.log
```

结果：
-------Final Results-------
 recall@50: 0.26024395
 recall@100: 0.29975054
 ndcg@50: 0.19639383
 ndcg@100: 0.20979795


可以看到结果：
1. 无需预训练和冻结主干，也能恢复正常性能。 这次主干从头训练，仅将损失拆开并隔离分支梯度，就从此前 Recall@50 约 0.0457 恢复到 0.26。这说明此前严重退化与评分融合后的训练目标及梯度耦合有关。

2. 双曲提供了一定的正向信号，但当前收益主要仍来自辅助评分。 双曲相对基线的 Recall@50、NDCG@50 分别提升约 1.51%、1.02%；相对欧氏则只提升约 0.38%、0.13%，几乎可以忽略不记。可以认为双曲在当前方案下略有优势，但并没有表现出明显的结构性优势。

3. 当前验证的是“独立损失＋梯度隔离”的整体效果。 两条命令都开启了禁止距离分支的梯度回传 --decoder_detach_backbone，因此尚不能把恢复完全归功于拆分损失。下一步是保持其他配置不变，去掉这个开关：若仍正常，说明拆分损失已足以避免退化；若明显下降，则说明分支 BPR 回传主干仍存在干扰。



# 20261028
## 独立损失，允许分支梯度回传主干的实验
### 1. 欧氏分支：
运行指令：
```bash
# 欧氏：独立损失，允许分支梯度回传主干
python -u main.py --dataset twitter --decoder_type euclidean \
  --decoder_objective separate --decoder_loss_weight 0.1 --decoder_weight 0.1 \
  --selection_split val --deterministic_eval \
  --early_stop_after_warmup --decoder_diagnostics --compare_decoder \
  2>&1 | tee result_record/twitter_separate_euclidean_joint.log
```

结果：
-------Final Results-------
 recall@50: 0.21095744
 recall@100: 0.26164433
 ndcg@50: 0.15432604
 ndcg@100: 0.17063250


### 2. 双曲分支：
#### （1）0.1融合
运行指令：
```bash
# 双曲：独立损失，允许分支梯度回传主干
python -u main.py --dataset twitter --decoder_type hyperbolic \
  --decoder_objective separate --decoder_loss_weight 0.1 --decoder_weight 0.1 \
  --selection_split val --deterministic_eval \
  --early_stop_after_warmup --decoder_diagnostics --compare_decoder \
  2>&1 | tee result_record/twitter_separate_hyperbolic_joint.log
```

结果：
-------Final Results-------
 recall@50: 0.21462515
 recall@100: 0.26589060
 ndcg@50: 0.15485239
 ndcg@100: 0.17133096

#### （2）0.05融合
运行指令：
```bash
# 双曲：独立损失，允许分支梯度回传主干
python -u main.py --dataset twitter --decoder_type hyperbolic \
  --decoder_objective separate --decoder_loss_weight 0.05 --decoder_weight 0.05 \
  --selection_split val --deterministic_eval \
  --early_stop_after_warmup --decoder_diagnostics --compare_decoder \
  2>&1 | tee result_record/twitter_separate_hyperbolic_joint.log
```

结果：
-------Final Results-------
 recall@50: 0.22645959
 recall@100: 0.27482146
 ndcg@50: 0.17084217
 ndcg@100: 0.18653291

#### （3）0.01融合
运行指令：
```bash
# 双曲：独立损失，允许分支梯度回传主干
python -u main.py --dataset twitter --decoder_type hyperbolic \
  --decoder_objective separate --decoder_loss_weight 0.01 --decoder_weight 0.01 \
  --selection_split val --deterministic_eval \
  --early_stop_after_warmup --decoder_diagnostics --compare_decoder \
  2>&1 | tee result_record/twitter_separate_hyperbolic_joint.log
```

结果：
-------Final Results-------
 recall@50: 0.24786288
 recall@100: 0.28757146
 ndcg@50: 0.18837656
 ndcg@100: 0.20193994

#### （4）0融合
运行指令：
```bash
# 双曲：独立损失，允许分支梯度回传主干
python -u main.py --dataset twitter --decoder_type hyperbolic \
  --decoder_objective separate --decoder_loss_weight 0 --decoder_weight 0 \
  --selection_split val --deterministic_eval \
  --early_stop_after_warmup --decoder_diagnostics --compare_decoder \
  2>&1 | tee result_record/twitter_separate_hyperbolic_joint.log
```

结果：
-------Final Results-------
 recall@50: 0.25538608
 recall@100: 0.29918081
 ndcg@50: 0.19420218
 ndcg@100: 0.20828202

结论：
1. 分支梯度确实带来了不利影响。
同样采用独立损失，隔离梯度时维持基线水平，允许回传后明显下降。双曲在 0.1 设置下，Recall@50、NDCG@50 相对基线分别下降约 16%、20%。
可能的原因是：主干原本学习的是“哪些特征有助于预测”，而距离 BPR 又要求这些共享表示满足“正例近、负例远”。当前距离约束与主任务并没有很好地配合，反而干扰了表示学习。 即使损失权重只有 0.1，也不代表它产生的梯度影响只有主任务的十分之一。

2. 之前不能只归因于 BCE。
这次距离分支已经不直接优化 BCE，性能仍然下降。因此，之前的“融合 BCE 导致整体压分”最多解释部分问题；距离分支对主干的优化干扰是另一个重要问题。

3. 权重越小，结果越接近基线，说明当前分支参与越弱，负面影响越小。

4. 目前没法证明双曲比欧氏更有用。
隔离时两者都接近基线，回传时两者都明显退化。双曲数值略高不足以作为方法有效性的依据。

综合来看，我觉得不应该继续从额外的距离分支下手了，目前的实验已经差不多可以说明这个额外的距离分支会起到负面作用，或者说起码在当前的设计下起到了负面作用。


# 20261029
## 下一步的想法
目前的实验已经差不多可以说明这个额外的距离分支会起到负面作用，或者说起码在当前的设计下起到了负面作用。我现在的想法是，在主干的图编码阶段，就采用双曲空间，比如用双曲图卷积等方式，且也在双曲空间计算距离、找群体。

第一步可以看看当前方法怎么做的，可以先在图编码阶段改一下，比如修改双曲图编码，输出通过对数映射送入现有分组和预测模块，验证双曲编码是否能提供更好的用户表示。


# 20261111
## 双曲编码器实验
采用lightHGCN作为编码器替代，将 GRID 原有的欧氏邻居均值聚合替换为 Lorentz 双曲空间中的重心聚合，学习用户表示，再通过对数映射接回原有的分组、注意力和预测模块。保持原损失并端到端训练，先验证双曲图编码本身是否有用。

### twitter数据集-双曲
```bash
python -u main.py --dataset twitter --gnn_type lorentz_lightgcn \
  --selection_split val --deterministic_eval --early_stop_after_warmup \
  2>&1 | tee result_record/twitter_lorentz_lightgcn.log
```

实验结果：
-------Final Results-------
recall@50: 0.25636342
recall@100: 0.29817307
ndcg@50: 0.19506283
ndcg@100: 0.20903297


### twitter数据集-欧氏
```bash
python -u main.py --dataset twitter --gnn_type lightgcn \
  --selection_split val --deterministic_eval --early_stop_after_warmup \
  2>&1 | tee result_record/twitter_lightgcn.log
```

实验结果：
-------Final Results-------
recall@50: 0.25620976
recall@100: 0.29928923
ndcg@50: 0.19415666
ndcg@100: 0.20825554


### douban数据集-双曲
实验结果：
-------Final Results-------
recall@50: 0.16592513
recall@100: 0.20215558
ndcg@50: 0.12407889
ndcg@100: 0.13271783


### douban数据集-欧氏
实验结果：
-------Final Results-------
recall@50: 0.16183317
recall@100: 0.20740366
ndcg@50: 0.12184194
ndcg@100: 0.13236372


### weibo数据集-双曲
实验结果：
-------Final Results-------
recall@50: 0.05762776
recall@100: 0.07248323
ndcg@50: 0.03499420
ndcg@100: 0.03959607


### weibo数据集-欧氏
实验结果：
-------Final Results-------
recall@50: 0.05638088
recall@100: 0.07248323
ndcg@50: 0.03471773
ndcg@100: 0.03959062


实验结果分析：
整体上双曲和欧氏图编码没有拉开差距，结果几乎可以说是一模一样。

没有效果的原因：
当前只改变邻居聚合，分组和预测依然采用欧氏方式，而且没有显式的层级或传播关系约束。
1. 分组前的 LayerNorm 会削弱径向信息。
KMeansLayer 首先执行 x = self.layer_norm(x)，再计算欧氏距离。双曲表示到原点的距离体现在对数映射后的向量范数中，而 LayerNorm 会大幅削弱这种整体尺度差异。如果双曲聚合主要改变了向量长度、没有明显改变方向，分组模块看到的差异就很有限。
2. 当前双曲聚合可能本来就很接近欧氏均值。
用户嵌入初始化尺度较小，原点附近的双曲几何近似欧氏几何；邻居聚合还可能进一步抵消不同方向的分量。另外，当邻居向量范数相近时，双曲重心映射回切空间后的方向与欧氏均值方向接近，更容易被上述 LayerNorm 抹平差异。
3. 缺少要求模型学习双曲层级信息的机制。
目前仍使用相同社交边、等权邻居聚合和原预测损失，只改变编码方式。没有传播层级、影响力或时序关系的监督，模型完全可能学出与欧氏方案相似的表示。双曲空间提供了表达层级的能力，但并不自动产生层级语义。
4. 目前只是使用了 LHGCN 的局部聚合，后续群体划分仍使用欧氏距离，尚未直接利用双曲点之间的关系。


## 下一步实验思路：
现在感觉需要改的主要是群体划分的部分，尝试改成一个双曲的分组模块，直接使用双曲点计算距离和群体重心，之后再映射给注意力模块。

但是具体的方案还需要再调研、思考一下，主要是在考虑Kmeans这个方式在双曲空间中还能正常用吗，可以先用双曲距离作为kmeans的距离计算试一下。然后用双曲重心更新群体中心。



# 20261124
## 双曲编码+双曲分组
### twitter双曲编码+欧氏分组
实验结果：
-------Final Results-------
recall@50: 0.26995790
recall@100: 0.31296310
ndcg@50: 0.20133172
ndcg@100: 0.21531452

### twitter双曲编码+双曲分组
实验结果：
-------Final Results-------
recall@50: 0.27025145
recall@100: 0.31240398
ndcg@50: 0.20143518
ndcg@100: 0.21524009

### twitter欧氏编码+欧氏分组
实验结果：
-------Final Results-------
recall@50: 0.27032691
recall@100: 0.31273991
ndcg@50: 0.20193288
ndcg@100: 0.215956462

### twitter欧氏编码+双曲分组
实验结果：
-------Final Results-------
recall@50: 0.27063575
recall@100: 0.31471333
ndcg@50: 0.20153818
ndcg@100: 0.21565177

### douban双曲编码+欧氏分组
实验结果：
-------Final Results-------
 recall@50: 0.15714295
 recall@100: 0.19626771
 ndcg@50: 0.11326196
 ndcg@100: 0.12199882

### douban双曲编码+双曲分组
实验结果：
-------Final Results-------
 recall@50: 0.15733685
 recall@100: 0.19626771
 ndcg@50: 0.11343424
 ndcg@100: 0.12209440

整体实验来看，都没什么改进。而且，欧氏和双曲两种软 KMeans 都出现了近乎均匀的分配，实际上没有把用户明显分开。

**分组模块给同一个用户分到各群的权重几乎一样。**每条级联有 19 个可用群，如果一个用户对所有群都没有偏好，每个群的归属概率就是 $1/19 \approx 0.05263$。三个数据集、两种分组的最终测试日志里，平均最大归属概率全部都是 0.0526。也就是说，连每个用户最偏好的那个群，平均权重都接近均匀分配的下限。这样更新重心时，各群几乎都用相同权重汇总同一批用户，得到的群体表示自然也很接近。日志里“平均占用 4～5 个群”只统计哪个群的权重最大，极小的数值差也能决定第一名。

这意味着，同一条级联里的 19 个群几乎在用相同的权重汇总同一批用户，各群中心就会接近整条级联的中心。这也解释了为什么换成双曲距离后，预测结果几乎没变。


所以我觉得当前的核心瓶颈在于，原有的损失函数只对最终预测目标负责，无法监督双曲结构和群体表示。原 GRID 损失能把梯度传回双曲编码器和分组层，但它只根据最终的用户预测打分，没有直接要求各群学到不同的传播特征。


# 20261126
## 双曲编码+双曲分组温度实验
### T1.0
实验结果：
-------Final Results-------
 recall@50: 0.27025145
 recall@100: 0.31240398
 ndcg@50: 0.20143518
 ndcg@100: 0.21524009
Grouping: occupied/cascade=4.21, mean_max_assignment=0.0526, mean_radius=0.2372
Grouping first/final: max_assignment=0.05582/0.05263, center_distance=0.83671/0.00000


### T0.1
实验结果：
-------Final Results-------
 recall@50: 0.26923242
 recall@100: 0.31366783
 ndcg@50: 0.20088491
 ndcg@100: 0.21515815
Grouping: occupied/cascade=3.07, mean_max_assignment=0.0527, mean_radius=0.2366
Grouping first/final: max_assignment=0.24391/0.05270, center_distance=0.82497/0.00130


## T0.1+群体损失
### 群体loss 权重0.1
实验结果：
-------Final Results-------
 recall@50: 0.26476306
 recall@100: 0.31636521
 ndcg@50: 0.19622476
 ndcg@100: 0.21268205

### 群体loss 权重0.5
实验结果：
-------Final Results-------
 recall@50: 0.20259370
 recall@100: 0.25975862
 ndcg@50: 0.14016797
 ndcg@100: 0.15655021


bad实验结果，坏坏坏
最重要的是，我改了这么久没有效果，回过头去看他最初版本的时候，才发现居然原版的GRID对于不同群体也没什么区分性。在绝大多数的级联中，模型学到的每个用户最高的群归属概率，都几乎等于 19 个群完全均分时的 5.263%，

| 检查点 | 级联中位数 | 平均最大归属概率 ≤ 6% 的级联 | 平均最大归属概率 > 20% 的级联 |
|---|---:|---:|---:|
| `original_cp/model.bin` | 5.263% | 1,031 / 1,031（100%） | 0 |
| `twitter_base.pt` | 5.264% | 923 / 1,031（89.5%） | 49 / 1,031（4.8%） |


我真没招了，难道这个思路就要止步于此了吗？

这两天再看看文章找下灵感。


嘶，哦不对，我目前加的群体监督只是预测真实的下一位用户最接近当前级联中的哪个群，本身没有要求群中心彼此分开。



# 20261129
## 0 0
实验结果：
-------Final Results-------
 recall@50: 0.26982859
 recall@100: 0.31134471
 ndcg@50: 0.20117354
 ndcg@100: 0.21493445

## 0.1 0
实验结果：
-------Final Results-------
 recall@50: 0.27112550
 recall@100: 0.31368083
 ndcg@50: 0.20086563
 ndcg@100: 0.21477900

## 0.1 0.1
实验结果：
-------Final Results-------
 recall@50: 0.26963955
 recall@100: 0.31713259
 ndcg@50: 0.19928038
 ndcg@100: 0.21455115


这轮 Twitter 实验中，间距和偏好损失让分组产生了一些可测的变化，但绝大多数用户仍没有明确的群偏好，传播预测也没有整体改善。 三组均固定温度 0.1、最多更新两次群中心，以下取最佳模型的最终测试结果。

| 损失设置 | 最终中心间距 | 最终平均首选群概率 | 首选概率达到次选 2 倍 | Recall@50 | Recall@100 | NDCG@50 | NDCG@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 无结构损失 | 0.00193 | 5.28% | 0 / 21,809 | 0.2698 | 0.3113 | 0.2012 | 0.2149 |
| 仅间距损失 | 0.00342 | 5.29% | 0 / 21,809 | 0.2711 | 0.3137 | 0.2009 | 0.2148 |
| 间距＋偏好损失 | 0.00764 | 6.57% | 102 / 21,809 | 0.2696 | 0.3171 | 0.1993 | 0.2146 |


分组方面，瓶颈在前两次中心更新内就已经出现。 19 个群均分时，首选群概率是 5.26%。只加间距损失后，中心虽然稍微拉远，最终首选概率仍是 5.29%。两项损失一起加，首次分配的首选概率达到 17.00%，更新后却降到 6.57%，中心间距也从 0.80502 缩到 0.00764。最终只有 0.47% 的有效用户位置达到“两倍偏好”。这说明偏好损失确实起了作用，但把迭代上限从 10 次减到 2 次，仍不足以保留初始分组差异。


1. GRID 可以在群体几乎没有分开的情况下，仍然取得不错的预测结果。 原版 model.bin 在 Twitter 全部 1,031 条测试级联上的软分配几乎都是均匀的。新版加入间距和偏好损失后，最终首选群概率从 5.28% 升到 6.57%，但只有 102/21,809 个用户位置达到“两倍偏好”，四项预测指标也没有一致改善。由此看，一个很值得检验的解释是：群体模块的收益主要来自对历史用户的聚合，其中有多少来自分组本身，还缺一个直接对照。

2. 双曲几何目前没有解决群体的传播含义。 改图编码、改分组距离、改重心，都没有带来一致收益。后来用“下一位用户离哪个中心最近”做监督，模型预测下一群还不如总猜最大群。在这个设计里，即使把两个中心推得更远，也没有直接回答“这两个群分别能预测哪些后续用户”。

3. 时间位置在数据里确实提供了可利用的信号。在训练集统计“某用户之后紧接着出现过哪些用户”，再对验证级联分别取最早 3 人和最近 3 人，用各自的历史后继组成候选集。筛选观测长度为 6～200、下一用户尚未出现的级联，并排除与训练样本“前缀＋下一用户”完全相同的记录后，共 180 条。两边的候选集平均大小几乎相同，分别为 15.5 人和 15.3 人；最早 3 人的候选集命中下一用户 12 次（6.7%），最近 3 人命中 41 次（22.8%）。这是候选覆盖率，不能直接和 GRID 的 Recall@50 比，但它给出了一个具体的研究方向：用户处在传播过程的哪个阶段，会影响其对下一跳的预测价值。


# 20261214
## 加入用户-级联历史的twitter实验
### 原版 GRID（Baseline）
实验结果：
-------Final Results-------
 recall@50: 0.25573692
 recall@100: 0.30023596
 ndcg@50: 0.19412734
 ndcg@100: 0.20849392

### GRID + 真实用户–级联图
实验结果：
-------Final Results-------
 recall@50: 0.24339506
 recall@100: 0.28828493
 ndcg@50: 0.19000955
 ndcg@100: 0.20355129

### GRID + 随机打乱用户–级联图
实验结果：
-------Final Results-------
 recall@50: 0.23479119
 recall@100: 0.27675310
 ndcg@50: 0.18174550
 ndcg@100: 0.19521195



## 使用用于训练的所有级联构建图、改进自适应门控融合权重机制
``` bash
common=(--dataset twitter --gnn_type lightgcn --grouping_space euclidean
        --group_diagnostics --selection_split val --deterministic_eval --early_stop_after_warmup)
python -u main.py "${common[@]}" --history_graph off 2>&1 | tee result_record/twitter_static_off.log
python -u main.py "${common[@]}" --history_graph real --history_fusion fixed 2>&1 | tee result_record/twitter_static_fixed.log
python -u main.py "${common[@]}" --history_graph real --history_fusion gate 2>&1 | tee result_record/twitter_static_gate.log
python -u main.py "${common[@]}" --history_graph real --history_fusion degree_gate 2>&1 | tee result_record/twitter_static_degree_gate.log
```

| 实验 | Recall@50 | Recall@100 | NDCG@50 | NDCG@100 |
|---|---:|---:|---:|---:|
| 原版 GRID | 0.25662 | **0.29928** | 0.19447 | 0.20835 |
| 上一轮时间分段图 | 0.24340 | 0.28828 | 0.19001 | 0.20355 |
| 静态图 + 固定权重 | 0.25920 | 0.29384 | 0.20515 | 0.21707 |
| 静态图 + 自适应门控 | **0.26058** | 0.29650 | 0.20649 | **0.21829** |
| 静态图 + 历史丰富度门控 | 0.26024 | 0.29529 | **0.20656** | 0.21821 |

| 实验 | Recall@50 | Recall@100 | NDCG@50 | NDCG@100 |
|---|---:|---:|---:|---:|
| 固定权重 | +1.01% | -1.82% | +5.49% | +4.19% |
| 自适应门控 | +1.54% | -0.93% | +6.18% | +4.77% |
| 历史丰富度门控 | +1.41% | -1.33% | +6.22% | +4.73% |



# 20261217
## 实验（记得改名字）

先比较四组分组设置，再把 `fixes` 设为选定的开关做历史图对照。

```bash
mkdir -p result_record
common=(--dataset twitter --gnn_type lightgcn --grouping_space euclidean
        --group_diagnostics --selection_split val --deterministic_eval --early_stop_after_warmup)
run_twitter_grid() {
    local name="$1"
    shift
    python -u main.py "${common[@]}" "$@" 2>&1 | tee "result_record/twitter_${name}.log"
}
run_twitter_grid fix_off
run_twitter_grid fix_padding --fix_group_padding
run_twitter_grid fix_attention --fix_group_attention
run_twitter_grid fix_both --fix_group_padding --fix_group_attention

fixes=(--fix_group_padding --fix_group_attention)
run_twitter_grid fixed_real "${fixes[@]}" --history_graph real --history_fusion fixed
for edges in binary tfidf ppmi both; do
    run_twitter_grid "mdfi_${edges}" "${fixes[@]}" --history_graph mdfi --mdfi_edges "$edges" --history_fusion fixed
done
```




