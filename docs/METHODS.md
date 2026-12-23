# 哪种训练方法最好 / Which training method works best

多台电脑一起训练时，怎样分工最好？我们让几种方法从同一个模型（Qwen2.5-Coder-0.5B-Instruct）出发，用已知的算力训练，再考同一份试卷：280 道训练科目、210 道从未练过的科目、164 道 HumanEval。脚本是 `scripts/methods.py`，配对检验用 `scripts/compare_methods.py`。

| 方法 | 次数 | 总算力 | 实际用时 | 训练科目 | 未练过 | HumanEval |
|---|---|---|---|---|---|---|
| 原始模型 | 1 | — | — | 40.7% | 35.2% | 53.0% |
| 一台电脑：做题、验证、训练，反复进行 | 2 | 8 分钟 | 8 分钟 | **70.0%** | 35.5% | **60.1%** |
| 两台一起做题，一台用全部答案训练 | 3 | 8 分钟 | 4 分钟 | 65.5% | 35.1% | 57.7% |
| 两台各自训练，再把改动相加 | 3 | 8 分钟 | 4 分钟 | 64.6% | 33.5% | 56.1% |
| 进化策略 | 1 | 20 分钟 | — | 50.0% | 32.9% | 54.9% |
| 分块进化策略（每步搜索四分之一的层） | 1 | 约 10 分钟 | — | 43.6% | 34.3% | 53.7% |

两台电脑的方法是在一台电脑上依次模拟的，"实际用时"按两台同时工作折算，不含传输。第三组重复和分块进化策略在较慢的 M3 Max 上运行，时间按速度放大。

## 结论

- **做题、验证、用正确答案训练**最有效，也就是本项目现在的方法。
- 多台电脑时，**一起做题**与**各自训练再相加**没有分出高下（HumanEval p=0.26）。我们选前者：答案比模型小得多，而且可以逐份核对。
- 同样的总算力，一台连续训练强于两台相加（训练科目 p<0.001，HumanEval p=0.041）。分工换来的是时间，不是效率。
- **进化策略**几乎不用传数据（只传编号和得分），它确实在进步，但用 2.5 倍算力只得到约三分之一的提升。
- 没有一种方法显著提高未练过的科目。我们当时猜测原因是题目种类太少，后来的实验没有支持这个猜测，见文末。

## 合并与压缩

用两台真实电脑各自训练的模型测试，每种考一次：

- 平均两个模型会冲淡进步。相加更好（HumanEval 59.8%），但**把其中一个模型的改动直接放大一倍也得到 59.8%**，所以这不是合并的功劳。
- 改动压缩到每个数 4 位后，成绩没有可测的变化，文件从 17.6 MB 降到 4.7 MB。协议 6 起采用这种格式。
- 每 4096 个数只传最大的 256 或 64 个，单次使用会丢掉大部分进步。文献中的做法会把没传的部分留到下一轮，我们没有测试。

## 局限

只有一个很小的模型、几分钟的训练和一到三次重复；p 值没有做多重比较校正。进化策略通常需要多得多的步数，它的参数取自论文，没有调整。大到一台电脑装不下的模型是另一个问题，这里没有回答。有一次运行因电脑休眠而作废，已重跑。

---

**English summary.** With equal computing time, "answer, verify, train on what is correct" beat evolution strategies by a wide margin on a 0.5B model. With two computers, pooling the answers and adding up separately trained changes were indistinguishable; we keep pooling, because answers are small and can be checked. One computer training continuously still beat two that add up their changes for the same total compute. Averaging two models dilutes progress; adding them helped no more than doubling one of them. Packing changes into 4 bits per number cost nothing measurable. No method improved subjects that were never practised: the narrow range of tasks is the current bottleneck. Small model, minutes of training, one to three repeats.

## 增加题目种类有用吗？（2026-12-23，结果是没有）

我们把练习题从 4 类加到 8 类，希望进步能迁移到没练过的题。0.5B 模型，新旧题库各训练 3 次，同一套考卷：

| 考试 | 题数 | 训练前 | 旧题库 | 新题库 | 新旧之差的 p |
|---|---|---|---|---|---|
| 旧的 4 类练习题 | 280 | 41.4 | 69.4 | 61.2 | <0.001 |
| 新的 4 类练习题 | 160 | 48.1 | 52.1 | 59.0 | 0.044 |
| 没练过的旧科目 | 210 | 33.3 | 31.4 | 35.7 | 0.096 |
| 没练过的表格题 | 70 | 38.6 | 41.0 | 33.3 | 0.080 |
| HumanEval | 164 | 53.0 | 59.3 | 56.7 | 0.12 |
| MBPP | 427 | 46.1 | 48.1 | 47.9 | 0.91 |

练什么就提高什么，新题库没有带来更广的进步，所以没有采用。

6 次训练合起来与原始模型比：HumanEval +5.0 分（95% 区间 +0.3 到 +9.8，p=0.047），MBPP +1.8（−1.0 到 +4.8，p=0.23），没练过的旧科目 +0.2，表格题 −1.4。我们同时看了 4 项，只有一项勉强过线，**不能据此说模型变聪明了**。下一步用 1.5B 模型和事先写定的标准再测。
