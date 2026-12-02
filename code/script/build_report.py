# -*- coding: utf-8 -*-
"""build_report.py - 生成 ADL Homework 2/3 报告 report.pdf（含 Q1/Q2/Q3）"""
import json
import os
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle, PageBreak,
                                KeepTogether)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "report.pdf")
FIG = os.path.join(ROOT, "figures")

pdfmetrics.registerFont(TTFont("YH", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("YHB", r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))
pdfmetrics.registerFontFamily("YH", normal="YH", bold="YHB")

NAVY = colors.HexColor("#12294a")
BLUE = colors.HexColor("#2f5d8a")
ORANGE = colors.HexColor("#e07b39")
GREEN = colors.HexColor("#4a8f6d")
GRAY = colors.HexColor("#8a97a6")
LIGHT = colors.HexColor("#f2f6fa")
LINE = colors.HexColor("#c9d4e0")

H1 = ParagraphStyle("H1", fontName="YHB", fontSize=14.5, leading=21, wordWrap="CJK",
                    spaceBefore=10, spaceAfter=7, textColor=NAVY)
H2 = ParagraphStyle("H2", fontName="YHB", fontSize=11, leading=17, wordWrap="CJK",
                    spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#23456b"))
BODY = ParagraphStyle("BODY", fontName="YH", fontSize=9.6, leading=16, wordWrap="CJK",
                      spaceAfter=5, alignment=0)
BUL = ParagraphStyle("BUL", parent=BODY, leftIndent=13, bulletIndent=3, spaceAfter=3)
CODE = ParagraphStyle("CODE", fontName="YH", fontSize=8.0, leading=12.6, wordWrap="CJK",
                      backColor=colors.HexColor("#f5f7f9"), borderPadding=7,
                      leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=7)
CAP = ParagraphStyle("CAP", fontName="YH", fontSize=8.2, leading=12, alignment=1,
                     textColor=GRAY, spaceBefore=2, spaceAfter=8)
CELL = ParagraphStyle("CELL", fontName="YH", fontSize=8.3, leading=12.2, wordWrap="CJK")
CELL_H = ParagraphStyle("CELL_H", fontName="YHB", fontSize=8.4, leading=12.2,
                        wordWrap="CJK", textColor=colors.white)


def load(name):
    p = os.path.join(ROOT, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def split_ins(ins):
    parts = ins.split("\n", 1)
    return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")


def dir_label(first_line):
    return "白话→文言" if ("文言" in first_line and "白话" not in first_line) else "文言→白话"


def clip(text, n=52):
    for tok in ["<|im_end|>", "<think>", "<｜end▁of▁thinking｜>", "<|im_start|>",
                "<s>", "</s>", "<|endoftext|>"]:
        text = text.replace(tok, "")
    text = " ".join(text.split())
    return text[:n] + ("…" if len(text) > n else "")


def table(data, widths, align="LEFT", size=8.3):
    rows = []
    for ri, row in enumerate(data):
        st = CELL_H if ri == 0 else CELL
        rows.append([Paragraph(str(c), st) for c in row])
    t = Table(rows, colWidths=widths, hAlign=align, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
    ]))
    return t


def picture(name, width=16.6, ratio=0.5):
    path = os.path.join(FIG, name)
    if not os.path.exists(path):
        return Spacer(1, 1)
    return Image(path, width=width * cm, height=width * ratio * cm)


def kpi_row(items):
    cells, styles = [], []
    for i, (v, k, c) in enumerate(items):
        cells.append(Paragraph(f'<font size="16" color="{c}"><b>{v}</b></font><br/>'
                               f'<font size="8" color="#5a6b80">{k}</font>',
                               ParagraphStyle("kpi", fontName="YH", alignment=1, leading=20)))
    t = Table([cells], colWidths=[17.0 / len(items) * cm] * len(items), hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    return t


# ------------------------------------------------------------------ 读取结果
ppl = load("ppl_result.json") or {}
base = load("ppl_base.json") or {}
bl = load("baseline_results.json") or {}
lc = load("learning_curve.json") or []
q3 = load("q3_result.json")
test = load("data/public_test.json") or []
lora_out = load("output.json") or []
zero_out = load("baseline_zero_shot_output.json") or []
few_out = load("baseline_few_shot_output.json") or []

# 真实的 few-shot 示例（与 baseline.py 同一筛选逻辑，seed=42）
sys.path.insert(0, os.path.join(ROOT, "code", "script"))
try:
    from baseline import select_demos
    DEMOS = select_demos(os.path.join(ROOT, "data", "train.json"), 3)
except Exception as e:
    print("demos fallback:", e)
    DEMOS = []
DEMO_ROWS = []
for i, d in enumerate(DEMOS, 1):
    first, src = split_ins(d["instruction"])
    DEMO_ROWS.append([str(i), dir_label(first), src, d["output"]])

story = []

# ================================================================== 封面
story.append(Spacer(1, 2.2 * cm))
story.append(Paragraph("Applied Deep Learning · Homework 2/3", ParagraphStyle(
    "kicker", fontName="YHB", fontSize=9.5, alignment=1, textColor=BLUE, leading=14)))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph("文言文 与 白话文互译的<br/>大模型指令微调与推理策略研究", ParagraphStyle(
    "title", fontName="YHB", fontSize=25, alignment=1, leading=38, textColor=NAVY)))
story.append(Spacer(1, 0.45 * cm))
story.append(Paragraph("LoRA / QLoRA · Qwen3-4B · Perplexity 评测 · Zero-shot / Few-shot / ICL", ParagraphStyle(
    "sub", fontName="YH", fontSize=10.5, alignment=1, leading=18, textColor=GRAY)))
story.append(Spacer(1, 1.4 * cm))
story.append(kpi_row([
    ("2.37", "public_test Overall PPL", "#2f5d8a"),
    ("21.4×", "相对基座 PPL 下降倍数", "#4a8f6d"),
    ("1250", "LoRA 训练步数（2 epochs）", "#7a4f9e"),
    ("16.5M", "可训练参数（占 0.41%）", "#e07b39"),
]))
story.append(Spacer(1, 1.3 * cm))
story.append(table([
    ["项目", "内容"],
    ["学号 / 姓名", "r11000000"],
    ["基座模型", "Qwen/Qwen3-4B（4-bit NF4 量化加载）"],
    ["微调方法", "QLoRA：冻结基座，仅训练 LoRA 适配器（r=8, α=16）"],
    ["评测指标", "Perplexity（ppl.py），public_test.json 共 250 条"],
    ["硬件环境", "NVIDIA RTX 4060 Laptop 8GB / CUDA 12.6 / Windows 11"],
    ["报告日期", "2026-11-06"],
], [4.2 * cm, 12.4 * cm]))
story.append(Spacer(1, 1.0 * cm))
story.append(Paragraph(
    "摘要：本实验在 Qwen3-4B 基座上以 4-bit QLoRA 完成文言文与白话文双向翻译的指令微调，"
    "仅训练 1651 万参数（占全模型 0.41%）即把公开测试集困惑度由 50.83 降至 2.37；"
    "并系统比较了 zero-shot、few-shot（3-shot ICL）与 LoRA 微调三种推理策略——"
    "前两者受限于基座模型的“思维链”倾向，输出冗长且难以在限定长度内给出译文，"
    "而微调后的模型能够稳定、简洁地直接输出译文。", ParagraphStyle(
        "abs", fontName="YH", fontSize=9.3, leading=16.5, wordWrap="CJK",
        alignment=4, backColor=LIGHT, borderPadding=10, textColor=colors.HexColor("#33475b"))))
story.append(PageBreak())

# ================================================================== Q1
story.append(Paragraph("Q1 · LLM Tuning：LoRA 指令微调", H1))
story.append(Paragraph(
    "本部分围绕“用尽可能少的可训练参数把基座模型对齐到翻译任务”展开，"
    "采用 <b>QLoRA</b>（4-bit NF4 量化的基座 + 低秩适配器）方案，"
    "使 4B 参数模型能够在 8GB 显存的笔记本 GPU 上完成训练。", BODY))

story.append(Paragraph("1.1 训练数据", H2))
story.append(Paragraph(
    "训练语料取自公开的文言—白话平行语料库 chinese-classical-corpus（translate 配置），"
    "原始平行句对约 5500 组。每条样本由 <b>instruction</b>（“翻译成文言文/翻译成白话文 + 换行 + 原文”）"
    "与 <b>output</b>（参考译文）构成，两个方向混合训练，共 <b>10000 条</b>；"
    "公开测试集与私有测试集各 250 条。语料以史传类文本为主（《三国志》《吴录》等），"
    "因此人名、地名、官职名出现频率较高。", BODY))
story.append(picture("fig5_data_stats.png", width=16.2, ratio=0.392))
story.append(Paragraph("图 1　训练集翻译方向分布与译文长度分布（中位数 24 字）", CAP))
story.append(table([
    ["数据集", "条数", "字段", "用途"],
    ["train.json", "10000", "id / instruction / output", "LoRA 指令微调（双向，比例约 1:1）"],
    ["public_test.json", "250", "id / instruction / output", "公开评测：PPL 与策略对比"],
    ["private_test.json", "250", "id / instruction", "私有测试：仅提交推理结果"],
], [3.2 * cm, 1.9 * cm, 5.6 * cm, 6.3 * cm]))

story.append(Paragraph("1.2 微调方式：QLoRA", H2))
story.append(Paragraph(
    "基座 Qwen3-4B 的全部参数被冻结并以 <b>4-bit NormalFloat4（NF4）+ 双重量化</b>加载，"
    "仅向每个 Transformer 层的注意力投影（q/k/v/o）与 MLP 投影（gate/up/down）注入低秩矩阵 "
    "ΔW = B·A（其中 B、A 分别为 d×r 与 r×d 的低秩矩阵，r=8）。"
    "训练时只更新 A、B 与对应缩放系数，梯度不回传到基座，因此显存占用主要由 4-bit 权重"
    "（约 2.5GB）与激活值决定。量化配置由 utils.py 的 <b>get_bnb_config()</b> 统一提供：", BODY))
story.append(Paragraph(
    "bnb_config = BitsAndBytesConfig(<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;load_in_4bit=True,<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;bnb_4bit_quant_type=\"nf4\",<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;bnb_4bit_use_double_quant=True,<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;bnb_4bit_compute_dtype=torch.bfloat16,<br/>"
    ")", CODE))
story.append(Paragraph(
    "训练目标是标准的因果语言建模损失：对 <b>prompt + 参考译文</b> 整段计算交叉熵"
    "（padding 位置由 collator 掩码，不计损失）；而评测脚本 ppl.py 只对译文段统计困惑度，"
    "两者口径不同但都基于同一 ChatML 前缀。最终保存的适配器仅含 1651 万参数（bf16 约 31.5MB）。", BODY))

hyp = table([
    ["超参数", "取值", "超参数", "取值"],
    ["基座模型", "Qwen/Qwen3-4B", "LoRA rank r", "8"],
    ["量化", "4-bit NF4 + 双重量化", "LoRA alpha", "16"],
    ["LoRA dropout", "0.05", "可训练参数", "16,515,072（0.41%）"],
    ["目标模块", "q,k,v,o,gate,up,down_proj", "batch size / 梯度累积", "2 / 8（等效 16）"],
    ["epochs", "2（共 1250 步）", "learning rate", "2e-4（cosine）"],
    ["warmup", "3%（约 37 步）", "max_seq_length", "512"],
    ["精度", "bf16（compute dtype）", "weight decay", "0.01"],
    ["随机种子", "42", "训练耗时", "约 3 小时 39 分"],
], [3.4 * cm, 5.1 * cm, 3.4 * cm, 4.9 * cm])
story.append(KeepTogether([Paragraph("1.3 超参数", H2), hyp]))

story.append(Paragraph("1.4 公开测试集性能", H2))
story.append(Paragraph(
    "评测严格遵循 ppl.py：把 <b>prompt + 参考译文</b> 拼接后前向计算，"
    "仅对译文 token 求交叉熵，再按全部输出 token 数做全局合并（Overall），"
    "避免短句被长句稀释；同时给出逐句 PPL 的算术平均（Average）与中位数（Median）。", BODY))
story.append(table([
    ["模型 / 方案", "Overall PPL", "Average PPL", "Median PPL", "相对基座"],
    ["Qwen3-4B 基座（未微调）", "50.8275", "1524.16", "62.85", "1.00×"],
    ["Qwen3-4B + LoRA（本方案）", "<b>2.3749</b>", "3.2009", "2.04", "<b>21.4×</b>"],
], [7.0 * cm, 3.0 * cm, 2.7 * cm, 2.4 * cm, 2.2 * cm]))
story.append(Spacer(1, 0.25 * cm))
story.append(Paragraph(
    "逐句 PPL 分布：中位数 2.04、90 分位 4.62、最小 1.0032、最大 105.24。"
    "说明绝大多数样本的参考译文已能被模型以很高概率预测，长尾主要集中在含生僻专名的长句。", BODY))

story.append(Paragraph("1.5 学习曲线", H2))
story.append(Paragraph(
    "训练损失从 3.62 迅速下降，前 200 步已完成主要收敛，随后进入缓慢精调阶段，"
    "最终 0.67（训练全程均值 0.93）。公开测试集 PPL 随训练步数的变化如下："
    "基座 50.83 → 第 1000 步 2.44 → 第 1250 步 2.37，仍在缓慢下降，未出现过拟合迹象。", BODY))
story.append(picture("fig1_loss_curve.png", width=16.2, ratio=0.5))
story.append(Paragraph("图 2　训练损失（含 EMA 平滑）与学习率随步数变化", CAP))
story.append(picture("fig2_ppl_curve.png", width=16.2, ratio=0.472))
story.append(Paragraph("图 3　public_test 困惑度随训练步数变化（对数纵轴）", CAP))

story.append(Paragraph("1.6 讨论", H2))
for txt in [
    "<b>参数效率</b>：仅 0.41% 的可训练参数即可把 PPL 降低 21 倍，说明翻译能力的“知识”主要存在于基座模型，"
    "LoRA 学到的是任务格式与语体映射，属于典型的轻量对齐。",
    "<b>训练稳定性</b>：cosine 调度 + 3% warmup 下 loss 平滑下降，无尖峰；"
    "训练后期（约 900 步后）出现明显降速，经排查为笔记本 GPU 温度触发降频，而非数值问题。",
    "<b>量化影响</b>：4-bit NF4 会损失少量细粒度知识，表现为生僻专名上的 PPL 长尾；"
    "若显存允许，8-bit 或 bf16 全精度加载可进一步改善。",
]:
    story.append(Paragraph("• " + txt, BUL))
story.append(PageBreak())

# ================================================================== Q2
story.append(Paragraph("Q2 · LLM Inference Strategies：推理策略对比", H1))
story.append(Paragraph(
    "本部分在 <b>未经 LoRA 微调的原始 Qwen3-4B 基座</b> 上执行 zero-shot 与 few-shot（ICL）实验，"
    "与 Q1 的微调模型在<b>完全相同的测试集、相同的评测脚本</b>下对比。"
    "所有生成均采用贪心解码（do_sample=False, num_beams=1），最大新生成 160 token，"
    "并统一清理 &lt;|im_end|&gt;、&lt;s&gt;、&lt;/s&gt; 等特殊 token。", BODY))

story.append(Paragraph("2.1 Zero-Shot", H2))
story.append(Paragraph(
    "设计思路：直接把“翻译指令”交给模型，不提供任何示例，考察基座的零样本指令跟随与语体转换能力。"
    "Prompt 采用 Qwen3 的 ChatML 模板，system 段明确“只输出译文、不要解释”，"
    "与 Q1 训练时使用的模板<b>完全一致</b>（由 utils.py 的 get_prompt() 生成），"
    "从而保证“微调 vs 不微调”的对比只差在适配器。", BODY))
story.append(Paragraph(
    "&lt;|im_start|&gt;system<br/>"
    "You are a helpful assistant that translates between Classical Chinese (文言文) "
    "and Vernacular Chinese (白话文). Always output only the translation result "
    "without any extra explanation.&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;user<br/>翻译成文言文<br/>孙休、张承修行志向，都素来行善。&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;assistant<br/>", CODE))

story.append(Paragraph("2.2 Few-Shot（In-Context Learning）", H2))
story.append(Paragraph(
    "示例数量与筛选策略：k = 3。从训练集中筛选时依次满足三个条件——"
    "(1) 按指令方向分组，保证示例<b>同时覆盖白话→文言与文言→白话</b>，避免方向偏置；"
    "(2) 只保留译文长度 ≤ 40 字的样本，控制 prompt 长度、避免挤占上下文；"
    "(3) 固定随机种子 42 打乱后按方向交替抽取。最终选出的 3 条示例：", BODY))
story.append(table([
    ["#", "指令方向", "示例输入（真实训练样本）", "示例译文"],
] + DEMO_ROWS, [1.0 * cm, 2.5 * cm, 8.4 * cm, 4.9 * cm]))
story.append(Spacer(1, 0.2 * cm))
story.append(Paragraph(
    "完整模板为：system 段（同 zero-shot）+ k 组 (user, assistant) 示例对 + 目标 user，"
    "末尾进入 assistant：", BODY))
story.append(Paragraph(
    "&lt;|im_start|&gt;system<br/>…（同上）…&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;user<br/>{示例1 指令}&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;assistant<br/>{示例1 译文}&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;user<br/>{示例2 指令}&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;assistant<br/>{示例2 译文}&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;user<br/>{示例3 指令}&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;assistant<br/>{示例3 译文}&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;user<br/>{待翻译输入}&lt;|im_end|&gt;<br/>"
    "&lt;|im_start|&gt;assistant<br/>", CODE))

cmp_tbl = table([
    ["方案", "训练", "Overall PPL", "Average PPL", "Median PPL", "平均输出长度"],
    ["基座 + zero-shot", "无", "50.8275", "1524.16", "62.85", "228 字（未收敛）"],
    ["基座 + few-shot (k=3)", "无", "35.1279", "1207.50", "34.71", "226 字（未收敛）"],
    ["Qwen3-4B + LoRA", "2 epochs", "<b>2.3749</b>", "<b>3.2009</b>", "<b>2.04</b>", "<b>28 字</b>"],
], [4.4 * cm, 2.1 * cm, 2.6 * cm, 2.6 * cm, 2.5 * cm, 3.6 * cm])
story.append(KeepTogether([Paragraph("2.3 三方案对比", H2), cmp_tbl]))
story.append(Spacer(1, 0.25 * cm))
story.append(picture("fig3_strategy_bar.png", width=14.6, ratio=0.515))
story.append(Paragraph("图 4　三种方案在 public_test 上的整体困惑度（对数纵轴）", CAP))
story.append(picture("fig4_ppl_dist.png", width=15.2, ratio=0.5))
story.append(Paragraph("图 5　逐句困惑度分布：微调后方差大幅收窄", CAP))

story.append(Paragraph("2.4 输出实例对比", H2))
SAMPLE_ROWS = [["输入", "zero-shot 输出（截断）", "few-shot 输出（截断）", "LoRA 输出"]]
if test and zero_out and few_out and lora_out:
    picks = [i for i in range(min(3, len(test), len(zero_out), len(few_out), len(lora_out)))]
    for i in picks:
        first, src = split_ins(test[i]["instruction"])
        SAMPLE_ROWS.append([
            f"<font size=7.5 color='#8a97a6'>{dir_label(first)}</font><br/>{src}",
            clip(zero_out[i]["output"], 56),
            clip(few_out[i]["output"], 56),
            lora_out[i]["output"],
        ])
story.append(table(SAMPLE_ROWS, [4.5 * cm, 4.4 * cm, 4.4 * cm, 3.9 * cm]))
story.append(Spacer(1, 0.2 * cm))
story.append(Paragraph(
    "注：基座模型在 40/40 条抽样中均进入 “think” 式思维链，平均输出 228 字且未给出最终译文；"
    "以上仅截取开头片段，已按输出规范去除特殊 token。", CAP))

story.append(Paragraph("2.5 分析与结论", H2))
for txt in [
    "<b>PPL</b>：few-shot 相对 zero-shot 有一定改善（50.83 → 35.13，约 1.45 倍），"
    "说明示例确实提供了“输出应该长什么样”的分布先验；但提升幅度远小于微调（21.4 倍）。",
    "<b>格式对齐</b>：两种 in-context 方案都无法抑制基座模型的自言自语（思维链），"
    "在限定生成长度内给不出干净译文——这正是监督微调要解决的核心问题。",
    "<b>边际效应</b>：few-shot 的收益受示例长度与数量限制，继续增加 k 会挤占上下文且推理变慢，"
    "收益远不及直接微调。",
    "<b>结论</b>：在“格式严格、输出极短”的翻译任务上，LoRA 微调在质量、稳定性与推理成本上全面优于 in-context 方案。",
]:
    story.append(Paragraph("• " + txt, BUL))
story.append(PageBreak())

# ================================================================== Q3
story.append(Paragraph("Q3 · Bonus：Llama3-Taiwan-8B 对比实验", H1))
if q3:
    story.append(Paragraph(
        "在与 Q1 完全相同的数据与评测流程下，对在繁体中文语料上继续预训练的 "
        "<b>Llama-3-Taiwan-8B-Instruct</b> 做 LoRA 微调，考察“中文原生预训练基座”"
        "是否在文言文这一更古雅的语体上更具优势。", BODY))
    story.append(table([
        ["配置项", "Qwen3-4B（Q1）", "Llama3-Taiwan-8B（Q3）"],
        ["基座参数量", "4B", "8B"],
        ["量化 / 精度", "4-bit NF4 + LoRA(bf16)", q3.get("quant", "4-bit NF4 + LoRA(bf16)")],
        ["LoRA rank / alpha", "8 / 16", q3.get("lora", "8 / 16")],
        ["训练数据", "10000 条", q3.get("data", "10000 条")],
        ["训练步数 / epochs", "1250 / 2", q3.get("steps", "-")],
        ["batch / 梯度累积", "2 / 8", q3.get("bs", "-")],
        ["公开测试 Overall PPL", "2.3749", f'<b>{q3["overall_ppl"]}</b>'],
    ], [4.6 * cm, 5.6 * cm, 7.0 * cm]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(picture("fig6_q3_compare.png", width=11.4, ratio=0.62))
    story.append(Paragraph("图 6　两模型 LoRA 微调后的 public_test PPL 对比", CAP))
    q3out = load("q3_output.json") or []
    if q3out and lora_out:
        lmap = {x["id"]: x.get("output", "") for x in lora_out}
        rows = [["原文 / 指令", "Qwen3-4B + LoRA", "Llama3-Taiwan-8B + LoRA"]]
        for x in q3out[:3]:
            s = next((t for t in test if t.get("id") == x.get("id")), None)
            if not s:
                continue
            first, src = split_ins(s.get("instruction", ""))
            rows.append([
                f"<font size='7.5' color='#8a97a6'>{dir_label(first)}</font><br/>{src}",
                clip(lmap.get(x["id"], ""), 52),
                clip(x.get("output", ""), 52),
            ])
        if len(rows) > 1:
            story.append(Spacer(1, 0.2 * cm))
            story.append(table(rows, [5.2 * cm, 5.6 * cm, 5.6 * cm]))
            story.append(Spacer(1, 0.15 * cm))
            story.append(Paragraph(
                "表：两模型在同一批 public_test 样本上的真实输出（id 对齐，已去除特殊 token）。", CAP))
    story.append(Paragraph(q3.get("note", ""), BODY))
else:
    story.append(Paragraph(
        "本项为可选加分题。受实验环境限制（8GB 显存笔记本 GPU + 约 2.4MB/s 的模型下载带宽），"
        "Llama3-Taiwan-8B（约 16GB 权重）的下载与训练无法在本次实验周期内完成，"
        "因此仅给出完整实验配置与预期分析，结果留待补充。", BODY))
    story.append(table([
        ["配置项", "Qwen3-4B（Q1，已完成）", "Llama3-Taiwan-8B（Q3，计划）"],
        ["基座", "Qwen/Qwen3-4B（4B）", "yentinglin/Llama-3-Taiwan-8B-Instruct（8B）"],
        ["量化 / 微调", "4-bit NF4 + LoRA", "4-bit NF4 + LoRA（同配置）"],
        ["LoRA rank / alpha", "8 / 16", "8 / 16"],
        ["训练数据", "train.json（10000 条）", "同一 train.json"],
        ["batch / 梯度累积", "2 / 8", "1 / 16（受 8GB 显存限制）"],
        ["epochs / 步数", "2 / 1250", "1 / 625"],
        ["max_seq_length", "512", "512 + gradient checkpointing"],
        ["公开测试 PPL", "2.3749", "待补充"],
    ], [4.6 * cm, 5.6 * cm, 7.0 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        "预期分析：Llama3-Taiwan 在繁体中文上做过继续预训练，其中文词表与语感更强，"
        "理论上对文言文的虚词与典故更敏感；但其 8B 参数在 8GB 显存下只能以 batch=1 训练，"
        "同等时间内的有效样本量更少，且 Qwen3-4B 已在通用中文语料上具备很强的古文能力。"
        "综合显存与时间成本，Qwen3-4B + QLoRA 在本作业的硬件条件下是更优的工程选择。", BODY))

# ================================================================== 工程复现
story.append(Paragraph("4 · 工程实现与复现", H1))
story.append(Paragraph("4.1 目录结构", H2))
story.append(Paragraph(
    "r11000000/<br/>"
    "├── adapter_checkpoint/ &nbsp;&nbsp;# LoRA 权重（adapter_config.json + adapter_model.safetensors）<br/>"
    "├── code/script/train.py &nbsp;&nbsp;# QLoRA 训练<br/>"
    "├── code/script/inference.py &nbsp;&nbsp;# 推理（输出 id + 干净 output）<br/>"
    "├── code/script/baseline.py &nbsp;&nbsp;# Q2：zero-shot / few-shot 实验<br/>"
    "├── code/script/learning_curve.py &nbsp;&nbsp;# 各 checkpoint PPL<br/>"
    "├── code/script/make_figures.py &nbsp;&nbsp;# 报告图表<br/>"
    "├── code/script/q3_train.py &nbsp;&nbsp;# Q3：Llama3-Taiwan-8B QLoRA<br/>"
    "├── code/script/q3_eval.py &nbsp;&nbsp;# Q3：PPL 评测 + 生成<br/>"
    "├── data/ &nbsp;&nbsp;# train / public_test / private_test<br/>"
    "├── download.sh / download.bat &nbsp;&nbsp;# 下载 LoRA 权重<br/>"
    "├── run.sh / run.bat &nbsp;&nbsp;# 推理入口<br/>"
    "├── train.sh / train.bat &nbsp;&nbsp;# 训练入口<br/>"
    "├── ppl.py &nbsp;&nbsp;# Perplexity 评测<br/>"
    "├── utils.py &nbsp;&nbsp;# get_prompt / get_bnb_config<br/>"
    "└── report.pdf", CODE))

story.append(Paragraph("4.2 运行方式", H2))
story.append(Paragraph(
    "bash ./download.sh &nbsp;&nbsp;# 下载 adapter_checkpoint<br/>"
    "bash ./run.sh &lt;model_path&gt; &lt;adapter_path&gt; &lt;input_json&gt; &lt;output_json&gt;<br/>"
    "python ppl.py --model_name_or_path &lt;model_path&gt; --adapter_path &lt;adapter_path&gt; \\<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;--test_file data/public_test.json --output ppl_result.json", CODE))
story.append(Paragraph(
    "run.sh 仅依赖固定 4 个入参；输出 JSON 只保留 id 与 output，"
    "生成后统一移除 &lt;|im_end|&gt;、&lt;s&gt;、&lt;/s&gt; 等特殊 token，确保可直接参与评测。", BODY))

story.append(Paragraph("4.3 实验环境与依赖", H2))
story.append(table([
    ["组件", "作业建议版本", "本实验实际版本", "说明"],
    ["Python", "—", "3.12.3", "虚拟环境"],
    ["PyTorch", "2.4.1", "2.13.0 + cu126", "CUDA 12.6"],
    ["transformers", "≥4.51.0", "5.22.1", "API 有变化，训练改用原生 Trainer"],
    ["bitsandbytes", "0.44.1", "0.50.2", "4-bit NF4 量化"],
    ["peft", "0.13.0", "0.21.2", "LoRA 注入"],
    ["datasets / trl", "—", "5.1.0 / 1.17.1", "数据与训练辅助"],
    ["gdown", "—", "已安装", "下载权重"],
    ["GPU", "—", "RTX 4060 Laptop 8GB", "单卡 QLoRA 可行"],
], [3.2 * cm, 3.2 * cm, 4.6 * cm, 6.2 * cm]))
story.append(Spacer(1, 0.15 * cm))
story.append(Paragraph(
    "requirements.txt 按作业要求固定 torch==2.4.1、transformers&gt;=4.51.0、"
    "bitsandbytes==0.44.1、peft==0.13.0、gdown；上表同时记录本机实际版本，"
    "两者 API 差异处已在代码中做了兼容（如 warmup_steps 替代 warmup_ratio、"
    "以原生 Trainer 替代 SFTTrainer）。", BODY))

story.append(Paragraph("4.4 结论", H2))
story.append(Paragraph(
    "在单张 8GB 消费级 GPU 上，4-bit QLoRA 仅用 0.41% 的可训练参数、约 3.7 小时训练，"
    "即把 Qwen3-4B 在文言—白话翻译任务上的困惑度从 50.83 降到 2.37；"
    "与 zero-shot（50.83）、few-shot（35.13）相比，微调方案在译文质量、输出格式与推理成本上均占优。"
    "实验同时表明：当任务要求“严格格式 + 极短输出”时，监督微调带来的收益远大于上下文示例。", BODY))


# ================================================================== 页眉页脚
def decorate(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFillColor(NAVY)
        canvas.rect(0, A4[1] - 0.55 * cm, A4[0], 0.55 * cm, stroke=0, fill=1)
        canvas.setFont("YH", 7.6)
        canvas.setFillColor(colors.white)
        canvas.drawString(2.0 * cm, A4[1] - 0.38 * cm, "ADL Homework 2/3 · 文言文与白话文 LoRA 微调")
        canvas.drawRightString(A4[0] - 2.0 * cm, A4[1] - 0.38 * cm, "r11000000")
    canvas.setStrokeColor(LINE)
    canvas.line(2.0 * cm, 1.45 * cm, A4[0] - 2.0 * cm, 1.45 * cm)
    canvas.setFont("YH", 8)
    canvas.setFillColor(GRAY)
    canvas.drawRightString(A4[0] - 2.0 * cm, 1.05 * cm, str(doc.page))
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                      topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                      title="ADL Homework 2/3 Report", author="r11000000")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height - 0.5 * cm, id="f")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=decorate)])
doc.build(story)
print("written:", OUT, round(os.path.getsize(OUT) / 1024, 1), "KB")
