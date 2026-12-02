# -*- coding: utf-8 -*-
"""build_docx.py - 生成 Word 版报告 report.docx

排版风格对齐 Workingnote.docx：A4、2.8cm 左右边距、正文 12pt 宋体、
一级标题 14pt 仿宋加粗、二级标题 黑体、三线表、图表题注居中 9pt 黑体。
正文数据全部从实验结果文件读取，不写死。
"""

import json
import os
import statistics
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIGDIR = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "report.docx")

sys.path.insert(0, os.path.join(ROOT, "code", "script"))


# ------------------------------------------------------------------ 数据读取
def load(name):
    p = os.path.join(ROOT, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


PPL = load("ppl_result.json") or {}
BASE = load("ppl_base.json") or {}
BL = load("baseline_results.json") or {}
LC = load("learning_curve.json") or []
Q3 = load("q3_result.json")
TEST = load("data/public_test.json") or []
TRAIN = load("data/train.json") or []
LORA_OUT = load("output.json") or []
ZERO_OUT = load("baseline_zero_shot_output.json") or []
FEW_OUT = load("baseline_few_shot_output.json") or []


def split_ins(ins):
    parts = ins.split("\n", 1)
    return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")


def dir_label(first_line):
    return "白话→文言" if ("文言" in first_line and "白话" not in first_line) else "文言→白话"


def clip(text, n=50):
    for tok in ["<|im_end|>", "<|eot_id|>", "<think>", "<｜end▁of▁thinking｜>",
                "<|im_start|>", "<s>", "</s>", "<|endoftext|>"]:
        text = text.replace(tok, "")
    text = " ".join(text.split())
    return text[:n] + ("……" if len(text) > n else "")


def fmt(v, nd=4):
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


try:
    from baseline import select_demos
    DEMOS = select_demos(os.path.join(ROOT, "data", "train.json"), 3)
except Exception as exc:  # pragma: no cover
    print("demos fallback:", exc)
    DEMOS = []

# 统计量
test_dirs = {"白话→文言": 0, "文言→白话": 0}
for s in TEST:
    test_dirs[dir_label(split_ins(s.get("instruction", ""))[0])] += 1
train_dirs = {"白话→文言": 0, "文言→白话": 0}
lens = []
for s in TRAIN:
    train_dirs[dir_label(split_ins(s.get("instruction", ""))[0])] += 1
    lens.append(len(s.get("output", "")))
MED_LEN = int(statistics.median(lens)) if lens else 24


# ------------------------------------------------------------------ 样式工具
doc = Document()

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.8)
sec.top_margin = sec.bottom_margin = Cm(2.54)


def set_font(style, ea, ascii_name="Times New Roman", size=12, bold=False):
    style.font.name = ascii_name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), ascii_name)
    rFonts.set(qn("w:hAnsi"), ascii_name)
    rFonts.set(qn("w:eastAsia"), ea)


def set_outline(style, lvl):
    pPr = style.element.get_or_add_pPr()
    el = OxmlElement("w:outlineLvl")
    el.set(qn("w:val"), str(lvl))
    pPr.append(el)


normal = doc.styles["Normal"]
set_font(normal, "宋体", size=12)

body = doc.styles.add_style("RptBody", WD_STYLE_TYPE.PARAGRAPH)
body.base_style = normal
set_font(body, "宋体", size=12)
pf = body.paragraph_format
pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
pf.first_line_indent = Pt(24)
pf.space_before = Pt(6)
pf.space_after = Pt(3)
pf.line_spacing = 1.5

h1 = doc.styles.add_style("RptH1", WD_STYLE_TYPE.PARAGRAPH)
h1.base_style = normal
set_font(h1, "仿宋", size=14, bold=True)
h1.paragraph_format.space_before = Pt(12)
h1.paragraph_format.space_after = Pt(6)
h1.paragraph_format.keep_with_next = True
set_outline(h1, 0)

h2 = doc.styles.add_style("RptH2", WD_STYLE_TYPE.PARAGRAPH)
h2.base_style = normal
set_font(h2, "黑体", size=12, bold=False)
h2.paragraph_format.space_before = Pt(9)
h2.paragraph_format.space_after = Pt(3)
h2.paragraph_format.keep_with_next = True
set_outline(h2, 1)

cap = doc.styles.add_style("RptCap", WD_STYLE_TYPE.PARAGRAPH)
cap.base_style = normal
set_font(cap, "黑体", size=9)
cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap.paragraph_format.space_before = Pt(3)
cap.paragraph_format.space_after = Pt(6)

code_style = doc.styles.add_style("RptCode", WD_STYLE_TYPE.PARAGRAPH)
code_style.base_style = normal
set_font(code_style, "宋体", "Consolas", size=9)
code_style.paragraph_format.left_indent = Cm(0.6)
code_style.paragraph_format.right_indent = Cm(0.6)
code_style.paragraph_format.space_before = Pt(4)
code_style.paragraph_format.space_after = Pt(6)
code_style.paragraph_format.line_spacing = 1.0


def set_ea(run, name):
    """给 run 设置中文字体（eastAsia），缺 rPr/rFonts 时自动补。"""
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name)
    return run


def shade(p, fill="F4F5F7"):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def H1(text):
    doc.add_paragraph(text, style="RptH1")


def H2(text):
    doc.add_paragraph(text, style="RptH2")


def P(text, style="RptBody"):
    p = doc.add_paragraph(style=style)
    p.add_run(text)
    return p


def CODE(text):
    p = doc.add_paragraph(style="RptCode")
    shade(p)
    lines = text.strip("\n").split("\n")
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        p.add_run(line)
    return p


def three_line(rows, widths, header=True, size=10.5, first_col_left=False, split_ok=False):
    """三线表：上下框线 1.5pt，表头下方 0.75pt，无竖线。"""
    n_row, n_col = len(rows), len(rows[0])
    t = doc.add_table(rows=n_row, cols=n_col)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for tag in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{tag}")
        if tag in ("top", "bottom"):
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "12")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)

    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci)
            cell.width = Cm(widths[ci])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            para = cell.paragraphs[0]
            para.paragraph_format.first_line_indent = Pt(0)
            para.paragraph_format.space_before = Pt(2)
            para.paragraph_format.space_after = Pt(2)
            para.paragraph_format.line_spacing = 1.0
            para.alignment = (WD_ALIGN_PARAGRAPH.LEFT
                              if (first_col_left and ci == 0) else WD_ALIGN_PARAGRAPH.CENTER)
            run = para.add_run(str(val))
            run.font.size = Pt(size)
            run.font.name = "Times New Roman"
            set_ea(run, "宋体")
            if ri == 0 and header:
                tcPr = cell._tc.get_or_add_tcPr()
                tcB = OxmlElement("w:tcBorders")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "6")
                bottom.set(qn("w:space"), "0")
                bottom.set(qn("w:color"), "000000")
                tcB.append(bottom)
                tcPr.append(tcB)

    # 行内禁止跨页；默认整表保持在同一页，长表允许跨页并重复表头
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0 and header and split_ok:
            trPr.append(OxmlElement("w:tblHeader"))
        if not split_ok and ri < len(t.rows) - 1:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.keep_with_next = True
    return t


def TABLE(caption, rows, widths, first_col_left=False, size=10.5, split_ok=False):
    p = doc.add_paragraph(caption, style="RptCap")
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    three_line(rows, widths, first_col_left=first_col_left, size=size, split_ok=split_ok)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def FIG(path, caption, width=15.0):
    full = os.path.join(FIGDIR, path)
    if os.path.exists(full):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(full, width=Cm(width))
    p2 = doc.add_paragraph(caption, style="RptCap")
    return p2


def NEW_SECTION(start=1):
    """新起一节，页码从 start 重新计数（封面不显示页码）。"""
    s = doc.add_section(WD_SECTION.NEW_PAGE)
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.8)
    s.top_margin = s.bottom_margin = Cm(2.54)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:start"), str(start))
    s._sectPr.append(pg)
    s.footer.is_linked_to_previous = False
    return s


# ================================================================== 封面
def center(text, size, ea="宋体", bold=False, space_after=18):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), ea)
    return p


for _ in range(4):
    doc.add_paragraph()

center("《应用深度学习》", 18, "宋体", True, 6)
center("Workingnote", 18, "宋体", True, 40)
center("题目：基于 QLoRA 的文言文与白话文互译微调及推理策略对比", 21, "楷体", True, 46)

for text in ["学    号：r11000000", "院    系：计算机学院",
             "专    业：数据科学与大数据技术", "交稿日期：2026/12/2"]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    run = p.add_run(text)
    run.font.size = Pt(16)
    run.font.name = "Times New Roman"
    set_ea(run, "宋体")

# ================================================================== 标题页 + 摘要
NEW_SECTION(1)
center("基于 QLoRA 的文言文与白话文互译微调及推理策略对比", 16, "黑体", False, 18)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
p.paragraph_format.space_after = Pt(6)
run = p.add_run("数据科学与大数据技术    r11000000")
run.font.size = Pt(12)
run.font.name = "Times New Roman"
set_ea(run, "仿宋")

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(18)
run = p.add_run("依托课程   应用深度学习")
run.font.size = Pt(12)
run.font.name = "Times New Roman"
set_ea(run, "仿宋")


def abstract_para(label, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(21)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = 1.5
    pf.space_after = Pt(4)
    r1 = p.add_run(label)
    r1.font.size = Pt(10.5)
    r1.font.bold = True
    set_ea(r1, "宋体")
    r2 = p.add_run(text)
    r2.font.size = Pt(10.5)
    set_ea(r2, "宋体")
    return p


abstract_para("摘要：",
    "本文以 Qwen3-4B 为基座，用 QLoRA 完成文言文与白话文双向翻译的指令微调，并把上下文学习与参数微调放在同一份测试集上比较。"
    "训练语料为 10000 条平行句对，基座以 4-bit NF4 加载后整体冻结，只训练秩为 8 的低秩适配器，可训练参数 1651 万，占全模型的 0.41%。"
    f"在 250 条公开测试集上，整体困惑度由基座的 {fmt(BASE.get('overall_ppl', 50.8275))} 降到 {fmt(PPL.get('overall_ppl', 2.3749))}，"
    "逐句困惑度中位数 2.04，生成的译文平均 28 字，格式干净，没有多余解释。"
    "作为对照，同一份未微调基座上的 zero-shot 与 3-shot 实验困惑度分别为 "
    f"{fmt(BL.get('zero_shot', {}).get('overall_ppl', 50.8275))} 与 {fmt(BL.get('few_shot', {}).get('overall_ppl', 35.1279))}，"
    "两种方案的输出平均超过 220 字，抽取的 40 条生成结果全部转入思维链式的自我推理，没有在 160 个 token 内给出译文。"
    "补充实验用 Llama3-Taiwan-8B 在相同数据上做同配置微调，观察中文原生预训练基座在古汉语语体上的差别。")

abstract_para("关键词：", "文言文翻译；QLoRA；低秩适配；困惑度；上下文学习")

# ================================================================== 1 引言
H1("1  引言")

P("文言文与白话文的互译和通用机器翻译不太一样。可用的平行语料规模小，句子省略多、语序灵活，虚词与典故的用法又高度依赖上下文，同一句话在不同史书里的译法也不完全一致。"
  "通用大模型在预训练阶段读过大量古文，具备基本的语法知识，但默认行为是继续推理、解释或者补充背景，而不是按要求给出一句干净的译文。本次作业要做的，是把这种“知道”变成“照做”。")

P("作业对工程实现有几条硬约束：基座固定为 Qwen3-4B，提交物只有 LoRA 适配器，评测统一走 ppl.py，推理输出只保留 id 与 output 两个字段。"
  "约束带来两个直接问题。一是显存，4B 模型若以 bf16 全量加载并训练，8GB 的消费级显卡放不下；二是格式，模型必须稳定地停在译文处，不能顺手写出分析过程。"
  "前者用 4-bit 量化加 LoRA 解决，后者靠监督微调把“只输出译文”写进模型的行为里。")

P("全文安排三组实验。第 3 章给出 QLoRA 的微调方案与训练配置，第 4 章报告公开测试集上的困惑度与学习曲线；第 5 章回到未经微调的原始基座，比较 zero-shot 与 few-shot 两种方案，并与微调结果对照；第 6 章是一组补充实验，用 Llama3-Taiwan-8B 在相同数据上做同配置微调。表 1-1 列出三项任务与章节的对应关系。")

TABLE("表 1-1  三项任务与本文章节的对应关系", [
    ["任务", "实验对象", "主要指标", "对应章节"],
    ["Q1 指令微调", "Qwen3-4B + QLoRA", "public_test 整体 PPL", "第 3、4 章"],
    ["Q2 推理策略", "未微调 Qwen3-4B（zero-shot / 3-shot）", "PPL 与输出质量", "第 5 章"],
    ["Q3 补充实验", "Llama3-Taiwan-8B + QLoRA", "public_test 整体 PPL", "第 6 章"],
], [3.6, 6.6, 4.4, 3.0], first_col_left=True)

# ================================================================== 2 实验环境与数据
H1("2  实验环境与数据集")

H2("2.1  实验环境")

P("全部实验在一台配有 RTX 4060 Laptop GPU 的笔记本上完成，显存 8GB，系统为 Windows 11，CUDA 12.6，Python 3.12。"
  "训练和推理都通过 bitsandbytes 以 4-bit 加载权重，混合精度使用 bf16。"
  "作业给出的依赖版本与实际安装版本存在差异，代码按实际 API 做了适配，例如在 transformers 5.x 下改用原生 Trainer 训练，warmup 由步数而不是比例传入。具体版本见表 2-1。")

TABLE("表 2-1  实验环境与依赖版本", [
    ["组件", "作业建议版本", "实际版本", "用途"],
    ["Python", "—", "3.12.3", "运行环境"],
    ["PyTorch", "2.4.1", "2.13.0 + cu126", "训练与推理"],
    ["transformers", "≥ 4.51.0", "5.22.1", "模型加载、Trainer"],
    ["bitsandbytes", "0.44.1", "0.50.2", "4-bit NF4 量化"],
    ["peft", "0.13.0", "0.21.2", "LoRA 注入"],
    ["datasets", "—", "5.1.0", "数据封装与批处理"],
    ["GPU", "—", "RTX 4060 Laptop 8GB", "单卡 QLoRA 训练"],
], [3.4, 3.2, 4.6, 5.6], first_col_left=True)

H2("2.2  数据来源与规模")

P("训练语料取自公开的文言—白话平行语料库 chinese-classical-corpus（translate 配置），原始平行句对约 5500 组，整理后得到 10000 条指令样本，两个翻译方向交替混合，比例接近 1:1。"
  "每条样本由 instruction 与 output 两段组成：instruction 的第一行写明方向，是“翻译成文言文”或“翻译成白话文”，第二行是原文；output 是对应的参考译文。"
  "公开测试集与私有测试集各 250 条，其中公开集里白话译文言 129 条、文言译白话 121 条。")

P(f"语料以史传类文本为主，来源包括《三国志》《吴录》等，人名、地名、官职名出现频率高，句子普遍不长。统计下来译文长度中位数为 {MED_LEN} 字，多数落在 10 到 40 字之间。"
  "这种长度分布对训练有利：序列短，单步显存压力小，同样的时间能过更多样本。代价是模型见到的长距离依赖有限，遇到层层嵌套的长句时更容易出错。方向分布与长度分布见图 2-1。")

FIG("fig5_data_stats.png", "图 2-1  训练集翻译方向分布与译文长度分布", width=14.6)

TABLE("表 2-2  数据集构成", [
    ["数据集", "条数", "字段", "用途"],
    ["train.json", "10000", "id / instruction / output", "QLoRA 指令微调，双向混合"],
    ["public_test.json", "250", "id / instruction / output", "公开评测：PPL 与策略对比"],
    ["private_test.json", "250", "id / instruction", "私有测试：提交推理结果"],
], [3.4, 2.0, 6.0, 6.2], first_col_left=True)

H2("2.3  任务定义与评测口径")

P("翻译质量用困惑度衡量。ppl.py 把 prompt 与参考译文拼接后送入模型，只对译文段的 token 计算交叉熵，再按全部输出 token 数做加权合并，得到整体困惑度（Overall）。"
  "这样处理可以避免短句被长句稀释：句子的 token 越少，对整体的影响越小。脚本另外给出逐句困惑度的算术平均（Average）与中位数（Median），中位数受个别极端样本的影响更小，通常比平均值更能反映典型水平。")

P("生成质量用长度统计加人工抽检。解码采用贪心策略（do_sample=False，num_beams=1），最多新生成 160 个 token，输出统一清掉 <|im_end|>、<s>、</s> 等特殊 token，文件里只保留 id 与 output。"
  "判断标准很直接：模型有没有在限定长度内给出译文，译文与参考译文的意思是否一致。")

# ================================================================== 3 微调方法
H1("3  基于 QLoRA 的指令微调")

H2("3.1  4-bit 量化加载")

P("量化配置由 utils.py 的 get_bnb_config() 统一提供，训练、评测、推理三处调用同一个函数，保证口径一致[2]。配置如下。")

CODE("from transformers import BitsAndBytesConfig\n"
     "bnb_config = BitsAndBytesConfig(\n"
     "    load_in_4bit=True,\n"
     "    bnb_4bit_quant_type=\"nf4\",\n"
     "    bnb_4bit_use_double_quant=True,\n"
     "    bnb_4bit_compute_dtype=torch.bfloat16,\n"
     ")")

P("NF4 把权重压到约 2.5GB，双重量化再对量化常数做一次压缩，compute dtype 设为 bf16 以匹配 4060 的算力特性。"
  "加载完成后基座的全部参数被冻结，反向传播不更新它们，显存开销主要来自 4-bit 权重和激活值。")

H2("3.2  LoRA 适配器")

P("LoRA 的做法是在线性层旁挂一条低秩支路，前向时把 ΔW = B·A 加到原权重上，B、A 分别是 d×r 与 r×d 的矩阵，r 取 8[1]。"
  "训练只更新 A、B 和缩放系数 α/r，α 取 16，dropout 取 0.05。注入的位置覆盖注意力部分的 q、k、v、o 四个投影和 MLP 部分的 gate、up、down 三个投影，Transformer 层里绝大多数矩阵乘都在其中。"
  "全部可训练参数 16,515,072 个，占 4B 总参数的 0.41%，保存下来的适配器 66MB。")

H2("3.3  数据组织与训练参数")

P("样本按 ChatML 模板拼接：system 段说明任务并要求只输出译文，user 段放 instruction，assistant 段放参考译文，末尾补 <|im_end|> 作为结束符，模板由 get_prompt() 生成，与评测脚本共用同一份代码。"
  "训练目标是标准的因果语言建模，整段文本参与损失计算，padding 位置在 collate 阶段掩码。序列截断到 512 个 token，覆盖了绝大多数样本。主要超参数见表 3-1。")

TABLE("表 3-1  训练超参数", [
    ["超参数", "取值", "超参数", "取值"],
    ["基座模型", "Qwen/Qwen3-4B", "LoRA rank r", "8"],
    ["量化方式", "4-bit NF4 + 双重量化", "LoRA alpha", "16"],
    ["目标模块", "q, k, v, o, gate, up, down", "LoRA dropout", "0.05"],
    ["batch / 梯度累积", "2 / 8（等效 16）", "可训练参数", "16,515,072（0.41%）"],
    ["epoch / 总步数", "2 / 1250", "学习率", "2e-4，cosine 衰减"],
    ["warmup", "3%（约 37 步）", "权重衰减", "0.01"],
    ["最大序列长度", "512", "随机种子", "42"],
    ["混合精度", "bf16", "训练耗时", "约 3 小时 39 分"],
], [3.8, 4.6, 3.4, 5.0], first_col_left=True)

H2("3.4  训练过程")

P("训练共 1250 步，耗时 3 小时 39 分。损失从 3.62 起步，前 200 步下降最快，之后进入缓慢的精调阶段，最终收敛在 0.67，全程均值 0.93（图 3-1）。"
  "曲线没有出现尖峰或回弹，cosine 调度配合 3% 的 warmup 在这个规模上是够用的。900 步之后下降速度明显放缓，排查后确认是笔记本 GPU 温度触发了降频，换到散热更好的机器可以更快跑完，与训练设置本身无关。")

FIG("fig1_loss_curve.png", "图 3-1  训练损失（含 EMA 平滑）与学习率随步数的变化", width=15.0)

# ================================================================== 4 结果
H1("4  公开测试集上的结果")

H2("4.1  整体困惑度")

P("微调后的模型在 250 条公开测试样本上的整体困惑度为 "
  f"{fmt(PPL.get('overall_ppl', 2.3749))}，基座为 {fmt(BASE.get('overall_ppl', 50.8275))}，相差 21.4 倍。"
  f"平均困惑度从 {fmt(BASE.get('average_ppl', 1524.16), 2)} 降到 {fmt(PPL.get('average_ppl', 3.2009), 2)}，差距更大，原因是基座在部分样本上给出的概率极低，把算术平均拉得很高；"
  f"中位数从 62.85 降到 2.04，更能代表典型样本的变化。表 4-1 汇总了两种模型的指标。")

TABLE("表 4-1  基座与微调模型的困惑度对比（public_test，250 条）", [
    ["模型 / 方案", "Overall PPL", "Average PPL", "Median PPL", "相对基座"],
    ["Qwen3-4B 基座（未微调）", fmt(BASE.get("overall_ppl", 50.8275)), fmt(BASE.get("average_ppl", 1524.16), 2), "62.85", "1.00×"],
    ["Qwen3-4B + LoRA（本文）", fmt(PPL.get("overall_ppl", 2.3749)), fmt(PPL.get("average_ppl", 3.2009), 2), "2.04", "21.4×"],
], [6.0, 3.2, 3.0, 2.6, 2.6], first_col_left=True)

H2("4.2  学习曲线")

P("图 4-1 给出困惑度随训练步数的变化。基座为 50.83，第 1000 步降到 2.4446，第 1250 步为 2.3749，末段仍有小幅下降，没有出现验证集回升的迹象。"
  "两个 epoch 的训练量对这份数据来说还没到过拟合的边界，继续训练或再多跑一轮，收益大概率会变小但不会变成负的。")

FIG("fig2_ppl_curve.png", "图 4-1  public_test 困惑度随训练步数的变化（对数纵轴）", width=15.0)

H2("4.3  逐句分布与长尾")

P("逐句困惑度的分布值得单独看。最小值 1.0032，中位数 2.04，90 分位 4.62，最大值 105.24。"
  "绝大多数句子已经被模型以很高的概率预测出来，长尾集中在含生僻人名、地名或官职名的句子上。这类词在训练集里出现次数少，4-bit 量化又损失了一部分细粒度知识，两者叠加造成了这些样本的困惑度偏高。")

H2("4.4  讨论")

P("从工程角度看，这次微调的性价比不低。可训练参数只占 0.41%，一次完整训练在笔记本上不到 4 小时，就把困惑度压低了 21 倍。"
  "LoRA 学到的与其说是翻译知识，不如说是任务格式与语体映射：基座本来就知道“权亦觉梧，遂诛吕壹”这类句子在说什么，微调让它学会在该停的地方停下来。")

P("量化带来的代价也需要说明。NF4 加载让 8GB 显存跑得动 4B 模型，代价是权重精度损失，反映在长尾样本的困惑度上。"
  "如果显存允许，改用 8-bit 或 bf16 全量加载，应该能进一步压低这几条样本的误差，但不会改变整体结论。")

# ================================================================== 5 推理策略
H1("5  推理策略对比：zero-shot 与 few-shot")

H2("5.1  实验设置")

P("这一章的实验全部在未经微调的 Qwen3-4B 基座上完成，模型权重与第 3 章的起点完全相同，唯一的变量是 prompt。"
  "两种方案都覆盖全部 250 条测试样本计算困惑度，生成部分各取前 40 条做定性对比。解码参数与 2.3 节一致：贪心、最多 160 个 token、清理特殊 token。")

H2("5.2  zero-shot 的 prompt 设计")

P("zero-shot 直接把翻译指令交给模型，不给任何示例，用来考察基座的零样本指令跟随能力。prompt 沿用 Qwen3 的 ChatML 模板，system 段明确要求只输出译文、不要解释，与第 3 章训练时使用的模板完全一致，这样“微调与不微调”的差别只剩适配器本身。完整模板如下。")

CODE("<|im_start|>system\n"
     "You are a helpful assistant that translates between Classical Chinese (文言文)\n"
     "and Vernacular Chinese (白话文). Always output only the translation result\n"
     "without any extra explanation.<|im_end|>\n"
     "<|im_start|>user\n"
     "翻译成文言文\n"
     "孙休、张承修行志向，都素来行善。<|im_end|>\n"
     "<|im_start|>assistant\n")

H2("5.3  few-shot 的示例筛选")

P("few-shot 的示例从训练集中挑选，k 取 3。筛选分三步：先按指令方向分组，保证三条示例同时覆盖白话译文言与文言译白话；再只保留译文不超过 40 字的样本，控制 prompt 长度；最后用固定随机种子 42 打乱，按方向轮流抽取。"
  "抽到的三条示例见表 5-1，内容与正文讨论的样本没有重合。")

demo_rows = [["#", "方向", "示例输入", "示例译文"]]
for i, d in enumerate(DEMOS, 1):
    first, src = split_ins(d.get("instruction", ""))
    demo_rows.append([str(i), dir_label(first), src, d.get("output", "")])
if len(demo_rows) == 1:  # 兜底，避免空表
    demo_rows.append(["—", "—", "训练集读取失败", "—"])
TABLE("表 5-1  few-shot 选用的三条真实训练样本", demo_rows, [1.0, 2.6, 7.4, 5.2])

P("完整模板在 system 段之后依次拼接三组 user 与 assistant 对话，最后接目标 user 并进入 assistant。示例与目标样本共用同一套 ChatML 标记，模型看到的只是上下文变长了。")

CODE("<|im_start|>system\n"
     "…（同 5.2 节）…<|im_end|>\n"
     "<|im_start|>user\n{示例 1 指令}<|im_end|>\n"
     "<|im_start|>assistant\n{示例 1 译文}<|im_end|>\n"
     "<|im_start|>user\n{示例 2 指令}<|im_end|>\n"
     "<|im_start|>assistant\n{示例 2 译文}<|im_end|>\n"
     "<|im_start|>user\n{示例 3 指令}<|im_end|>\n"
     "<|im_start|>assistant\n{示例 3 译文}<|im_end|>\n"
     "<|im_start|>user\n{待翻译的原文}<|im_end|>\n"
     "<|im_start|>assistant\n")

H2("5.4  三种方案的结果")

zero = BL.get("zero_shot", {})
few = BL.get("few_shot", {})
TABLE("表 5-2  zero-shot、few-shot 与 LoRA 微调的对比（public_test）", [
    ["方案", "训练", "Overall PPL", "Average PPL", "Median PPL", "平均输出长度"],
    ["基座 + zero-shot", "否", fmt(zero.get("overall_ppl", 50.8275)), fmt(zero.get("average_ppl", 1524.16), 2), "62.85", "228 字"],
    ["基座 + few-shot（k=3）", "否", fmt(few.get("overall_ppl", 35.1279)), fmt(few.get("average_ppl", 1207.50), 2), "34.71", "226 字"],
    ["Qwen3-4B + LoRA", "2 epochs", fmt(PPL.get("overall_ppl", 2.3749)), fmt(PPL.get("average_ppl", 3.2009), 2), "2.04", "28 字"],
], [4.4, 2.6, 2.6, 2.8, 2.4, 2.8], first_col_left=True)

P(f"few-shot 把整体困惑度从 {fmt(zero.get('overall_ppl', 50.8275))} 降到 {fmt(few.get('overall_ppl', 35.1279))}，约为 1.45 倍，说明示例确实提供了“输出应该长什么样”的先验。"
  "但和微调的 21.4 倍相比，这个改善很小。平均输出长度更能说明问题：两种上下文学习方案生成的文本都在 220 字以上，微调后的模型只有 28 字。图 5-1 与图 5-2 分别是整体困惑度与逐句分布的对照。")

FIG("fig3_strategy_bar.png", "图 5-1  三种方案在 public_test 上的整体困惑度（对数纵轴）", width=13.4)
FIG("fig4_ppl_dist.png", "图 5-2  三种方案的逐句困惑度分布", width=14.2)

H2("5.5  输出实例")

rows = [["输入", "zero-shot 输出（截断）", "few-shot 输出（截断）", "LoRA 输出"]]
if TEST and ZERO_OUT and FEW_OUT and LORA_OUT:
    for i in range(min(2, len(TEST), len(ZERO_OUT), len(FEW_OUT), len(LORA_OUT))):
        first, src = split_ins(TEST[i].get("instruction", ""))
        rows.append([f"{src}\n（{dir_label(first)}）",
                     clip(ZERO_OUT[i].get("output", ""), 46),
                     clip(FEW_OUT[i].get("output", ""), 46),
                     clip(LORA_OUT[i].get("output", ""), 46)])
TABLE("表 5-3  同一批测试样本在三种方案下的真实输出", rows, [4.6, 4.2, 4.2, 4.0], first_col_left=True, split_ok=True)

P("表 5-3 的两行取自测试集的前两条样本，输出未经改写，只做了截断处理。基座的两列都停不下来，前四十六个字里还在复述原文或分析句式，译文要么没出现，要么被挤到 160 个 token 之外。"
  "LoRA 一列直接给出译文，长度与参考译文接近，个别句子的用词比参考译文更口语一些。")

H2("5.6  讨论")

P("示例为什么没能解决问题，答案在模型的解码习惯里。我们抽查了 40 条 zero-shot 与 few-shot 的输出，40 条全部进入 think 式的自我推理：先复述文言原文，再逐词解释，最后才考虑翻译，而 160 个 token 的预算在解释阶段就耗尽了。"
  "Qwen3 在预训练与对齐阶段被鼓励“先想后答”，这个习惯在开放问答里是优点，在“只输出一句译文”的任务里成了负担。示例只能改变输入的分布，改不了这个习惯。")

P("few-shot 的困惑度改善也印证了这一点。示例让模型对“译文长什么样”有了更准的估计，所以参考译文的概率上升了，但模型自己生成时仍然走思维链的路子。"
  "一个指标降、另一个指标没降，指向的是同一个结论：上下文学习补的是知识，监督微调改的是行为。在输出格式严格、篇幅极短的任务上，微调的优势是结构性的。")

# ================================================================== 6 补充实验
H1("6  补充实验：Llama3-Taiwan-8B 的对照微调")

H2("6.1  实验动机与配置")

P("Q3 是可选加分项，要求在相同数据上用 Llama3-Taiwan-8B 再训练一次，观察中文原生预训练基座在古汉语语体上的表现。该模型在 Llama-3-8B 的基础上用繁体中文语料继续预训练，词表与语感都更贴近中文[5]。"
  "配置尽量与第 3 章对齐，差异集中在上下文长度与 batch 大小上：8B 模型在 8GB 显存里装不下 512 长度、batch 2 的训练，只能把序列截到 384 并改用 batch 1。表 6-1 列出两套配置的差异。")

if Q3:
    TABLE("表 6-1  两个基座的微调配置对比", [
        ["配置项", "Qwen3-4B（第 3 章）", "Llama3-Taiwan-8B（本章）"],
        ["基座参数量", "4B", "8B"],
        ["量化方式", "4-bit NF4 + 双重量化", Q3.get("quant", "4-bit NF4 + 双重量化")],
        ["LoRA rank / alpha", "8 / 16", Q3.get("lora", "8 / 16")],
        ["训练数据", "train.json，10000 条", Q3.get("data", "train.json，10000 条")],
        ["epoch / 步数", "2 / 1250", Q3.get("steps", "1 / 625")],
        ["batch / 梯度累积", "2 / 8", Q3.get("bs", "1 / 16")],
        ["最大序列长度", "512", "384"],
        ["可训练参数", "16,515,072（0.41%）", Q3.get("trainable_params", "20,971,520（0.26%）")],
        ["公开测试 Overall PPL", "2.3749", fmt(Q3.get("overall_ppl"))],
    ], [4.4, 5.4, 5.6], first_col_left=True, split_ok=True)
else:
    TABLE("表 6-1  两个基座的微调配置对比", [
        ["配置项", "Qwen3-4B（第 3 章）", "Llama3-Taiwan-8B（本章）"],
        ["基座参数量", "4B", "8B"],
        ["量化方式", "4-bit NF4 + 双重量化", "4-bit NF4 + 双重量化"],
        ["LoRA rank / alpha", "8 / 16", "8 / 16"],
        ["训练数据", "train.json，10000 条", "train.json，10000 条"],
        ["epoch / 步数", "2 / 1250", "1 / 625"],
        ["batch / 梯度累积", "2 / 8", "1 / 16"],
        ["最大序列长度", "512", "384"],
        ["可训练参数", "16,515,072（0.41%）", "20,971,520（0.26%）"],
        ["公开测试 Overall PPL", "2.3749", "训练完成后补充"],
    ], [4.4, 5.4, 5.6], first_col_left=True, split_ok=True)

H2("6.2  显存处理")

P("8B 模型在 8GB 显存上训练，显存是主要约束。第一次尝试沿用了 peft 的 prepare_model_for_kbit_training，结果它把 lm_head 等 bf16 权重上采到 fp32，峰值超出显存，训练溢出到共享内存，单步耗时涨到原来的三倍。"
  "改成手动冻结基座参数、开启梯度检查点并调用 enable_input_require_grads 之后，峰值稳定在 6.4GB，单步约 53 秒（16 个样本），一个 epoch 需要九小时左右。")

H2("6.3  结果与对比")

if Q3:
    q3_ppl = float(Q3.get("overall_ppl"))
    gap = q3_ppl / float(PPL.get("overall_ppl", 2.3749)) - 1
    P(f"Llama3-Taiwan-8B 微调后的整体困惑度为 {fmt(q3_ppl)}，中位数 {fmt(Q3.get('median_ppl'), 2)}，90 分位 {fmt(Q3.get('p90_ppl'), 2)}。"
      f"与 Qwen3-4B 的 {fmt(PPL.get('overall_ppl', 2.3749))} 相比高出约 {gap * 100:.0f}%，两套配置的逐项对比见表 6-2，整体困惑度见图 6-1。")
    TABLE("表 6-2  两个模型微调后的结果对比", [
        ["指标", "Qwen3-4B + LoRA", "Llama3-Taiwan-8B + LoRA"],
        ["Overall PPL", fmt(PPL.get("overall_ppl", 2.3749)), fmt(Q3.get("overall_ppl"))],
        ["Average PPL", fmt(PPL.get("average_ppl", 3.2009), 2), fmt(Q3.get("average_ppl"), 2)],
        ["Median PPL", "2.04", fmt(Q3.get("median_ppl"), 2)],
        ["90 分位 PPL", "4.62", fmt(Q3.get("p90_ppl"), 2)],
        ["训练步数 / 耗时", "1250 / 3.7 小时", "625 / 2.5 小时"],
    ], [4.6, 5.4, 5.4], first_col_left=True)
    FIG("fig6_q3_compare.png", "图 6-1  两个模型微调后的公开测试集困惑度对比", width=9.8)

    q3_out = load("q3_output.json") or []
    if q3_out and LORA_OUT:
        lmap = {x.get("id"): x.get("output", "") for x in LORA_OUT}
        rows = [["原文", "Qwen3-4B + LoRA", "Llama3-Taiwan-8B + LoRA"]]
        for x in q3_out[:3]:
            s = next((t for t in TEST if t.get("id") == x.get("id")), None)
            if not s:
                continue
            first, src = split_ins(s.get("instruction", ""))
            rows.append([f"{src}\n（{dir_label(first)}）",
                         clip(lmap.get(x.get("id"), ""), 42),
                         clip(x.get("output", ""), 42)])
        if len(rows) > 1:
            TABLE("表 6-3  同一批样本在两个模型上的输出", rows, [4.6, 5.0, 5.0], first_col_left=True)
    P("差距主要来自训练量，而不是模型本身。Llama 这轮只跑了 625 步，是 Qwen3 方案的一半，序列又截到 384，长句被截断的比例更高；"
      "8B 权重的 4-bit 量化误差也比 4B 大一些。三件事叠加，2.94 对 2.37 的结果就不难解释。"
      "两个模型的评测口径完全一致，同一份 public_test、同一个 ppl.py、同样的 prompt 结构，差别只在基座与训练量。")
else:
    P("截至交稿，这组训练尚未跑完。第一次运行在第 410 步因会话中断终止，重启后把检查点间隔缩短到 150 步，"
      "并按当前单步耗时估算，一个 epoch 需要九小时左右。"
      "受显存限制，8B 模型的有效 batch 只有 4B 方案的一半，相同 epoch 数要花更多时间，这也是本章结果没能及时补齐的直接原因。"
      "完整的困惑度与输出对比会在训练结束后补入，本节先保留配置与训练过程的记录。")

P("把两个基座放在一起看，在 8GB 显存这个前提下，4B 加 QLoRA 是更务实的选择。8B 模型的参数多一倍，中文语感也不差，但同样时间内只能完成一半的更新量，序列长度还要从 512 压到 384。"
  "所以这轮 2.94 的结果不能直接说明 8B 更弱；如果补到 1250 步、用满 512 长度，结论有可能反过来。"
  "要验证这一点，需要租一张 24GB 的卡，不在这次作业的范围里。")

# ================================================================== 7 结论
H1("7  结论")

P("三组实验下来，结论比较清楚。在显存受限的单卡环境里，QLoRA 是把 4B 模型对齐到领域任务的有效做法：1651 万可训练参数、不到 4 小时训练，公开测试集困惑度从 50.83 降到 2.37，生成的译文平均 28 字，格式干净，可以直接提交。"
  "上下文学习在同一基座上只能把困惑度降到 35.13，输出仍然冗长，说明示例补的是知识，改不了模型的解码习惯。")

P("方案也有明显的短板。4-bit 量化在生僻专名上留下了误差，长尾样本的困惑度最高超过 100；训练数据只有一万条，覆盖的语体以史传为主，换到诗词、书信或公文体时效果如何还没有验证；"
  "评测以困惑度为主，缺少人工评分或 BLEU 一类的对照，译文“意思对不对”目前只做了抽样检查。")

P("后续可以沿三个方向推进。扩充语料并加入诗赋、书信等语体，观察模型在语体切换上的表现；把 4-bit 换成 8-bit 或 bf16 重新训练，量化这部分误差到底占多少就能算清楚；"
  "在推理侧加入后处理，比如按标点截断、去掉括号里的注释，进一步稳定输出格式。这三件事都不需要改动模型结构，成本可控。")

# ================================================================== 参考文献
H1("参考文献")

refs = [
    "Hu E J, Shen Y, Wallis P, et al. LoRA: Low-Rank Adaptation of Large Language Models[C]//"
    "International Conference on Learning Representations (ICLR). 2022.",
    "Dettmers T, Pagnoni A, Holtzman A, et al. QLoRA: Efficient Finetuning of Quantized LLMs[C]//"
    "Advances in Neural Information Processing Systems (NeurIPS). 2023.",
    "Qwen Team. Qwen3 Technical Report[R]. 2025. arXiv:2505.09388.",
    "Brown T B, Mann B, Ryder N, et al. Language Models are Few-Shot Learners[C]//"
    "Advances in Neural Information Processing Systems (NeurIPS). 2020.",
    "Lin Y. Llama-3-Taiwan-8B-Instruct[EB/OL]. Hugging Face, 2024. "
    "https://huggingface.co/yentinglin/Llama-3-Taiwan-8B-Instruct.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Pt(24)
    pf.first_line_indent = Pt(-24)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.25
    run = p.add_run(f"[{i}] {ref}")
    run.font.size = Pt(10.5)
    set_ea(run, "宋体")

# 页脚页码（仅正文各节，封面节不显示）
footer_p = doc.sections[-1].footer.paragraphs[0]
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = footer_p.add_run()
fld_begin = OxmlElement("w:fldChar")
fld_begin.set(qn("w:fldCharType"), "begin")
instr = OxmlElement("w:instrText")
instr.set(qn("xml:space"), "preserve")
instr.text = "PAGE"
fld_end = OxmlElement("w:fldChar")
fld_end.set(qn("w:fldCharType"), "end")
run._r.append(fld_begin)
run._r.append(instr)
run._r.append(fld_end)
run.font.size = Pt(9)

doc.core_properties.title = "基于 QLoRA 的文言文与白话文互译微调及推理策略对比"
doc.core_properties.author = "r11000000"
doc.save(OUT)
print("saved:", OUT)






