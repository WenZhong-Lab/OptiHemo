#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JTM (BMC) 投稿图统一样式模块 (2026-09-01)

全部论文绘图脚本 import 本模块后调用 setup_jtm() 即可获得:
  - 无衬线字体 (Liberation Sans, Arial 度量兼容; 需中文时加 Noto Sans CJK SC)
  - 字号体系: 正文基准 FONT_SIZE_PT, 轴标签/图例/标注均不低于 MIN_PT
  - 白底, 无透明, 合适线宽/网格样式
  - 保存: PDF (矢量, 投稿首选) + PNG (600 dpi, 预览/Word 插入)
    输出目录 results/figures_jtm/<图号>/, 不覆盖既有 results/ 产物

用法:
    import plot_style as ps
    ps.setup_jtm()                       # 必须在 import pyplot 之后、绘图之前调用
    fig, ax = plt.subplots(figsize=ps.DOUBLE_COL_IN)   # 或 ps.SINGLE_COL_IN
    ...
    ps.save(fig, 'Fig4a_calibration_cv_main', jtm_id='Fig. 4a')

期刊硬性参数 (JTM/BMC submission guidelines, 2026-09 调研确认后固化):
"""
import os

# ── 期刊参数 ──
# 列宽: 单栏 85 mm / 双栏 170 mm; 图最大高度 225 mm (BMC 规格)
SINGLE_COL_MM = 85.0
DOUBLE_COL_MM = 170.0
MAX_HEIGHT_MM = 225.0
IN_PER_MM = 1 / 25.4
SINGLE_COL_IN = (SINGLE_COL_MM * IN_PER_MM,)
DOUBLE_COL_IN = (DOUBLE_COL_MM * IN_PER_MM,)

FONT_SIZE_PT = 8          # rcParams font.size 基准 (BMC: 文字不小于 8pt)
MIN_PT = 8                # 图中任何文字下限
DPI_PNG = 600             # 线条图位图版 600 dpi (BMC 要求)
DPI_PDF = 600             # PDF 栅格嵌入上限 (矢量元素不受影响)

# Arial 已装入用户字体目录 (~/.fonts, 2026-09-08, mscorefonts 官方 arial32.exe 提取);
# 缺失时回退到度量兼容的 Liberation Sans
FONT_SANS = ['Arial', 'Liberation Sans', 'DejaVu Sans']
FONT_SANS_CJK = ['Arial', 'Liberation Sans', 'Noto Sans CJK SC', 'DejaVu Sans']
FONT_MONO = ['Liberation Mono', 'Courier New', 'DejaVu Sans Mono']

# 输出目录 (相对 CUR_DIR=our_model/): 论文投稿图全放这里, 不动 results/ 旧产物
JTM_OUT_SUBDIR = 'results/figures_jtm'


def cur_dir():
    return os.path.dirname(os.path.abspath(__file__))


def setup_jtm(cjk=False, font_size=None):
    """调用前必须先 import matplotlib.pyplot (rcParams 需已可写)。"""
    import matplotlib as mpl
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = FONT_SANS_CJK if cjk else FONT_SANS
    mpl.rcParams['font.monospace'] = FONT_MONO
    mpl.rcParams['font.size'] = font_size or FONT_SIZE_PT
    mpl.rcParams['axes.labelsize'] = FONT_SIZE_PT
    mpl.rcParams['axes.titlesize'] = FONT_SIZE_PT + 1
    mpl.rcParams['xtick.labelsize'] = FONT_SIZE_PT - 1 if FONT_SIZE_PT - 1 >= MIN_PT - 2 else FONT_SIZE_PT
    mpl.rcParams['ytick.labelsize'] = FONT_SIZE_PT - 1 if FONT_SIZE_PT - 1 >= MIN_PT - 2 else FONT_SIZE_PT
    mpl.rcParams['legend.fontsize'] = FONT_SIZE_PT - 1 if FONT_SIZE_PT - 1 >= MIN_PT - 2 else FONT_SIZE_PT
    mpl.rcParams['axes.linewidth'] = 0.8
    mpl.rcParams['grid.linewidth'] = 0.5
    mpl.rcParams['pdf.fonttype'] = 42      # TrueType 嵌入, 投稿必须
    mpl.rcParams['ps.fonttype'] = 42
    mpl.rcParams['svg.fonttype'] = 'none'


def out_dir():
    d = os.path.join(cur_dir(), JTM_OUT_SUBDIR)
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, name, png=True, pdf=True):
    """以图号命名的投稿文件写入 results/figures_jtm/; 返回写出的路径列表。

    name 例: 'Fig4a_calibration_cv_main' → Fig4a_calibration_cv_main.pdf/.png
    """
    out = out_dir()
    paths = []
    if pdf:
        p = os.path.join(out, name + '.pdf')
        fig.savefig(p, dpi=DPI_PDF, bbox_inches='tight', facecolor='white')
        paths.append(p)
    if png:
        p = os.path.join(out, name + '.png')
        fig.savefig(p, dpi=DPI_PNG, bbox_inches='tight', facecolor='white')
        paths.append(p)
    return paths
