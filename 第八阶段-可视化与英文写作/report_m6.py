"""M6（可视化与英文写作）阶段报告自动生成脚本。

输入路径：
    - 老师 M6 原始模板：`<本脚本目录>/老师原始模板/专业班级-学号-姓名-M6-可视化与英文写作（第15周）.docx`
    - 复用高清图表：M1/M4/M5 目录及 `<本脚本目录>/figures/` 下的 PNG/JPG 文件
    - 本地实测 JSON：第六、七阶段 `metrics.json`

输出路径：
    - `<本脚本目录>/人工智能2411-241003660702-沈亦博-M6-可视化与英文写作.docx`

参考说明：
    - 排版壳（页眉页脚、蓝灰表头三线表、宋体+Times New Roman、图片居中）沿用第六阶段 `report.py`；
    - 本脚本按 M6 官方模板 5 章 + 6 附录完整生成，不改动任何已锁定实验数据。
"""

from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as W
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r"d:\大三上内容\机器学习实验\期末项目")
M6_DIR = Path(__file__).resolve().parent
S3 = ROOT / "第三阶段-数据获取与EDA" / "统计与图表"
S6 = ROOT / "第六阶段-对比实验"
S7 = ROOT / "第七阶段-优化与失败归因"
FIG_M6 = M6_DIR / "figures"

TEMPLATE_PATH = M6_DIR / "老师原始模板" / "专业班级-学号-姓名-M6-可视化与英文写作（第15周）.docx"
OUT_DOCX = M6_DIR / "人工智能2411-241003660702-沈亦博-M6-可视化与英文写作.docx"


def set_run_font(run, size: float, bold: bool = False, zh_font: str = "宋体", en_font: str = "Times New Roman") -> None:
    """统一设置中英文字体、字号与颜色。"""
    run.font.name = en_font
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string("000000")
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), zh_font)


def set_cell_props(cell, fill_hex: str | None = None, v_align: str = "center") -> None:
    """设置单元格垂直对齐、内边距与可选背景底纹。"""
    tc_pr = cell._tc.get_or_add_tcPr()
    if fill_hex:
        shd = O("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill_hex)
        tc_pr.append(shd)
    va = O("w:vAlign")
    va.set(qn("w:val"), v_align)
    tc_pr.append(va)
    mar = O("w:tcMar")
    for side, val in [("top", "30"), ("bottom", "30"), ("left", "68"), ("right", "68")]:
        node = O(f"w:{side}")
        node.set(qn("w:w"), val)
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


class M6ReportBuilder:
    """基于老师 M6 官方模板的 Word 文档构建器。"""

    def __init__(self, template_path: Path) -> None:
        self.doc = Document(str(template_path))
        for child in list(self.doc._element.body):
            if child.tag != qn("w:sectPr"):
                self.doc._element.body.remove(child)

        sec = self.doc.sections[0]
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.3)
        sec.top_margin = sec.bottom_margin = Cm(2.1)
        sec.header_distance = sec.footer_distance = Cm(1.15)
        sec.different_first_page_header_footer = False
        for grid in sec._sectPr.findall(qn("w:docGrid")):
            sec._sectPr.remove(grid)

        for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3"]:
            if style_name in self.doc.styles:
                st = self.doc.styles[style_name]
                st.font.name = "Times New Roman"
                st.font.size = Pt(12)
                st.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")

        # 页眉与居中页码
        hp = sec.header.paragraphs[0]
        hp.clear()
        hp.alignment = W.CENTER
        set_run_font(hp.add_run("上海电机学院《机器学习实验》综合实践项目报告"), 10)

        fp = sec.footer.paragraphs[0]
        fp.clear()
        fp.alignment = W.CENTER
        field = O("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        fp._p.append(field)

        # 文档标题与学生信息栏
        self.para("可视化与英文写作", size=18, bold=True, center=True, zh_font="微软雅黑", indent=False, space_before=0, space_after=4)
        self.para(
            "基于YOLOv10的智能厨房目标检测   ｜   第15周 · M6\n人工智能2411      沈亦博      241003660702",
            size=10.5,
            bold=False,
            center=True,
            indent=False,
            space_before=0,
            space_after=8,
        )

    def para(
        self,
        text: str,
        size: float = 12,
        bold: bool = False,
        center: bool = False,
        keep: bool = False,
        indent: bool = True,
        line_spacing: float = 1.22,
        zh_font: str = "宋体",
        align: int | None = None,
        space_before: float | None = None,
        space_after: float = 4,
    ):
        """添加标准正文、参考文献或标题段落。"""
        p = self.doc.add_paragraph()
        if align is not None:
            p.alignment = align
        else:
            p.alignment = W.CENTER if center else (W.LEFT if bold else W.JUSTIFY)
        fmt = p.paragraph_format
        fmt.line_spacing = line_spacing
        fmt.space_before = Pt(space_before if space_before is not None else (6 if bold else 0))
        fmt.space_after = Pt(space_after)
        fmt.first_line_indent = Pt(size * 2) if (indent and not bold and not center) else Pt(0)
        fmt.keep_with_next = keep
        set_run_font(p.add_run(text), size, bold, zh_font=zh_font)
        return p

    def en_para(self, text: str, bold: bool = False, center: bool = False, indent: bool = False, space_before: float = 0):
        """添加规范英文段落（Times New Roman，小四号，1.4 倍行距，紧凑美观）。"""
        p = self.doc.add_paragraph()
        p.alignment = W.CENTER if center else W.JUSTIFY
        fmt = p.paragraph_format
        fmt.line_spacing = 1.4
        fmt.space_before = Pt(space_before if space_before else (6 if bold else 0))
        fmt.space_after = Pt(4.5)
        fmt.first_line_indent = Pt(24) if indent else Pt(0)
        set_run_font(p.add_run(text), 11.5, bold, zh_font="宋体", en_font="Times New Roman")
        return p

    def h1(self, title: str):
        """一级标题（微软雅黑 14pt 加粗，与下段同页）。"""
        return self.para(title, size=14, bold=True, center=False, keep=True, indent=False, zh_font="微软雅黑", space_before=10, space_after=4)

    def h2(self, title: str):
        """二级标题（微软雅黑 12pt 加粗，与下段同页）。"""
        return self.para(title, size=12, bold=True, center=False, keep=True, indent=False, zh_font="微软雅黑", space_before=7, space_after=3)

    def page(self):
        """插入分页符。"""
        self.doc.add_page_break()

    def tab(
        self,
        title: str,
        rows: list[list],
        widths: list[float] | None = None,
        font_size: float = 9.5,
        center_cols: set[int] | None = None,
        keep_together: bool | None = None,
    ):
        """添加带蓝灰表头底纹（#E1EAF0）的标准三线表，小表自动整表同页不劈断。"""
        if keep_together is None:
            keep_together = len(rows) <= 10
        self.para(title, size=10.5, bold=False, center=True, keep=True, indent=False, space_before=4, space_after=2)
        tb = self.doc.add_table(rows=0, cols=len(rows[0]))
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb.autofit = False
        widths = widths or [1.0] * len(rows[0])
        total_w = sum(widths)
        table_cm = 16.4
        col_cms = [table_cm * w / total_w for w in widths]
        for col, w_cm in zip(tb.columns, col_cms):
            col.width = Cm(w_cm)

        for i, row in enumerate(rows):
            rr = tb.add_row()
            tr_pr = rr._tr.get_or_add_trPr()
            tr_pr.append(O("w:cantSplit"))
            if i == 0:
                tr_pr.append(O("w:tblHeader"))
            for j, (cell, val) in enumerate(zip(rr.cells, row)):
                cell.width = Cm(col_cms[j])
                set_cell_props(cell, fill_hex="E1EAF0" if i == 0 else None, v_align="center")
                edges = O("w:tcBorders")
                for side in ["top", "bottom", "left", "right"]:
                    edge = O("w:" + side)
                    ink = (side == "top" and i == 0) or (side == "bottom" and i in (0, len(rows) - 1))
                    edge.set(qn("w:val"), "single" if ink else "nil")
                    edge.set(qn("w:sz"), "6" if (i == 0 and side == "bottom") else "10")
                    edges.append(edge)
                cell._tc.get_or_add_tcPr().append(edges)
                p = cell.paragraphs[0]
                text = str(val)
                if i == 0:
                    p.alignment = W.CENTER
                elif center_cols is not None:
                    p.alignment = W.CENTER if j in center_cols else W.LEFT
                else:
                    p.alignment = W.CENTER if len(text) <= 12 else W.LEFT
                fmt = p.paragraph_format
                fmt.space_before = Pt(1)
                fmt.space_after = Pt(1)
                fmt.line_spacing = 1.08
                fmt.first_line_indent = Pt(0)
                if keep_together and i < len(rows) - 1:
                    fmt.keep_with_next = True
                set_run_font(p.add_run(text), font_size, bold=(i == 0))

        # 表后极小留白，防止紧贴下一段文字
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(2)
        spacer.paragraph_format.line_spacing = Pt(2)

    def fig(self, img_path: Path, caption: str, width_cm: float = 14.8):
        """居中插入高清插图并在下方添加图题。"""
        p = self.doc.add_paragraph()
        p.alignment = W.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(img_path), width=Cm(width_cm))
        self.para(caption, size=10.5, bold=False, center=True, keep=False, indent=False, space_before=0, space_after=5)

    def save(self, out_path: Path):
        """保存最终 Word 文档。"""
        self.doc.core_properties.author = "沈亦博"
        self.doc.core_properties.title = "可视化与英文写作"
        self.doc.save(str(out_path))


def build_m6_report() -> None:
    """生成 M6 完整阶段报告。"""
    b = M6ReportBuilder(TEMPLATE_PATH)

    # ==================== 第 1 章 ====================
    b.h1("1 本周任务与M5结果回顾")

    b.h2("1.1 本周任务、提交物与时间安排")
    b.para(
        "本周为第 15 周（里程碑 M6），不再开展新的模型训练或参数调整，全部沿用 M1 至 M5 已锁定的数据集划分、权重文件、验证指标与厨房终测结果。本周工作包含三项：筛选并统一整理全项目可视化图表，补充优化前后厨房同图检测框对比图；撰写中英文摘要与一节英文章节（附中文对照）并核对英文文献引用；按最终总报告模板完成目录设计、规范性检查、学习体会初稿以及日志和代码记录核对。"
    )
    b.para(
        "本阶段提交物为《人工智能2411-241003660702-沈亦博-M6-可视化与英文写作.docx》，配套脚本 figures_m6.py 与 report_m6.py 已提交至本地 Git 仓库，新生成图表归档于本地 figures 目录并可由脚本复现，供第 16 周整理总报告和制作答辩 PPT 使用。"
    )

    b.h2("1.2 M5优化与失败归因结论回顾")
    b.para(
        "M4 在 108 张通用验证图（115 个目标框）的原生推理口径下完成三模型 100 轮对照：YOLOv8n 的 mAP@0.5:0.95 最高，为 57.68%（mAP@0.5 为 90.39%）；YOLOv5nu 次之，为 55.60%（mAP@0.5 为 87.08%）；主线模型 YOLOv10n 最低，为 54.43%（mAP@0.5 为 84.92%），但推理融合参数量仅 2.281 M、单图后处理耗时仅 0.358 毫秒，均为三组最低。原版 YOLOv10n 的失分集中在鼠类（AP@0.5:0.95 为 28.21%，比 YOLOv8n 低 13.69 个百分点），将置信度阈值由 0.25 调至 0.30 后误报由 17 个减至 14 个，鼠类仍有 11 个漏检。"
    )
    b.para(
        "M5 针对尺度变化与小目标漏检，在 YOLOv10n 上开展两组单因素对照：将输入尺寸提高至 768 后，鼠类 AP 提高 4.65 个百分点，但其余三类下降，整体 mAP@0.5:0.95 降至 54.06%（-0.37 个百分点），峰值显存增至 3.66 GiB，因此未采用该配置；保持 640 输入并将随机缩放幅度由 0.50 扩大至 0.75 后，通用验证集 mAP@0.5:0.95 升至 59.08%（+4.66 个百分点），鼠类 AP 由 28.21% 升至 42.34%（+14.13 个百分点），蛇类 AP 由 68.65% 升至 74.07%。"
    )
    b.para(
        "配置与阈值写入 locked.json 后，对封存的 80 张厨房实拍测试图（81 个目标框）执行一次性终测。优化版 YOLOv10n（scale=0.75，t=0.30）取得 mAP@0.5:0.95 = 47.70%（较原版 42.66% 提高 5.04 个百分点）、mAP@0.5 = 78.14%（+10.14 个百分点）、微平均 F1 = 75.00%（57 命中 / 14 误报 / 24 漏检），在四组方案中总指标最高，其中鼠类命中由 8/20 升至 13/20。遗留问题集中在厨房测试集的三类典型错例（暗角小目标低分漏检如 001294.jpg，鼠框占图 3.83%、预测 IoU 为 0.598 但置信度仅 0.126；细长弯曲蛇身局部框偏如 001191.jpg；墙角木纹背景误报如 001269.jpg）以及通用验证集中的多鼠密集遮挡（如 000511.jpg）。"
    )

    b.h2("1.3 本周图表、英文写作与报告整合的总体要求")
    b.para(
        "图表部分要求覆盖数据探索分析、模型对比与优化前后变化、厨房实拍检测框与失败案例三类视图，每张图按章编号、图题在下、正文先引用后解释，并附可复现脚本路径与函数注释。英文写作部分要求英文摘要另起页、关键词不少于 5 个且用分号隔开并附中文对照；英文章节选取三模型对比实验一节并附完整中文对照，术语、数值与图表编号和中文保持一致；核对至少 3 篇近 3 年英文顶会或核心期刊文献并标注正文引用位置。报告整合部分需明确总报告模板固定模块与自定章节的对应关系，说明章节安排依据，形成可供第 16 周定稿使用的章节目录与待改清单。"
    )

    # ==================== 第 2 章（自然衔接，不留空页） ====================
    b.h1("2 结果可视化图表设计与制作")

    b.h2("2.1 图表清单与数据来源")
    b.para(
        "从第二阶段文献与技术路线至 M5，本项目共整理出 19 张过程与结果图表。本阶段复用前期 8 张图表（7 张实验结果图与 1 张技术路线图），并读取 M5 已保存的 kitchen/yolov10n/predictions.json 与 kitchen/scale075/predictions.json，编写 第八阶段-可视化与英文写作/figures_m6.py 新增 1 张优化前后检测框对比图（图 2-7），正文共展示 9 张图表。各图数据来源、对应阶段及输出路径见表 2-1，全项目完整图表清单见附录 A。"
    )
    b.tab(
        "表2-1　M6 精选核心图表清单、数据来源与生成路径",
        [
            ["编号", "图表标题", "阶段", "数据来源与生成脚本", "相对输出路径"],
            ["图2-1", "通用验证集与厨房实拍四类样本标注对照", "M1", "数据集/厨房四类_训练就绪版；eda.py", "第三阶段-数据获取与EDA/统计与图表/图4-2.jpg"],
            ["图2-2", "三划分四类目标面积占比与640短边中位数", "M1", "样本清单.csv；eda.py", "第三阶段-数据获取与EDA/统计与图表/图4-4.png"],
            ["图2-3", "三模型在通用验证集上的总体与四类指标对比", "M4", "第六阶段 validation/*/metrics.json；figures_m5.py", "第六阶段-对比实验/compare.png"],
            ["图2-4", "置信度阈值扫描曲线与调参前后 F1 对照", "M4", "第六阶段 validation/*/metrics.json；figures_m5.py", "第六阶段-对比实验/threshold.png"],
            ["图2-5", "YOLOv10n 通用验证集单因素消融对比", "M5", "第六、七阶段 validation/*/metrics.json；figures_m5.py", "第七阶段-优化与失败归因/ablation.png"],
            ["图2-6", "80 张厨房实拍测试集四模型终测指标对比", "M5", "第七阶段 kitchen/*/metrics.json；figures_m5.py", "第七阶段-优化与失败归因/kitchen_compare.png"],
            ["图2-7", "原版与优化版 YOLOv10n 厨房同图检测框对比", "M6", "第七阶段 kitchen/*/predictions.json；figures_m6.py", "第八阶段-可视化与英文写作/figures/kitchen_before_after.png"],
            ["图2-8", "优化版 YOLOv10n 厨房典型失败案例诊断图", "M5", "第七阶段 kitchen/scale075/predictions.json；figures_m5.py", "第七阶段-优化与失败归因/cases.png"],
            ["图4-1", "本项目全流程技术路线图（M1—M7）", "二阶段", "双图完成版原图提取；figures_m6.py", "第八阶段-可视化与英文写作/figures/stage2_image2.png"],
        ],
        widths=[1.25, 3.6, 1.15, 4.1, 4.3],
        font_size=8.8,
        center_cols={0, 2},
    )

    b.h2("2.2 数据探索性分析图表")
    b.para(
        "图 2-1 并排展示通用验证集（上排）与厨房实拍测试集（下排）四类动物的真实画面与标注框。图 2-2 给出三套划分下四类目标的面积占比中位数以及折算至 640 输入后的短边像素中位数。"
    )
    b.fig(S3 / "图4-2.jpg", "图2-1　通用验证集（上排）与厨房实拍测试集（下排）四类样本及标注框对比", width_cm=14.6)
    b.fig(S3 / "图4-4.png", "图2-2　三划分下四类目标面积占比中位数（a）与640输入短边中位数（b）对比", width_cm=14.6)

    b.h2("2.3 模型对比与优化前后图表")
    b.para(
        "图 2-3 和图 2-4 展示 M4 阶段三种候选模型在 108 张通用验证集上的原生推理指标、分项 AP 以及 8 档置信度阈值扫描曲线。图 2-5 和图 2-6 展示 M5 阶段 YOLOv10n 单因素消融结果，以及四组锁定方案在 80 张厨房实拍测试集上的一次性终测对比。"
    )
    b.fig(S6 / "compare.png", "图2-3　三模型在通用验证集上的总体指标（a）与四类 AP@0.5:0.95（b）对比", width_cm=14.8)
    b.fig(S6 / "threshold.png", "图2-4　三模型 8 档置信度 F1 曲线（a）与阈值调参前后变化（b）", width_cm=14.6)
    b.fig(S7 / "ablation.png", "图2-5　YOLOv10n 通用验证集单因素消融总体指标（a）与四类 AP（b）", width_cm=14.8)
    b.fig(S7 / "kitchen_compare.png", "图2-6　80 张厨房实拍测试集四模型综合指标（a）与四类 AP@0.5:0.95（b）", width_cm=14.8)

    b.h2("2.4 任务相关结果可视化")
    b.para(
        "为比较随机缩放幅度由 0.50 调至 0.75 前后的厨房实拍检测结果，图 2-7 选取 001296.jpg、001295.jpg 和 001276.jpg 三张测试图，在同一阈值（0.30）下将原版与优化版 YOLOv10n 的端到端预测框上下对照。图 2-8 保留优化版模型在厨房测试集上的三例典型失败样本，标注真值绿框与过阈值橙框。"
    )
    b.fig(FIG_M6 / "kitchen_before_after.png", "图2-7　原版（上排）与优化版 YOLOv10n（下排）在三张厨房实拍图上的检测框对比", width_cm=15.2)
    b.fig(S7 / "cases.png", "图2-8　优化版 YOLOv10n 厨房实拍典型失败案例诊断图（低分漏检、局部框偏与墙角误报）", width_cm=15.0)

    b.h2("2.5 图表解释与结论")
    b.para(
        "图 2-1 与图 2-2 显示，训练集与厨房测试集中的目标尺寸存在明显差异：通用训练集以近景特写为主，四类面积占比中位数介于 21.4% 至 56.8%，鼠类 640 短边中位数为 207.8 像素；厨房实拍测试集因拍摄距离远、地面与橱柜背景占比大，四类面积占比中位数降至 10.5% 至 33.1%，鼠类 640 短边中位数仅 139.8 像素。通用验证集整体尺度并未缩小（鼠类短边中位数 269.2 像素），其难点主要集中在多鼠遮挡与 3 个占图不足 5% 的极小目标。M5 的优化方案即基于上述尺度差异设计。"
    )
    b.para(
        "图 2-3 与图 2-4 表明，原版三模型在通用验证集上的排序在 mAP@0.5 与 mAP@0.5:0.95 两种口径下一致，均为 YOLOv8n > YOLOv5nu > YOLOv10n。YOLOv10n 与 YOLOv8n 的主要差距在鼠类（28.21% 对 41.89%），其余三类接近。通过阈值扫描，YOLOv10n 在 0.30 处误报由 17 降至 14 且命中不变（F1 84.82%），YOLOv8n 在 0.30 处 F1 达 87.18%，YOLOv5nu 在 0.40 处误报由 27 降至 16（F1 85.59%）。"
    )
    b.para(
        "图 2-5 和图 2-6 分别展示通用验证集单因素对照和厨房测试集的实验结果。将输入分辨率提高至 768 后，鼠类 AP 提高 4.65 个百分点，但其余三类下降，整体 mAP@0.5:0.95 降至 54.06%（-0.37 个百分点）；扩大训练随机缩放至 0.75 后，通用验证集升至 59.08%（+4.66 个百分点），且在 80 张厨房实拍测试集上同步由 42.66% 升至 47.70%（+5.04 个百分点），高于 YOLOv8n 的 44.78% 与 YOLOv5nu 的 42.31%；同组厨房 mAP@0.5 由 68.00% 升至 78.14%，锁定阈值微平均 F1 为 75.00%（YOLOv8n 为 74.68%，YOLOv5nu 为 72.85%）。进一步核对通用验证集中 3 个占图面积不足 5% 的鼠类小目标（t=0.30），原版检出 0/3，尺度增强版检出 1/3（新增检出 000147.jpg，置信度 0.39）。初步观察，更宽的训练随机缩放范围使模型在训练期接触了更多小尺度目标，从而缓解了通用特写到厨房远景的尺度落差。"
    )
    b.para(
        "从图 2-7 的单图检测框看：001296.jpg 中柜内角落的鼠原版完全漏检，优化版以 0.41 置信度命中（IoU=0.858）；001295.jpg 中水槽内的鼠原版误判为蟑螂（0.67），优化版纠正为鼠（0.57，IoU=0.921）；001276.jpg 中橱柜底部的蛇原版产生两段重叠蛇框并把木地板出风口误报为蜈蚣（0.52），优化版输出单一完整蛇框（0.65，IoU=0.909），该图中未出现误报。图 2-8 列出剩余典型错例：001294.jpg 暗角小鼠（面积 3.83%）虽有定位合格的候选框（IoU=0.598），但得分仅 0.126 低于锁定阈值；001191.jpg 弯曲细蛇仅框住下半段躯干（IoU=0.421 / 0.324）；001269.jpg 阴影细蛇漏检并将木纹墙角误报为蟑螂（0.562）。"
    )

    # ==================== 第 3 章（另起页，直接接英文摘要，零空页） ====================
    b.page()
    b.h1("3 英文摘要与英文章节撰写")

    b.h2("3.1 英文摘要")
    b.en_para("Abstract", bold=True, center=True, space_before=4)
    b.en_para(
        "Detecting pests and small animals entering kitchens is difficult because targets often appear at small scales against cluttered backgrounds with uneven lighting. Based on Experiment 1 of Deep Learning and Its Applications, this project studies four-class object detection (centipede, cockroach, mouse, and snake) using lightweight YOLO detectors under a cross-scene evaluation protocol. A verified dataset of 1,384 images and 1,416 bounding boxes is divided into a general training set (1,196 images, 1,220 boxes), a general validation set (108 images, 115 boxes), and a held-out test set of 80 images (81 boxes) captured in real kitchens, which remains sealed until final evaluation."
    )
    b.en_para(
        "Three lightweight models—YOLOv10n (end-to-end one-to-one head without NMS), YOLOv8n, and YOLOv5nu—are trained for 100 epochs under identical data splits, preprocessing, and hyperparameters on a single RTX 3070 Ti GPU. On the general validation set under native inference modes, YOLOv8n achieves the highest baseline mAP@0.5:0.95 of 57.68%, followed by YOLOv5nu (55.60%) and YOLOv10n (54.43%). Although YOLOv10n uses the fewest fused parameters (2.281 M) and the shortest post-processing time (0.358 ms per image), its mouse AP@0.5:0.95 (28.21%) lags behind YOLOv8n (41.89%)."
    )
    b.en_para(
        "To address the scale difference between general training close-ups and test images captured in real kitchens, two single-factor modifications are evaluated on YOLOv10n. Increasing the input resolution from 640x640 to 768x768 raises mouse AP by 4.65 percentage points, but lowers overall validation mAP@0.5:0.95 to 54.06% (-0.37 percentage points) and increases memory usage to 3.66 GiB. In contrast, widening the random scale augmentation factor from 0.50 to 0.75 at an input resolution of 640x640 improves validation mAP@0.5:0.95 to 59.08% (+4.66 percentage points), with mouse AP rising from 28.21% to 42.34%. In the one-time evaluation on the 80 kitchen test images with locked thresholds, the scale-augmented YOLOv10n reaches 47.70% mAP@0.5:0.95 (+5.04 percentage points over baseline YOLOv10n), outperforming YOLOv8n (44.78%) and YOLOv5nu (42.31%). Its kitchen mAP@0.5 reaches 78.14% (+10.14 percentage points), and its micro-F1 reaches 75.00% versus 74.68% for YOLOv8n and 72.85% for YOLOv5nu. Typical errors on the kitchen test set include low-confidence detections of tiny mice in dark corners, partial bounding boxes on elongated curved snakes, and background textures mistaken for cockroaches."
    )
    b.en_para(
        "Keywords: Smart kitchen object detection; YOLOv10; End-to-end detection; Cross-scene evaluation; Scale augmentation; Failure case analysis",
        bold=False,
    )

    b.para("中文摘要对照", size=11.5, bold=True, center=True, indent=False, keep=True, space_before=8, space_after=3)
    b.para(
        "厨房环境下的有害生物与闯入小动物检测常受目标尺寸小、背景杂乱及光照不均等因素制约。本项目以《深度学习及其应用》实验一为基础，在跨场景评估流程下开展四类目标（蜈蚣、蟑螂、鼠类、蛇）的轻量级 YOLO 检测研究。经核验的数据集包含 1384 张图像与 1416 个标注框，划分为通用训练集（1196 图 / 1220 框）、通用验证集（108 图 / 115 框）与独立封存的厨房实拍测试集（80 图 / 81 框），后者仅在全部配置与阈值锁定后用于一次性终测。"
    )
    b.para(
        "在单张 RTX 3070 Ti 显卡及统一的数据划分、预处理与超参数条件下，对 YOLOv10n（免 NMS 端到端一对一检测头）、YOLOv8n 与 YOLOv5nu 分别完成 100 轮训练。在通用验证集原生推理口径下，基线 YOLOv8n 的 mAP@0.5:0.95 最高，为 57.68%，YOLOv5nu 为 55.60%，YOLOv10n 为 54.43%。YOLOv10n 推理融合参数量最少（2.281 M）且单图后处理最短（0.358 ms），但鼠类 AP@0.5:0.95（28.21%）明显落后于 YOLOv8n（41.89%）。"
    )
    b.para(
        "针对通用训练特写图与厨房实拍远景之间的尺度落差，在 YOLOv10n 上开展两组单因素对照实验。将输入尺寸由 640 增至 768 后，鼠类 AP 提高 4.65 个百分点，但整体验证集 mAP@0.5:0.95 降至 54.06%（下降 0.37 个百分点），显存升至 3.66 GiB；保持 640 输入并将训练随机缩放幅度由 0.50 扩至 0.75 后，验证集 mAP@0.5:0.95 升至 59.08%（提高 4.66 个百分点），鼠类 AP 由 28.21% 升至 42.34%。在 80 张厨房实拍测试集锁定阈值终测中，尺度增强版 YOLOv10n 的 mAP@0.5:0.95 达到 47.70%（较原版提高 5.04 个百分点，高于 YOLOv8n 的 44.78% 与 YOLOv5nu 的 42.31%），mAP@0.5 达到 78.14%（提高 10.14 个百分点），微平均 F1 为 75.00%（YOLOv8n 为 74.68%，YOLOv5nu 为 72.85%）。厨房测试集中的典型错误包括暗角极小鼠低分漏检、细长弯曲蛇身局部框偏以及背景纹理误报为蟑螂。"
    )
    b.para("关键词：智能厨房目标检测；YOLOv10；端到端检测；跨场景评估；尺度增强；失败案例分析", indent=False)

    # ---- 3.2 英文章节选写 ----
    b.h2("3.2 英文章节选写")
    b.para(
        "本节选取总报告第五章核心内容“三模型在通用验证集上的对比实验与结果分析”进行英文撰写，与图 2-3、图 2-4 及 M4 实测数据一致。下文中节号 5.2 沿用总报告规划，文献 [7] 为第 4.5 节所列 Ultralytics 官方文档，英文正文后附逐段中文对照。"
    )

    b.en_para("5.2 Comparative Experiments and Result Analysis on the General Validation Set", bold=True, space_before=4)
    b.en_para(
        "To evaluate lightweight detectors under controlled conditions, YOLOv10n [2], YOLOv8n [7], and YOLOv5nu [7] are trained for 100 epochs on the same 1,196 training images and assessed on the 108 general validation images (115 ground-truth boxes). All models share an input resolution of 640x640, batch size 16, SGD optimizer (initial learning rate 0.01, momentum 0.937, weight decay 0.0005, 3 warmup epochs), random seed 20261130, automatic mixed precision, and disabled class remapping to avoid mismatches with the COCO computer-mouse class. The best checkpoint for each model was selected by in-training validation mAP@0.5:0.95 and independently verified in its native inference mode: YOLOv10n uses the one-to-one end-to-end branch (nms=False) [2], whereas YOLOv8n and YOLOv5nu retain standard NMS with an IoU threshold of 0.70 [3]."
    )
    b.tab(
        "Table 3-1　Native Validation Results of Three Lightweight YOLO Models (108 Images, 115 Boxes)",
        [
            ["Model", "Params", "Ep.", "P (%)", "R (%)", "mAP50", "mAP50-95", "Mouse AP", "Latency / Post (ms)", "t / F1 (%)"],
            ["YOLOv10n", "2.281 M", "73", "86.38", "81.68", "84.92", "54.43", "28.21", "7.479 / 0.358", "0.30 / 84.82"],
            ["YOLOv8n", "3.133 M", "99", "85.79", "85.77", "90.39", "57.68", "41.89", "7.085 / 0.958", "0.30 / 87.18"],
            ["YOLOv5nu", "2.631 M", "100", "84.29", "85.73", "87.08", "55.60", "37.22", "7.690 / 0.964", "0.40 / 85.59"],
        ],
        widths=[1.85, 1.55, 0.85, 1.15, 1.15, 1.3, 1.75, 1.65, 2.55, 2.0],
        font_size=8.5,
        center_cols=set(range(10)),
    )
    b.para(
        "Note: P, R, mAP50, and mAP50-95 are validator macro-averaged outputs (conf >= 0.001), whereas t / F1 (%) reports micro-averaged F1 across all four classes at the selected threshold t (IoU >= 0.50).",
        size=9.5,
        indent=False,
        align=W.LEFT,
        line_spacing=1.15,
        space_after=4,
    )
    b.en_para(
        "As summarized in Table 3-1 and illustrated in Fig. 2-3, YOLOv8n ranks first on both mAP@0.5 (90.39%) and mAP@0.5:0.95 (57.68%), followed by YOLOv5nu (87.08% and 55.60%) and YOLOv10n (84.92% and 54.43%). Notably, the 3.25-percentage-point gap in overall mAP@0.5:0.95 between YOLOv10n and YOLOv8n is dominated by the mouse class: YOLOv10n obtains 28.21% AP@0.5:0.95 on mice versus 41.89% for YOLOv8n, while their scores on centipede (65.34% vs. 65.61%), cockroach (55.50% vs. 53.85%), and snake (68.65% vs. 69.35%) are close. In addition, the same epoch-73 YOLOv10n weights score 58.42% under the compatible NMS validation path versus 54.43% under the native one-to-one branch, showing a 3.99-percentage-point difference between the two validation paths."
    )
    b.en_para(
        "Regarding inference speed at batch size 1 on RTX 3070 Ti (Table 3-1), YOLOv10n cuts post-processing latency to 0.358 ms per image compared with 0.958 ms for YOLOv8n and 0.964 ms for YOLOv5nu, consistent with the NMS-free design reported in [2]. However, its forward pass takes slightly longer, resulting in a total single-image latency of 7.479 ms versus 7.085 ms for YOLOv8n. Confidence threshold scanning across eight levels from 0.10 to 0.50 (Fig. 2-4) shows that raising the threshold from 0.25 to 0.30 reduces false positives from 17 to 14 for YOLOv10n (micro-F1 84.82%) and from 21 to 17 for YOLOv8n (87.18%) without losing true positives, while YOLOv5nu peaks at 0.40 (85.59%, false positives down from 27 to 16). Qualitative inspection on an image containing multiple mice (000511.jpg) further shows that YOLOv10n, YOLOv8n, and YOLOv5nu match 0, 1, and 3 of the 4 tightly clustered mice at threshold 0.25; together with the mouse AP gap above, these results suggest that mouse localization and small-target recall are the main issues to address in subsequent YOLOv10n optimization."
    )

    b.para("对应中文对照（第五章 5.2 节）", size=11.5, bold=True, indent=False, keep=True, space_before=6, space_after=3)
    b.para(
        "为在受控条件下评估轻量级检测器，本研究在相同的 1196 张训练图上将 YOLOv10n[2]、YOLOv8n[7] 与 YOLOv5nu[7] 各训练 100 轮，并在 108 张通用验证图（115 个真值框）上开展评估。三组模型共用 640×640 输入、批大小 16、SGD 优化器（初始学习率 0.01、动量 0.937、权重衰减 0.0005、预热 3 轮）、随机种子 20261130 与混合精度，并关闭类别重映射以避免与 COCO 鼠标类别错配。各模型按训练内验证 mAP@0.5:0.95 保存最佳权重后，按原生推理模式独立核验：YOLOv10n 使用一对一端到端分支（nms=False）[2]，YOLOv8n 与 YOLOv5nu 保留 IoU 阈值为 0.70 的常规 NMS[3]。"
    )
    b.para(
        "由表 3-1 与图 2-3 可见，YOLOv8n 在 mAP@0.5（90.39%）与 mAP@0.5:0.95（57.68%）上均居首位，YOLOv5nu（87.08% / 55.60%）次之，YOLOv10n（84.92% / 54.43%）最低。YOLOv10n 与 YOLOv8n 在总指标上 3.25 个百分点的差距主要由鼠类造成：二者鼠类 AP@0.5:0.95 分别为 28.21% 与 41.89%，而在蜈蚣（65.34% 对 65.61%）、蟑螂（55.50% 对 53.85%）和蛇（68.65% 对 69.35%）上表现接近。此外，同一份第 73 轮 YOLOv10n 权重在兼容 NMS 验证路径下为 58.42%，切换至原生一对一分支后为 54.43%，两种验证路径下实测相差 3.99 个百分点。"
    )
    b.para(
        "在 RTX 3070 Ti 上 batch=1 测速显示，YOLOv10n 将单图后处理时间降至 0.358 ms，低于 YOLOv8n 的 0.958 ms 与 YOLOv5nu 的 0.964 ms，与文献[2]所述免 NMS 特性一致；但因前向耗时略长，单图总时延为 7.479 ms，略高于 YOLOv8n 的 7.085 ms。在 0.10 至 0.50 共 8 档阈值扫描中（图 2-4），将阈值由 0.25 调至 0.30 可使 YOLOv10n 误报由 17 减至 14（微平均 F1 84.82%）、YOLOv8n 误报由 21 减至 17（87.18%）且不损失命中数，YOLOv5nu 在 0.40 处达到峰值（85.59%，误报由 27 减至 16）。在多鼠遮挡图 000511.jpg 上，三组模型在 0.25 阈值下对 4 只紧挨鼠依次命中 0、1、3 只；结合前文鼠类分项 AP 差距，说明鼠类定位与小目标召回是后续 YOLOv10n 优化的重点。"
    )

    # ---- 3.3 英文文献引用核对 ----
    b.h2("3.3 英文文献引用核对")
    b.para(
        "本项目共检索并精读 4 篇近 3 年英文顶会或核心期刊论文（2023—2026 年），同时配套 2 篇中文核心期刊与 1 本课程指定教材。表 3-2 核对全部英文文献的年份、刊物、DOI/URL 以及在总报告中的正文引用章节位置，完整阅读笔记见附录 C。"
    )
    b.tab(
        "表3-2　英文核心文献清单与总报告引用位置核对（近3年，共4篇）",
        [
            ["编号", "作者与年份", "论文标题", "会议 / 期刊", "DOI / URL", "引用章节"],
            ["[2]", "Wang A 等 (2024)", "YOLOv10: Real-Time End-to-End Object Detection", "NeurIPS 2024", "arXiv:2405.14458", "第1、4、5、6章"],
            ["[3]", "Zou Z 等 (2023)", "Object Detection in 20 Years: A Survey", "Proc. IEEE, 111(3)", "10.1109/JPROC.2023.3238524", "第1、4、5章"],
            ["[4]", "Ong S Q 等 (2026)", "Practical use of computer vision for cockroach monitoring in food premises...", "J. Integr. Pest Manag., 17(1)", "10.1093/jipm/pmag007", "第1、2、6章"],
            ["[5]", "Zhao Y 等 (2024)", "DETRs Beat YOLOs on Real-time Object Detection", "CVPR 2024", "10.1109/CVPR52733.2024.01605", "第1、4章"],
        ],
        widths=[1.15, 2.2, 4.1, 2.4, 3.65, 2.1],
        font_size=8.6,
        center_cols={0, 5},
    )

    # ---- 3.4 英文写作自查与AI润色声明 ----
    b.h2("3.4 英文写作自查与AI润色声明")
    b.para(
        "完成初稿后逐项检查以下细节：指标写法统一采用 mAP@0.5、mAP@0.5:0.95、micro-F1 与 AP@0.5:0.95，类别名称统一为 centipede / cockroach / mouse / snake，中英文摘要及模型性能对比表中的评价指标统一保留两位小数；英文摘要包含 6 个关键词并以分号隔开；英文章节中引用的表 3-1、图 2-3、图 2-4 及文献序号 [2][3][7] 均与正文对应。英文写作由本人确定论述提纲与全部实验数据，借助 AI 工具进行语序与冠词润色后，由本人逐句核对专业术语与实验数值，具体使用记录已列入附录 F《AI 使用声明表》。"
    )

    # ==================== 第 4 章（自然衔接） ====================
    b.h1("4 报告初稿整合与规范性检查")

    b.h2("4.1 报告模板固定部分与正文自定部分的区分")
    b.para(
        "核对课程发布的最终报告模板《专业班级-学号-姓名-题目.docx》与《期末考核要求》，最终总报告由“固定模块”和“正文自定模块”两部分构成，具体边界见表 4-1。"
    )
    b.tab(
        "表4-1　总报告模板固定部分与正文自定部分划分",
        [
            ["类别", "包含模块", "填写与排版要求"],
            ["固定部分（不得缺项）", "封面、成绩评定表、中文摘要与关键词、英文摘要与关键词、自动目录、参考文献、课程学习体会、附录（含AI声明表等）", "1:1 沿用学院模板字段；封面与成绩评定表不编页码，中英文摘要编罗马数字页码，正文第1章起编阿拉伯数字页码。"],
            ["自定部分（按题目设计）", "正文各章（绪论、数据准备、清洗增强、模型设计、对比实验、优化与终测、可视化与失败归因、总结展望）", "按 A 类目标检测任务逻辑自主命名与拆分章节，不照搬通用模板示例，须覆盖考核要求全部核心要素。"],
        ],
        widths=[2.8, 5.6, 6.6],
        font_size=9.2,
        center_cols={0},
    )

    b.h2("4.2 正文核心要素与章节设计")
    b.para(
        "结合“通用场景训练 + 独立厨房实拍测试”的跨场景目标检测特点，总报告正文规划为 8 章（见表 4-2），完整覆盖考核要求中的绪论、数据准备、特征工程/增强、模型设计、实验结果分析、可视化分析、问题与改进以及结论等全部核心要素。"
    )
    b.tab(
        "表4-2　最终总报告正文 8 章结构设计与分章理由",
        [
            ["章号与章名", "对应核心要素", "来源", "命名与拆分理由"],
            ["第1章 绪论与相关研究", "选题背景、目标、文献综述", "选题/二阶段", "交代智能厨房四类检测场景及近3年中英文文献依据。"],
            ["第2章 实验环境与数据准备", "数据来源、字典、EDA", "M1", "说明 1384 图/1416 框来源、目标尺度差异及测试集的使用原则。"],
            ["第3章 数据清洗与数据增强", "清洗规则、增强与基线复现", "M2", "本项目采用 YOLO 模型自动提取图像特征，本章介绍数据清洗、图像增强与基线复现方法。"],
            ["第4章 检测模型原理与实验设计", "三模型原理、选型与初训", "M3", "说明 YOLOv10n/v8n/v5nu 结构差异、统一超参及 10 轮初训与双解码口径。"],
            ["第5章 三模型对比实验与结果分析", "公平对比、阈值调参（含英文章节）", "M4 + M6", "集中呈现 100 轮原生对比、时延测速与阈值扫描，并将 5.2 节作为英文章节。"],
            ["第6章 YOLOv10n优化与厨房场景验证", "单因素消融与一次性厨房终测", "M5", "比较提高输入分辨率和扩大随机缩放范围的实验效果，并汇报 80 张厨房实拍终测结果。"],
            ["第7章 可视化分析与失败案例归因", "结果可视化与错例定位", "M5 + M6", "将检测框对比图与三类典型错例归因合并单列，直观支撑改进方向。"],
            ["第8章 总结与展望", "全文结论与后续工作", "M6 汇总", "总结实验结果，提出针对暗角小目标与细长蛇身的后续方案。"],
        ],
        widths=[3.6, 2.7, 1.8, 6.3],
        font_size=8.8,
        center_cols={2},
    )

    b.h2("4.3 不同题目的正文结构适配说明")
    b.para(
        "本题属于 A 类计算机视觉目标检测任务，与传统表格机器学习任务存在两点结构差异：其一，本项目采用 YOLO 系列模型自动提取图像特征，数据处理主要包括数据清洗、图像预处理与数据增强，因此将“特征工程”具体适配为第 3 章的“数据清洗与数据增强”，重点阐述 Letterbox 缩放、Mosaic 拼接、随机缩放与关闭类别重映射（cls_remap=False）的工程依据；其二，由于本项目设置独立封存的厨房实拍测试集，且 M4 三模型对照与 M5 单因素优化的目的和评价内容不同，因此将“实验结果与分析”拆分为第 5 章（通用验证集公平对比）与第 6 章（单因素消融与跨场景终测），并将视觉检测框对比与错例剖析单列为第 7 章。表 4-3 列出总报告各章与图 4-1 技术路线图各里程碑的对应关系。"
    )
    b.tab(
        "表4-3　总报告正文目录与技术路线图（M1—M7）对应关系",
        [
            ["技术路线图节点", "对应总报告章节", "核心产物衔接"],
            ["选题与文献调研（第10—11周）", "第1章 绪论与相关研究", "4 篇英文文献、2 篇中文文献、YOLOv10 原理图与技术路线图"],
            ["M1 通用标注图与厨房图核查", "第2章 实验环境与数据准备", "数据字典、SHA-256 指纹、尺度统计图与跨场景样本图"],
            ["M2 预处理与教材基线", "第3章 数据清洗与数据增强", "23 张疑点图处理明细、增强参数表、100 轮基线曲线"],
            ["M3 三种模型初训", "第4章 检测模型原理与实验设计", "三模型参数表、10 轮收敛曲线、原生与兼容解码口径说明"],
            ["M4 通用验证集公平对比", "第5章 三模型对比实验与结果分析", "100 轮原生对比表、batch=1/16 测速表、8 档阈值 F1 曲线、英文章节"],
            ["M5 优化 YOLOv10n 与厨房测试", "第6章 优化与验证 / 第7章 可视化归因", "单因素消融表、80 图终测表、优化前后对比图与三错例诊断图"],
            ["M6—M7 整合写作与答辩", "摘要、第8章、参考文献、体会与附录", "中英文摘要、全文结论、学习体会、完整代码仓库与答辩 PPT"],
        ],
        widths=[4.1, 4.2, 6.1],
        font_size=8.9,
        center_cols=set(),
    )

    b.h2("4.4 技术路线图与图表编号标题统一")
    b.para(
        "图 4-1 复用第二阶段定稿的全流程技术路线图，展示从通用标注图核查、清洗基线、三模型初训与对比、单因素优化到独立厨房测试集一次性终测及最终答辩的完整流程。总报告整合时，所有图题统一置于图下方居中（如“图5-1”），所有表题统一置于表上方居中（如“表5-1”），图号与表号均按所在章独立顺编，并在正文中先写明“如图 X-Y 所示”“见表 X-Y”再插入对应图表。"
    )
    b.fig(FIG_M6 / "stage2_image2.png", "图4-1　本项目全流程技术路线图（M1—M7 及独立厨房测试流程）", width_cm=8.3)

    b.h2("4.5 参考文献格式与引用位置核对")
    b.para("全报告参考文献按正文出现顺序编号，统一采用 GB/T 7714 格式著录，中文文献用宋体、英文文献用 Times New Roman，共 8 条（含 4 篇近 3 年英文顶会/核心期刊）：")
    refs = [
        "[1] 赵卫东. 深度学习及其应用[M]. 北京: 人民邮电出版社, 2026: 80-85.",
        "[2] WANG A, CHEN H, LIU L, et al. YOLOv10: Real-Time End-to-End Object Detection[C]//Advances in Neural Information Processing Systems (NeurIPS), 2024, 37: 107984-108011. https://arxiv.org/abs/2405.14458.",
        "[3] ZOU Z, CHEN K, SHI Z, et al. Object Detection in 20 Years: A Survey[J]. Proceedings of the IEEE, 2023, 111(3): 257-276. DOI: 10.1109/JPROC.2023.3238524.",
        "[4] ONG S Q, SAFREE A S A, NGIAM A R, et al. Practical use of computer vision for cockroach monitoring in food premises: a case study in North Borneo, Malaysia[J]. Journal of Integrated Pest Management, 2026, 17(1): pmag007. DOI: 10.1093/jipm/pmag007.",
        "[5] ZHAO Y, LV W, XU S, et al. DETRs Beat YOLOs on Real-time Object Detection[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024: 16965-16974. DOI: 10.1109/CVPR52733.2024.01605.",
        "[6] 潘晓英, 贾凝心, 穆元震, 等. 小目标检测研究综述[J]. 中国图象图形学报, 2023, 28(9): 2587-2615. DOI: 10.11834/jig.220455.",
        "[7] Ultralytics. YOLOv8 & YOLOv5u Model Documentation[EB/OL]. https://docs.ultralytics.com/models/yolov8/, https://docs.ultralytics.com/models/yolov5/.",
        "[8] 谭泗桥, 陈涵, 朱磊, 等. 基于改进YOLOv8m的稻田害虫识别方法[J]. 农业工程学报, 2025, 41(2): 185-195. DOI: 10.11975/j.issn.1002-6819.202406125.",
    ]
    for ref in refs:
        b.para(ref, size=10.5, indent=False, line_spacing=1.2, align=W.LEFT, space_after=2.5)

    b.h2("4.6 问题与改进、结论与学习体会初稿")
    b.para(
        "问题与改进、结论要点：本实验以 YOLOv10n 为主线，在 1384 图 / 1416 框数据集上完成三模型原生对照与单因素优化。尺度增强组（scale=0.75）在不增加部署计算量的条件下，将通用验证集 mAP@0.5:0.95 由 54.43% 提至 59.08%，并将 80 张厨房实拍终测 mAP@0.5:0.95 由 42.66% 提至 47.70%（mAP@0.5 达 78.14%）。后续若继续迭代，重点在两处：一是补充暗光与远景小目标厨房样本，解决 001294.jpg 这类低分漏检；二是补充弯曲细长蛇身及空厨房负样本，压低墙角木纹等背景误报并评估空场景误报率。"
    )
    b.para("课程学习体会初稿（待第 16 周本人核对定稿，约 1060 字）", size=11.5, bold=True, indent=False, keep=True, space_before=5, space_after=3)
    b.para(
        "刚接《基于 YOLOv10 的智能厨房目标检测》这个题目时，我对目标检测基本没什么概念，原本以为把图片放进现成模型里跑完训练、改改学习率就能出不错的结果。从 M1 一路做到 M5 才真正明白，数据和评测口径比盲目调参重要得多。M1 统计 640 输入下的目标短边中位数时，通用训练集里鼠类有 207.8 像素，动物大多像近景特写；到了 80 张厨房实拍测试集，鼠类短边中位数直接掉到 139.8 像素，目标常常缩在墙角或设备底下。看到这组数字后我才真搞懂，模型换到厨房里掉点并不是随机波动，而是用近景特写练出来的权重去测远景画面，本身就存在明显的尺度落差。"
    )
    b.para(
        "这几周真卡住我的地方有两处。第一处是 M2 准备加载 COCO 预训练权重时，数据里鼠类的英文标签叫 mouse，而 COCO 预训练类别里的 mouse 指的是电脑鼠标。如果不关类别重映射，训练一开始分类就会错位，查完 Ultralytics 参数说明后，全流程统一锁成 cls_remap=False 才稳住。第二处卡得更久，出在 M3 和 M4 衔接时：M2 第 73 轮 YOLOv10n 训练日志里验证集 mAP@0.5:0.95 是 58.54%，用默认兼容路径独立验证是 58.42%，到了 M4 按原生端到端模式显式设成 nms=False 后，同一份权重直接变成 54.43%，差了 3.99 个百分点。当时我还反复查是不是自己写错了验证代码，后来对照框架源码和 M3 第 10 轮的两种结果（19.19% 对 13.46%）逐批核对，才搞清楚默认路径走了带 NMS 的兼容分支，而 YOLOv10 原生推理只走一对一分支。把这件事弄透后，三组模型才算真正按各自的原生方式比出高低。"
    )
    b.para(
        "M5 的两组单因素对照也打破了我原本的直觉。我本来觉得小目标看不清，把输入尺寸从 640 拉到 768 应该能涨点，结果实测鼠类 AP 虽然涨了 4.65 个百分点，但其余三类全往下掉，整体 mAP@0.5:0.95 反倒从 54.43% 降到 54.06%，显存还冲到 3.66 GiB，单图推理慢了 0.81 毫秒，只好放弃。反而是保持 640 输入、把训练随机缩放幅度从 0.50 放宽到 0.75，通用验证集升到 59.08%，80 张厨房终测从 42.66% 升到 47.70%，鼠类命中数从 8/20 涨到 13/20。不过翻看失败样本图也挺清醒：001294.jpg 暗角小鼠其实框准了位置（IoU=0.598），只是置信度只有 0.126，过不了 0.30 的锁定阈值；001191.jpg 弯曲细蛇只框住了下半截；验证集多鼠图 000511.jpg 还是 0/4 没分开；另外 80 张厨房测试图全都含有目标，还没测过空厨房会不会误报警。这些短板靠调一个缩放参数是治不了的。"
    )
    b.para(
        "自学方法上，这学期从零摸索完整流程，我主要靠几件事互相印证：先对着 Wang 等人的 YOLOv10 论文和 Ultralytics 文档查清参数和推理路径的区别，再把预测框和匹配结果存成 JSON 画图复盘；遇到环境报错、写脚本草稿或润色英文和文字时也会用 AI 辅助，但每次都在本机亲自重跑、逐张核对图片和数字。后面如果继续做这类项目或者准备毕业设计，我不会等训完模型再去硬调阈值，而是在采集和整理数据时就优先把暗光远景、细长目标和空场景负样本补齐，先把数据基础打实再考虑改模型结构。"
    )

    b.h2("4.7 格式规范与可复现性检查")
    b.para("按《期末考核要求》第九条及代码实现评分标准，对当前整合状态逐项核对如表 4-4。")
    b.tab(
        "表4-4　总报告格式规范与可复现性核查表",
        [
            ["核查项", "课程要求标准", "当前核查状态"],
            ["字体与行距", "正文宋体小四、英文 Times New Roman、1.5 倍行距；表题/图题宋体五号", "M6 字体已统一并沿用 M4/M5 紧凑行距；第16周总报告定稿时统一调整为 1.5 倍行距。"],
            ["页眉与页码", "页眉统一课程名；封面与成绩表无页码，摘要罗马数字，正文第1章起阿拉伯数字", "第16周在总报告模板中通过分节符设置三段页码。"],
            ["公式格式", "Word 公式编辑器录入，居中、右侧按章编号如（4-1），不贴截图", "第16周在总报告第4章补齐 IoU、Precision、Recall、AP、mAP 公式对象。"],
            ["数据与脚本路径", "提供数据放置路径、环境依赖与可复现运行脚本，核心函数含 docstring", "各阶段脚本均位于对应目录，figures_m6.py 已补全 docstring 与路径说明。"],
            ["Git 与 AI 声明", "覆盖第8—16周至少8次有意义提交；附录附 4 列《AI使用声明表》", "截至节点 1983f32 已完成 10 次主要里程碑提交（后续修订见仓库日志）；AI 声明已更新。"],
        ],
        widths=[2.6, 5.7, 6.1],
        font_size=9.0,
        center_cols={0},
    )

    # ==================== 第 5 章（自然衔接） ====================
    b.h1("5 本周结论与第16周衔接")

    b.h2("5.1 本周初步结论与待完善清单")
    b.para(
        "截至本周，项目已整理 9 张图表（含新增的厨房优化前后同图检测框对比图与技术路线图）、中英文摘要（含 6 个关键词及中文对照）、三模型对比英文章节（含完整中文对照）、4 篇近 3 年英文文献引用核对表、总报告 8 章目录以及学习体会初稿。第 16 周需完成的完善项已归档至附录 D，主要为合并总报告正文、插入 Word 公式编辑器公式、设置分节页码、整理一键复现 README 与制作答辩 PPT。"
    )

    b.h2("5.2 第16周定稿、代码仓库整理与答辩PPT准备")
    b.para(
        "第 16 周（里程碑 M7，截止 2027-01-03 23:59）按两项附件提交：附件 1 为含七项完整材料的压缩包（人工智能2411-241003660702-沈亦博-基于YOLOv10的智能厨房目标检测.zip），包含最终报告 Word 版与 PDF 版、代码仓库链接及运行说明、全周期实验日志、甘特图与里程碑达成表、英文文献清单及阅读笔记、完整版《AI 使用声明表》以及 8—12 页答辩 PPT；附件 2 为单独提交的最终报告文件（提交前核对学习通说明中 Word/PDF 格式要求，确保与压缩包内版本完全一致）。答辩 PPT 计划安排 10 页，依次覆盖选题背景、跨场景数据与尺度分析、清洗与增强、三模型原理与公平对比、YOLOv10n 单因素优化、厨房实拍终测、可视化与错例归因、英文文献引用以及总结与问答准备。"
    )

    b.h2("5.3 实验日志、代码仓库提交记录与AI使用声明检查")
    b.para(
        "本周已核对截至第 15 周的实验日志（附录 E 表 E-1）、本地 Git 仓库截至 1983f32 的 10 次主要里程碑提交记录（表 E-2，后续排版微调提交以仓库实时日志为准，已满足 ≥8 次要求）以及 4 列格式《AI 使用声明表》（附录 F 表 F-1）。核查重点包括三模型验证指标、单因素消融数值、厨房终测命中与误报计数以及图 2-1 至图 4-1 的编号对应关系。"
    )

    # ==================== 附录 A（自然衔接，杜绝前页孤行空白） ====================
    b.h1("附录A 图表集清单与图表说明")
    b.para("表 A-1 分 18 行汇总第二阶段至 M6 全周期共 20 张主要图表（前期 19 张与 M6 新增 1 张）及其生成脚本与用途说明，供第 16 周总报告与答辩 PPT 选用。", indent=False)
    b.tab(
        "表A-1　M1—M6 全项目图表集清单与复现脚本说明",
        [
            ["阶段", "文件名", "图表内容说明", "生成脚本 / 来源"],
            ["二阶段", "stage2_image1.png", "YOLOv10 训练双重标签分配与端到端推理示意图", "第二阶段双图完成版；figures_m6.py 提取"],
            ["二阶段", "stage2_image2.png", "本项目全流程技术路线图（M1—M7）", "第二阶段双图完成版；figures_m6.py 提取"],
            ["M1", "图4-1.png", "三划分含四类动物的图片数量分布", "第三阶段-数据获取与EDA/eda.py"],
            ["M1", "图4-2.jpg", "通用验证集与厨房实拍四类样本及标注框对照", "第三阶段-数据获取与EDA/eda.py"],
            ["M1", "图4-3.png", "23 张历史疑点图的人工复核处理分布", "第三阶段-数据获取与EDA/eda.py"],
            ["M1", "图4-4.png", "三划分四类目标面积占比与 640 短边中位数对比", "第三阶段-数据获取与EDA/eda.py"],
            ["M2", "图1-1.png", "数据清洗前后四类图像数与各划分框数对比", "第四阶段-数据清洗与基线复现/make_m2_figures.py"],
            ["M2", "图2-1.jpg", "真实训练样本 Letterbox 与在线数据增强效果", "第四阶段-数据清洗与基线复现/make_m2_figures.py"],
            ["M2", "图3-1.png", "YOLOv10n 基线 100 轮损失与验证 mAP 收敛曲线", "第四阶段-数据清洗与基线复现/make_m2_figures.py"],
            ["M2", "图4-1.png", "YOLOv10n 基线验证集四类 AP 柱状图", "第四阶段-数据清洗与基线复现/make_m2_figures.py"],
            ["M2", "图4-2.jpg", "YOLOv10n 基线通用验证集典型错例诊断图", "第四阶段-数据清洗与基线复现/make_m2_figures.py"],
            ["M3", "loss.png / metrics.png", "三候选模型前 10 轮损失与指标收敛曲线（2张）", "第五阶段-模型设计与初步训练/collect_m3.py"],
            ["M4", "compare.png", "三模型 100 轮原生验证总体指标与四类 AP 对比", "第七阶段-优化与失败归因/figures_m5.py"],
            ["M4", "threshold.png", "8 档置信度阈值 F1 曲线与调参前后对比", "第七阶段-优化与失败归因/figures_m5.py"],
            ["M4", "mice.png", "验证图 000511.jpg 多鼠遮挡三模型检测对比", "第七阶段-优化与失败归因/figures_m5.py"],
            ["M5", "ablation.png", "YOLOv10n 通用验证集单因素消融双联图", "第七阶段-优化与失败归因/figures_m5.py"],
            ["M5", "kitchen_compare.png", "80 张厨房实拍终测四模型综合与分项对比", "第七阶段-优化与失败归因/figures_m5.py"],
            ["M5/M6", "cases.png / kitchen_before_after.png", "厨房失败案例诊断图与优化前后同图检测框对比（2张）", "figures_m5.py / 第八阶段 figures_m6.py"],
        ],
        widths=[1.35, 3.65, 5.2, 4.4],
        font_size=8.4,
        center_cols={0},
    )
    b.para(
        "M6 新增图表脚本说明：第八阶段-可视化与英文写作/figures_m6.py 运行于 Test_1 环境（Pillow 12.3.0），数据输入路径为 数据集/厨房四类_训练就绪版/images/test/ 与 第七阶段-优化与失败归因/kitchen/{yolov10n,scale075}/predictions.json，结果输出至 第八阶段-可视化与英文写作/figures/。核心函数 draw_single_image() 实现单图缩放、真值绿框与过阈值预测橙框绘制，plot_kitchen_before_after() 生成 2×3 对比图 kitchen_before_after.png，extract_stage2_diagrams() 从第二阶段双图完成版定稿文档提取原理图与技术路线图。配色与防重叠标签排版沿用第七阶段 figures_m5.py，修改为双行同图上下对照布局并补充中文行标题与统一底部图例。",
        size=10.5,
        indent=True,
        line_spacing=1.18,
    )

    # ==================== 附录 B ====================
    b.h1("附录B 英文摘要、英文章节及中文对照")
    b.para(
        "完整的英文摘要（含 6 个分号隔开关键词）与对应中文摘要、以及选写的第五章 5.2 节英文正文（含 Table 3-1）与逐段中文对照，已在正文第 3.1 节和第 3.2 节成对排布。为便于总报告定稿与答辩核查中英文术语一致性，表 B-1 汇总本文统一使用的核心专业术语与指标缩写。"
    )
    b.tab(
        "表B-1　中英文核心专业术语与评价指标统一对照表",
        [
            ["中文术语", "英文标准表达", "使用位置"],
            ["端到端一对一检测头", "End-to-end one-to-one detection head", "摘要、第3章、第4/5章"],
            ["非极大值抑制", "Non-Maximum Suppression (NMS)", "摘要、第3章、第4/5章"],
            ["交并比", "Intersection over Union (IoU)", "摘要、第3章、第5/7章"],
            ["平均精度均值（多阈值）", "mAP@0.5:0.95", "全文指标表与图表"],
            ["微平均 F1 分数", "Micro-averaged F1 score (micro-F1)", "摘要、第3章、第5/6章"],
            ["跨场景评估", "Cross-scene evaluation", "摘要、第1/2/6章"],
            ["随机缩放增强", "Random scale augmentation", "摘要、第3/6章"],
            ["四类目标名称", "centipede / cockroach / mouse / snake", "全文中英文图、表与代码"],
        ],
        widths=[3.8, 5.8, 3.8],
        font_size=9.0,
        center_cols={2},
    )

    # ==================== 附录 C ====================
    b.h1("附录C 英文文献清单与阅读笔记（含引用位置）")
    b.para("以下四篇英文文献均发表于 2023—2026 年顶会或核心期刊，第二阶段已精读并形成笔记，本阶段核对其在总报告中的具体引用位置如下：", indent=False)
    b.tab(
        "表C-1　近3年英文科技文献精炼阅读笔记与总报告引用位置",
        [
            ["文献", "核心内容与方法要点", "对本项目的直接作用与引用位置"],
            ["[2] Wang A 等 (2024), NeurIPS", "提出一致的双重标签分配（训练期一对多+一对一并行，推理期仅保留一对一分支）与效率-精度驱动架构，实现免 NMS 实时检测。", "确立本项目主线模型 YOLOv10n，为理解 M4 中双检测头推理路径设计（本地实测两条路径相差 3.99 个百分点，原生后处理耗时 0.358 ms）提供结构依据。引用：第 1、4、5、6 章。"],
            ["[3] Zou Z 等 (2023), Proc. IEEE", "系统梳理目标检测演进、多尺度特征融合与 COCO 多 IoU 阈值 AP 评价体系，总结小目标特征丢失与密集遮挡难点。", "作为本项目选取 mAP@0.5:0.95 主指标、NMS IoU 阈值设定及分析验证集小目标/多鼠遮挡的理论依据。引用：第 1、4、5 章。"],
            ["[4] Ong S Q 等 (2026), JIPM", "在 97 处真实餐饮场所布设粘捕板采集蟑螂图像，对比多代 YOLO 模型并结合现场背景讨论实用监测流程。", "提供餐饮/厨房害虫视觉监测的实际应用参照，印证实验室/通用图到真实厨房环境的域落差问题。引用：第 1、2、6 章。"],
            ["[5] Zhao Y 等 (2024), CVPR", "提出 RT-DETR 实时端到端检测框架，指出在对比实时检测器速度时必须把 NMS 后处理开销纳入统一端到端时延口径。", "指导本项目在 M4 中区分纯前向耗时、后处理耗时与 batch=1 端到端总时延，避免只看前向速度得出片面结论。引用：第 1、4 章。"],
        ],
        widths=[3.0, 5.4, 6.0],
        font_size=8.8,
        center_cols=set(),
    )

    # ==================== 附录 D ====================
    b.h1("附录D 报告初稿待修改清单")
    b.tab(
        "表D-1　第 16 周总报告定稿前待完善与核对清单",
        [
            ["序号", "待完善事项", "涉及位置", "计划完成方式"],
            ["1", "基于 M6 已定稿图表、英文内容与 8 章目录，完成正文合并与重复段删减", "总报告正文", "将 M1—M6 各阶段内容整合入最终总报告模板。"],
            ["2", "使用 Word 公式编辑器补录 IoU、Precision、Recall、AP、mAP 公式并右侧按章编号", "总报告第 4 章", "按考核要求第九条第 5 款录入，不贴公式截图。"],
            ["3", "设置三段分节页码并更新自动目录（封面/成绩表无页码、摘要罗马、正文阿拉伯）", "总报告全篇", "在 Word 中插入分节符并刷新目录与图表编号。"],
            ["4", "由本人复核并定稿 800—1200 字课程学习体会", "总报告学习体会", "基于 M6 第 4.6 节初稿，补充个人复盘细节后定稿。"],
            ["5", "整理代码仓库 README 运行说明并补全第 8—16 周甘特图与里程碑达成表", "M7 附件 1 压缩包", "核对仓库链接可访问性、环境依赖与数据路径。"],
            ["6", "制作 8—12 页答辩 PPT 并同步核对 Word/PDF 双版本最终报告一致性", "M7 附件 1 与附件 2", "直接复用本阶段锁定图表，进行一次计时试讲。"],
        ],
        widths=[1.15, 5.2, 2.8, 5.25],
        font_size=8.8,
        center_cols={0, 2},
    )

    # ==================== 附录 E ====================
    b.h1("附录E 实验日志摘录与代码仓库提交记录")
    b.tab(
        "表E-1　截至第 15 周（M6）项目关键实验日志摘录",
        [
            ["日期", "阶段", "完成任务与实测结果", "发现问题与处理"],
            ["2026-11-27", "二阶段", "完成 4 篇英文与 2 篇中文核心文献精读，绘制 YOLOv10 原理图与技术路线图。", "确认数据需分离通用训练/验证与独立厨房测试集。"],
            ["2026-11-30", "M1—M2", "完成 1384 图/1416 框 EDA，逐张复核 23 张疑点图并按结果保留、修正或排除；复现 YOLOv10n 100 轮基线（兼容验证 58.42%）。", "发现 COCO mouse 鼠标标签错配，统一锁定 cls_remap=False。"],
            ["2026-12-09", "M3", "完成 YOLOv10n、YOLOv8n、YOLOv5nu 前 10 轮初训与原生/兼容口径核查。", "确认 YOLOv10n 原生一对一分支与兼容 NMS 存在口径差，后续统一按原生模式对比。"],
            ["2026-12-14", "M4—M5", "完成三模型 100 轮原生对比（v8n 57.68% > v5nu 55.60% > v10n 54.43%）；完成 768 与 0.75 单因素消融及 80 图厨房一次性终测（0.75 组 47.70%）。", "输入分辨率提高至 768 后，验证集 mAP@0.5:0.95 下降 0.37 个百分点，峰值显存增至 3.66 GiB，未予采用；归档三例厨房失败诊断图。"],
            ["2026-12-14", "M6", "归档 M6 官方模板；编写 figures_m6.py 生成厨房优化前后检测框对比图并提取技术路线图；完成中英文摘要、三模型对比英文章节、总报告 8 章架构与学习体会初稿。", "复核预测结果后，修正了 001295.jpg 的误分类说明。"],
        ],
        widths=[1.95, 1.45, 5.9, 5.1],
        font_size=8.6,
        center_cols={0, 1},
    )

    b.tab(
        "表E-2　本地 Git 代码仓库截至 1983f32 的 10 次主要里程碑提交记录（后续修订见仓库实时日志）",
        [
            ["提交哈希", "提交日期", "提交说明"],
            ["88afe91", "2026-11-30", "M1: 添加数据核验与EDA脚本及全量统计结果"],
            ["479f30c", "2026-11-30", "M2: 添加数据清洗脚本、统一预处理配置与YOLOv10n基线训练评测脚本"],
            ["0b840b3", "2026-12-09", "M3: 复用M2配置的候选模型初训与逐轮记录绘图"],
            ["98f0798", "2026-12-09", "M3: 断点续训、十轮记录与原生模式验证"],
            ["3904e2a", "2026-12-09", "M3: 使用训练环境自带的 YAML 读取器生成核查图表"],
            ["4954ab3", "2026-12-09", "M3: 升级全中文图表脚本并归档逐轮汇总与原生验证结果"],
            ["734d3ab", "2026-12-14", "M4: 统一三模型原生验证、记录阈值对照与本机时延"],
            ["c84b34c", "2026-12-14", "M5: 保存两组单因素实验、验证选模清单与厨房终测记录"],
            ["69e0de7", "2026-12-14", "M4/M5: 更新全中文双联科研绘图脚本并保持 cases.py 兼容"],
            ["1983f32", "2026-12-14", "M6: 添加厨房优化前后检测框对比脚本 figures_m6.py 与 M6 报告排版脚本 report_m6.py"],
        ],
        widths=[2.0, 2.2, 10.2],
        font_size=8.6,
        center_cols={0, 1},
    )

    # ==================== 附录 F（自然紧凑，确保整表不跨页） ====================
    b.h1("附录F AI使用声明表（相关部分）")
    b.tab(
        "表F-1　M6 阶段 AI 工具使用声明表",
        [
            ["工具名称", "使用场景", "涉及章节或文件", "本人核实与修改部分"],
            ["Antigravity (Gemini)", "辅助编写厨房优化前后检测框对比脚本与 Word 排版脚本草稿。", "figures_m6.py、report_m6.py", "本人确定展示样本（001296/001295/001276）、锁定阈值 0.30 与图例配色，在本地运行脚本并逐图核查检测框与列标题（修正 001295 误判描述）。"],
            ["Antigravity (Gemini)", "辅助进行英文摘要与第五章英文章节的语法润色，协助梳理学习体会初稿提纲并整理报告核查表。", "第 3 章、第 4 章、附录 A—E", "本人提供全部 M1—M5 锁定实验数据、文献清单、章节设计及个人真实实验反思要点，逐项核对中英文指标数值、文献年份与图表编号，并对学习体会初稿逐句审阅修改。"],
        ],
        widths=[2.4, 3.4, 2.8, 5.8],
        font_size=8.8,
        center_cols={0},
    )

    b.save(OUT_DOCX)
    print(f"OK: 已重新生成 M6 报告 -> {OUT_DOCX} ({OUT_DOCX.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_m6_report()
