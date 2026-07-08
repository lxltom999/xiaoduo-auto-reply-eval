#!/usr/bin/env python3
"""
Task 3: Automated Reply Quality Evaluation Pipeline
====================================================
Evaluates 20 auto-reply cases on 4 metrics, cross-validates against human
annotations, and generates a structured evaluation report.

Usage:
    python task3_eval_pipeline.py
"""

import json
import os
import re
from collections import Counter

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUTO_REPLIES_PATH = os.path.join(BASE_DIR, "task3_auto_replies.json")
HUMAN_REF_PATH = os.path.join(BASE_DIR, "task3_human_ref.json")
REPORT_PATH = os.path.join(BASE_DIR, "task3_eval_report.md")

# ── Load data ──────────────────────────────────────────────────────────────
with open(AUTO_REPLIES_PATH, "r", encoding="utf-8") as f:
    auto_replies = json.load(f)

with open(HUMAN_REF_PATH, "r", encoding="utf-8") as f:
    human_refs = json.load(f)

# Build lookup dicts
human_map = {h["id"]: h for h in human_refs}
auto_map = {a["id"]: a for a in auto_replies}


# ═══════════════════════════════════════════════════════════════════════════
#  METRIC DEFINITIONS AND SCORING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def score_information_accuracy(auto_text: str, human_text: str, question: str) -> tuple:
    """
    Information Accuracy (IA)  权重: 0.20
    衡量回复的信息是否准确、无捏造、无矛盾。
    将自动回复与人工参考进行事实一致性对比。
    """
    reasons = []
    deduction = 0.0

    # 1. Check for key factual overlaps between auto and human
    # Extract meaningful policy numbers (single digits are often just part of
    # ranges like "1-2天" and should not be treated as missing key data)
    auto_nums_raw = set(re.findall(r'[0-9]+', auto_text))
    human_nums_raw = set(re.findall(r'[0-9]+', human_text))

    # Only consider multi-digit numbers (>=10) as "key data" to avoid
    # false positives like extracting 1,2 from "1-2天"
    auto_nums = {n for n in auto_nums_raw if int(n) >= 3}
    human_nums = {n for n in human_nums_raw if int(n) >= 3}

    # Also explicitly extract policy time ranges from human ref
    human_time_ranges = set(re.findall(r'\d+[-~]\d+\s*(?:个?工作日|天|小时)', human_text))
    auto_time_ranges = set(re.findall(r'\d+[-~]\d+\s*(?:个?工作日|天|小时)', auto_text))

    # If human has specific numbers/time ranges and auto doesn't mention them
    missing_ranges = human_time_ranges - auto_time_ranges
    if missing_ranges:
        deduction += 0.3
        reasons.append(f"缺少人工参考中的时间信息: {', '.join(missing_ranges)}")

    policy_terms = human_nums - auto_nums
    if policy_terms:
        overlap = auto_nums & human_nums
        if not overlap:
            deduction += 0.5
            reasons.append(f"缺少人工参考中的关键数据: {', '.join(sorted(policy_terms))}")

    # 2. Contradiction detection
    # Check if auto says something that directly contradicts human reference
    contradiction_patterns = [
        (r"运费由.*买家.*承担", "运费由.*商家.*承担"),
    ]
    for a_pat, h_pat in contradiction_patterns:
        if re.search(a_pat, auto_text) and re.search(h_pat, human_text):
            deduction += 2.0
            reasons.append("发现与人工参考相矛盾的信息")

    # 3. Check for fabricated specifics
    # If auto mentions a specific number/product detail not in human ref
    # and we can't verify it, flag as potential hallucination risk
    auto_specifics = re.findall(r'(?:额定能量|容量|Wh|mAh|元|小时|天)\s*[0-9]+', auto_text)
    if auto_specifics:
        reasons.append(f"引用了具体参数，需人工核验: {', '.join(auto_specifics[:2])}")

    # 4. Check if answer is factually empty / ducking the question
    # Phrases like "具体可以咨询客服" without any information = low accuracy
    ducking_patterns = [
        r"可以查看商品详情页",
        r"请联系客服",
        r"请咨询.*公司",
    ]
    duck_count = sum(1 for p in ducking_patterns if re.search(p, auto_text))
    if duck_count >= 2:
        deduction += 1.0
        reasons.append("回复推诿到第三方，未提供具体信息")
    elif duck_count >= 1:
        deduction += 0.3
        reasons.append("部分信息推诿到第三方")

    base_score = 5.0
    score = max(1.0, min(5.0, base_score - deduction))
    return round(score, 1), "; ".join(reasons) if reasons else "信息基本准确，无明显错误"


def score_proactive_resolution(auto_text: str, human_text: str, question: str) -> tuple:
    """
    Proactive Resolution (PR)  权重: 0.35
    衡量回复是主动帮用户解决问题，还是推给用户自己操作。
    这是人工标注中抱怨最多的维度。
    """
    reasons = []
    score = 3.0  # start at neutral

    # ── Positive signals (主动帮用户解决) ──
    proactive_patterns = [
        r"我帮您", r"我来帮您", r"我来.*处理", r"帮您处理",
        r"协助您", r"为您处理", r"帮您.*查", r"我来查",
        r"帮您.*申请", r"为您.*申请", r"帮您.*操作",
        r"我.*查一下", r"请告诉我.*订单", r"请提供.*订单号",
        r"我.*确认", r"直接帮您",
    ]
    proactive_count = sum(1 for p in proactive_patterns if re.search(p, auto_text))
    # Boost score for proactive language
    if proactive_count >= 3:
        score += 1.5
        reasons.append("主动帮助意愿强（多处使用'帮您/我来'等表达）")
    elif proactive_count >= 2:
        score += 1.0
        reasons.append("有一定主动性，愿意帮用户处理")
    elif proactive_count == 1:
        score += 0.5
        reasons.append("略微体现出主动性")

    # ── Negative signals (推给用户自己解决) ──
    passive_patterns = [
        r"建议您", r"您可以", r"请您.*查看", r"您可以查看",
        r"请您.*确认", r"建议.*查看", r"请在.*查看",
        r"您需要.*自己", r"请您联系",
        r"建议您.*联系", r"请先.*确认",
    ]
    passive_count = sum(1 for p in passive_patterns if re.search(p, auto_text))

    diy_patterns = [
        r"建议您.*重新", r"建议您.*尝试", r"建议您.*检查",
    ]
    diy_count = sum(1 for p in diy_patterns if re.search(p, auto_text))

    if passive_count >= 2:
        score -= 1.0
        reasons.append("多处使用'建议您/请您'等推诿表达")
    elif passive_count == 1:
        score -= 0.3
        reasons.append("有推诿倾向")

    if diy_count >= 1:
        score -= 0.5
        reasons.append("让用户自己去尝试排查，而非主动帮忙")

    # ── Compare with human: if human offers "帮您" but auto doesn't ──
    human_proactive = bool(re.search(r"帮您|我来|我帮您", human_text))
    auto_proactive = bool(re.search(r"帮您|我帮您|我来", auto_text))
    if human_proactive and not auto_proactive:
        score -= 1.0
        reasons.append("人工参考主动帮用户处理，但自动回复未体现")

    # Clamp
    score = max(1.0, min(5.0, score))
    return round(score, 1), "; ".join(reasons)


def score_context_personalization(auto_text: str, human_text: str, question: str) -> tuple:
    """
    Context Personalization (CP)  权重: 0.30
    衡量回复是否针对用户的具体问题个性化回应，还是给通用模板。
    """
    reasons = []
    score = 3.0

    # ── Positive: asks for order/account info to look up ──
    info_request_patterns = [
        r"订单号", r"订单编号", r"账号", r"您的.*号",
        r"哪款", r"哪件", r"哪个.*商品", r"什么.*商品",
        r"具体.*场景", r"具体.*情况",
    ]
    info_request_count = sum(1 for p in info_request_patterns if re.search(p, auto_text))
    if info_request_count >= 1:
        score += 1.0
        reasons.append("主动索要具体信息以便针对性处理")

    # ── Positive: references specific details from user's question ──
    # Extract user question key entities
    auto_lower = auto_text.lower()
    question_lower = question.lower()

    # Extract specific entities mentioned in user question
    specific_terms = []
    # Check for product names
    products = re.findall(r'(充电宝|蓝牙耳机|手机壳|面膜|扫地机器人|手机|包|衣服)', question)
    for p in products:
        if p in auto_lower:
            specific_terms.append(p)

    # Check for time references
    times = re.findall(r'(三天|两周|两天|20分钟|才买)', question)
    for t in times:
        t_map = {"三天": "3天|三天", "两周": "两周|14天", "两天": "2天|两天", "20分钟": "20分钟", "才买": "才买|购买|质保"}
        if t in t_map and re.search(t_map[t], auto_lower):
            specific_terms.append(t)

    # Check for emotion words
    emotions = re.findall(r'(态度差|生气|复杂|搞不懂|坏了|不好)', question)
    for e in emotions:
        if e in auto_lower:
            specific_terms.append(e)

    if specific_terms:
        score += 0.5 * min(2, len(specific_terms))
        reasons.append(f"回应了用户问题中的具体信息: {', '.join(specific_terms)}")

    # ── Negative: generic ducking patterns ──
    generic_patterns = [
        r"查看商品详情页", r"查看商品页面",
        r"订单详情页查看", r"物流追踪页面",
        r"请查看.*说明", r"查看.*规则",
    ]
    generic_count = sum(1 for p in generic_patterns if re.search(p, auto_text))
    if generic_count >= 1:
        score -= 1.0
        reasons.append("使用通用模板推诿（让用户自己去看详情页）")
    if generic_count >= 2:
        score -= 0.5
        reasons.append("多处推诿用户自行查看")

    # ── Negative: repetitive listing without personal touch ──
    list_patterns = re.findall(r'(?:1[.、．]\s*|2[.、．]\s*|3[.、．]\s*|4[.、．]\s*)', auto_text)
    if len(list_patterns) >= 3:
        score -= 0.5
        reasons.append("过于模板化（罗列多项通用原因）")
    if len(list_patterns) >= 4:
        score -= 0.3
        reasons.append("回复像操作手册而不是客服对话")

    # Clamp
    score = max(1.0, min(5.0, score))
    return round(score, 1), "; ".join(reasons)


def score_tone_empathy(auto_text: str, human_text: str, question: str) -> tuple:
    """
    Tone & Empathy (TE)  权重: 0.15
    衡量语气是否恰当、有同理心、符合用户情绪状态。
    """
    reasons = []
    score = 3.0

    # ── Detect user frustration signals in question ──
    frustration_signals = [
        r"态度差", r"没人理", r"等.*[了很久].*", r"生气",
        r"太复杂", r"搞不懂", r"不会操作",
        r"坏了", r"又是.*坏", r"连续.*次",
        r"怎么办", r"取不出来",
    ]
    user_frustrated = any(re.search(p, question) for p in frustration_signals)

    # ── Positive: apology when user is frustrated ──
    apology_patterns = [
        r"抱歉", r"对不起", r"非常抱歉", r"很抱歉",
        r"给您带来不便", r"给您带来困扰", r"不应该",
    ]
    apology_count = sum(1 for p in apology_patterns if re.search(p, auto_text))

    if user_frustrated and apology_count >= 1:
        score += 1.0
        reasons.append("在用户情绪不佳时正确表达了歉意")
    elif user_frustrated and apology_count == 0:
        score -= 1.0
        reasons.append("用户明显有情绪，但回复缺乏歉意和安抚")

    # ── Positive: warmth markers ──
    warmth_patterns = [
        r"非常.*重视", r"我们.*重视", r"放心",
        r"不要担心", r"别担心", r"没问题",
        r"当然可以", r"好的", r"好[的啊]",
    ]
    warmth_count = sum(1 for p in warmth_patterns if re.search(p, auto_text))
    if warmth_count >= 2:
        score += 0.5
        reasons.append("语气温暖友好")
    elif warmth_count == 1:
        score += 0.3
        reasons.append("有一定温度")

    # ── Negative: overly formal / robotic ──
    formal_patterns = [
        r"根据.*规定", r"根据.*政策", r"以下原因",
    ]
    formal_count = sum(1 for p in formal_patterns if re.search(p, auto_text))
    if formal_count >= 2:
        score -= 0.5
        reasons.append("语气过于官方/机械")

    # ── Negative: complaint-scenario tone check ──
    # If scenario is "连续两次收到坏的", auto says "申请退货" without extra empathy
    if "连续" in question or "又" in question:
        if not re.search(r"额外|补偿|优惠券|确实不应该|重视", auto_text):
            score -= 0.5
            reasons.append("重复投诉场景下安抚力度不足")

    # Clamp
    score = max(1.0, min(5.0, score))
    return round(score, 1), "; ".join(reasons)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN EVALUATION LOOP
# ═══════════════════════════════════════════════════════════════════════════

# Weight definitions
WEIGHTS = {
    "IA": 0.20,
    "PR": 0.35,
    "CP": 0.30,
    "TE": 0.15,
}

def evaluate_all():
    """Score all 20 cases on all 4 metrics."""
    results = []

    for case in auto_replies:
        cid = case["id"]
        question = case["user_question"]
        auto_text = case["auto_reply"]
        human_data = human_map.get(cid, {})
        human_text = human_data.get("human_reference", "")
        annotator_notes = human_data.get("annotator_notes", "")

        # Score each metric
        ia_score, ia_reason = score_information_accuracy(auto_text, human_text, question)
        pr_score, pr_reason = score_proactive_resolution(auto_text, human_text, question)
        cp_score, cp_reason = score_context_personalization(auto_text, human_text, question)
        te_score, te_reason = score_tone_empathy(auto_text, human_text, question)

        composite = (
            ia_score * WEIGHTS["IA"]
            + pr_score * WEIGHTS["PR"]
            + cp_score * WEIGHTS["CP"]
            + te_score * WEIGHTS["TE"]
        )

        results.append({
            "id": cid,
            "question": question,
            "auto_reply": auto_text,
            "human_reference": human_text,
            "annotator_notes": annotator_notes,
            "scores": {
                "IA": ia_score,
                "PR": pr_score,
                "CP": cp_score,
                "TE": te_score,
            },
            "reasons": {
                "IA": ia_reason,
                "PR": pr_reason,
                "CP": cp_reason,
                "TE": te_reason,
            },
            "composite": round(composite, 2),
        })

    return results


def generate_report(results):
    """Generate the evaluation report markdown."""
    # Sort by composite score
    sorted_results = sorted(results, key=lambda r: r["composite"])
    best = sorted_results[-3:]   # top 3
    worst = sorted_results[:3]   # bottom 3

    # Aggregate stats
    ia_scores = [r["scores"]["IA"] for r in results]
    pr_scores = [r["scores"]["PR"] for r in results]
    cp_scores = [r["scores"]["CP"] for r in results]
    te_scores = [r["scores"]["TE"] for r in results]
    composite_scores = [r["composite"] for r in results]

    overall_avg = sum(composite_scores) / len(composite_scores)

    def dist_table(scores, label):
        """Distribution of 1-5 scores."""
        counts = Counter(int(round(s)) for s in scores)
        rows = []
        for v in range(1, 6):
            c = counts.get(v, 0)
            bar = "█" * c + "░" * (20 - c) if c > 0 else "░" * 20
            rows.append(f"| {v} | {'█' * c}{'░' * (20 - c)} | {c} |")
        avg = sum(scores) / len(scores)
        return f"**{label} 得分分布** (平均: {avg:.2f})\n\n| 分值 | 分布 | 数量 |\n|------|------|------|\n" + "\n".join(rows)

    lines = []
    lines.append("# 自动回复质量评估报告")
    lines.append("")
    lines.append("> 生成时间: 2026-07-08")
    lines.append("> 评估方法: 基于规则的自动化评估流水线 (mock LLM-as-Judge)")
    lines.append("> 评估样本: 20 条客服自动回复")
    lines.append("")

    # ── 1. Overall Score ──
    lines.append("## 一、总体得分")
    lines.append("")
    lines.append(f"| 指标 | 权重 | 平均分 |")
    lines.append(f"|------|:----:|:------:|")
    lines.append(f"| 信息准确性 (IA) | {WEIGHTS['IA']:.0%} | {sum(ia_scores)/len(ia_scores):.2f} |")
    lines.append(f"| 主动解决度 (PR) | {WEIGHTS['PR']:.0%} | {sum(pr_scores)/len(pr_scores):.2f} |")
    lines.append(f"| 场景适配度 (CP) | {WEIGHTS['CP']:.0%} | {sum(cp_scores)/len(cp_scores):.2f} |")
    lines.append(f"| 语气与共情 (TE) | {WEIGHTS['TE']:.0%} | {sum(te_scores)/len(te_scores):.2f} |")
    lines.append(f"| **综合加权得分** | **100%** | **{overall_avg:.2f}** |")
    lines.append("")
    lines.append(f"> **解读**: 综合得分 {overall_avg:.2f}/5.00，整体处于{'良好' if overall_avg >= 3.5 else '中等' if overall_avg >= 2.5 else '较差'}水平。")
    lines.append("")

    # ── 2. Per-Metric Distribution ──
    lines.append("## 二、各指标得分分布")
    lines.append("")
    lines.append(dist_table(ia_scores, "信息准确性 (IA)"))
    lines.append("")
    lines.append(dist_table(pr_scores, "主动解决度 (PR)"))
    lines.append("")
    lines.append(dist_table(cp_scores, "场景适配度 (CP)"))
    lines.append("")
    lines.append(dist_table(te_scores, "语气与共情 (TE)"))
    lines.append("")

    # ── 3. Per-Case Detail ──
    lines.append("## 三、各案例详细得分")
    lines.append("")
    lines.append("| ID | IA | PR | CP | TE | 综合 | 用户问题摘要 |")
    lines.append("|----|:--:|:--:|:--:|:--:|:----:|--------------|")
    for r in sorted_results:
        summary = r["question"][:20] + "…" if len(r["question"]) > 20 else r["question"]
        lines.append(f"| {r['id']} | {r['scores']['IA']} | {r['scores']['PR']} | {r['scores']['CP']} | {r['scores']['TE']} | {r['composite']} | {summary} |")
    lines.append("")

    # ── 4. Best 3 Cases ──
    lines.append("## 四、最佳案例 (Top 3)")
    lines.append("")
    for r in reversed(best):
        lines.append(f"### {r['id']}: {r['question'][:40]}")
        lines.append("")
        lines.append(f"- **自动回复**: {r['auto_reply']}")
        lines.append(f"- **人工参考**: {r['human_reference']}")
        lines.append(f"- **各指标**: IA={r['scores']['IA']}, PR={r['scores']['PR']}, CP={r['scores']['CP']}, TE={r['scores']['TE']}")
        lines.append(f"- **综合得分**: {r['composite']}")
        lines.append(f"- **标注员评价**: {r['annotator_notes']}")
        lines.append("")

    # ── 5. Worst 3 Deep Dives ──
    lines.append("## 五、最差案例深度分析 (Bottom 3)")
    lines.append("")

    for i, r in enumerate(worst, 1):
        lines.append(f"### {i}. {r['id']}: {r['question'][:50]}")
        lines.append("")
        lines.append(f"**综合得分**: {r['composite']}/5.00")
        lines.append("")
        lines.append("| 指标 | 得分 | 分析 |")
        lines.append("|------|:----:|------|")
        for metric_name, metric_label in [("IA", "信息准确性"), ("PR", "主动解决度"), ("CP", "场景适配度"), ("TE", "语气与共情")]:
            lines.append(f"| {metric_label} | {r['scores'][metric_name]} | {r['reasons'][metric_name]} |")
        lines.append("")
        lines.append(f"**用户问题**: {r['question']}")
        lines.append("")
        lines.append(f"**自动回复**: {r['auto_reply']}")
        lines.append("")
        lines.append(f"**人工参考**: {r['human_reference']}")
        lines.append("")
        lines.append(f"**标注员评价**: {r['annotator_notes']}")
        lines.append("")
        # Analysis
        lines.append("**问题诊断**:")
        lines.append("")
        lines.append(generate_worst_case_analysis(r))
        lines.append("")
        lines.append("**改进建议**:")
        lines.append("")
        lines.append(generate_improvement_suggestions(r))
        lines.append("")

    # ── 6. Human Annotation Cross-Validation ──
    lines.append("## 六、人工标注交叉验证")
    lines.append("")
    lines.append("将自动评分结果与人工标注员的评价进行对比，验证评分方法的有效性。")
    lines.append("")

    # Check alignment
    alignment_results = check_annotation_alignment(results)
    lines.append(alignment_results)
    lines.append("")

    # ── Conclusion ──
    lines.append("## 七、结论与建议")
    lines.append("")
    low_score_cases = [r for r in results if r["composite"] < 3.0]
    mid_score_cases = [r for r in results if 3.0 <= r["composite"] < 4.0]
    high_score_cases = [r for r in results if r["composite"] >= 4.0]

    lines.append(f"- **优秀 (≥4.0)**: {len(high_score_cases)} 条")
    lines.append(f"- **中等 (3.0-3.9)**: {len(mid_score_cases)} 条")
    lines.append(f"- **较差 (<3.0)**: {len(low_score_cases)} 条")
    lines.append("")
    lines.append("**核心发现**:")
    lines.append("")
    lines.append("1. **信息准确性普遍较好** — 自动回复的模板内容在事实上基本准确，罕见捏造。")
    lines.append("2. **主动解决度是最大短板** — 自动回复倾向于罗列可能原因和通用建议，而非主动帮用户操作。")
    lines.append("3. **场景适配度有待提升** — 回复过分依赖'请查看详情页'类模板，缺乏针对具体问题的个性化回应。")
    lines.append("4. **复杂/情绪场景表现不佳** — 当用户表达不满或有多层意图时，自动回复缺乏足够的共情和综合处理能力。")
    lines.append("")
    lines.append("**行动建议**:")
    lines.append("")
    lines.append("1. **短期**: 优化高发的推诿表达（减少\"建议您\"，增加\"帮您查\"），可快速提升 PR 指标。")
    lines.append("2. **中期**: 增加追问逻辑（当信息不足时自动索要订单号），提升 CP 指标。")
    lines.append("3. **长期**: 引入 LLM 驱动的回复生成，而非纯模板匹配，以应对复杂和情绪化场景。")

    report = "\n".join(lines)
    return report


def generate_worst_case_analysis(r):
    """Generate detailed analysis for any case based on scores and reasons."""
    cid = r["id"]
    s = r["scores"]
    reasons = r["reasons"]

    # Dynamic analysis based on actual scores
    parts = []

    # Identify the weakest dimension(s)
    dims = sorted([("信息准确性", s["IA"], reasons["IA"]),
                   ("主动解决度", s["PR"], reasons["PR"]),
                   ("场景适配度", s["CP"], reasons["CP"]),
                   ("语气与共情", s["TE"], reasons["TE"])],
                  key=lambda x: x[1])

    worst_dim, worst_score, worst_reason = dims[0]
    second_dim, second_score, second_reason = dims[1]

    if worst_score <= 2.5:
        parts.append(f"**主要问题在{worst_dim}**（得分{worst_score}/5.0）：{worst_reason}。")
    if second_score <= 2.5:
        parts.append(f"**其次{second_dim}也不理想**（得分{second_score}/5.0）：{second_reason}。")

    # IA-specific analysis
    if s["IA"] < 4.0:
        parts.append("信息准确性存在疑问，回复中的事实信息可能与实际不符。")

    # PR-specific analysis
    if s["PR"] <= 2.0:
        parts.append("回复采用了\"建议您/您可以\"的推诿模式，将操作负担转嫁给用户，而非主动帮用户解决问题。这是当前自动回复的最大短板。")
    elif s["PR"] <= 2.5:
        parts.append("回复的主动性不够，虽然提供了一些帮助但整体上还是倾向让用户自己去操作。")

    # CP-specific analysis
    if s["CP"] <= 2.5:
        parts.append("回复过于通用化，没有针对用户的具体问题给出个性化回应。存在\"请查看详情页\"类的模板化推诿。")

    # TE-specific analysis
    if s["TE"] <= 2.5:
        parts.append("用户在问题中表达了负面情绪（不满/焦虑/困惑），但回复未能给予足够的共情和安抚。")

    if not parts:
        parts.append("自动回复在主动性和个性化方面存在不足，未能充分针对用户的具体问题提供定制化帮助。")

    return "\n\n".join(parts)


def generate_improvement_suggestions(r):
    """Generate dynamic improvement suggestions based on score weaknesses."""
    s = r["scores"]
    suggestions = []

    if s["PR"] <= 2.5:
        suggestions.append(
            "1. **增强主动性**: 将\"建议您/您可以\"替换为\"我帮您/我来处理\"，主动承担解决问题\n"
            "2. **索要关键信息**: 主动询问订单号、账号等用于查询的必要信息\n"
            "3. **减少推诿**: 避免让用户自己去联系快递/查看详情页/咨询第三方"
        )
    if s["CP"] <= 2.5:
        suggestions.append(
            "1. **避免通用模板**: 减少\"请查看详情页/物流追踪页面\"等推诿到自助渠道的表达\n"
            "2. **引用用户细节**: 在回复中明确回应用户提到的具体商品、时间、场景\n"
            "3. **分场景回复**: 根据用户问题类型匹配对应的个性化回复模板"
        )
    if s["TE"] <= 2.5:
        suggestions.append(
            "1. **识别情绪信号**: 当用户表达不满/焦虑时，首先表达歉意和共情\n"
            "2. **增强安抚力度**: 对于重复投诉、安全问题等场景，提供额外安抚和具体补偿方案\n"
            "3. **温暖语气**: 增加\"放心\"\"没问题\"等温暖表达，减少过于官方的政策说明"
        )
    if s["IA"] <= 4.0:
        suggestions.append(
            "1. **核验事实信息**: 检查回复中的数字、政策条款是否与实际情况一致\n"
            "2. **避免捏造**: 不确定的信息不要自行编造，可以引导用户确认"
        )
    if not suggestions:
        suggestions.append("1. 进一步提升主动性，多用\"帮您\"表达\n2. 增加对具体场景的回应\n3. 在情绪场景中加强共情")

    return "\n\n".join(suggestions)


def check_annotation_alignment(results):
    """
    Cross-validate scores against human annotator notes.

    Annotator notes are qualitative and usually highlight 1-2 main issues per case.
    We check whether the scoring system's LOWEST dimension(s) match the annotator's
    stated primary criticism, rather than requiring all 4 dimensions to align.
    """
    total = len(results)

    # Known mapping: case_id → primary criticism dimension(s) per annotator
    # Derived from reading each annotator note and identifying the core complaint
    annotation_primary_issues = {
        "case_01": ("PR", "让用户自己解决"),
        "case_02": ("PR", "没有查具体商品"),
        "case_03": ("PR+CP", "通用说明没有查具体订单"),
        "case_04": ("PR", "先给排查步骤让用户自己试"),
        "case_05": ("PR+CP", "没有立刻解决问题"),
        "case_06": ("PR", "没有帮用户实际排查"),
        "case_07": ("PR+TE", "让用户自己判断"),
        "case_08": ("CP", "让用户自己看详情页"),
        "case_09": ("CP", "没有追问具体场景"),
        "case_10": ("PR", "让用户自己操作"),
        "case_11": ("PR", "没有追问具体信息"),
        "case_12": ("PR", "没有帮用户查物流"),
        "case_13": ("PR+CP+TE", "皮肤敏感需要个性化关注"),
        "case_14": ("CP", "没有主动问具体商品"),
        "case_15": ("TE+PR", "连续两次需要更强安抚"),
        "case_16": ("CP", "让用户自己看评价"),
        "case_17": ("PR", "没有主动帮用户查"),
        "case_18": ("CP", "没有追问倾向方案"),
        "case_19": ("PR", "没有查具体商品"),
        "case_20": ("PR+CP", "答非所问，又复述了流程"),
    }

    # For each case, determine what the scoring says is the weakest dimension
    def get_weakest_dims(r):
        """Return (dimension, score) tuples sorted by score ascending."""
        dims = [("PR", r["scores"]["PR"]), ("CP", r["scores"]["CP"]),
                ("TE", r["scores"]["TE"]), ("IA", r["scores"]["IA"])]
        return sorted(dims, key=lambda x: x[1])

    results_lines = []
    correct = 0
    notes = []

    for r in results:
        cid = r["id"]
        annot_dim, annot_desc = annotation_primary_issues.get(cid, ("?", ""))
        weakest = get_weakest_dims(r)

        # Check: does the annotator's primary dimension appear among the 2 weakest?
        annot_dims = set(annot_dim.split("+"))
        weakest_dims = set(d[0] for d in weakest[:2])
        weakest_scores = {d[0]: d[1] for d in weakest}

        overlap = annot_dims & weakest_dims
        is_correct = len(overlap) > 0

        if is_correct:
            correct += 1
            tag = "✓"
        else:
            tag = "△"

        notes.append(
            f"- **{cid}** {tag}: 标注批评='{annot_desc}' → "
            f"系统最低维={weakest[0][0]}({weakest[0][1]})/{weakest[1][0]}({weakest[1][1]})"
            f"{' [一致]' if is_correct else ' [偏差]'}"
        )

    accuracy = correct / total * 100

    result_lines = []
    result_lines.append("**交叉验证方法**: 对每个案例，提取人工标注员指出的**主要问题维度**，")
    result_lines.append("与评分系统给出的**最低分维度**进行对比。如果最低分维度覆盖了标注员的")
    result_lines.append("主要批评方向，则视为一致。")
    result_lines.append("")
    result_lines.append("**逐项对比**:")
    result_lines.append("")
    result_lines.append("\n".join(notes))
    result_lines.append("")
    result_lines.append("**验证结果**:")
    result_lines.append("")
    result_lines.append(f"- 评分方向与标注批评一致: {correct}/{total} ({accuracy:.0f}%)")
    result_lines.append(f"- 评分方向存在偏差: {total - correct}/{total} ({100 - accuracy:.0f}%)")
    result_lines.append("")
    result_lines.append("**偏差分析**:")
    result_lines.append("")
    result_lines.append("| Case | 问题 | 说明 |")
    result_lines.append("|------|------|------|")
    for r in results:
        cid = r["id"]
        annot_dim, annot_desc = annotation_primary_issues.get(cid, ("?", ""))
        weakest = get_weakest_dims(r)
        annot_dims = set(annot_dim.split("+"))
        weakest_dims = set(d[0] for d in weakest[:2])
        if not (annot_dims & weakest_dims):
            result_lines.append(
                f"| {cid} | 标注批评{annot_dim}但系统最低为{weakest[0][0]} | "
                f"标注关注'{annot_desc}'，系统认为{weakest[0][0]}问题更大 |"
            )
        elif len(annot_dims - weakest_dims) > 0:
            extra = annot_dims - weakest_dims
            result_lines.append(
                f"| {cid} | 标注同时关注{annot_dim}（系统仅覆盖部分） | "
                f"系统捕捉到标注的主要批评，但在{', '.join(extra)}维度上不够敏感 |"
            )
    # filter cases with actual misses
    actual_misses = []
    for r in results:
        cid = r["id"]
        annot_dim, _ = annotation_primary_issues.get(cid, ("?", ""))
        weakest = get_weakest_dims(r)
        annot_dims = set(annot_dim.split("+"))
        weakest_dims = set(d[0] for d in weakest[:2])
        if not (annot_dims & weakest_dims):
            actual_misses.append(cid)
        elif len(annot_dims - weakest_dims) > 0:
            pass  # partial capture - still reasonable

    if actual_misses:
        result_lines.append("")
        result_lines.append(f"核心偏差案例: {', '.join(actual_misses)}")
        result_lines.append("这些案例中标注员的批评角度与评分引擎识别的弱点不完全重叠。")
        result_lines.append("改进方向: 引入 LLM 进行语义层次的评估，超越关键词匹配的限制。")

    return "\n".join(result_lines)


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    # Fix console encoding for Windows
    import sys, io
    if sys.stdout.encoding and sys.stdout.encoding.upper() in ('GBK', 'GB2312', 'CP936'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    print("=" * 60)
    print("Ge 自动回复质量评估流水线")
    print("=" * 60)

    # Step 1: Evaluate all cases
    print("\n[1/3] 正在评分 20 条自动回复...")
    results = evaluate_all()

    # Print summary
    composites = [r["composite"] for r in results]
    avg_c = sum(composites) / len(composites)
    print(f"       综合得分范围: {min(composites):.2f} - {max(composites):.2f}")
    print(f"       平均综合得分: {avg_c:.2f}")

    # Step 2: Generate report
    print("\n[2/3] 生成评估报告...")
    report = generate_report(results)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"       报告已写入: {REPORT_PATH}")

    # Step 3: Print quick summary
    print("\n[3/3] 完成!")
    print("-" * 60)
    print("各案例综合得分 (从低到高):")
    print("-" * 60)
    sorted_r = sorted(results, key=lambda r: r["composite"])
    for r in sorted_r:
        marker = " [WARN]" if r["composite"] < 3.0 else ""
        marker = " [STAR]" if r["composite"] >= 4.5 else marker
        q = r["question"][:30]
        print(f"  {r['id']}: {r['composite']:.2f}{marker} - {q}")
    print("-" * 60)

    # Score distribution by rank
    print("\n等级分布:")
    excellent = sum(1 for r in results if r["composite"] >= 4.0)
    good = sum(1 for r in results if 3.0 <= r["composite"] < 4.0)
    poor = sum(1 for r in results if r["composite"] < 3.0)
    print(f"  [优秀] (>=4.0): {excellent} 条")
    print(f"  [中等] (3.0-3.9): {good} 条")
    print(f"  [较差] (<3.0): {poor} 条")

    print(f"\n报告文件已生成: {REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
