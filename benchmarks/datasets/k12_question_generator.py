#!/usr/bin/env python3
"""K-12 教育对比测试问题集生成器。"""

import json
from pathlib import Path


def get_k12_questions():
    """获取 K-12 教育测试问题集。"""
    
    return {
        "metadata": {
            "version": "1.0",
            "description": "K-12 教育对比测试问题集",
            "created_by": "KAG-Pro Benchmark Suite"
        },
        "questions": [
            {"id": "math_001", "subject": "math", "stage": "初中", "difficulty": "easy", 
             "question": "计算：2 + 3 × 4 = ?", "answer": "14",
             "knowledge_points": ["四则运算", "运算顺序"], "type": "calculation"},
            
            {"id": "math_002", "subject": "math", "stage": "初中", "difficulty": "medium",
             "question": "解方程：2x + 5 = 13", "answer": "x = 4",
             "knowledge_points": ["一元一次方程", "方程求解"], "type": "problem_solving"},
             
            {"id": "chinese_001", "subject": "chinese", "stage": "初中", "difficulty": "easy",
             "question": "《春》的作者是谁？", "answer": "朱自清",
             "knowledge_points": ["现代文学", "散文欣赏"], "type": "literature_knowledge"},
             
            {"id": "english_001", "subject": "english", "stage": "初中", "difficulty": "easy",
             "question": "What is the past tense of 'go'?", "answer": "went",
             "knowledge_points": ["动词变位", "一般过去时"], "type": "grammar"},
             
            {"id": "physics_001", "subject": "physics", "stage": "初中", "difficulty": "medium",
             "question": "一个质量为 2kg 的物体，在地球表面受到的重力是多少？(g=10N/kg)", "answer": "20N",
             "knowledge_points": ["重力", "G=mg"], "type": "calculation"},

            {"id": "physics_002", "subject": "physics", "stage": "高中", "difficulty": "hard",
             "question": "物体做自由落体运动，3秒末的速度是多少？(g=10m/s²)", "answer": "30m/s",
             "knowledge_points": ["自由落体", "匀变速直线运动"], "type": "calculation"},

            {"id": "chemistry_001", "subject": "chemistry", "stage": "初中", "difficulty": "medium",
             "question": "配平化学方程式：H₂ + O₂ → H₂O", "answer": "2H₂ + O₂ → 2H₂O",
             "knowledge_points": ["化学方程式配平", "质量守恒"], "type": "problem_solving"},

            {"id": "math_003", "subject": "math", "stage": "小学", "difficulty": "easy",
             "question": "1/2 和 1/3 哪个更大？", "answer": "1/2",
             "knowledge_points": ["分数比较", "分数的认识"], "type": "concept"},

            {"id": "math_004", "subject": "math", "stage": "高中", "difficulty": "hard",
             "question": "求函数 f(x)=x³-3x 的极小值点", "answer": "x=1",
             "knowledge_points": ["导数与极值", "函数"], "type": "problem_solving"},

            {"id": "biology_001", "subject": "biology", "stage": "初中", "difficulty": "easy",
             "question": "绿色植物进行光合作用的主要场所是什么？", "answer": "叶绿体",
             "knowledge_points": ["光合作用", "细胞结构"], "type": "concept"},

            # ---- 数学扩充 ----
            {"id": "math_101", "subject": "math", "stage": "小学", "difficulty": "easy",
             "question": "计算：3 × 5 + 2 = ?", "answer": "17",
             "knowledge_points": ["四则运算"], "type": "calculation"},
            {"id": "math_102", "subject": "math", "stage": "小学", "difficulty": "easy",
             "question": "把一根绳子平均分成4段，每段是这根绳子的几分之几？", "answer": "1/4",
             "knowledge_points": ["分数的认识"], "type": "concept"},
            {"id": "math_103", "subject": "math", "stage": "小学", "difficulty": "medium",
             "question": "一个三角形的内角和是多少度？", "answer": "180度",
             "knowledge_points": ["三角形", "内角和"], "type": "concept"},
            {"id": "math_104", "subject": "math", "stage": "小学", "difficulty": "medium",
             "question": "圆的周长公式是什么？", "answer": "C=2πr",
             "knowledge_points": ["圆", "周长"], "type": "concept"},
            {"id": "math_105", "subject": "math", "stage": "初中", "difficulty": "easy",
             "question": "解方程：x + 5 = 12", "answer": "x=7",
             "knowledge_points": ["一元一次方程"], "type": "calculation"},
            {"id": "math_106", "subject": "math", "stage": "初中", "difficulty": "medium",
             "question": "解方程：x² - 4 = 0", "answer": "x=2或x=-2",
             "knowledge_points": ["一元二次方程求根"], "type": "calculation"},
            {"id": "math_107", "subject": "math", "stage": "初中", "difficulty": "medium",
             "question": "勾股定理的表达式是什么？（直角边a、b，斜边c）", "answer": "a²+b²=c²",
             "knowledge_points": ["勾股定理"], "type": "concept"},
            {"id": "math_108", "subject": "math", "stage": "高中", "difficulty": "medium",
             "question": "求函数 f(x)=x² 在 x=2 处的导数", "answer": "4",
             "knowledge_points": ["导数"], "type": "calculation"},
            {"id": "math_109", "subject": "math", "stage": "高中", "difficulty": "hard",
             "question": "求函数 f(x)=x³-3x 的极值点个数", "answer": "2个",
             "knowledge_points": ["导数与极值"], "type": "problem_solving"},
            {"id": "math_110", "subject": "math", "stage": "高中", "difficulty": "hard",
             "question": "计算定积分 ∫₀¹ 2x dx", "answer": "1",
             "knowledge_points": ["定积分"], "type": "calculation"},

            # ---- 物理扩充 ----
            {"id": "physics_101", "subject": "physics", "stage": "初中", "difficulty": "easy",
             "question": "光在真空中的传播速度约为多少？", "answer": "3×10⁸ m/s",
             "knowledge_points": ["光的传播"], "type": "concept"},
            {"id": "physics_102", "subject": "physics", "stage": "初中", "difficulty": "medium",
             "question": "密度公式是什么？", "answer": "ρ=m/V",
             "knowledge_points": ["密度"], "type": "concept"},
            {"id": "physics_103", "subject": "physics", "stage": "初中", "difficulty": "medium",
             "question": "一个体积为2m³的物体，密度为500kg/m³，其质量是多少？", "answer": "1000kg",
             "knowledge_points": ["密度", "质量"], "type": "calculation"},
            {"id": "physics_104", "subject": "physics", "stage": "初中", "difficulty": "medium",
             "question": "牛顿第一定律的内容是什么？", "answer": "物体在不受力时保持静止或匀速直线运动",
             "knowledge_points": ["牛顿第一定律"], "type": "concept"},
            {"id": "physics_105", "subject": "physics", "stage": "高中", "difficulty": "medium",
             "question": "匀变速直线运动的速度公式是什么？", "answer": "v=v₀+at",
             "knowledge_points": ["匀变速直线运动"], "type": "concept"},
            {"id": "physics_106", "subject": "physics", "stage": "高中", "difficulty": "hard",
             "question": "一个物体做自由落体运动，2秒内下落的距离是多少？(g=10m/s²)", "answer": "20m",
             "knowledge_points": ["自由落体"], "type": "calculation"},
            {"id": "physics_107", "subject": "physics", "stage": "高中", "difficulty": "hard",
             "question": "电路中欧姆定律的表达式是什么？", "answer": "I=U/R",
             "knowledge_points": ["欧姆定律"], "type": "concept"},

            # ---- 化学扩充 ----
            {"id": "chemistry_101", "subject": "chemistry", "stage": "初中", "difficulty": "easy",
             "question": "水的化学式是什么？", "answer": "H₂O",
             "knowledge_points": ["化学式"], "type": "concept"},
            {"id": "chemistry_102", "subject": "chemistry", "stage": "初中", "difficulty": "medium",
             "question": "二氧化碳的化学式是什么？", "answer": "CO₂",
             "knowledge_points": ["化学式"], "type": "concept"},
            {"id": "chemistry_103", "subject": "chemistry", "stage": "初中", "difficulty": "medium",
             "question": "氧气在空气中的体积占比约为多少？", "answer": "21%",
             "knowledge_points": ["空气组成"], "type": "concept"},
            {"id": "chemistry_104", "subject": "chemistry", "stage": "初中", "difficulty": "hard",
             "question": "电解水实验中，正极产生的气体是什么？", "answer": "氧气",
             "knowledge_points": ["电解水"], "type": "concept"},
            {"id": "chemistry_105", "subject": "chemistry", "stage": "高中", "difficulty": "hard",
             "question": "化学平衡的标志是什么？", "answer": "正逆反应速率相等且各物质浓度不再改变",
             "knowledge_points": ["化学平衡"], "type": "concept"},

            # ---- 生物扩充 ----
            {"id": "biology_101", "subject": "biology", "stage": "初中", "difficulty": "easy",
             "question": "人体最大的器官是什么？", "answer": "皮肤",
             "knowledge_points": ["人体结构"], "type": "concept"},
            {"id": "biology_102", "subject": "biology", "stage": "初中", "difficulty": "medium",
             "question": "细胞中遗传信息的携带者是什么？", "answer": "DNA",
             "knowledge_points": ["细胞结构", "遗传"], "type": "concept"},
            {"id": "biology_103", "subject": "biology", "stage": "初中", "difficulty": "medium",
             "question": "光合作用的原料是什么？", "answer": "二氧化碳和水",
             "knowledge_points": ["光合作用"], "type": "concept"},
            {"id": "biology_104", "subject": "biology", "stage": "高中", "difficulty": "hard",
             "question": "有丝分裂过程中DNA复制发生在哪个时期？", "answer": "间期",
             "knowledge_points": ["细胞分裂"], "type": "concept"},

            # ---- 语文扩充 ----
            {"id": "chinese_101", "subject": "chinese", "stage": "小学", "difficulty": "easy",
             "question": "《静夜思》的作者是谁？", "answer": "李白",
             "knowledge_points": ["古诗文"], "type": "literature_knowledge"},
            {"id": "chinese_102", "subject": "chinese", "stage": "初中", "difficulty": "medium",
             "question": "《岳阳楼记》的作者是谁？", "answer": "范仲淹",
             "knowledge_points": ["古文", "唐宋八大家"], "type": "literature_knowledge"},
            {"id": "chinese_103", "subject": "chinese", "stage": "初中", "difficulty": "medium",
             "question": '“比喻”这种修辞手法的定义是什么？', "answer": "用相似的事物来描写另一事物",
             "knowledge_points": ["修辞手法"], "type": "concept"},
            {"id": "chinese_104", "subject": "chinese", "stage": "高中", "difficulty": "hard",
             "question": "《红楼梦》的作者是谁？", "answer": "曹雪芹",
             "knowledge_points": ["名著导读"], "type": "literature_knowledge"},

            # ---- 英语扩充 ----
            {"id": "english_101", "subject": "english", "stage": "小学", "difficulty": "easy",
             "question": "What color is the sky?", "answer": "blue",
             "knowledge_points": ["基础词汇"], "type": "vocabulary"},
            {"id": "english_102", "subject": "english", "stage": "初中", "difficulty": "medium",
             "question": "The plural form of 'child' is ______", "answer": "children",
             "knowledge_points": ["名词复数"], "type": "grammar"},
            {"id": "english_103", "subject": "english", "stage": "初中", "difficulty": "medium",
             "question": "She ______ (go) to school every day.", "answer": "goes",
             "knowledge_points": ["一般现在时"], "type": "grammar"},
            {"id": "english_104", "subject": "english", "stage": "高中", "difficulty": "hard",
             "question": "The past participle of 'write' is ______", "answer": "written",
             "knowledge_points": ["不规则动词"], "type": "grammar"},

            # ---- 地理扩充 ----
            {"id": "geo_101", "subject": "geography", "stage": "初中", "difficulty": "easy",
             "question": "地球自转的方向是什么？", "answer": "自西向东",
             "knowledge_points": ["地球运动"], "type": "concept"},
            {"id": "geo_102", "subject": "geography", "stage": "初中", "difficulty": "medium",
             "question": "中国最长的河流是什么？", "answer": "长江",
             "knowledge_points": ["中国地理"], "type": "concept"},
            {"id": "geo_103", "subject": "geography", "stage": "高中", "difficulty": "hard",
             "question": "季风气候的主要特征是什么？", "answer": "夏季高温多雨，冬季寒冷干燥",
             "knowledge_points": ["气候类型"], "type": "concept"},

            # ---- 历史扩充 ----
            {"id": "history_101", "subject": "history", "stage": "初中", "difficulty": "easy",
             "question": "秦始皇统一六国是在哪一年？", "answer": "公元前221年",
             "knowledge_points": ["秦朝统一"], "type": "concept"},
            {"id": "history_102", "subject": "history", "stage": "初中", "difficulty": "medium",
             "question": "《史记》的作者是谁？", "answer": "司马迁",
             "knowledge_points": ["史学著作"], "type": "literature_knowledge"},
            {"id": "history_103", "subject": "history", "stage": "高中", "difficulty": "hard",
             "question": "辛亥革命发生在哪一年？", "answer": "1911年",
             "knowledge_points": ["近代史"], "type": "concept"},
        ]
    }


def main():
    """生成 benchmarks/datasets/k12_test_questions.json。"""
    output = Path(__file__).resolve().parent / "k12_test_questions.json"
    data = get_k12_questions()
    output.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(data['questions'])} questions -> {output}")


if __name__ == "__main__":
    main()