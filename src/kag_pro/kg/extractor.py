"""Curated K-12 knowledge graph builder (refined handwritten backbone)."""

from kag_pro.kg.graph import KnowledgeGraph


class EntityExtractor:
    """Build a curated, restrained K-12 educational knowledge graph.

    Design principles:
    - Compact & curriculum-grounded (182 entities across 9 K-12 subject domains).
    - Every entity carries explicit `subject` and `stage` metadata plus curated `aliases`
      (Chinese/English variants, abbreviations, and sub-laws) for accurate entity linking.
    - Zero isolated nodes, zero duplicate entity names, and strictly acyclic `prerequisite` edges.
    """

    @staticmethod
    def build_default_kg() -> KnowledgeGraph:
        """Build the curated K-12 KG covering primary, middle, and high school curricula."""
        kg = KnowledgeGraph()

        def _add(
            eid: str,
            name: str,
            etype: str,
            subject: str,
            stage: str,
            aliases: list[str] | None = None,
        ) -> None:
            meta: dict = {"subject": subject, "stage": stage}
            if aliases:
                meta["aliases"] = aliases
            kg.add_entity(eid, name, etype, metadata=meta)

        # === High school math ===
        _add("math_set", "集合", "concept", "math", "high", ["交集", "并集", "补集"])
        _add("math_function", "函数", "concept", "math", "high", ["函数图像", "函数图象", "定义域", "值域"])
        _add("math_derivative", "导数", "concept", "math", "high", ["求导", "导函数", "微积分"])
        _add("math_limit", "极限", "concept", "math", "high")
        _add("math_monotonicity", "单调性", "concept", "math", "high", ["函数单调性"])
        _add("math_extreme", "极值与最值", "concept", "math", "high", ["极值", "最值", "最大值", "最小值"])
        _add("math_integral", "定积分", "concept", "math", "high", ["积分"])
        _add("math_probability", "概率", "concept", "math", "high", ["条件概率", "随机事件"])
        _add("math_permutation", "排列组合", "concept", "math", "high", ["排列", "组合", "计数原理", "二项式定理"])
        _add("math_statistics", "统计", "concept", "math", "high", ["平均数", "方差", "标准差"])
        _add("math_quadratic", "二次函数", "concept", "math", "middle/high", ["抛物线", "二次函数图像"])
        _add("math_chain_rule", "链式法则", "method", "math", "high", ["复合函数求导"])
        _add("math_derivative_zero_error", "导数零点≠极值点", "common_mistake", "math", "high")
        _add(
            "math_trigonometry",
            "三角函数",
            "concept",
            "math",
            "high",
            ["正弦", "余弦", "正切", "解三角形", "正弦定理", "余弦定理"],
        )
        _add(
            "math_analytic_geometry",
            "解析几何",
            "concept",
            "math",
            "high",
            ["直线方程", "椭圆", "双曲线", "圆锥曲线"],
        )
        _add("math_sequence", "数列", "concept", "math", "high", ["等差数列", "等比数列", "通项公式", "高斯求和"])
        _add("math_probability_adv", "概率统计进阶", "concept", "math", "high", ["正态分布", "二项分布"])

        # === Elementary math & Olympiad ===
        _add("elem_arithmetic", "四则运算", "concept", "math", "primary", ["加减乘除", "四则混合运算", "运算顺序", "简便计算"])
        _add("elem_fraction", "分数", "concept", "math", "primary", ["真分数", "假分数", "通分", "约分", "百分数"])
        _add("elem_decimal", "小数", "concept", "math", "primary")
        _add("elem_simple_equation", "简易方程", "concept", "math", "primary", ["用字母表示数"])
        _add("elem_triangle", "三角形", "concept", "math", "primary/middle", ["三角形内角和"])
        _add("elem_chicken_rabbit", "鸡兔同笼", "concept", "math", "primary")
        _add("elem_sum_multiple", "和倍问题", "concept", "math", "primary")
        _add("elem_diff_multiple", "差倍问题", "concept", "math", "primary")
        _add("elem_pursuit", "追及问题", "concept", "math", "primary")
        _add("elem_meeting", "相遇问题", "concept", "math", "primary")
        _add("elem_profit_loss", "盈亏问题", "concept", "math", "primary")
        _add("elem_tree_planting", "植树问题", "concept", "math", "primary")
        _add("elem_grazing", "牛吃草问题", "concept", "math", "primary")
        _add("elem_work", "工程问题", "concept", "math", "primary")
        _add("elem_concentration", "浓度问题", "concept", "math", "primary")
        _add("elem_assumption_method", "假设法", "method", "math", "primary")
        _add("elem_equation_method", "方程法", "method", "math", "primary")
        _add("elem_drawing_method", "画图法", "method", "math", "primary")
        _add("elem_line_diagram", "线段图法", "method", "math", "primary", ["线段图"])
        _add("elem_tree_planting_error", "植树问题忽略两端情况", "common_mistake", "math", "primary")

        # === Middle school math ===
        _add("mid_rational_numbers", "有理数", "concept", "math", "middle", ["负数", "绝对值", "相反数", "数轴"])
        _add("mid_algebraic_expressions", "整式", "concept", "math", "middle", ["代数式", "因式分解", "分式", "二次根式"])
        _add("mid_linear_equations", "一元一次方程", "concept", "math", "middle")
        _add("mid_systems_equations", "二元一次方程组", "concept", "math", "middle")
        _add(
            "mid_quadratic_equations",
            "一元二次方程",
            "concept",
            "math",
            "middle",
            ["判别式", "韦达定理", "求根公式"],
        )
        _add("mid_inequalities", "不等式", "concept", "math", "middle/high", ["一元一次不等式", "基本不等式"])
        _add("mid_linear_functions", "一次函数", "concept", "math", "middle", ["正比例函数"])
        _add("mid_inverse_proportion", "反比例函数", "concept", "math", "middle")
        _add("mid_congruent_triangles", "全等三角形", "concept", "math", "middle", ["三角形全等"])
        _add("mid_pythagorean_theorem", "勾股定理", "concept", "math", "middle", ["直角三角形"])
        _add("mid_parallelograms", "平行四边形", "concept", "math", "middle", ["矩形", "菱形", "正方形"])
        _add("mid_circle", "圆", "concept", "math", "middle", ["垂径定理", "圆周角", "切线"])
        _add("mid_probability", "概率初步", "concept", "math", "middle", ["可能性"])

        # Math relations (cross-stage unified DAG)
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_fraction")
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_simple_equation")
        kg.add_relation("elem_arithmetic", "prerequisite", "mid_rational_numbers")
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_chicken_rabbit")
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_sum_multiple")
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_diff_multiple")
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_profit_loss")
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_tree_planting")
        kg.add_relation("elem_arithmetic", "prerequisite", "elem_pursuit")
        kg.add_relation("elem_decimal", "related_to", "elem_fraction")
        kg.add_relation("elem_fraction", "prerequisite", "elem_work")
        kg.add_relation("elem_fraction", "prerequisite", "elem_concentration")
        kg.add_relation("elem_simple_equation", "prerequisite", "elem_chicken_rabbit")
        kg.add_relation("elem_simple_equation", "prerequisite", "elem_grazing")
        kg.add_relation("elem_simple_equation", "prerequisite", "mid_linear_equations")
        kg.add_relation("elem_pursuit", "related_to", "elem_meeting")
        kg.add_relation("elem_chicken_rabbit", "contains", "elem_assumption_method")
        kg.add_relation("elem_chicken_rabbit", "contains", "elem_equation_method")
        kg.add_relation("elem_grazing", "contains", "elem_assumption_method")
        kg.add_relation("elem_sum_multiple", "contains", "elem_line_diagram")
        kg.add_relation("elem_diff_multiple", "contains", "elem_line_diagram")
        kg.add_relation("elem_profit_loss", "contains", "elem_drawing_method")
        kg.add_relation("elem_tree_planting", "common_mistake", "elem_tree_planting_error")

        kg.add_relation("mid_rational_numbers", "prerequisite", "mid_algebraic_expressions")
        kg.add_relation("mid_algebraic_expressions", "prerequisite", "mid_linear_equations")
        kg.add_relation("mid_linear_equations", "prerequisite", "mid_systems_equations")
        kg.add_relation("mid_linear_equations", "prerequisite", "mid_quadratic_equations")
        kg.add_relation("mid_linear_equations", "related_to", "mid_inequalities")
        kg.add_relation("mid_linear_equations", "prerequisite", "mid_linear_functions")
        kg.add_relation("mid_linear_functions", "related_to", "mid_inverse_proportion")
        kg.add_relation("mid_quadratic_equations", "prerequisite", "math_quadratic")
        kg.add_relation("mid_algebraic_expressions", "prerequisite", "math_quadratic")
        kg.add_relation("mid_linear_functions", "prerequisite", "math_function")
        kg.add_relation("mid_inverse_proportion", "prerequisite", "math_function")
        kg.add_relation("mid_inequalities", "prerequisite", "math_function")

        kg.add_relation("elem_triangle", "prerequisite", "mid_congruent_triangles")
        kg.add_relation("elem_triangle", "prerequisite", "mid_pythagorean_theorem")
        kg.add_relation("elem_triangle", "related_to", "mid_circle")
        kg.add_relation("mid_congruent_triangles", "prerequisite", "mid_parallelograms")
        kg.add_relation("mid_pythagorean_theorem", "related_to", "mid_congruent_triangles")
        kg.add_relation("mid_circle", "prerequisite", "math_analytic_geometry")

        kg.add_relation("math_set", "prerequisite", "math_function")
        kg.add_relation("math_function", "contains", "math_quadratic")
        kg.add_relation("math_function", "prerequisite", "math_derivative")
        kg.add_relation("math_function", "prerequisite", "math_trigonometry")
        kg.add_relation("math_limit", "prerequisite", "math_derivative")
        kg.add_relation("math_derivative", "contains", "math_monotonicity")
        kg.add_relation("math_derivative", "contains", "math_extreme")
        kg.add_relation("math_derivative", "contains", "math_chain_rule")
        kg.add_relation("math_derivative", "common_mistake", "math_derivative_zero_error")
        kg.add_relation("math_quadratic", "related_to", "math_extreme")
        kg.add_relation("math_derivative", "prerequisite", "math_integral")
        kg.add_relation("math_trigonometry", "prerequisite", "math_analytic_geometry")
        kg.add_relation("math_sequence", "related_to", "math_derivative")
        kg.add_relation("mid_probability", "prerequisite", "math_probability")
        kg.add_relation("math_permutation", "prerequisite", "math_probability")
        kg.add_relation("math_permutation", "prerequisite", "math_probability_adv")
        kg.add_relation("math_probability_adv", "contains", "math_statistics")

        # === Physics (primary, middle, high) ===
        _add("elem_physics", "物理", "concept", "physics", "primary")
        _add(
            "mid_kinematics",
            "机械运动与速度",
            "concept",
            "physics",
            "middle/high",
            ["匀速直线运动", "匀变速直线运动", "自由落体", "加速度", "重力加速度"],
        )
        _add("mid_density", "质量与密度", "concept", "physics", "middle", ["密度", "密度公式"])
        _add("mid_force", "力", "concept", "physics", "middle", ["重力", "弹力", "摩擦力"])
        _add("mid_pressure", "压强", "concept", "physics", "middle", ["液体压强", "大气压强"])
        _add("mid_buoyancy", "浮力", "concept", "physics", "middle", ["阿基米德原理", "浮沉条件"])
        _add("mid_simple_machines", "简单机械", "concept", "physics", "middle", ["杠杆", "滑轮", "机械效率"])
        _add("mid_work_power", "功与功率", "concept", "physics", "middle")
        _add("mid_internal_energy", "内能", "concept", "physics", "middle", ["比热容", "热传递", "热机", "物态变化"])
        _add("mid_optics", "光现象", "concept", "physics", "middle/high", ["光的反射", "光的折射", "光速", "凸透镜成像"])
        _add("mid_acoustics", "声现象", "concept", "physics", "middle", ["声波", "响度", "音调"])
        _add("mid_circuit", "电流与电路", "concept", "physics", "middle", ["电流", "电阻", "串联电路", "并联电路"])

        _add("phys_mechanics", "力学", "concept", "physics", "high", ["受力分析", "力的合成", "力的分解", "二力平衡"])
        _add(
            "phys_newton_laws",
            "牛顿运动定律",
            "law",
            "physics",
            "middle/high",
            ["牛顿第一定律", "牛顿第二定律", "牛顿第三定律", "惯性", "惯性定律"],
        )
        _add("phys_circular_motion", "圆周运动", "concept", "physics", "high", ["向心力", "万有引力"])
        _add("phys_energy", "能量与功", "concept", "physics", "high", ["动能", "势能", "动能定理", "机械能", "机械能守恒"])
        _add("phys_momentum", "动量守恒定律", "law", "physics", "high", ["动量", "冲量", "碰撞"])
        _add("phys_electric_field", "电场", "concept", "physics", "high", ["电场强度", "静电场", "库仑定律"])
        _add("phys_potential", "电势与电势差", "concept", "physics", "high", ["电势", "电势差", "电压"])
        _add("phys_capacitor", "电容器", "concept", "physics", "high")
        _add("phys_ohm_law", "欧姆定律", "law", "physics", "middle/high", ["闭合电路欧姆定律", "电阻定律"])
        _add("phys_electric_power", "电功率", "concept", "physics", "middle/high", ["电功", "焦耳定律"])
        _add("phys_magnetic_field", "磁场", "concept", "physics", "high", ["磁感应强度"])
        _add("phys_ampere_force", "安培力", "concept", "physics", "high")
        _add("phys_lorentz_force", "洛伦兹力", "concept", "physics", "high")
        _add("phys_em_induction", "电磁感应", "concept", "physics", "high", ["法拉第电磁感应定律", "楞次定律", "感应电流"])
        _add("phys_left_hand_rule", "左手定则", "method", "physics", "high")
        _add("phys_right_hand_rule", "右手定则", "method", "physics", "high")
        _add("phys_hand_rule_confusion", "左右手定则混淆", "common_mistake", "physics", "high")

        # Physics relations (fixed ohm_law->electric_power to prerequisite, wired right_hand_rule)
        kg.add_relation("elem_physics", "prerequisite", "mid_kinematics")
        kg.add_relation("elem_physics", "prerequisite", "mid_density")
        kg.add_relation("elem_physics", "prerequisite", "mid_force")
        kg.add_relation("elem_physics", "prerequisite", "mid_optics")
        kg.add_relation("elem_physics", "prerequisite", "mid_acoustics")
        kg.add_relation("elem_physics", "prerequisite", "mid_circuit")

        kg.add_relation("mid_density", "prerequisite", "mid_pressure")
        kg.add_relation("mid_density", "prerequisite", "mid_buoyancy")
        kg.add_relation("mid_force", "prerequisite", "mid_pressure")
        kg.add_relation("mid_pressure", "prerequisite", "mid_buoyancy")
        kg.add_relation("mid_force", "prerequisite", "mid_simple_machines")
        kg.add_relation("mid_simple_machines", "prerequisite", "mid_work_power")
        kg.add_relation("mid_internal_energy", "related_to", "mid_work_power")

        kg.add_relation("mid_force", "prerequisite", "phys_mechanics")
        kg.add_relation("mid_kinematics", "prerequisite", "phys_newton_laws")
        kg.add_relation("mid_kinematics", "prerequisite", "phys_circular_motion")
        kg.add_relation("mid_work_power", "prerequisite", "phys_energy")
        kg.add_relation("phys_mechanics", "contains", "phys_newton_laws")
        kg.add_relation("phys_mechanics", "contains", "phys_circular_motion")
        kg.add_relation("phys_mechanics", "contains", "phys_energy")
        kg.add_relation("phys_newton_laws", "prerequisite", "phys_momentum")
        kg.add_relation("phys_energy", "related_to", "phys_momentum")
        kg.add_relation("phys_newton_laws", "related_to", "phys_ampere_force")

        kg.add_relation("mid_circuit", "prerequisite", "phys_ohm_law")
        kg.add_relation("mid_circuit", "related_to", "phys_electric_field")
        kg.add_relation("phys_electric_field", "contains", "phys_potential")
        kg.add_relation("phys_electric_field", "related_to", "phys_capacitor")
        kg.add_relation("phys_electric_field", "related_to", "phys_magnetic_field")
        kg.add_relation("phys_potential", "prerequisite", "phys_ohm_law")
        kg.add_relation("phys_ohm_law", "prerequisite", "phys_electric_power")
        kg.add_relation("phys_magnetic_field", "contains", "phys_ampere_force")
        kg.add_relation("phys_magnetic_field", "contains", "phys_lorentz_force")
        kg.add_relation("phys_magnetic_field", "contains", "phys_em_induction")
        kg.add_relation("phys_ampere_force", "related_to", "phys_left_hand_rule")
        kg.add_relation("phys_lorentz_force", "related_to", "phys_left_hand_rule")
        kg.add_relation("phys_em_induction", "related_to", "phys_right_hand_rule")
        kg.add_relation("phys_left_hand_rule", "common_mistake", "phys_hand_rule_confusion")
        kg.add_relation("phys_right_hand_rule", "common_mistake", "phys_hand_rule_confusion")

        # === Chemistry (primary, middle, high) ===
        _add("elem_chemistry", "化学", "concept", "chemistry", "primary")
        _add("mid_chemical_change", "化学变化", "concept", "chemistry", "middle", ["化学反应"])
        _add("mid_oxygen", "氧气", "concept", "chemistry", "middle")
        _add("mid_water", "水", "concept", "chemistry", "middle", ["硬水", "软水"])
        _add("mid_carbon", "碳", "concept", "chemistry", "middle", ["二氧化碳", "一氧化碳", "碳酸钙"])
        _add("mid_metals", "金属", "concept", "chemistry", "middle", ["金属活动性", "合金"])
        _add("mid_solution", "溶液", "concept", "chemistry", "middle", ["溶解度", "溶质质量分数", "饱和溶液"])
        _add("mid_acids_bases_salts", "酸碱盐", "concept", "chemistry", "middle", ["中和反应", "复分解反应"])
        _add("mid_mass_conservation", "质量守恒定律", "law", "chemistry", "middle", ["化学方程式", "配平"])

        _add("chem_mole", "物质的量", "concept", "chemistry", "high", ["摩尔", "阿伏伽德罗常数", "摩尔质量"])
        _add("chem_redox", "氧化还原反应", "concept", "chemistry", "high", ["氧化剂", "还原剂", "化合价"])
        _add("chem_reaction_rate", "化学反应速率", "concept", "chemistry", "high")
        _add("chem_equilibrium", "化学平衡", "concept", "chemistry", "high", ["可逆反应", "平衡移动"])
        _add("chem_eq_constant", "平衡常数", "concept", "chemistry", "high")
        _add("chem_le_chatelier", "勒夏特列原理", "principle", "chemistry", "high")
        _add("chem_ionization", "电离平衡", "concept", "chemistry", "high", ["弱电解质"])
        _add("chem_ph", "pH值", "concept", "chemistry", "high", ["pH", "酸碱度"])
        _add("chem_hydrolysis", "盐类水解", "concept", "chemistry", "high")
        _add("chem_organic", "有机化学", "concept", "chemistry", "high", ["官能团", "同分异构体"])
        _add("chem_electrochemistry", "电化学", "concept", "chemistry", "high", ["原电池", "电解池"])
        _add("chem_catalyst_error", "催化剂不改变平衡", "common_mistake", "chemistry", "high")

        # Chemistry relations (connected isolated chem_organic & elem_chemistry, upgraded reaction_rate->equilibrium)
        kg.add_relation("elem_chemistry", "prerequisite", "mid_chemical_change")
        kg.add_relation("mid_chemical_change", "related_to", "mid_oxygen")
        kg.add_relation("mid_chemical_change", "related_to", "mid_water")
        kg.add_relation("mid_chemical_change", "prerequisite", "mid_mass_conservation")
        kg.add_relation("mid_chemical_change", "related_to", "mid_metals")
        kg.add_relation("mid_carbon", "related_to", "mid_oxygen")
        kg.add_relation("mid_water", "prerequisite", "mid_solution")
        kg.add_relation("mid_solution", "prerequisite", "mid_acids_bases_salts")
        kg.add_relation("mid_metals", "related_to", "mid_acids_bases_salts")
        kg.add_relation("mid_carbon", "prerequisite", "chem_organic")
        kg.add_relation("mid_mass_conservation", "prerequisite", "chem_mole")
        kg.add_relation("mid_mass_conservation", "prerequisite", "chem_redox")
        kg.add_relation("mid_mass_conservation", "prerequisite", "chem_reaction_rate")
        kg.add_relation("mid_solution", "prerequisite", "chem_ionization")
        kg.add_relation("mid_acids_bases_salts", "prerequisite", "chem_ionization")
        kg.add_relation("chem_mole", "prerequisite", "chem_equilibrium")
        kg.add_relation("chem_redox", "prerequisite", "chem_electrochemistry")
        kg.add_relation("chem_reaction_rate", "prerequisite", "chem_equilibrium")
        kg.add_relation("chem_equilibrium", "contains", "chem_eq_constant")
        kg.add_relation("chem_equilibrium", "contains", "chem_le_chatelier")
        kg.add_relation("chem_le_chatelier", "common_mistake", "chem_catalyst_error")
        kg.add_relation("chem_equilibrium", "related_to", "chem_ionization")
        kg.add_relation("chem_equilibrium", "related_to", "chem_electrochemistry")
        kg.add_relation("chem_ionization", "contains", "chem_ph")
        kg.add_relation("chem_ionization", "contains", "chem_hydrolysis")

        # === Biology (primary, middle, high) ===
        _add("elem_biology", "生物", "concept", "biology", "primary")
        _add("mid_cells", "细胞", "concept", "biology", "middle")
        _add("mid_digestion", "消化", "concept", "biology", "middle", ["消化系统"])
        _add("mid_circulation", "血液循环", "concept", "biology", "middle", ["循环系统"])
        _add("mid_nervous_regulation", "神经调节", "concept", "biology", "middle/high", ["反射", "反射弧", "神经元"])
        _add("bio_cell", "细胞结构", "concept", "biology", "high", ["细胞器", "线粒体", "叶绿体", "细胞核"])
        _add("bio_photosynthesis", "光合作用", "concept", "biology", "middle/high", ["光合"])
        _add("bio_respiration", "呼吸作用", "concept", "biology", "middle/high", ["细胞呼吸", "有氧呼吸", "无氧呼吸"])
        _add("bio_genetics", "遗传与变异", "concept", "biology", "middle/high", ["孟德尔", "基因分离定律", "自由组合定律"])
        _add("bio_dna", "DNA", "concept", "biology", "high", ["脱氧核糖核酸", "基因", "染色体", "RNA"])
        _add("bio_mitosis", "有丝分裂", "concept", "biology", "high", ["细胞分裂"])
        _add("bio_meiosis", "减数分裂", "concept", "biology", "high", ["配子", "受精作用"])
        _add("bio_immunity", "免疫与传染病", "concept", "biology", "middle/high", ["免疫", "传染病", "抗原", "抗体"])
        _add("bio_ecosystem", "生态系统", "concept", "biology", "middle/high", ["种群", "群落"])
        _add("bio_food_chain", "食物链", "concept", "biology", "middle/high", ["食物网"])
        _add("bio_cell_organelle_error", "细胞器功能混淆", "common_mistake", "biology", "high")

        # Biology relations (fixed photosynthesis<->respiration to related_to, dna->genetics to prerequisite)
        kg.add_relation("elem_biology", "prerequisite", "mid_cells")
        kg.add_relation("mid_cells", "prerequisite", "bio_cell")
        kg.add_relation("mid_cells", "prerequisite", "bio_photosynthesis")
        kg.add_relation("mid_cells", "prerequisite", "bio_respiration")
        kg.add_relation("mid_cells", "prerequisite", "mid_digestion")
        kg.add_relation("mid_cells", "prerequisite", "bio_immunity")
        kg.add_relation("mid_digestion", "related_to", "mid_circulation")
        kg.add_relation("mid_nervous_regulation", "related_to", "mid_circulation")
        kg.add_relation("mid_circulation", "related_to", "bio_immunity")
        kg.add_relation("bio_cell", "contains", "bio_dna")
        kg.add_relation("bio_cell", "contains", "bio_mitosis")
        kg.add_relation("bio_cell", "prerequisite", "bio_genetics")
        kg.add_relation("bio_cell", "common_mistake", "bio_cell_organelle_error")
        kg.add_relation("bio_photosynthesis", "related_to", "bio_respiration")
        kg.add_relation("bio_photosynthesis", "related_to", "bio_ecosystem")
        kg.add_relation("bio_dna", "prerequisite", "bio_genetics")
        kg.add_relation("bio_mitosis", "prerequisite", "bio_meiosis")
        kg.add_relation("bio_meiosis", "prerequisite", "bio_genetics")
        kg.add_relation("bio_ecosystem", "contains", "bio_food_chain")

        # === Geography (primary, middle, high) ===
        _add("elem_geography", "地理", "concept", "geography", "primary")
        _add("mid_earth", "地球", "concept", "geography", "middle", ["经纬度", "地球仪"])
        _add("mid_climate", "气候", "concept", "geography", "middle", ["气温", "降水"])
        _add("mid_china_topography", "中国地形", "concept", "geography", "middle")
        _add("mid_china_climate", "中国气候", "concept", "geography", "middle")
        _add("mid_china_agriculture", "中国农业", "concept", "geography", "middle")
        _add("geo_earth_motion", "地球运动", "concept", "geography", "middle/high", ["昼夜交替", "四季变化"])
        _add("geo_rotation", "地球自转", "concept", "geography", "middle/high", ["自转"])
        _add("geo_revolution", "地球公转", "concept", "geography", "middle/high", ["公转"])
        _add("geo_climate", "气候类型", "concept", "geography", "middle/high")
        _add("geo_monsoon", "季风气候", "concept", "geography", "middle/high", ["季风"])
        _add("geo_landform", "地形地貌", "concept", "geography", "middle/high", ["板块构造"])
        _add("geo_river", "河流水系", "concept", "geography", "middle/high", ["长江", "黄河", "水循环"])
        _add("geo_rotation_revolution_error", "自转公转混淆", "common_mistake", "geography", "middle/high")

        # Geography relations (fixed geo_earth_motion -> geo_climate & unified middle/high islands)
        kg.add_relation("elem_geography", "prerequisite", "mid_earth")
        kg.add_relation("mid_earth", "prerequisite", "mid_climate")
        kg.add_relation("mid_earth", "prerequisite", "geo_earth_motion")
        kg.add_relation("mid_climate", "prerequisite", "geo_climate")
        kg.add_relation("geo_earth_motion", "contains", "geo_rotation")
        kg.add_relation("geo_earth_motion", "contains", "geo_revolution")
        kg.add_relation("geo_rotation", "common_mistake", "geo_rotation_revolution_error")
        kg.add_relation("geo_earth_motion", "prerequisite", "geo_climate")
        kg.add_relation("geo_climate", "contains", "geo_monsoon")
        kg.add_relation("mid_china_topography", "related_to", "mid_china_climate")
        kg.add_relation("mid_china_climate", "prerequisite", "mid_china_agriculture")
        kg.add_relation("mid_china_climate", "related_to", "geo_climate")
        kg.add_relation("mid_china_topography", "related_to", "geo_landform")
        kg.add_relation("geo_landform", "related_to", "geo_river")

        # === History (middle, high) ===
        _add("mid_xia_shang_zhou", "夏商周", "concept", "history", "middle/high", ["分封制", "宗法制"])
        _add("mid_qin_han", "秦汉", "concept", "history", "middle/high", ["秦朝", "汉朝", "丝绸之路"])
        _add("mid_sui_tang", "隋唐", "concept", "history", "middle/high", ["科举制", "贞观之治"])
        _add("mid_song_yuan", "宋元", "concept", "history", "middle/high", ["行省制"])
        _add("mid_ming_qing", "明清", "concept", "history", "middle/high")
        _add("mid_modern_history", "近代史", "concept", "history", "middle")
        _add("his_ancient_china", "中国古代史", "concept", "history", "middle/high")
        _add("his_qin_unification", "秦朝统一", "concept", "history", "middle/high", ["秦始皇", "中央集权"])
        _add("his_opium_war", "鸦片战争", "concept", "history", "middle/high", ["南京条约"])
        _add("his_modern_china", "中国近代史", "concept", "history", "middle/high")
        _add("his_xinhai_revolution", "辛亥革命", "concept", "history", "middle/high", ["孙中山"])
        _add("his_may_fourth", "五四运动", "concept", "history", "middle/high")
        _add("his_sima_qian", "司马迁", "concept", "history", "middle/high")
        _add("his_shiji", "史记", "concept", "history", "middle/high")
        _add("his_historical_materials", "史料实证", "method", "history", "high", ["史料"])
        _add("his_dynasty_sequence_error", "朝代顺序混淆", "common_mistake", "history", "middle/high")

        # History relations (unified dynasty chain with ancient/modern China backbone)
        kg.add_relation("his_ancient_china", "contains", "mid_xia_shang_zhou")
        kg.add_relation("mid_xia_shang_zhou", "prerequisite", "mid_qin_han")
        kg.add_relation("mid_qin_han", "prerequisite", "mid_sui_tang")
        kg.add_relation("mid_sui_tang", "prerequisite", "mid_song_yuan")
        kg.add_relation("mid_song_yuan", "prerequisite", "mid_ming_qing")
        kg.add_relation("mid_ming_qing", "prerequisite", "his_opium_war")
        kg.add_relation("mid_ming_qing", "prerequisite", "mid_modern_history")
        kg.add_relation("his_opium_war", "prerequisite", "his_modern_china")
        kg.add_relation("mid_modern_history", "related_to", "his_modern_china")
        kg.add_relation("his_ancient_china", "contains", "his_qin_unification")
        kg.add_relation("his_ancient_china", "contains", "his_shiji")
        kg.add_relation("his_shiji", "related_to", "his_sima_qian")
        kg.add_relation("his_modern_china", "contains", "his_xinhai_revolution")
        kg.add_relation("his_modern_china", "contains", "his_may_fourth")
        kg.add_relation("his_xinhai_revolution", "prerequisite", "his_may_fourth")
        kg.add_relation("his_ancient_china", "prerequisite", "his_modern_china")
        kg.add_relation("his_ancient_china", "common_mistake", "his_dynasty_sequence_error")
        kg.add_relation("his_historical_materials", "related_to", "his_ancient_china")

        # === Politics / Morality & Rule of Law (general) ===
        _add("mid_morality", "道德", "concept", "general", "middle", ["道德与法治", "社会主义核心价值观"])
        _add("mid_rule_of_law", "法治", "concept", "general", "middle/high", ["宪法", "依法治国", "公民权利"])
        _add("mid_national_conditions", "国情", "concept", "general", "middle", ["基本国情"])
        _add("mid_reform_opening", "改革开放", "concept", "general", "middle/high")
        _add("high_economy", "经济生活", "concept", "general", "high", ["商品", "货币", "价值规律", "市场经济"])
        _add("high_politics", "政治生活", "concept", "general", "high", ["人民代表大会", "政党制度"])
        _add("high_culture", "文化生活", "concept", "general", "high", ["传统文化", "民族精神"])
        _add("high_philosophy", "生活与哲学", "concept", "general", "high", ["唯物辩证法", "实践与认识"])

        kg.add_relation("mid_morality", "related_to", "mid_rule_of_law")
        kg.add_relation("mid_morality", "prerequisite", "high_culture")
        kg.add_relation("mid_rule_of_law", "prerequisite", "high_politics")
        kg.add_relation("mid_national_conditions", "prerequisite", "mid_reform_opening")
        kg.add_relation("mid_reform_opening", "prerequisite", "high_economy")
        kg.add_relation("high_economy", "related_to", "high_politics")
        kg.add_relation("high_culture", "related_to", "high_philosophy")

        # === Chinese language (merged duplicate pinyin/writing/ancient_poetry) ===
        _add("chn_pinyin", "拼音", "concept", "chinese", "primary", ["汉语拼音", "声调"])
        _add("elem_literacy", "识字", "concept", "chinese", "primary", ["字音", "字形", "多音字"])
        _add("elem_reading", "阅读", "concept", "chinese", "primary/middle", ["阅读理解"])
        _add("chn_rhetoric", "修辞手法", "concept", "chinese", "primary/middle", ["修辞"])
        _add("chn_metaphor", "比喻", "concept", "chinese", "primary/middle")
        _add("chn_personification", "拟人", "concept", "chinese", "primary/middle")
        _add("chn_ancient_poetry", "古诗词", "concept", "chinese", "primary/middle/high", ["古诗", "唐诗", "宋词", "诗词"])
        _add("chn_classical_chinese", "文言文", "concept", "chinese", "middle/high", ["实词", "虚词"])
        _add("chn_writing", "写作", "concept", "chinese", "primary/middle/high", ["作文"])
        _add("chn_argumentative", "议论文", "concept", "chinese", "middle/high")
        _add("chn_narrative", "记叙文", "concept", "chinese", "primary/middle")
        _add("chn_metaphor_mistake", "比喻与拟人混淆", "common_mistake", "chinese", "primary/middle")

        kg.add_relation("chn_pinyin", "prerequisite", "elem_literacy")
        kg.add_relation("elem_literacy", "prerequisite", "elem_reading")
        kg.add_relation("elem_reading", "prerequisite", "chn_writing")
        kg.add_relation("elem_reading", "prerequisite", "chn_ancient_poetry")
        kg.add_relation("elem_reading", "related_to", "chn_rhetoric")
        kg.add_relation("chn_rhetoric", "contains", "chn_metaphor")
        kg.add_relation("chn_rhetoric", "contains", "chn_personification")
        kg.add_relation("chn_rhetoric", "common_mistake", "chn_metaphor_mistake")
        kg.add_relation("chn_ancient_poetry", "prerequisite", "chn_classical_chinese")
        kg.add_relation("chn_writing", "contains", "chn_argumentative")
        kg.add_relation("chn_writing", "contains", "chn_narrative")
        kg.add_relation("chn_classical_chinese", "related_to", "chn_writing")

        # === English language (renamed elem_english_reading -> 英语阅读, added passive voice & clauses) ===
        _add("elem_alphabet", "字母", "concept", "english", "primary", ["26个字母", "音标"])
        _add("elem_vocabulary", "单词", "concept", "english", "primary")
        _add("elem_dialogue", "对话", "concept", "english", "primary", ["口语交际"])
        _add("elem_english_reading", "英语阅读", "concept", "english", "primary/middle", ["English reading", "英语阅读理解"])
        _add("eng_grammar", "英语语法", "concept", "english", "middle/high", ["grammar"])
        _add("eng_tense", "时态", "concept", "english", "middle/high", ["tense"])
        _add("eng_present_tense", "一般现在时", "concept", "english", "primary/middle", ["present tense", "第三人称单数"])
        _add("eng_past_tense", "一般过去时", "concept", "english", "middle", ["past tense", "过去式", "过去时"])
        _add("eng_future_tense", "一般将来时", "concept", "english", "middle", ["future tense", "将来时"])
        _add("eng_present_perfect", "现在完成时", "concept", "english", "middle/high", ["present perfect", "完成时"])
        _add("eng_passive_voice", "被动语态", "concept", "english", "middle/high", ["passive voice", "语态"])
        _add("eng_clauses", "从句", "concept", "english", "middle/high", ["定语从句", "宾语从句", "状语从句"])
        _add("eng_vocabulary", "词汇", "concept", "english", "middle/high", ["vocabulary"])
        _add("eng_plural", "名词复数", "concept", "english", "primary/middle", ["plural", "复数形式", "单复数"])
        _add("eng_irregular_verb", "不规则动词", "concept", "english", "middle/high", ["past participle", "过去分词"])
        _add("eng_tense_confusion", "时态混用", "common_mistake", "english", "middle/high")

        kg.add_relation("elem_alphabet", "prerequisite", "elem_vocabulary")
        kg.add_relation("elem_vocabulary", "prerequisite", "elem_dialogue")
        kg.add_relation("elem_vocabulary", "related_to", "eng_vocabulary")
        kg.add_relation("elem_dialogue", "prerequisite", "elem_english_reading")
        kg.add_relation("elem_english_reading", "related_to", "eng_grammar")
        kg.add_relation("eng_vocabulary", "prerequisite", "eng_grammar")
        kg.add_relation("eng_grammar", "contains", "eng_tense")
        kg.add_relation("eng_grammar", "contains", "eng_plural")
        kg.add_relation("eng_grammar", "contains", "eng_clauses")
        kg.add_relation("eng_tense", "contains", "eng_present_tense")
        kg.add_relation("eng_tense", "contains", "eng_past_tense")
        kg.add_relation("eng_tense", "contains", "eng_future_tense")
        kg.add_relation("eng_present_tense", "prerequisite", "eng_present_perfect")
        kg.add_relation("eng_past_tense", "prerequisite", "eng_present_perfect")
        kg.add_relation("eng_tense", "prerequisite", "eng_passive_voice")
        kg.add_relation("eng_irregular_verb", "prerequisite", "eng_passive_voice")
        kg.add_relation("eng_past_tense", "related_to", "eng_irregular_verb")
        kg.add_relation("eng_tense", "common_mistake", "eng_tense_confusion")

        return kg
