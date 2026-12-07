"""Rule-based case finding for the structured second-batch EMR export."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "label_studio/pneumonia_config.xml"
GUIDE = ROOT / "documentation/annotation/annotation_guide_v2.1.1.md"
FIELDS = {
    "emr_activity_info": ("chief_complaint", "present_illness_his", "physical_examination", "studies_summary_result"),
    "emr_admission_info": ("chief_complaint", "present_illness_his", "physical_examination", "specialized_examination", "studies_summary_result"),
    "emr_outpatient_record": ("chief_complaint", "present_illness_his", "physical_examination", "studies_summary_result"),
    "emr_outpatient_obs": ("chief_complaint", "present_illness_his", "studies_summary_result", "course"),
    "emr_first_course": ("chief_complaint", "present_illness_his", "diagnosis_basis", "treatment_plan"),
    "emr_daily_course": ("course", "treatment"),
    "emr_discharge_info": ("admission_desc", "discharge_desc", "studies_summary_result", "treatment_desc", "discharge_symptoms_signs"),
    "emr_ex_clinical": ("examination_subjective_desc", "examination_objective_desc", "examination_notes"),
}
PRIMARY = {"chief_complaint", "present_illness_his"}
DIAGNOSTIC = {"diagnosis_basis", "discharge_desc", "studies_summary_result", "examination_subjective_desc"}
PATTERNS = {
    "direct": r"(?:支气管|社区获得性|大叶性|细菌性|病毒性|吸入性|间质性|支原体)?肺炎(?!症|[\s（(]*(?:支原体|克雷伯|链球菌|衣原体|杆菌|球菌|疫苗|抗体|抗原))|"
              r"肺(?:部|实质|内|野|叶|[上中下]叶)?(?:急性)?(?:局灶性|少量|少许|少部|弥漫性|散在|局部|多发|局灶|斑片状)?(?:感染(?!性疾病诊断标志)|炎[症性](?!指标))|"
              r"(?:肺部|肺叶|肺段|上叶|中叶|下叶|舌段|肺野|肺实质)[^，,：:]{0,8}?(?:感染性病变|感染性病灶|炎症|感染)|"
              r"肺实变|(?:上叶|中叶|下叶|舌段|肺内)[^，,：:]{0,6}?实变|"
              r"(?:双肺|两肺|左肺|右肺)[^，,：:]{0,14}?(?:渗出|浸润)[^，,：:]{0,6}?实变",
    "cough": r"咳嗽|干咳|呛咳|咳[了得个声]|(?<!止)咳(?=(?:\d|[一二三四五六七八九十数半几])|[、，。；\s])",
    "sputum": r"咳痰|咯痰|(?:有|伴)痰|排痰(?!治疗)|痰(?:多|鸣|量增|黏稠|粘稠|难咳|黄|白)|(?:黄|白|脓|血丝)痰",
    "breath": r"呼吸(?:稍|略|明显)?(?:困难|急促|增快|急速|费力|窘迫)|气促|气急|气喘|喘息|(?:憋|喘)气|喘憋|三凹征|鼻翼扇动",
    "wet": r"湿[性]?[啰罗锣][音声]|(?<!皮下)(?:捻发|水泡)[音声]",
    "low": r"低氧血症|低氧|(?:SpO2|SaO2|氧饱和度|指氧|血氧)(?:[：:\s]|为|约|下降至)*(?:[6-8]\d|9[01])(?:\.\d)?(?:\s*[%％]|(?![\d.]))",
    "fever": r"发热|高热|高烧|发烧|低热|低烧|体温(?:升高|升至)|体温[：:\s]*(?:最高|为|达|约|波动在|T[：:]?)?[：:\s]*(?:3[89]|4[0-2])(?:\.\d)?(?:\s*[℃°度])?|(?<![\d.])(?:3[89]|4[0-2])(?:\.\d)?\s*(?:℃|°|摄氏度)",
    "image": r"斑片影|斑片状.{0,5}?(?:影|渗出)|片状(?:密度增高影|浸润|渗出|影)|磨玻璃(?:样|状)?(?:影|密度)(?!结节)|"
             r"浸润(?:性)?(?:阴影|影|病灶)|树芽征|(?:肺野|肺内|肺(?:上|中|下)叶).{0,7}?(?:渗出|模糊影|密度增高影)",
    "effusion": r"胸腔(?:包裹性)?积液|胸水",
    "lower": r"下呼吸道感染|(?:急性)?(?:喘息性|痉挛性)?支气管炎|毛细支气管炎|细支气管炎|支气管哮喘急性发作",
    "upper": r"上呼吸道感染|上感|普通感冒|扁桃体炎|咽炎|鼻炎|鼻窦炎|喉炎|疱疹性咽峡炎|咽痛|流涕|鼻塞",
    "other": r"尿路感染|泌尿系感染|肾盂肾炎|中耳炎|胃肠炎|肠炎|阑尾炎|胆囊炎|胆管炎|肝脓肿|胰腺炎|皮肤软组织感染|"
             r"蜂窝织炎|乳腺炎|手足口病|幼儿急疹|轮状病毒性肠炎|登革热|腹泻|腹痛|尿频|尿痛|皮疹|"
             r"心力衰竭|心源性肺水肿|肺栓塞|肺.{0,3}癌|肺肿瘤|活动性肺结核|肺挫伤|药物性肺炎|放射性肺炎",
    "check": r"胸(?:部|片|片正位)|肺CT|肺部CT|肺部影像|肺野|肺纹理|肺结节|呼吸音|肺不张|气胸",
}
MATCHERS = {key: re.compile(value, re.I) for key, value in PATTERNS.items()}
CLAUSE = re.compile(r"[^\n。；;！？!?]+")
HISTORY = re.compile(r"(?:既往史|个人史|家族史|传染病史|过敏史)\s*[：:]")
CURRENT = re.compile(r"(?:现病史|体格检查|辅助检查|诊断依据|诊疗经过|现症见|刻下|本次|此次)\s*[：:]?")
NEG = re.compile(r"(?:未见|未及|未闻及|未诉|未再|未发现|未出现|未提示|未考虑|未伴|没有|否认|排除|不支持|不伴|无(?:明显|特殊|诉)?|肺部听诊阴性)")
UNCERTAIN = re.compile(r"不除外|不能除外|不能排除|不排除|未排除|未除外|可疑|疑似|待排|待除外|可能|拟诊|倾向|待明确|待查|考虑")
RULE_OUT = re.compile(r"(?<!不)(?<!不能)(?<!未)排查|(?:建议|拟|必要时|需|为|明确)[^，,：:]{0,8}(?<!不)(?<!不能)(?<!未)(?:除外|排除)|以排除|筛查")
PAST = re.compile(r"既往|(?:曾因|曾患|曾诊断|曾有|史[：:]|儿时|幼时)|(?:\d+|[两三四五六七八九十数])\s*年前")
CURRENT_EVENT = re.compile(r"现因|本次|此次|近[日期]|今[日天]|[又再]次出现|新[发出]|入院[前后]|加重|复发")
NONACTIVE_DIRECT = re.compile(r"慢性|陈旧|陈积|稳定|后遗|遗留|后改变|炎症后|吸收后|药物[相性]|放射[相性]|免疫相关|机化性|过敏性|嗜酸[性粒]|间质性")
EARLY_FOLLOWUP = re.compile(r"复诊|随访|复查|出院后|已愈|痊愈")
LUNG_LOCATION = re.compile(r"双肺|两肺|[左右上下]肺|肺[叶野内部门实段]|[上中下]叶|舌段|胸[部片]|心膈角|肋膈角")
NON_LUNG_LOCATION = re.compile(r"冠状动脉|颅内|脑[室沟白]|脑白质|食管|肝[内实]|肾[脏皮实]|脾[内实]|盆腔|前列腺|皮下")
PATHOGEN = re.compile(r"流感病毒|呼吸道合胞病毒|RSV|鼻病毒|腺病毒|偏肺病毒|冠状病毒|博卡病毒|肺炎支原体|肺炎衣原体|百日咳", re.I)
RESP_ASSAY = re.compile(r"核酸|RNA|DNA|PCR|抗原|呼吸道病原|鼻咽|咽拭子|痰培养|灌洗液", re.I)
SEROLOGY = re.compile(r"抗体|IgM|IgG|血清", re.I)
POSITIVE = re.compile(r"^(?:弱|强)?阳性|^(?:弱)?检出(?!限)|^\s*[（(]?\+")
NEGATIVE_RESULT = re.compile(r"阴性|未检出|不确定|临界|假阳性")
PLACEHOLDER = re.compile(r"[\s./\\—_\-；;、。0]*|(?:无(?:特殊|异常)?|未(?:填(?:写)?|知)|未知|暂无|主诉暂无|无主诉|空|null|none)[。\s]*", re.I)
DURATION = re.compile(r"(\d{1,2}|[一二三四五六七八九十数几半])\s*(?:余|多|来|个)?\s*(天|日|周|月|年|小时|小時|h)")
RECENT = re.compile(r"加重|出现|反复|阵发|急性|突发|进行性|新发|入院前|今日|昨[日天]")
CXR_NEGATIVE = re.compile(r"(?:双肺|两肺|肺野|胸片|肺(?:部)?CT|胸(?:部)?CT)[^。；]{0,10}?(?:未见明显异常|未见异常|未见明显感染|未见明显活动性病变|无明显异常|无明显感染)")

TIERS = {4: "较高｜当前直接肺部证据", 3: "可能｜肺炎疑似或较强组合", 2: "可能｜部分支持证据",
         1: "弱线索｜肺炎证据不足", 0: "本次无支持或资料不足"}
SIGNALS = {
    "direct": "本次有肺炎、肺部感染或肺实质异常的直接记载",
    "suspected": "病历提及肺炎或肺部感染可能、待排或活动性待定",
    "resp_fever_objective": "同一临床记录发热及呼吸表现，另有肺部客观支持",
    "resp_objective": "同一临床记录有呼吸表现和客观肺部线索",
    "resp_fever": "同一临床记录有发热和呼吸表现",
    "resp_fever_split": "不同临床条目分别记录发热和呼吸表现，联属仍待确认",
    "image": "影像有肺胸异常，感染性解释待结合病历核对",
    "pathogen_resp": "结构化检验有呼吸道病原体阳性及相关症状",
    "pathogen": "结构化检验有呼吸道病原体阳性，肺部受累证据有限",
    "lower": "有支气管炎、下呼吸道感染或多项下呼吸道表征",
    "fever_inflammation": "发热伴炎症指标升高，感染部位未明确",
    "resp_only": "仅见呼吸症状或体征，肺炎支持有限",
    "fever_only": "主要是发热线索，肺部定位证据不足",
    "upper_only": "主要是上呼吸道表现，缺乏支持肺炎的组合证据",
    "other_explanation": "可见其他诊疗线索，当前缺少独立肺炎证据",
    "history_or_negated": "肺炎相关表述主要为既往、非活动、排查或否定语境",
    "no_signal": "临床文本未提取到本次肺炎支持线索",
    "insufficient": "临床叙述不足，无法判断本次肺部受累",
}


@dataclass(frozen=True)
class Hit:
    key: str
    table: str
    row: int
    field: str
    start: int
    term: str
    polarity: str = "current"
    recent: bool = False

    @property
    def location(self):
        return f"{self.table}[{self.row}].{self.field}[{self.start}:{self.start + len(self.term)}]"


@dataclass(frozen=True)
class Decision:
    tier: int
    score: int
    reason: str
    evidence: tuple[Hit, ...]
    signals: tuple[str, ...]


def negated(before: str, after: str) -> bool:
    """Detect local negation and a short coordinated list of negative findings."""
    prefix = before[-28:]
    # A renewed affirmative clause or an uncertainty marker ends previous negation.
    prefix = re.split(r"(?<!否认)(?<!未见)[：:]|(?<!未)(?:伴有|出现|伴发|主诉|可闻及|可见|查见)|[，,、]\s*有|不除外|不能排除|未排除|未除外", prefix)[-1]
    if re.search(r"(?<!再)(?:较|稍|轻度)?无(?:明显|特殊)?(?:改善|好转|减轻|缓解|变化|加重|进展)", prefix):
        return False
    if re.match(r"^[）)\s]*(?:阴性|未见|已排除|不支持|均无)", after):
        return True
    candidates = list(NEG.finditer(prefix))
    if not candidates:
        return False
    ending = prefix[candidates[-1].end():]
    if re.search(r"伴|予|体温|\d|正常|余|\)|）|继续|既往", ending):
        return False
    if "，" in ending or "," in ending:
        return False
    if "、" in ending:
        return re.fullmatch(
            r"(?:明显|特殊|偶有|干湿性?|干性?|发热|高热|咳嗽|咳痰|咯痰|咯血|胸痛|胸闷|气喘|气促|喘息|鼻塞|流涕|咽痛|畏寒|寒战|"
            r"恶心|呕吐|腹痛|腹泻|头晕|头痛|乏力|呼吸困难|呼吸急促|端坐呼吸|咳粉红色泡沫痰|夜间阵发性|"
            r"啰音|湿[性]?啰音|哮鸣音|肺炎|[\s、])+", ending
        ) is not None
    return len(ending) <= 10


def find_hits(text: str, table: str, row: int, field: str):
    historical_section = False
    for clause in CLAUSE.finditer(text):
        line = clause.group()
        section_start = HISTORY.search(line)
        resume = CURRENT.search(line, section_start.end() if section_start else 0)
        if not section_start and resume:
            historical_section = False
        for key, pattern in MATCHERS.items():
            for match in pattern.finditer(line):
                left = line[:match.start()]
                before = re.split(r"[，,：:]", left)[-1][-22:]
                after = re.split(r"[，,：:]", line[match.end():], maxsplit=1)[0][:20]
                recent = field in PRIMARY and bool(RECENT.search(before + after) or any(
                    unit in {"天", "日", "小时", "小時", "h"} or (unit == "周" and n in {"一", "1", "两", "2", "半"})
                    for n, unit in DURATION.findall(before + after)
                ))
                polarity = "current"
                masked_negation = re.sub(r"不能排除|不排除|未排除|不能除外|不除外|未除外|未考虑除外", "疑似", left)
                if key == "direct" and re.search(r"接触|家人|家属|母亲|父亲|同班|同住", before[-13:]):
                    polarity = "incidental"
                elif negated(masked_negation, after):
                    polarity = "negated"
                elif (section_start and section_start.start() < match.start()
                      and (not resume or resume.start() > match.start())) or historical_section or (
                    PAST.search(before) and not CURRENT_EVENT.search(before)
                ):
                    polarity = "historical"
                elif re.match(r"相关病例|相关检测|指南|共识|家属|疫苗|患者接触", after) and key == "direct":
                    polarity = "incidental"
                elif re.search(r"(?:如有|若有|如出现|若出现|警惕发生|注意有无|观察有无)", before[-12:]):
                    polarity = "planned"
                elif key in {"direct", "image", "effusion"} and RULE_OUT.search(before):
                    polarity = "planned"
                elif key == "direct":
                    same_clause = before + match.group() + after
                    if NONACTIVE_DIRECT.search(same_clause) or (field in PRIMARY and EARLY_FOLLOWUP.search(after)):
                        if re.search(r"陈旧|后遗|遗留|后改变|炎症后|吸收后|稳定|慢性|药物[相性]|放射[相性]|免疫相关|嗜酸[性粒]|过敏性", same_clause):
                            polarity = "nonacute"
                        else:
                            polarity = "suspected"
                    elif UNCERTAIN.search(re.split(r"[，,]", left)[-1][-13:] + after[:6]) or (
                        len(line) - match.end() <= 8 and text[clause.end():clause.end() + 1] in {"?", "？"}
                    ):
                        polarity = "suspected"
                if key == "image":
                    local = re.split(r"[：:|]", left)[-1][-50:] + match.group()
                    if NON_LUNG_LOCATION.search(before) or (not LUNG_LOCATION.search(local) and not re.search(r"树芽征", match.group())):
                        polarity = "incidental"
                    elif after.startswith("结节") or re.search(
                        r"微小.*结节|结节.*随访|陈旧|稳定|肿瘤所致|心衰所致|较前无变化", before + after
                    ) or ("磨玻璃" in match.group() and re.search(r"结节[^。；]{0,11}$", left)):
                        polarity = "nonacute"
                    elif polarity == "current" and re.match(r"^[，,\s]*(?:考虑|提示)[^。；，,]{0,6}炎症", line[match.end():]):
                        key_for_hit = "direct"
                        yield Hit(key_for_hit, table, row, field, clause.start() + match.start(), match.group(), "suspected", recent)
                if key == "direct" and field == "treatment_plan" and polarity == "current":
                    polarity = "suspected"
                yield Hit(key, table, row, field, clause.start() + match.start(), match.group(), polarity, recent)
        if section_start:
            historical_section = resume is None


def clinical_hits(record: dict):
    hits = []
    narrative = False
    normal_chest = False
    for table, fields in FIELDS.items():
        for index, row in enumerate(record.get(table, [])):
            for field in fields:
                text = row.get(field)
                if not isinstance(text, str) or PLACEHOLDER.fullmatch(text):
                    continue
                narrative |= table != "emr_ex_clinical" and field != "treatment_plan" and bool(re.search(r"[\u4e00-\u9fff]", text))
                normal_chest |= field in DIAGNOSTIC and bool(CXR_NEGATIVE.search(text))
                hits.extend(find_hits(text, table, index, field))
    return hits, narrative, normal_chest


def laboratory_hits(record: dict) -> list[Hit]:
    hits = []
    table = "emr_ex_lab_item"
    for index, row in enumerate(record.get(table, [])):
        name = str(row.get("item_name") or "")
        pathogen = PATHOGEN.search(name)
        results = [str(row.get(field) or "").strip() for field in (
            "examination_result_name", "source_examination_result_name",
        )]
        if pathogen and not any(NEGATIVE_RESULT.search(value) for value in results) and any(POSITIVE.search(value) for value in results):
            tag = "pathogen" if RESP_ASSAY.search(name) and not SEROLOGY.search(name) else "pathogen_unclear"
            hits.append(Hit(tag, table, index, "item_name", pathogen.start(), pathogen.group()))
        analyte = re.fullmatch(r"(?:超敏)?C[\-－ ]?反应蛋白(?:\s*\(?CRP\)?)?|超敏CRP|CRP|降钙素原|PCT", name, re.I)
        if (analyte and any(re.fullmatch(r"高|偏高|升高|H|↑|超过参考范围上限", value, re.I) for value in results)
                and not any(re.fullmatch(r"低|偏低|L|↓|正常", value, re.I) for value in results)):
            hits.append(Hit("inflammation", table, index, "item_name", 0, name))
    return hits


RESP = {"cough", "sputum", "breath", "wet", "low"}
OBJECTIVE = {"wet", "low", "image"}
COMBINATIONS = {
    "resp_fever_objective": lambda keys: (
        "fever" in keys and (keys & {"wet", "low"} or keys & (RESP - OBJECTIVE) and keys & OBJECTIVE)
    ),
    "resp_objective": lambda keys: keys & (RESP - OBJECTIVE) and keys & OBJECTIVE,
    "resp_fever": lambda keys: "fever" in keys and keys & RESP,
}


def screen(record: dict) -> Decision:
    hits, narrative, normal_chest = clinical_hits(record)
    hits.extend(laboratory_hits(record))
    active = {hit.key for hit in hits if hit.polarity == "current"}
    direct = [hit for hit in hits if hit.key == "direct" and hit.polarity == "current"]
    suspect = [hit for hit in hits if hit.key == "direct" and hit.polarity == "suspected"]
    primary = {hit.key for hit in hits if hit.field in PRIMARY and hit.polarity == "current"}
    recent = {hit.key for hit in hits if hit.recent and hit.polarity == "current"}
    by_row: dict[tuple[str, int], set[str]] = {}
    for hit in hits:
        if hit.polarity == "current":
            by_row.setdefault((hit.table, hit.row), set()).add(hit.key)
    supporting_rows = {
        reason: {address for address, keys in by_row.items() if supports(keys)}
        for reason, supports in COMBINATIONS.items()
    }
    # Only use a case-wide association for weak evidence, since rows can represent different dates.
    image = "image" in active
    effusion = "effusion" in active
    respiratory = active & RESP
    alternative = "other" in primary
    clinical_tie = (
        4 * len(recent & (RESP | {"fever"})) + 2 * len(primary & RESP)
        + 2 * len(active & OBJECTIVE) + 4 * image + min(len(respiratory), 4)
        + 2 * ("inflammation" in active) + ("pathogen" in active)
        - 3 * alternative - 2 * normal_chest
    )

    if direct:
        tier, base, reason = 4, 80 + 5 * any(h.field in DIAGNOSTIC for h in direct), "direct"
    elif suspect:
        tier, base, reason = 3, 67, "suspected"
    elif supporting_rows["resp_fever_objective"]:
        tier, base, reason = 3, 58, "resp_fever_objective"
    elif supporting_rows["resp_objective"] and not alternative:
        tier, base, reason = 3, 50, "resp_objective"
    elif supporting_rows["resp_fever"]:
        tier, base, reason = 2, 46 + 4 * ("pathogen" in active), "resp_fever"
    elif "pathogen" in active and respiratory:
        tier, base, reason = 2, 54, "pathogen_resp"
    elif image and (respiratory or "fever" in active) and not alternative:
        tier, base, reason = 2, 52, "image"
    elif "fever" in active and respiratory and not alternative and (primary & RESP or "fever" in primary):
        tier, base, reason = 2, 35, "resp_fever_split"
    elif "lower" in active and (respiratory or "fever" in active):
        tier, base, reason = 2, 34, "lower"
    elif (image or effusion) and not alternative:
        tier, base, reason = 2, 31, "image"
    elif "pathogen" in active:
        tier, base, reason = 2, 29, "pathogen"
    elif "lower" in active or len(respiratory) > 1:
        tier, base, reason = 1, 27, "lower"
    elif alternative and not respiratory:
        tier, base, reason = 0, 4, "other_explanation"
    elif "fever" in active and "inflammation" in active:
        tier, base, reason = 1, 23, "fever_inflammation"
    elif respiratory:
        tier, base, reason = 1, 18 + 4 * bool(primary & RESP) + 3 * bool(respiratory & {"breath", "low", "wet"}), "resp_only"
    elif "fever" in active:
        tier, base, reason = 1, 16 + 4 * ("fever" in primary) + 2 * ("pathogen_unclear" in active) - 2 * ("upper" in active), "fever_only"
    elif "upper" in active:
        tier, base, reason = 0, 8, "upper_only"
    elif any(hit.key == "direct" and hit.polarity != "current" for hit in hits):
        tier, base, reason = 0, 6, "history_or_negated"
    elif not narrative:
        tier, base, reason = 0, 0, "insufficient"
    else:
        tier, base, reason = 0, 3, "no_signal"

    priority = {
        "direct": ("direct", "image", "fever", "cough", "wet", "breath"),
        "suspected": ("direct", "image", "fever", "cough"),
        "resp_fever_objective": ("fever", "cough", "sputum", "breath", "wet", "low", "image"),
        "resp_objective": ("cough", "sputum", "breath", "wet", "low", "image"),
        "resp_fever": ("fever", "cough", "sputum", "breath", "wet", "low"),
        "resp_fever_split": ("fever", "cough", "sputum", "breath", "wet", "low"),
        "pathogen_resp": ("pathogen", "cough", "sputum", "breath", "fever"),
        "pathogen": ("pathogen", "fever"),
        "image": ("image", "effusion", "cough", "sputum", "breath", "fever"),
        "lower": ("lower", "sputum", "cough", "breath", "wet", "low", "fever"),
        "fever_inflammation": ("fever", "inflammation", "pathogen_unclear"),
        "resp_only": ("cough", "sputum", "breath", "wet", "low", "upper", "other"),
        "fever_only": ("fever", "upper", "pathogen_unclear"),
        "history_or_negated": ("direct",),
        "other_explanation": ("other", "fever", "direct", "image", "effusion"),
        "upper_only": ("upper", "direct"),
    }.get(reason, ("check", "direct", "other"))
    rows = supporting_rows.get(reason, set())
    best_row = max(rows, key=lambda address: (
        len(by_row[address] & (RESP | OBJECTIVE | {"fever"})),
        sum(hit.recent and hit.polarity == "current" for hit in hits if (hit.table, hit.row) == address),
        address,
    ), default=None)
    evidence = []
    for key in priority:
        if key == "direct" and reason != "direct":
            polarities = {"suspected"} if reason == "suspected" else {"incidental", "negated", "historical", "planned", "nonacute"}
        else:
            polarities = {"current"}
        relevant = [hit for hit in hits if hit.key == key and hit.polarity in polarities]
        if relevant:
            evidence.append(max(relevant, key=lambda hit: (
                (hit.table, hit.row) == best_row, hit.recent,
                hit.field in (DIAGNOSTIC if key in {"direct", "image"} else PRIMARY),
            )))
    flags = set(active)
    flags.update(hit.polarity + "_pneumonia" for hit in hits if hit.key == "direct" and hit.polarity != "current")
    if normal_chest:
        flags.add("normal_chest")
    return Decision(tier, base + clinical_tie, reason, tuple(evidence), tuple(sorted(flags)))


def read_objects(path: Path):
    """Keep original serialized objects so the two exports preserve every source value."""
    raw = path.read_bytes()
    if not raw.startswith(b"[\n  {") or not raw.endswith(b"\n  }\n]"):
        raise ValueError("Expected a UTF-8 array of two-space-indented encounter objects.")
    objects = raw[2:-2].split(b",\n  {")
    objects[1:] = [b"  {" + item for item in objects[1:]]
    records = [json.loads(item) for item in objects]
    if records != json.loads(raw):
        raise ValueError("Record boundaries do not agree with the JSON parser.")
    return raw, objects, records


def shortlist(decisions: list[Decision], count: int) -> list[int]:
    if not 0 < count <= len(decisions):
        raise ValueError("The requested count must be between 1 and the number of source records.")
    return sorted(range(len(decisions)), key=lambda i: (
        -decisions[i].tier, -decisions[i].score,
        sha256(f"pneumonia-screening-20261201:{i + 1}".encode()).hexdigest(),
    ))[:count]


def write_subset(stream, objects: list[bytes], indexes: list[int]):
    stream.write(b"[")
    for position, index in enumerate(indexes):
        stream.write(b",\n" if position else b"\n")
        stream.write(objects[index])
    stream.write(b"\n]")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def output_results(source: Path, destination: Path, count: int, zip_excluded: bool = False):
    raw, objects, records = read_objects(source)
    decisions = [screen(record) for record in records]
    ranked = shortlist(decisions, count)
    ranks = {index: rank for rank, index in enumerate(ranked, 1)}
    kept = sorted(ranks)
    removed = [i for i in range(len(records)) if i not in ranks]
    order_kept = {index: order for order, index in enumerate(kept, 1)}
    order_removed = {index: order for order, index in enumerate(removed, 1)}
    boundary = decisions[ranked[-1]]

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".screening-") as staging:
        run = Path(staging)
        kept_file = run / f"retained_{count}.json"
        excluded_member = f"excluded_{len(removed)}.json"
        removed_file = run / (f"excluded_{len(removed)}.zip" if zip_excluded else excluded_member)
        with kept_file.open("wb") as stream:
            write_subset(stream, objects, kept)
        if zip_excluded:
            with ZipFile(removed_file, "w", compression=ZIP_DEFLATED) as archive:
                with archive.open(excluded_member, "w") as stream:
                    write_subset(stream, objects, removed)
        else:
            with removed_file.open("wb") as stream:
                write_subset(stream, objects, removed)
        with (run / "screening_decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("原数组序号", "去留", "结果文件内序号", "入选优先次序", "证据等级", "排序分",
                             "主要理由代码", "逐条筛选理由", "证据词及原字段定位", "证据标记"))
            for index, decision in enumerate(decisions):
                retained = index in ranks
                why = SIGNALS[decision.reason]
                if retained and decision.tier <= 1:
                    why += "。按配额及相对优先级纳入弱证据候选"
                if not retained and decision.tier >= 1:
                    why += "。可见线索低于本轮保留边界或同分裁决未入选"
                if not retained and decision.tier == 0:
                    why += "。该记录优先级低于保留边界"
                evidence = " ｜ ".join(f"{hit.term} ({hit.polarity}, {hit.location})" for hit in decision.evidence)
                writer.writerow((index + 1, "保留" if retained else "剔除",
                                 order_kept[index] if retained else order_removed[index], ranks.get(index, ""),
                                 TIERS[decision.tier], decision.score, decision.reason, why, evidence, "|".join(decision.signals)))
        shutil.copyfile(SCHEMA, run / "schema_snapshot.xml")
        for file, indexes in ((kept_file, kept), (removed_file, removed)):
            if file == removed_file and zip_excluded:
                with ZipFile(file) as archive:
                    actual = archive.read(excluded_member)
            else:
                actual = file.read_bytes()
            expected = b"[\n" + b",\n".join(objects[i] for i in indexes) + b"\n]" if indexes else b"[\n]"
            if actual != expected or json.loads(actual) != [records[i] for i in indexes]:
                raise ValueError(f"Source object or order mismatch in {file.name}.")
        if len(kept) != count or sorted(kept + removed) != list(range(len(records))):
            raise ValueError("The outputs do not partition the original array.")
        if source.read_bytes() != raw:
            raise ValueError("The source changed during the screening run.")
        with (run / "screening_decisions.csv").open(encoding="utf-8-sig", newline="") as stream:
            ledger = list(csv.DictReader(stream))
        for index, row in enumerate(ledger):
            retained = index in ranks
            if (row["原数组序号"], row["去留"], row["结果文件内序号"]) != (
                str(index + 1), "保留" if retained else "剔除",
                str((order_kept if retained else order_removed)[index]),
            ):
                raise ValueError("The decision ledger does not map back to the result files.")
        if len(ledger) != len(records) or any(not row["逐条筛选理由"] for row in ledger):
            raise ValueError("The decision ledger has missing records or reasons.")
        for record, decision in zip(records, decisions, strict=True):
            for hit in decision.evidence:
                value = record[hit.table][hit.row][hit.field]
                if value[hit.start:hit.start + len(hit.term)] != hit.term:
                    raise ValueError("An evidence locator does not match its source.")
        kept_reasons = Counter(decisions[i].reason for i in kept)
        removed_reasons = Counter(decisions[i].reason for i in removed)
        tier_counts = {
            label: {"retained": sum(decisions[i].tier == key for i in kept),
                    "excluded": sum(decisions[i].tier == key for i in removed)}
            for key, label in TIERS.items()
        }
        reason_counts = {
            name: {"retained": kept_reasons[name], "excluded": removed_reasons[name]}
            for name in SIGNALS
        }
        manifest = {
            "batch_id": source.parent.name, "stage": "data_preparation", "run_id": destination.name,
            "input": {"path": str(source.resolve()), "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
                      "records": len(records), "unique_encounter_keys": len({(r["patient_id"], r["serial_number"]) for r in records}),
                      "empty_text": sum(not str(r.get("text") or "").strip() for r in records)},
            "guide": {"path": str(GUIDE.relative_to(ROOT)), "sha256": digest(GUIDE)},
            "clinical_references": [
                {"title": "中国成人社区获得性肺炎诊断和治疗指南（2016年版）", "doi": "10.3760/cma.j.issn.1001-0939.2016.04.005"},
                {"title": "儿童社区获得性肺炎诊疗规范（2019年版）", "doi": "10.3760/cma.j.issn.1674-2397.2019.01.002"},
            ],
            "schema_snapshot": {"source": str(SCHEMA.relative_to(ROOT)), "sha256": digest(run / "schema_snapshot.xml")},
            "code": {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                     "worktree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                     "path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": digest(Path(__file__))},
            "parameters": {"retain": count, "tie_break": "SHA-256 of pneumonia-screening-20261201:<1-based source position>",
                           "selection": "tier descending, score descending, tie hash ascending",
                           "source_order_in_exports": True, "zip_excluded": zip_excluded},
            "totals": {"retained": len(kept), "excluded": len(removed), "tiers": tier_counts, "reasons": reason_counts},
            "cutoff": {"tier": boundary.tier, "score": boundary.score,
                       "retained_at_same_tier_and_score": sum(
                           (decisions[i].tier, decisions[i].score) == (boundary.tier, boundary.score) for i in kept
                       ),
                       "excluded_at_same_tier_and_score": sum(
                           (decisions[i].tier, decisions[i].score) == (boundary.tier, boundary.score) for i in removed
                       )},
            "validation": {
                "both_outputs_parse": True, "source_unchanged": True,
                "exact_object_bytes_values_and_order": True, "complete_disjoint_partition_by_source_position": True,
                "ledger_decisions_reasons_and_output_positions": True,
                "all_evidence_locators_match_source": True,
                "full_clinician_or_human_double_review": False,
            },
            "outputs": {file.name: {"bytes": file.stat().st_size, "sha256": digest(file)}
                        for file in (kept_file, removed_file, run / "screening_decisions.csv", run / "schema_snapshot.xml")},
        }
        if zip_excluded:
            manifest["outputs"][removed_file.name]["json_member"] = excluded_member
        (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        run.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--retain", required=True, type=int)
    parser.add_argument("--zip-excluded", action="store_true")
    args = parser.parse_args()
    manifest = output_results(args.source, args.destination, args.retain, zip_excluded=args.zip_excluded)
    print(json.dumps({"totals": manifest["totals"], "cutoff": manifest["cutoff"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
