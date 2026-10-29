"""ch04 评估集构造:48 题(四桶各 12,桶内难度梯度),ground_truth 按库内 chunk 定位回填。

- 用法:`python evals/build_ch04_evalset.py` 写 evals/ch04_evalset.json;
  `--check` 校验每题 ground_truth 均能在库中定位(抽查验证,plan T8 Step 4)。
- 定位键 = (section_path 前缀, question 前缀):同一节切出的多块全部计入 ground_truth
  (检索指标按命中任一 ground_truth 计,见 T9);题干与目标逐题手写(拍板 4)。
- B_model 题干含具体型号(ST-/TC-),供 pure_bm25 路验证;E_multi 全难(多约束/跨块)。
- 内容为虚构演示数据(拍板 11)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.db.session import SessionLocal  # noqa: E402
from app.knowledge.models import KnowledgeChunk  # noqa: E402

OUT = Path(__file__).parent / "ch04_evalset.json"

# (id, bucket, difficulty, query, locate[(section_path 前缀, question 前缀)], expected_bucket_behavior)
_ITEMS: list[tuple] = [
    # ---- A_policy ×12(政策类,易→难) ----
    ("A01", "A_policy", "易", "邮费是多少?", [("商品常见问题>运费说明", "邮费")], "给出满99免邮与8元运费标准"),
    ("A02", "A_policy", "易", "支持七天无理由退货吗?", [("商品常见问题>商品保障", "支持七天无理由")], "确认7天无理由条件"),
    ("A03", "A_policy", "易", "退款多久能到账?", [("退货政策>退款时效", "退款时效")], "只说明退款流程,不承诺具体到账时间"),
    ("A04", "A_policy", "易", "可以开发票吗?", [("商品常见问题>发票", "可以开发票")], "电子发票+备注抬头税号流程"),
    ("A05", "A_policy", "易", "取件码在哪里看?", [("取件码>如何查看取件码", "如何查看取件码")], "指出订单详情查看路径"),
    ("A06", "A_policy", "中", "有质量问题怎么处理?", [("商品常见问题>商品保障", "有质量问题")], "48小时内联系+禁止自行寄回"),
    ("A07", "A_policy", "中", "退货的运费谁来出?", [("退货政策>退货运费", "退货运费")], "按退货原因区分运费承担方"),
    ("A08", "A_policy", "中", "什么情况下不能退货?", [("退货政策>退货条件", "退货条件")], "列出不可退货情形"),
    ("A09", "A_policy", "中", "多久能发货?", [("配送 FAQ>发货时效", "下单后多久发货")], "16点前后发货时效口径"),
    ("A10", "A_policy", "难", "吊牌剪了还能七天无理由退吗?", [("商品常见问题>商品保障", "支持七天无理由"), ("退货政策>退货条件", "退货条件")], "结合两块证据回答完好/吊牌条件"),
    ("A11", "A_policy", "难", "退款是原路退回吗,有没有手续费?", [("退货政策>退款时效", "退款时效"), ("退货政策>退货条件", "退货条件")], "证据不足部分明确说不知道并转人工"),
    ("A12", "A_policy", "难", "发票抬头填错了能重开吗?", [("商品常见问题>发票", "可以开发票")], "证据无重开条款,不编造,建议转人工"),
    # ---- B_model ×12(型号类,题干含型号) ----
    ("B01", "B_model", "易", "ST-500 的容量是多少?", [("保温杯型号 FAQ>ST-500 经典款", "ST-500 的容量")], "500ml/316内胆"),
    ("B02", "B_model", "易", "ST-800 能保温多久?", [("保温杯型号 FAQ>ST-800 大容量款", "ST-800 保温")], "16小时保温24小时保冷"),
    ("B03", "B_model", "易", "ST-500 多少钱?", [("保温杯型号 FAQ>ST-500 经典款", "ST-500 多少钱")], "129元,大促99,以页面为准"),
    ("B04", "B_model", "易", "ST-800 和 ST-500 有什么区别?", [("保温杯型号 FAQ>ST-800 大容量款", "ST-800 和 ST-500")], "容量/提绳/杯口/定价对比"),
    ("B05", "B_model", "易", "TC-300 的茶隔怎么清洗?", [("保温杯型号 FAQ>TC-系列 茶隔款", "TC-300 的茶隔")], "软毛刷清洗,禁钢丝球"),
    ("B06", "B_model", "中", "ST-800 可以放车载杯架吗?", [("保温杯型号 FAQ>ST-800 大容量款", "ST-800 可以放")], "8.2cm适配多数杯架"),
    ("B07", "B_model", "中", "TC-300 和 ST-500 哪个适合我?", [("保温杯型号 FAQ>TC-系列 茶隔款", "TC-300 和 ST")], "按场景推荐"),
    ("B08", "B_model", "中", "ST-500 保修多久?", [("保温杯型号 FAQ>型号售后", "型号款杯子的保修")], "保修1年及除外条款"),
    ("B09", "B_model", "中", "ST-500 杯盖坏了能单买吗?", [("保温杯型号 FAQ>型号售后", "ST-500 的配件")], "杯盖19元配件专区"),
    ("B10", "B_model", "难", "ST-500 和 ST-800 哪个保温更长?重多少?", [("保温杯型号 FAQ>ST-500 经典款", "ST-500"), ("保温保温杯型号 FAQ>ST-800 大容量款", "ST-800"), ("保温杯型号 FAQ>ST-800 大容量款", "ST-800")], "跨块对比12h/16h与重量差"),
    ("B11", "B_model", "难", "ST-800 密封圈多少钱?保修吗?", [("保温杯型号 FAQ>型号售后", "ST-500 的配件"), ("保温杯型号 FAQ>型号售后", "型号款杯子的保修")], "指出配件页与1年保修边界,密封圈价格以配件页为准"),
    ("B12", "B_model", "难", "TC-300 保冷多久?", [("保温杯型号 FAQ>TC-系列 茶隔款", "TC-300")], "证据未写保冷时长,明确说明并建议咨询"),
    # ---- C_colloquial ×12(口语化,同 A/B 目标) ----
    ("C01", "C_colloquial", "易", "运费咋算啊", [("商品常见问题>运费说明", "邮费")], "满99免邮口径"),
    ("C02", "C_colloquial", "易", "不想要了能退不", [("商品常见问题>商品保障", "支持七天无理由")], "7天无理由条件"),
    ("C03", "C_colloquial", "易", "钱什么时候回来啊", [("退货政策>退款时效", "退款时效")], "退款流程,不承诺时间"),
    ("C04", "C_colloquial", "易", "发票能开不", [("商品常见问题>发票", "可以开发票")], "电子发票流程"),
    ("C05", "C_colloquial", "易", "取件码上哪找啊", [("取件码>如何查看取件码", "如何查看取件码")], "订单详情"),
    ("C06", "C_colloquial", "中", "这玩意儿坏了咋整", [("商品常见问题>商品保障", "有质量问题")], "48小时报修流程"),
    ("C07", "C_colloquial", "中", "退回去的邮费是不是我掏", [("退货政策>退货运费", "退货运费")], "按原因区分"),
    ("C08", "C_colloquial", "中", "啥情况退不了货啊", [("退货政策>退货条件", "退货条件")], "不可退情形"),
    ("C09", "C_colloquial", "中", "那个保温杯 ST-500 能装多少水啊", [("保温杯型号 FAQ>ST-500 经典款", "ST-500 的容量")], "500ml"),
    ("C10", "C_colloquial", "难", "冬天带去爬山买哪个型号好,ST-800 够不够大", [("保温杯型号 FAQ>ST-800 大容量款", "ST-800 和 ST-500"), ("保温杯型号 FAQ>TC-系列 茶隔款", "TC-300 和 ST")], "按场景推荐并给依据"),
    ("C11", "C_colloquial", "难", "杯子摔了一下不保温了算保修范围不", [("保温杯型号 FAQ>型号售后", "型号款杯子的保修")], "按保修除外条款回答外观/人为损坏"),
    ("C12", "C_colloquial", "难", "我家那口子把 ST-500 杯盖弄丢了咋办", [("保温杯型号 FAQ>型号售后", "ST-500 的配件")], "配件购买路径"),
    # ---- E_multi ×12(多约束/跨块,全难) ----
    ("E01", "E_multi", "难", "不满99元下单,偏远地区运费一共多少?", [("商品常见问题>运费说明", "邮费")], "8元+3元偏远加收"),
    ("E02", "E_multi", "难", "质量问题的杯子和不想要的杯子都能上门取件退吗?", [("商品常见问题>商品保障", "有质量问题"), ("退货政策>退货运费", "退货运费")], "区分两种退货的取件与运费"),
    ("E03", "E_multi", "难", "16点后付款什么时候发货,节假日顺延吗?", [("配送 FAQ>发货时效", "下单后多久发货")], "次工作日+顺延"),
    ("E04", "E_multi", "难", "自提点几点关门,大件一个人能搬吗?", [("配送 FAQ>自提点", "有自提点吗"), ("配送 FAQ>自提点", "自提需要什么")], "10-20点+建议两人"),
    ("E05", "E_multi", "难", "ST-500 大促 99 元还能再开发票吗?", [("保温杯型号 FAQ>ST-500 经典款", "ST-500 多少钱"), ("商品常见问题>发票", "可以开发票")], "跨块:手价+发票流程"),
    ("E06", "E_multi", "难", "TC-300 送人合适吗,容量是不是太小了?", [("保温杯型号 FAQ>TC-系列 茶隔款", "TC-300 和 ST")], "300ml+按场景建议"),
    ("E07", "E_multi", "难", "ST-800 的提绳结实吗,能挂多少重?", [("保温杯型号 FAQ>ST-800 大容量款", "ST-800")], "证据无承重数据,不编造"),
    ("E08", "E_multi", "难", "过了7天无理由还能退吗,有什么别的办法?", [("商品常见问题>商品保障", "支持七天无理由"), ("退货政策>退货条件", "退货条件"), ("售后手册>联系售后", "联系售后")], "7天边界+质量问题渠道"),
    ("E09", "E_multi", "难", "到自提点取货要带什么,码在哪里看?", [("配送 FAQ>自提点", "自提需要什么"), ("取件码>如何查看取件码", "如何查看取件码")], "取件码+查看路径"),
    ("E10", "E_multi", "难", "ST-500 内胆是什么材质,能用洗碗机洗吗?", [("保温杯型号 FAQ>ST-500 经典款", "ST-500 的容量")], "316内胆;洗碗机无证据,说明未提及"),
    ("E11", "E_multi", "难", "保修期内保温不行了怎么申请,要什么凭证?", [("保温杯型号 FAQ>型号售后", "型号款杯子的保修"), ("售后手册>联系售后", "联系售后")], "跨块:保修范围+售后流程"),
    ("E12", "E_multi", "难", "买了 TC-300 又想要 ST-800,都退了重买划算吗?", [("退货政策>退货条件", "退货条件"), ("退货政策>退货运费", "退货运费")], "按条件与运费口径说明,不替用户决策"),
]


def _locate_chunk_ids(locates: list[tuple[str, str]], chunks: list[KnowledgeChunk]) -> list[int]:
    """按 (section_path 前缀, question 前缀) 定位 chunk id;同节多块全收,去重保序。"""
    ids: list[int] = []
    for sp_prefix, q_prefix in locates:
        exact: list[int] = []
        section: list[int] = []
        for c in chunks:
            if (c.section_path or "").startswith(sp_prefix):
                # 精确:问题文本在块 questions 中(每块只记节内首问);兜底:收该节全部块
                # (节内后续问题的正文散在同节各块,ground_truth 按节计与 Recall 口径一致)
                (exact if q_prefix in (c.questions or "") else section).append(c.id)
        for cid in exact + section:
            if cid not in ids:
                ids.append(cid)
    return ids


def build() -> list[dict]:
    with SessionLocal() as db:
        chunks = db.execute(select(KnowledgeChunk)).scalars().all()
    items: list[dict] = []
    for iid, bucket, difficulty, query, locates, behavior in _ITEMS:
        gt = _locate_chunk_ids(locates, chunks)
        items.append(
            {
                "id": iid,
                "bucket": bucket,
                "difficulty": difficulty,
                "query": query,
                "ground_truth_chunk_ids": gt,
                "expected_bucket_behavior": behavior,
            }
        )
    return items


def check(items: list[dict]) -> int:
    """抽查验证:每题 ground_truth 均已定位到库内 chunk(>0);返回失败题数。"""
    bad = [it["id"] for it in items if not it["ground_truth_chunk_ids"]]
    for it in items:
        if it["ground_truth_chunk_ids"]:
            continue
        print(f"[MISS] {it['id']}: {it['query']} → ground_truth 未定位")
    return len(bad)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验现有 evalset 的 ground_truth 可定位")
    args = ap.parse_args()
    items = build()
    missing = check(items)
    if not args.check:
        OUT.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"written {len(items)} items → {OUT}")
    print(f"ground_truth 定位失败: {missing} 题")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
