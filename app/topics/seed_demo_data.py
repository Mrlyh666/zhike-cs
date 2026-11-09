"""Ch10 演示数据集(确定性,不依赖 LLM):17 类 × 10 条手写模拟问题,带多标签。

背景:LLM 批量造数据端点不稳定(长 prompt 时快时慢、批量 ainvoke cancel 卡死),
演示级改用确定性手写数据集推进验证链路——模拟问题本来就是"造出来的",
手写等价且立刻可用、可复现。生成 data/ch10/full.csv
(列 question/source/true_labels/split,80/10/10 分层,复用 data_gen 管线)。

数据格式:每行 "标签1 标签2||问题文本"(空格分隔多标签,|| 后是问题)。
"""
import csv
import json
import os
import random
import re
import sys

# 纯 Python 清洗(不依赖 data_gen,避免触发 langchain import 链)
_PHONE_RE = re.compile(r"1[3-9]\d{9}")
_ORDER_RE = re.compile(r"(?:订单号|单号|订单)[:：]?\s*[A-Za-z0-9]{8,}")


def clean(text: str) -> str:
    text = _PHONE_RE.sub(lambda m: m.group()[:3] + "****" + m.group()[-4:], text)
    text = _ORDER_RE.sub("***", text)
    return text.strip()


def stratified_split(rows: list[dict], labels: list[str]) -> dict[str, list[dict]]:
    """样本级迭代分层 80/10/10(多标签样本按任一类计,逐类贪心按比例)。"""
    rng = random.Random(42)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    result: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    label_totals: dict[str, int] = {}
    for row in shuffled:
        for lbl in row["true_labels"]:
            label_totals[lbl] = label_totals.get(lbl, 0) + 1
    split_counts = {l: {"train": 0, "val": 0, "test": 0} for l in labels}
    for row in shuffled:
        best = "train"
        best_def = float("-inf")
        for s in ("train", "val", "test"):
            d = 0.0
            for lbl in row["true_labels"]:
                if lbl in label_totals:
                    d += ratios[s] * label_totals[lbl] - split_counts.get(lbl, {}).get(s, 0)
            if d > best_def:
                best_def, best = d, s
        result[best].append(row)
        for lbl in row["true_labels"]:
            if lbl in split_counts:
                split_counts[lbl][best] += 1
    return result

DATA = [
    # 退换货(10)
    "退换货||这件衣服不满意想退货",
    "退换货||买的鞋不合适可以换一双吗",
    "退换货||能退款吗 我不想要了",
    "退换货||七天无理由退货怎么操作",
    "退换货||退货流程麻烦帮我走一下",
    "退换货||我想把这两件都退掉",
    "退换货||换货要多久才能到",
    "退换货||申请退款后钱多久到账",
    "退换货 质量问题||收到的有破损 我要退货",
    "退换货 运费||退回去的运费怎么算",
    # 物流(10)
    "物流||快递到哪了 怎么还没到",
    "物流||物流信息三天没更新了",
    "物流||包裹显示已签收但我没收到",
    "物流||能帮我查一下快递单号吗",
    "物流||发货多久了还没物流信息",
    "物流 其他||包裹破了 里面的东西压坏了",
    "物流||快递一直卡在转运中心不动",
    "物流||能换个快递吗 太慢了",
    "物流 订单修改||收货地址写错了 快递还在路上",
    "物流 其他||我要投诉物流太慢了",
    # 尺码(10)
    "尺码||这个尺码怎么选 我平时穿M",
    "尺码||衣服偏大还是偏小",
    "尺码 退换货||买大了想退",
    "尺码||L码和XL码差多少",
    "尺码||这个鞋码正不正",
    "尺码||我身高175 体重70 穿什么码",
    "尺码 退换货||买小了 想换大一码",
    "尺码||尺码表在哪里看",
    "尺码||这件偏大 建议拍小一码吗",
    "尺码 退换货||想换小一号的",
    # 发票(10)
    "发票||能开发票吗",
    "发票||发票抬头怎么修改",
    "发票||发票什么时候能开",
    "发票||能开增值税专用发票吗",
    "发票||发票开错了能重开吗",
    "发票||怎么申请电子发票",
    "发票||发票抬头写错了 能改吗",
    "发票||发票金额和实付不一样",
    "发票||发票多久能开好",
    "发票||开票信息填在哪里",
    # 质量问题(10)
    "质量问题||收到的杯子有裂纹",
    "质量问题||衣服有色差 跟图片不一样",
    "质量问题||用了两天就坏了",
    "质量问题||这个是次品吧",
    "质量问题||商品跟描述不符",
    "质量问题 退换货||收到的有划痕 想退",
    "质量问题 保修维修||这个功能用不了 能修吗",
    "质量问题 退换货||质量太差了想退货",
    "质量问题||包装破损 商品也坏了",
    "质量问题||做工粗糙 线头很多",
    # 运费(10)
    "运费||满多少能包邮",
    "运费||运费是怎么算的",
    "运费||为什么还收我运费",
    "运费 退换货||退货运费谁承担",
    "运费||能免运费吗",
    "运费||运费太贵了",
    "运费 退换货||补运费要怎么补",
    "运费||偏远地区运费怎么收",
    "运费||为什么运费这么高",
    "运费 退换货||退货的运费怎么算",
    # 优惠活动(10)
    "优惠活动||这个优惠券怎么用",
    "优惠活动||满减活动怎么没生效",
    "优惠活动||优惠券快过期了还能用吗",
    "优惠活动||有没有新客优惠",
    "优惠活动||领券入口在哪里",
    "优惠活动||这个折扣是怎么算的",
    "优惠活动||活动什么时候开始",
    "优惠活动||优惠券和满减能一起用吗",
    "优惠活动 会员积分||会员有什么专属优惠",
    "优惠活动||为什么我的优惠没减",
    # 价保(10)
    "价保||刚买就降价了 能退差价吗",
    "价保||价保期是多久",
    "价保||怎么申请价保",
    "价保||降价了帮我补个差价",
    "价保||价保规则是什么",
    "价保||这个能保价吗",
    "价保||申请价保多久到账",
    "价保||为什么价保不通过",
    "价保||买贵了怎么退差价",
    "价保||价保范围包括哪些",
    # 库存补货(10)
    "库存补货||这个有货吗",
    "库存补货||什么时候能补货",
    "库存补货||预售要等多久",
    "库存补货||显示无货 啥时候有",
    "库存补货||这个颜色还有货吗",
    "库存补货||补货了会通知吗",
    "库存补货||断货了还会再上架吗",
    "库存补货||库存不够 能帮我预留吗",
    "库存补货||什么时候能买到",
    "库存补货||这个款式还在卖吗",
    # 商品信息(10)
    "商品信息||这件大衣是什么材质",
    "商品信息||这个手机支持5G吗",
    "商品信息||保温杯能保温多久",
    "商品信息||这个颜色是什么色号",
    "商品信息||重量是多少",
    "商品信息||尺寸规格具体是多少",
    "商品信息||这个能用几年",
    "商品信息||产地是哪里",
    "商品信息||主要成分是什么",
    "商品信息||有几种颜色可选",
    # 保修维修(10)
    "保修维修||保修期是多久",
    "保修维修||怎么申请保修",
    "保修维修||坏了能修吗",
    "保修维修||维修要多久",
    "保修维修||保修范围包括什么",
    "保修维修||报修流程怎么走",
    "保修维修||过了保修期还能修吗",
    "保修维修||维修要收费吗",
    "保修维修 质量问题||这个质量问题在保修范围内吗",
    "保修维修||寄修要怎么寄",
    # 账号(10)
    "账号||登录不上去了",
    "账号||密码忘了怎么找回",
    "账号||怎么注册新账号",
    "账号||账号被封了怎么办",
    "账号||怎么换绑手机号",
    "账号||登录提示密码错误",
    "账号||怎么注销账号",
    "账号||验证码收不到",
    "账号||账号安全设置在哪里",
    "账号||怎么修改登录密码",
    # 会员积分(10)
    "会员积分||积分怎么获取",
    "会员积分||积分能兑换什么",
    "会员积分||怎么成为会员",
    "会员积分||我的积分过期了吗",
    "会员积分||会员等级怎么提升",
    "会员积分||积分抵扣怎么用",
    "会员积分||会员有什么权益",
    "会员积分||积分明细在哪里看",
    "会员积分||怎么累积积分",
    "会员积分||会员价是怎么算的",
    # 评价(10)
    "评价||怎么评价",
    "评价||评价晒图怎么上传",
    "评价||能修改评价吗",
    "评价||追评要怎么写",
    "评价||评价了有奖励吗",
    "评价||怎么给差评",
    "评价||评价图片怎么删",
    "评价||匿名评价怎么开",
    "评价||评价多久能显示",
    "评价||想补充一下评价",
    # 其他(10)
    "其他||你们客服电话是多少",
    "其他||怎么联系人工客服",
    "其他||你们是正规店铺吗",
    "其他 发票 保修维修||能开发票和保修吗",
    "其他||你们公司叫什么",
    "其他 评价||怎么投诉你们",
    "其他 优惠活动||能优惠点吗 我想多买",
    "其他||你们实体店在哪里",
    "其他||怎么关注你们店铺",
    "其他||这个不太会用 怎么操作",
    # 支付(10)
    "支付||支付失败了 怎么办",
    "支付||支持微信支付吗",
    "支付||扣款了但订单没生成",
    "支付||能分期付款吗",
    "支付 账号||支付密码忘了",
    "支付 订单修改||想改一下支付方式",
    "支付||重复扣款了 怎么退回来",
    "支付||能用花呗付吗",
    "支付||支付超时了 能重新付吗",
    "支付||银行卡支付一直失败",
    # 订单修改(10)
    "订单修改||能改收货地址吗",
    "订单修改||想换个颜色 能改吗",
    "订单修改||能取消订单吗",
    "订单修改||帮我加一条备注",
    "订单修改||改一下收货人电话",
    "订单修改||商品买错了 能换规格吗",
    "订单修改||还没发货 能改地址吗",
    "订单修改||能不能加急发货",
    "订单修改||订单填错电话了 能改吗",
    "订单修改||想改一下配送时间",
]


def build_rows() -> list[dict]:
    rows = []
    for line in DATA:
        if "||" not in line:
            continue
        labels, q = line.split("||", 1)
        rows.append({"question": q, "source": "demo_seed",
                     "true_labels": labels.split()})
    return rows


def main() -> None:
    from app.topics.taxonomy import LABELS

    rows = build_rows()
    seen: set[str] = set()
    cleaned: list[dict] = []
    for r in rows:
        q = clean(r["question"])
        if not q or q in seen:
            continue
        seen.add(q)
        # 只保留术语表内标签,主标签缺失则补"其他"
        labs = [l for l in r["true_labels"] if l in LABELS] or ["其他"]
        cleaned.append({"question": q, "source": r["source"], "true_labels": labs})

    splits = stratified_split(cleaned, LABELS)
    out_dir = "data/ch10"
    os.makedirs(out_dir, exist_ok=True)
    # 生成三份 split CSV(对齐 train.py 的 load_split:列 question/labels)
    for split in ("train", "val", "test"):
        with open(os.path.join(out_dir, f"{split}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["question", "labels", "split"])
            w.writeheader()
            for r in splits[split]:
                w.writerow({"question": r["question"],
                            "labels": json.dumps(r["true_labels"], ensure_ascii=False),
                            "split": split})
    total = sum(len(v) for v in splits.values())
    per = {l: sum(1 for r in cleaned for x in r["true_labels"] if x == l) for l in LABELS}
    print(f"[seed] 共 {total} 条(去重后 {len(cleaned)}) → {out_dir}/{{train,val,test}}.csv")
    print(f"[seed] 分层 train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    print(f"[seed] 各类条数: {per}")


if __name__ == "__main__":
    main()
