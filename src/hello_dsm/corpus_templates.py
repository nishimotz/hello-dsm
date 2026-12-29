"""Template-generated Japanese sentences to enlarge the AI-generated corpus.

Each combination yields a distinct sentence. Templates and word lists are
written by the project authors for this teaching corpus; no scraping is used.
The generator is deterministic (fixed enumeration order and seed).
"""
from __future__ import annotations

import random

PLACES = [
    "公園", "図書館", "駅前", "海辺", "山の上", "商店街", "学校", "病院",
    "港", "川沿い", "庭", "台所", "教室", "広場", "森の中", "畑", "町の中心",
    "古い橋", "温泉", "美術館",
]
ACTIVITIES = [
    "本を読んだ", "散歩をした", "写真を撮った", "絵を描いた", "音楽を聴いた",
    "友達と話した", "お弁当を食べた", "買い物をした", "勉強をした", "料理を作った",
    "手紙を書いた", "星を眺めた", "釣りをした", "歌を歌った", "花を眺めた",
    "お茶を飲んだ", "自転車に乗った", "海を見た", "鳥の声を聞いた", "写真を並べた",
    "本棚を片付けた", "パンを買った", "新聞を読んだ", "昼寝をした", "野菜を育てた",
    "友達を待った", "絵葉書を送った", "地図を広げた", "靴を直した", "窓を開けた",
]
TIMES = [
    "朝", "昼", "夕方", "夜", "週末", "休日", "日曜日", "夏休み", "春", "秋",
    "冬", "雨の日", "晴れた日", "風の強い日", "雪の朝", "新学期", "年末", "連休",
]
PEOPLE = [
    "私", "兄", "姉", "母", "父", "祖母", "祖父", "友達", "先生", "近所の人",
    "子どもたち", "同僚", "妹", "弟", "従兄弟", "お客さん", "店の人", "学生",
]
PLACES2 = [
    "駅", "図書館", "公園", "店", "学校", "会場", "病院", "港", "町", "村",
    "山", "川", "海", "広場", "市場", "教室", "公民館", "ホール", "工場", "農家",
]
VERBS2 = [
    "集まりました", "働いています", "勉強しています", "待っていました", "話をしました",
    "写真を撮りました", "料理を作りました", "本を読みました", "歌を歌いました",
    "道を尋ねました", "荷物を運びました", "花を植えました", "絵を飾りました",
    "音楽を演奏しました", "手紙を出しました", "買い物をしました", "料理を味わいました",
    "掃除をしました", "お茶を飲みました", "準備を進めました", "記録を取りました",
    "意見を交換しました", "道具をそろえました", "計画を立てました", "道を掃きました",
]
OBJECTS = [
    "本", "手紙", "写真", "料理", "花", "地図", "切符", "傘", "時計", "眼鏡",
    "鍵", "財布", "ノート", "辞書", "鞄", "帽子", "靴", "自転車", "カメラ", "ラジオ",
    "楽器", "道具", "荷物", "贈り物", "お土産", "新聞", "雑誌", "絵", "服", "毛布",
]
ADJS = [
    "古い", "新しい", "小さな", "大きな", "静かな", "明るい", "温かい", "冷たい",
    "美しい", "珍しい", "重い", "軽い", "丈夫な", "素敵な", "懐かしい", "やさしい",
    "面白い", "難しい", "簡単な", "大切な",
]


def _all_candidates() -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def add(sentence: str) -> None:
        if sentence not in seen:
            seen.add(sentence)
            out.append(sentence)

    for t in TIMES:
        for p in PLACES:
            for a in ACTIVITIES:
                add(f"私は{t}に{p}で{a}。")
    for person in PEOPLE:
        for t in TIMES:
            for p in PLACES:
                for a in ACTIVITIES:
                    add(f"{person}は{t}、{p}で{a}。")
    for adj in ADJS:
        for obj in OBJECTS:
            for p in PLACES:
                add(f"この{adj}{obj}は、{p}で見つけました。")
    for person in PEOPLE:
        for p in PLACES2:
            for v in VERBS2:
                add(f"{person}たちは{p}で{v}。")
    for t in TIMES:
        for p in PLACES:
            for adj in ADJS:
                add(f"{t}の{p}は、とても{adj}です。")
    for person in PEOPLE:
        for obj in OBJECTS:
            for p in PLACES2:
                add(f"{person}は{obj}を{p}へ持って行きました。")
    return out


def generate(limit: int | None = None, seed: int = 20261228) -> list[str]:
    """Return up to ``limit`` deterministically sampled template sentences."""
    candidates = _all_candidates()
    rng = random.Random(seed)
    rng.shuffle(candidates)
    if limit is not None:
        candidates = candidates[:limit]
    return candidates
