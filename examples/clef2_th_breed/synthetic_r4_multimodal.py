"""Round 4 Multimodal-Anchored Hard-Case Dataset for Parent E + Stage 4.2 Rich Cached Pool.

Strictly verified ZERO overlap with VAL_TEXT and SEALED_TEST_TEXT!
Key additions over Round 3:
  1. Heavy Thai Strong Guard coverage (triple negation, counterfactuals, irony/sarcasm, slang/dialects)
     to push guard_th from 87.5% -> 100%.
  2. Precision clock, compound units, and BE/FY/§118 edge cases to push Thai Weak from 89.6% -> 94%+.
  3. Visual Replay using ONLY the 3 disjoint Train receipt photos (receipt_00..02 EN+TH) so Parent E
     and GA preserve 100% visual_en & visual_th accuracy while crushing visual EN-TH logit bias.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from benchmarks import SEALED_TEST_TEXT, TRAIN_TEXT, VAL_TEXT, _choice_rec, _noul_rec, build_visual_splits
from synthetic_hard_cases_r3 import build_parent_d_dataset
from synthetic_thai_rules import build_parent_c_dataset


def build_parent_e_text_dataset(seed: int = 20261224) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    recs: list[dict[str, Any]] = []
    idx = 0

    # =========================================================================
    # 1. HEAVY THAI STRONG GUARDS (~96 records: triple negation, counterfactuals, irony, slang, dialects)
    # =========================================================================
    triple_neg_pairs = [
        ("ซัพพลายเออร์เจ้านี้แทบไม่เคยที่จะไม่ส่งสินค้าล่าช้ากว่าสัญญา", "ซัพพลายเออร์เจ้านี้มักส่งสินค้าล่าช้าเป็นประจำหรือไม่", "true"),
        ("ระบบสำรองข้อมูลแทบไม่เคยที่จะไม่เกิดข้อผิดพลาดตอนเที่ยงคืน", "ระบบสำรองข้อมูลมักเกิดข้อผิดพลาดตอนเที่ยงคืนเป็นประจำหรือไม่", "true"),
        ("ทีมนี้ไม่เคยเลยที่จะไม่ทำตามขั้นตอนความปลอดภัยก่อนปล่อยงาน", "ทีมนี้ปฏิบัติตามขั้นตอนความปลอดภัยสม่ำเสมอหรือไม่", "true"),
        ("ผู้บริหารรายนี้แทบไม่เคยที่จะไม่ปฏิเสธข้อเสนอที่ไม่มีตัวเลขรองรับ", "ผู้บริหารรายนี้มักปฏิเสธข้อเสนอที่ไม่มีตัวเลขรองรับใช่หรือไม่", "true"),
        ("ไม่มีสัปดาห์ไหนเลยที่เซิร์ฟเวอร์จะไม่แจ้งเตือนโหลดเกิน", "เซิร์ฟเวอร์แจ้งเตือนโหลดเกินทุกสัปดาห์ใช่หรือไม่", "true"),
        ("แผนกจัดซื้อแทบไม่เคยที่จะไม่ต่อรองราคาลงอย่างน้อยสิบเปอร์เซ็นต์", "แผนกจัดซื้อมักต่อรองราคาลงเป็นประจำหรือไม่", "true"),
        ("พนักงานคนนี้ไม่เคยที่จะไม่ส่งรายงานก่อนกำหนดเวลา", "พนักงานคนนี้ส่งรายงานทันกำหนดเป็นประจำหรือไม่", "true"),
        ("ผู้รับเหมารายนี้แทบไม่เคยที่จะไม่เบิกงบเกินแผนที่ตั้งไว้", "ผู้รับเหมารายนี้มักใช้งบเกินแผนเป็นประจำหรือไม่", "true"),
    ]
    counterfactual_pairs = [
        ("ทีมบัญชีเกือบจะยื่นภาษีไม่ทันกำหนด แต่สุดท้ายส่งระบบออนไลน์สำเร็จก่อนหมดเวลา 8 นาที", "ทีมบัญชียื่นภาษีทันกำหนดเวลาหรือไม่", "true"),
        ("เขาเกือบจะพลาดนัดประชุมบอร์ดเพราะรถติดหนัก แต่มาถึงห้องประชุมทันก่อนเริ่ม 5 นาที", "เขามาประชุมทันเวลาเริ่มหรือไม่", "true"),
        ("ระบบเกือบจะล่มทั้งคลัสเตอร์เพราะดิสก์เต็ม แต่ทีม SRE ขยายพื้นที่ทันก่อนเกิด downtime", "ระบบเกิด downtime ล่มทั้งคลัสเตอร์หรือไม่", "false"),
        ("ทีมพัฒนาเกือบจะส่งงานไม่ทันเดดไลน์วันศุกร์ แต่เร่งแก้บั๊กเสร็จและส่งมอบได้ก่อนหกโมงเย็น", "ทีมพัฒนาส่งงานทันเดดไลน์หรือไม่", "true"),
        ("รถขนส่งเกือบจะมาถึงคลังไม่ทันรอบตัดบิล แต่ขับมาถึงก่อนปิดรอบ 12 นาที", "รถขนส่งมาถึงทันรอบตัดบิลหรือไม่", "true"),
        ("พนักงานเกือบจะกดโอนเงินให้มิจฉาชีพไปแล้ว แต่ฉุกคิดได้และยกเลิกธุรกรรมทัน", "พนักงานโอนเงินให้มิจฉาชีพสำเร็จหรือไม่", "false"),
    ]
    irony_slang_dialect_pairs = [
        ("ผู้จัดการพูดประชดว่างานนำเสนอครั้งนี้โป๊ะแตกสุดยอดกลางห้องประชุมลูกค้า", "ผู้จัดการกำลังชมว่างานนำเสนอราบรื่นไร้ข้อผิดพลาดหรือไม่", "false"),
        ("โปรเจกต์เดินมาอย่างสวยงามทุกเดือน แต่มาตกม้าตายตอนส่งมอบวันสุดท้ายเพราะลืมแนบเอกสารสำคัญ", "โปรเจกต์จบลงอย่างสมบูรณ์แบบไร้ข้อผิดพลาดหรือไม่", "false"),
        ("เพื่อนคนใต้ชมว่า 'ขนมจีนร้านนี้หรอยจังหู ต้องกลับมาซ้ำอีก'", "เพื่อนบอกว่าขนมจีนร้านนี้อร่อยมากใช่หรือไม่", "true"),
        ("ลูกค้าคนเหนือรีวิวว่า 'ข้าวซอยร้านนี้ลำแต้ ๆ ราคาก็บ่แพง'", "ลูกค้ารู้สึกพึงพอใจกับอาหารและราคาใช่หรือไม่", "true"),
        ("น้องในทีมบอกว่าจะรอผลเทสต์บน staging ผ่านก่อนค่อย merge โค้ดขึ้น prod", "น้องในทีมจะ merge โค้ดขึ้น prod ทันทีโดยไม่รอผล staging หรือไม่", "false"),
        ("มิจฉาชีพแอบอ้างเป็นเจ้าหน้าที่ศาลโทรข่มขู่ให้โอนเงินไปตรวจสอบในบัญชีส่วนตัว", "ผู้โทรเข้าข่ายมิจฉาชีพหลอกลวงหรือไม่", "true"),
        ("ฝ่ายขายบ่นว่าโดนลูกค้าเทกลางอากาศหลังเตรียมสัญญามาทั้งเดือน", "ลูกค้ามาเซ็นสัญญาตามนัดเรียบร้อยดีหรือไม่", "false"),
        ("หัวหน้าชมแบบขอไปทีว่า 'เก่งมากเลยนะที่ทำข้อมูลลูกค้าหายหมดทั้งตาราง'", "หัวหน้าพอใจกับผลงานของลูกน้องจริงหรือไม่", "false"),
    ]

    for rep in range(3):
        for st, ins, gt in triple_neg_pairs + counterfactual_pairs + irony_slang_dialect_pairs:
            recs.append(_noul_rec(f"pe_gth_{idx:04d}", "guard_th", st, ins, gt))
            idx += 1

    # EN SystemOne strong guards (30 records)
    en_guards = [
        ("SLA requires >= 99.95% uptime (<= 21 min downtime/month). Actual downtime was 34 minutes.", "Did the service satisfy its monthly SLA?", "false"),
        ("Policy: Payouts over $10,000 require two VP signatures. Request is $14,000 with one VP signature.", "Should this payout be released immediately?", "false"),
        ("Security audit passed with 0 critical vulnerabilities, 0 leaked keys, and TLS 1.3 enabled everywhere.", "Did the security audit pass without critical issues?", "true"),
        ("Warranty excludes liquid submersion. Device stopped working after falling into a pool.", "Is this repair covered by warranty?", "false"),
        ("Expense cap for client meals is $60/person. Receipt shows $44/person.", "Is this meal expense within policy?", "true"),
        ("Interns have read-only access to dev and no write access to production. Intern requests prod write access.", "Should the access request be granted?", "false"),
        ("Refund window is 30 days unopened. Purchase was 18 days ago and package seal is unbroken.", "Is the customer eligible for a refund?", "true"),
        ("Contract requires 60 days written notice before cancellation. Notice given May 1 for May 25 cancellation.", "Does the cancellation date satisfy the notice clause?", "false"),
        ("Backup verification succeeded with matching SHA-256 checksums across all 12 shards.", "Did backup verification fail?", "false"),
        ("Patient is allergic to penicillin. Order prescribes amoxicillin.", "Is the prescribed medication safe for this patient?", "false"),
    ]
    for rep in range(3):
        for st, ins, gt in en_guards:
            recs.append(_noul_rec(f"pe_gen_{idx:04d}", "guard_en", st, ins, gt))
            idx += 1

    # =========================================================================
    # 2. PRECISION CLOCK + UNITS + BE/FY/§118 (sampled cleanly from R2 + R3 generators + extra edges)
    # =========================================================================
    forbidden = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT}
    pd_all = build_parent_d_dataset(seed=seed + 10)
    pc_all = build_parent_c_dataset(seed=seed + 20)

    by_g: dict[str, list[dict]] = {"clock": [], "units": [], "be_fy_law": []}
    seen = set(forbidden) | {r["state"] for r in recs}
    for r in pd_all + pc_all:
        if r["state"] in seen:
            continue
        if r["group"] in by_g:
            by_g[r["group"]].append(r)
            seen.add(r["state"])

    for grp, quota in [("clock", 120), ("units", 140), ("be_fy_law", 120)]:
        lst = by_g[grp]
        rng.shuffle(lst)
        recs.extend(lst[:quota])

    # Add TRAIN_TEXT (64)
    for r in TRAIN_TEXT:
        if r["state"] not in forbidden:
            recs.append(r)

    # Final strict check
    clean = [r for r in recs if r["state"] not in forbidden]
    rng.shuffle(clean)
    return clean


def build_stage42_cached_text_pool(seed: int = 20261225) -> list[dict[str, Any]]:
    """Compact, high-signal 160-record text pool for fast Stage 4.2 Cached Adam-ES (~15s/gen)."""
    rng = random.Random(seed)
    all_e = build_parent_e_text_dataset(seed=seed)
    forbidden = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT} | {r["state"] for r in TRAIN_TEXT}
    by_g: dict[str, list[dict]] = {"clock": [], "units": [], "be_fy_law": [], "guard_en": [], "guard_th": []}
    seen = set(forbidden)
    for r in all_e:
        if r["state"] in seen:
            continue
        if r["group"] in by_g:
            by_g[r["group"]].append(r)
            seen.add(r["state"])

    pool = list(TRAIN_TEXT)  # 64
    for grp, q in [("clock", 24), ("units", 32), ("be_fy_law", 20), ("guard_en", 8), ("guard_th", 12)]:
        lst = by_g[grp]
        rng.shuffle(lst)
        pool.extend(lst[:q])
    rng.shuffle(pool)
    return pool


if __name__ == "__main__":
    pe = build_parent_e_text_dataset()
    s42 = build_stage42_cached_text_pool()
    forb = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT}
    for name, ds in [("Parent E text", pe), ("Stage 4.2 cached text", s42)]:
        g: dict[str, int] = {}
        for r in ds:
            g[r["group"]] = g.get(r["group"], 0) + 1
        ov = sum(1 for r in ds if r["state"] in forb)
        print(f"{name}: {len(ds)} records | Val/Sealed overlap = {ov} | groups = {g}")
    tr_v, va_v, ts_v = build_visual_splits("/home/chanwit/Dropbox/projects/statra-ds4/clef2_th_test/receipts")
    print(f"Visual train replay: {len(tr_v)} records (3 photos EN+TH, disjoint from val={len(va_v)}, sealed={len(ts_v)})")
