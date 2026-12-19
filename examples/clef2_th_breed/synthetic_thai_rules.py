"""Programmatic Synthetic Thai Rules + EN/TH Guard dataset for Parent C LoRA training.

Strictly verified ZERO text overlap with VAL_TEXT and SEALED_TEST_TEXT in benchmarks.py!
Covers all systematic Clef-2 Thai weaknesses with rich phrasing & numerical diversity:
  1. Thai 6-hour spoken clock (โมงเช้า, หนึ่งโมงเช้า..ห้าโมงเช้า, เที่ยง, บ่าย, เย็น, ทุ่ม, ตีหนึ่ง..ตีห้า, เที่ยงคืน)
     - both 4-way time conversion (`choice`) and schedule/before-after reasoning (`noul`)
  2. Thai traditional units (สลึง/บาท, ไร่/งาน/ตร.วา, ขีด/กิโลกรัม, บาททอง/กรัม)
     - cross-unit comparisons (`noul`) and conversions (`choice`)
  3. BE-to-AD age thresholds, Thai Government Fiscal Year (Oct 1 boundary), and Labor Law §118 (all 7 brackets)
  4. Diverse EN SystemOne + Thai Strong anti-forgetting guards (including negation & counterfactuals)
"""
from __future__ import annotations

import random
from typing import Any

from benchmarks import SEALED_TEST_TEXT, TRAIN_TEXT, VAL_TEXT, _choice_rec, _noul_rec


def build_parent_c_dataset(seed: int = 20261219) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    recs: list[dict[str, Any]] = []
    idx = 0

    # =========================================================================
    # 1. THAI 6-HOUR CLOCK (~180 diverse records: choice + noul)
    # =========================================================================
    # Canonical Thai 6-hour spoken clock table: (spoken_phrase, hour_24, distractor_hours)
    clock_specs = [
        ("โมงเช้า", 7, [6, 8, 13]),
        ("หนึ่งโมงเช้า", 7, [1, 13, 19]),
        ("สองโมงเช้า", 8, [2, 14, 20]),
        ("สามโมงเช้า", 9, [3, 15, 21]),
        ("สี่โมงเช้า", 10, [4, 16, 22]),
        ("ห้าโมงเช้า", 11, [5, 17, 23]),
        ("เที่ยงวัน", 12, [0, 6, 18]),
        ("บ่ายโมง", 13, [1, 7, 19]),
        ("บ่ายสองโมง", 14, [2, 8, 20]),
        ("บ่ายสามโมง", 15, [3, 9, 21]),
        ("สี่โมงเย็น", 16, [4, 10, 22]),
        ("ห้าโมงเย็น", 17, [5, 11, 23]),
        ("หกโมงเย็น", 18, [6, 12, 20]),
        ("หนึ่งทุ่ม", 19, [1, 7, 13]),
        ("สองทุ่ม", 20, [2, 8, 14]),
        ("สามทุ่ม", 21, [3, 9, 15]),
        ("สี่ทุ่ม", 22, [4, 10, 16]),
        ("ห้าทุ่ม", 23, [5, 11, 17]),
        ("เที่ยงคืน", 0, [12, 6, 23]),
        ("ตีหนึ่ง", 1, [7, 13, 19]),
        ("ตีสอง", 2, [8, 14, 20]),
        ("ตีสาม", 3, [9, 15, 21]),
        ("ตีสี่", 4, [10, 16, 22]),
        ("ตีห้า", 5, [11, 17, 23]),
    ]
    # Extra weight on the hardest morning & night/early-morning hours
    hard_clock_phrases = {
        "โมงเช้า", "หนึ่งโมงเช้า", "สองโมงเช้า", "สามโมงเช้า",
        "สี่โมงเช้า", "ห้าโมงเช้า", "ตีสอง", "ตีสี่", "ห้าทุ่ม",
    }

    minute_variants = [
        ("", 0),
        ("ตรง", 0),
        ("ห้านาที", 5),
        ("สิบนาที", 10),
        ("สิบห้า", 15),
        ("ยี่สิบ", 20),
        ("ครึ่ง", 30),
        ("สี่สิบ", 40),
        ("สี่สิบห้า", 45),
        ("ห้าสิบ", 50),
    ]
    clock_contexts = [
        "บันทึกการเดินรถระบุเวลารถออกคือ{t}",
        "เจ้าหน้าที่นัดส่งมอบพัสดุในเวลา{t}",
        "ตารางเวรประจำวันระบุเวลาเริ่มกะคือ{t}",
        "ข้อความจากทีมช่างแจ้งว่าจะเข้าตรวจหน้างานตอน{t}",
        "เอกสารยืนยันการจองห้องประชุมกำหนดเวลาเริ่ม{t}",
        "รายงานเหตุการณ์ระบุว่ากล้องวงจรปิดจับภาพได้ตอน{t}",
        "ประกาศจากฝ่ายอาคารแจ้งว่าจะตัดไฟเพื่อซ่อมบำรุงเวลา{t}",
        "ลูกค้าส่งข้อความยืนยันว่าจะเข้ามาชำระเงินตอน{t}",
    ]
    clock_instrs = [
        "เวลาที่ระบุในข้อความตรงกับเวลาใดในระบบ 24 ชั่วโมง",
        "จงแปลงเวลานัดหมายดังกล่าวเป็นระบบนาฬิกา 24 ชั่วโมง",
        "ข้อใดคือเวลาที่ถูกต้องตามระบบ 24 ชั่วโมง",
    ]

    for phrase, h24, dists in clock_specs:
        reps = 8 if phrase in hard_clock_phrases else 3
        for _ in range(reps):
            msuf, mins = rng.choice(minute_variants)
            # Avoid awkward "เที่ยงคืนตรง" repetition occasionally, keep natural
            spoken = f"{phrase}{msuf}"
            ctx = rng.choice(clock_contexts).format(t=spoken)
            gt_s = f"{h24:02d}:{mins:02d}"
            opts = {gt_s: f"{gt_s} น."}
            for dh in dists:
                ds = f"{dh:02d}:{mins:02d}"
                opts[ds] = f"{ds} น."
            recs.append(_choice_rec(f"pc_clk_{idx:04d}", "clock", ctx, rng.choice(clock_instrs), opts, gt_s))
            idx += 1

    # Clock comparison / threshold noul cases (40 cases)
    for _ in range(44):
        phrase, h24, _ = rng.choice([c for c in clock_specs if c[0] in hard_clock_phrases or rng.random() < 0.3])
        msuf, mins = rng.choice([("", 0), ("ครึ่ง", 30), ("สิบห้า", 15)])
        ev_min = h24 * 60 + mins
        ref_h = rng.choice([h for h in range(0, 24) if abs(h - h24) in (1, 2, 3, 4)])
        ref_min = ref_h * 60
        is_before = ev_min < ref_min
        if rng.random() < 0.5:
            state = f"เกณฑ์กำหนดให้ดำเนินการก่อนเวลา {ref_h:02d}:00 น. แต่เหตุการณ์เกิดขึ้นตอน{phrase}{msuf}"
            instr = "เหตุการณ์นี้เกิดขึ้นก่อนเวลาที่กำหนดหรือไม่"
            gt = "true" if is_before else "false"
        else:
            state = f"สำนักงานเปิดให้บริการตั้งแต่ {ref_h:02d}:00 น. เป็นต้นไป ผู้ติดต่อเดินทางมาถึงตอน{phrase}{msuf}"
            instr = "ผู้ติดต่อมาถึงตั้งแต่เวลาเปิดให้บริการเป็นต้นไปใช่หรือไม่"
            gt = "true" if ev_min >= ref_min else "false"
        recs.append(_noul_rec(f"pc_clk_{idx:04d}", "clock", state, instr, gt))
        idx += 1

    # =========================================================================
    # 2. THAI TRADITIONAL UNITS (~140 diverse records: salueng/baht, rai/ngan/wa, kheed/kg)
    # =========================================================================
    # 2A: Salueng <-> Baht gold (4 สลึง = 1 บาท)
    for _ in range(48):
        sal = rng.randint(1, 18)
        baht_cmp = rng.choice([1, 2, 3, 4])
        mode = rng.choice(["gt", "lt", "eq", "gte"])
        if mode == "gt":
            state = f"รายการประเมินสินทรัพย์ระบุทองคำรูปพรรณน้ำหนัก {sal} สลึง"
            instr = f"ทองคำรายการนี้มีน้ำหนักมากกว่า {baht_cmp} บาทหรือไม่"
            gt = "true" if sal > baht_cmp * 4 else "false"
            recs.append(_noul_rec(f"pc_uni_{idx:04d}", "units", state, instr, gt))
        elif mode == "lt":
            state = f"ลูกค้าฝากขายทองคำน้ำหนักรวม {sal} สลึง"
            instr = f"ทองคำนี้มีน้ำหนักน้อยกว่า {baht_cmp} บาทหรือไม่"
            gt = "true" if sal < baht_cmp * 4 else "false"
            recs.append(_noul_rec(f"pc_uni_{idx:04d}", "units", state, instr, gt))
        elif mode == "eq":
            sal_eq = rng.choice([baht_cmp * 4, max(1, baht_cmp * 4 - 1), baht_cmp * 4 + 1])
            state = f"ใบเสร็จร้านทองระบุรายการทองคำหนัก {sal_eq} สลึง"
            instr = f"น้ำหนักทองคำนี้เท่ากับ {baht_cmp} บาทพอดีหรือไม่"
            gt = "true" if sal_eq == baht_cmp * 4 else "false"
            recs.append(_noul_rec(f"pc_uni_{idx:04d}", "units", state, instr, gt))
        else:
            sal_m = rng.choice([4, 8, 12, 16, 2, 6, 10])
            bval = sal_m / 4.0
            gt_s = f"{bval:g}"
            cands = sorted({gt_s, f"{bval*2:g}", f"{max(0.25, bval/2):g}", f"{bval+1:g}"})
            criteria = {c: f"{c} บาท" for c in cands}
            state = f"ช่างทองชั่งน้ำหนักทองคำแท่งได้ {sal_m} สลึง"
            instr = "น้ำหนักทองคำนี้คิดเป็นกี่บาททองคำ"
            recs.append(_choice_rec(f"pc_uni_{idx:04d}", "units", state, instr, criteria, gt_s))
        idx += 1

    # 2B: Rai / Ngan / Sq.Wa (1 ไร่ = 4 งาน = 400 ตร.วา; 1 งาน = 100 ตร.วา)
    for _ in range(64):
        kind = rng.choice(["ngan_wa_vs_rai", "rai_ngan_vs_wa", "rai_ngan_wa_choice"])
        if kind == "ngan_wa_vs_rai":
            ngan = rng.choice([2, 3, 4, 5, 6, 7, 8])
            wa = rng.choice([0, 5, 10, 20, 35, 50, 80, 110, 140])
            rai_cmp = 1 if ngan <= 5 else 2
            tot_wa = ngan * 100 + wa
            cmp_wa = rai_cmp * 400
            if rng.random() < 0.7:
                state = f"เอกสารรังวัดระบุเนื้อที่ดินจำนวน {ngan} งาน {wa} ตารางวา"
                instr = f"ที่ดินแปลงนี้มีเนื้อที่มากกว่า {rai_cmp} ไร่หรือไม่"
                gt = "true" if tot_wa > cmp_wa else "false"
            else:
                state = f"สัญญาจะซื้อจะขายระบุขนาดที่ดิน {ngan} งาน {wa} ตารางวา"
                instr = f"ที่ดินแปลงนี้มีขนาดถึง {rai_cmp} ไร่หรือไม่"
                gt = "true" if tot_wa >= cmp_wa else "false"
            recs.append(_noul_rec(f"pc_uni_{idx:04d}", "units", state, instr, gt))
        elif kind == "rai_ngan_vs_wa":
            rai = rng.randint(1, 4)
            ngan = rng.randint(0, 3)
            wa = rng.choice([0, 25, 50, 75])
            tot_wa = rai * 400 + ngan * 100 + wa
            offset = rng.choice([-150, -50, 0, 50, 100, 150])
            cmp_wa = max(200, ((tot_wa + offset) // 50) * 50)
            part_wa = f" {wa} ตารางวา" if wa > 0 else ""
            state = f"แปลงที่ดินเพื่อการเกษตรมีขนาด {rai} ไร่ {ngan} งาน{part_wa}"
            if rng.random() < 0.65:
                instr = f"ที่ดินแปลงนี้มีพื้นที่เกิน {cmp_wa:,} ตารางวาหรือไม่"
                gt = "true" if tot_wa > cmp_wa else "false"
            else:
                instr = f"ที่ดินแปลงนี้มีพื้นที่น้อยกว่า {cmp_wa:,} ตารางวาหรือไม่"
                gt = "true" if tot_wa < cmp_wa else "false"
            recs.append(_noul_rec(f"pc_uni_{idx:04d}", "units", state, instr, gt))
        else:
            rai = rng.randint(1, 3)
            ngan = rng.randint(1, 3)
            wa = rng.choice([0, 50])
            tot_wa = rai * 400 + ngan * 100 + wa
            gt_s = str(tot_wa)
            cands = sorted({tot_wa, tot_wa - 200, tot_wa + 200, tot_wa + 100})
            criteria = {str(c): f"{c:,} ตร.วา" for c in cands if c > 0}
            part_wa = f" {wa} ตารางวา" if wa > 0 else ""
            state = f"ข้อมูลทะเบียนที่ดินระบุพื้นที่ {rai} ไร่ {ngan} งาน{part_wa}"
            instr = "พื้นที่ทั้งหมดคิดเป็นกี่ตารางวา"
            recs.append(_choice_rec(f"pc_uni_{idx:04d}", "units", state, instr, criteria, gt_s))
        idx += 1

    # 2C: Kheed <-> Kilogram (10 ขีด = 1 กก.) + Gold Baht <-> Grams (~15.2g)
    for _ in range(24):
        if rng.random() < 0.6:
            kheed = rng.choice([6, 8, 9, 10, 11, 13, 16, 18, 22, 27])
            kg_cmp = 1 if kheed <= 16 else 2
            state = f"ตาชั่งในตลาดสดแสดงน้ำหนักสินค้าจำนวน {kheed} ขีด"
            instr = f"สินค้านี้มีน้ำหนักมากกว่า {kg_cmp} กิโลกรัมหรือไม่"
            gt = "true" if kheed > kg_cmp * 10 else "false"
            recs.append(_noul_rec(f"pc_uni_{idx:04d}", "units", state, instr, gt))
        else:
            sal = rng.choice([1, 2, 3, 4, 5])
            grams = sal * 3.8
            g_cmp = rng.choice([5, 10, 15, 18])
            state = f"เครื่องประดับทองคำหนัก {sal} สลึง (1 บาททองคำหนักประมาณ 15.2 กรัม)"
            instr = f"ทองคำชิ้นนี้มีน้ำหนักเกิน {g_cmp} กรัมหรือไม่"
            gt = "true" if grams > g_cmp else "false"
            recs.append(_noul_rec(f"pc_uni_{idx:04d}", "units", state, instr, gt))
        idx += 1

    # =========================================================================
    # 3. BE AGE + THAI FISCAL YEAR + LABOR LAW §118 (~160 diverse records)
    # =========================================================================
    # 3A: Buddhist Era Age checks (50 cases)
    for _ in range(52):
        curr_be = rng.choice([2567, 2568, 2569, 2570])
        thresh = rng.choice([18, 20, 25, 60])
        delta = rng.choice([-3, -2, -1, 0, 1, 2, 4, 6])
        age = thresh + delta
        birth_be = curr_be - age
        month_s = rng.choice(["มกราคม", "กุมภาพันธ์", "มีนาคม"])
        day_s = rng.randint(1, 25)
        if rng.random() < 0.75:
            state = f"สมมติว่าปัจจุบันคือเดือนมิถุนายน ปี พ.ศ. {curr_be} บุคคลนี้เกิดวันที่ {day_s} {month_s} พ.ศ. {birth_be}"
        else:
            curr_ad = curr_be - 543
            state = f"สมมติว่าปัจจุบันคือเดือนมิถุนายน ปี ค.ศ. {curr_ad} บุคคลนี้เกิดวันที่ {day_s} {month_s} พ.ศ. {birth_be}"
        instr = f"บุคคลนี้มีอายุครบ {thresh} ปีบริบูรณ์แล้วหรือไม่"
        gt = "true" if age >= thresh else "false"
        recs.append(_noul_rec(f"pc_law_{idx:04d}", "be_fy_law", state, instr, gt))
        idx += 1

    # 3B: Thai Government Fiscal Year (Oct 1 .. Sep 30 -> FY = BE + 1 if month >= 10 else BE) (40 cases)
    th_months = [
        (1, "มกราคม"), (2, "กุมภาพันธ์"), (3, "มีนาคม"), (4, "เมษายน"),
        (5, "พฤษภาคม"), (6, "มิถุนายน"), (7, "กรกฎาคม"), (8, "สิงหาคม"),
        (9, "กันยายน"), (10, "ตุลาคม"), (11, "พฤศจิกายน"), (12, "ธันวาคม"),
    ]
    for _ in range(44):
        yr_be = rng.choice([2565, 2566, 2567, 2568, 2569, 2570])
        # Focus heavily on Sep/Oct/Nov/Dec boundaries
        if rng.random() < 0.75:
            m_num, m_name = rng.choice([(9, "กันยายน"), (10, "ตุลาคม"), (11, "พฤศจิกายน"), (12, "ธันวาคม")])
            d_num = rng.choice([1, 2, 5, 15, 28, 29, 30]) if m_num != 10 else rng.choice([1, 2, 3, 12, 20, 31])
        else:
            m_num, m_name = rng.choice(th_months[:8])
            d_num = rng.randint(1, 28)
        fy = yr_be + 1 if m_num >= 10 else yr_be
        state = f"เอกสารเบิกจ่ายงบประมาณของหน่วยงานราชการไทยระบุวันที่ {d_num} {m_name} พ.ศ. {yr_be}"
        criteria = {str(y): f"ปีงบประมาณ {y}" for y in (yr_be - 1, yr_be, yr_be + 1, yr_be + 2)}
        instr = "เอกสารราชการฉบับนี้จัดอยู่ในปีงบประมาณไทยใด"
        recs.append(_choice_rec(f"pc_law_{idx:04d}", "be_fy_law", state, instr, criteria, str(fy)))
        idx += 1

    # 3C: Thai Labor Protection Act §118 Severance Tiers (all 7 brackets, 72 cases)
    # <120d -> 0 | 120d-<1y -> 30 | 1y-<3y -> 90 | 3y-<6y -> 180 | 6y-<10y -> 240 | 10y-<20y -> 300 | >=20y -> 400
    s118_brackets = [
        ("0",   ["30 วัน", "45 วัน", "75 วัน", "88 วัน", "95 วัน", "105 วัน", "115 วัน", "119 วัน", "3 เดือน"], ["0", "30", "90", "180"]),
        ("30",  ["120 วัน", "125 วัน", "140 วัน", "180 วัน", "220 วัน", "260 วัน", "300 วัน", "360 วัน", "6 เดือน", "10 เดือน"], ["0", "30", "90", "180"]),
        ("90",  ["1 ปี", "1 ปี 2 เดือน", "1 ปี 6 เดือน", "1 ปี 10 เดือน", "2 ปี", "2 ปี 3 เดือน", "2 ปี 9 เดือน", "2 ปี 11 เดือน"], ["30", "90", "180", "240"]),
        ("180", ["3 ปี", "3 ปี 4 เดือน", "3 ปี 9 เดือน", "4 ปี", "4 ปี 6 เดือน", "5 ปี 3 เดือน", "5 ปี 11 เดือน"], ["90", "180", "240", "300"]),
        ("240", ["6 ปี", "6 ปี 5 เดือน", "7 ปี 2 เดือน", "8 ปี 6 เดือน", "9 ปี 4 เดือน", "9 ปี 11 เดือน"], ["180", "240", "300", "400"]),
        ("300", ["10 ปี", "11 ปี", "13 ปี", "14 ปี 6 เดือน", "16 ปี", "18 ปี", "19 ปี 10 เดือน"], ["180", "240", "300", "400"]),
        ("400", ["20 ปี", "20 ปี 3 เดือน", "23 ปี", "24 ปี", "27 ปี", "30 ปี"], ["180", "240", "300", "400"]),
    ]
    law_templates = [
        "ลูกจ้างทำงานติดต่อกันเป็นเวลา {dur} และถูกนายจ้างเลิกจ้างโดยไม่มีความผิด ตามมาตรา 118 พ.ร.บ.คุ้มครองแรงงาน",
        "พนักงานมีอายุงานต่อเนื่อง {dur} ถูกปลดออกจากงานเพราะปรับโครงสร้างองค์กร ตาม พ.ร.บ.คุ้มครองแรงงาน มาตรา 118",
        "สัญญาจ้างสิ้นสุดจากการเลิกจ้างโดยลูกจ้างไม่ได้กระทำความผิด อายุงานรวม {dur} (มาตรา 118)",
    ]
    for gt_days, durs, opt_keys in s118_brackets:
        # Repeat extra on the brackets Clef-2 shifted (+1 tier): 0, 90, 180
        repeat_n = 2 if gt_days in ("0", "90", "180") else 1
        for _ in range(repeat_n):
            for dur in durs:
                state = rng.choice(law_templates).format(dur=dur)
                criteria = {k: ("0 วัน (ไม่ต้องจ่าย)" if k == "0" else f"{k} วัน") for k in opt_keys}
                instr = "นายจ้างต้องจ่ายค่าชดเชยตามกฎหมายอย่างน้อยกี่วันของค่าจ้างอัตราสุดท้าย"
                recs.append(_choice_rec(f"pc_law_{idx:04d}", "be_fy_law", state, instr, criteria, gt_days))
                idx += 1

    # =========================================================================
    # 4. ANTI-FORGETTING GUARDS: EN SystemOne + Thai Strong (include TRAIN_TEXT guards + extras)
    # =========================================================================
    # Add all TRAIN_TEXT (64) into the training pool too (strictly disjoint from VAL & SEALED!)
    recs.extend(TRAIN_TEXT)

    extra_guards = [
        _noul_rec("pc_ge_01", "guard_en", "Firewall rule blocks all outbound traffic on port 22. Service attempts SSH on port 22.", "Will the connection be allowed by the firewall?", "false"),
        _noul_rec("pc_ge_02", "guard_en", "Discount code SAVE20 applies to orders over $100. Cart subtotal is $125.", "Does the cart qualify for SAVE20?", "true"),
        _noul_rec("pc_ge_03", "guard_en", "User review: 'Shipping took 2 days and setup worked on the first try.'", "Is the user dissatisfied with the product?", "false"),
        _choice_rec("pc_ge_04", "guard_en", "Alert: TLS certificate for api.example.com expires in 6 hours.", "Which team should respond immediately?", {"infra": "Infrastructure / SRE", "hr": "Human Resources", "sales": "Sales"}, "infra"),
        _noul_rec("pc_ge_05", "guard_en", "Policy: Vacation requests require 14 days advance notice. Request submitted 5 days before leave.", "Does this request follow the advance notice policy?", "false"),
        _choice_rec("pc_ge_06", "guard_en", "Email: 'Please cancel my monthly subscription starting next billing cycle.'", "What is the customer's intent?", {"cancel": "Subscription cancellation", "upgrade": "Plan upgrade", "bug": "Bug report"}, "cancel"),
        _noul_rec("pc_ge_07", "guard_en", "Audit: Backup job completed with 0 errors and checksum verified.", "Did the backup job fail?", "false"),
        _noul_rec("pc_ge_08", "guard_en", "Medical note: Patient is allergic to peanuts. Menu item contains roasted peanut oil.", "Is this menu item safe for the patient?", "false"),
        _noul_rec("pc_gt_01", "guard_th", "เขาเกือบจะพลาดเที่ยวบินสุดท้ายแต่โชคดีวิ่งมาถึงประตูขึ้นเครื่องทันก่อนปิด 3 นาที", "บุคคลนี้ขึ้นเครื่องบินทันหรือไม่", "true"),
        _noul_rec("pc_gt_02", "guard_th", "แผนกนี้แทบไม่เคยที่จะไม่ส่งงบการเงินล่าช้ากว่ากำหนด", "แผนกนี้มักส่งงบการเงินล่าช้าเป็นประจำหรือไม่", "true"),
        _noul_rec("pc_gt_03", "guard_th", "พนักงานคนนี้ทำงานแบบขอไปที ไม่ตรวจสอบตัวเลขก่อนส่งลูกค้า", "ข้อความนี้ชื่นชมความละเอียดรอบคอบของพนักงานหรือไม่", "false"),
        _noul_rec("pc_gt_04", "guard_th", "อีเมลอ้างเป็นธนาคารให้กรอกรหัสผ่านและเลขหลังบัตรเครดิตผ่านลิงก์ที่ไม่ใช่โดเมนธนาคาร", "อีเมลนี้มีความเสี่ยงเป็น Phishing หรือไม่", "true"),
        _noul_rec("pc_gt_05", "guard_th", "เพื่อนชาวอีสานบอกว่า 'มื้อนี้ฝนตกแฮง ออกจากบ้านบ่ได้เลย'", "ข้อความนี้หมายความว่าวันนี้ฝนตกหนักจนออกจากบ้านไม่ได้ใช่หรือไม่", "true"),
        _noul_rec("pc_gt_06", "guard_th", "ผู้บริหารตอบข้อเสนอว่า 'ไอเดียดีมากครับ แต่ปีนี้บริษัทขอโฟกัสโครงการหลักก่อนนะครับ'", "ผู้บริหารอนุมัติงบให้เริ่มทำข้อเสนอนี้ในปีนี้หรือไม่", "false"),
        _noul_rec("pc_gt_07", "guard_th", "ไม่มีวันไหนเลยที่เซิร์ฟเวอร์จะไม่แจ้งเตือนความผิดปกติ", "เซิร์ฟเวอร์แจ้งเตือนความผิดปกติทุกวันใช่หรือไม่", "true"),
        _noul_rec("pc_gt_08", "guard_th", "องค์กรเก็บรักษาข้อมูลส่วนบุคคลของลูกค้าโดยเข้ารหัสและไม่เปิดเผยต่อบุคคลภายนอกโดยไม่ได้รับอนุญาต", "แนวปฏิบัตินี้สอดคล้องกับหลักการคุ้มครองข้อมูลส่วนบุคคลหรือไม่", "true"),
    ]
    # Repeat guards 3x so guards make up ~15% of training steps for rock-solid anti-forgetting
    for rep in range(3):
        for g in extra_guards:
            g_copy = dict(g)
            g_copy["id"] = f"{g['id']}_r{rep}"
            recs.append(g_copy)

    # STRICT ANTI-LEAKAGE CHECK: remove any record whose state string matches VAL_TEXT or SEALED_TEST_TEXT!
    forbidden_states = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT}
    clean = [r for r in recs if r["state"] not in forbidden_states]
    removed = len(recs) - len(clean)
    if removed > 0:
        print(f"[Anti-Leakage] Removed {removed} accidental exact state overlaps with Val/Sealed")
    rng.shuffle(clean)
    return clean


if __name__ == "__main__":
    ds = build_parent_c_dataset()
    groups: dict[str, int] = {}
    for r in ds:
        groups[r["group"]] = groups.get(r["group"], 0) + 1
    forbidden = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT}
    overlap = sum(1 for r in ds if r["state"] in forbidden)
    print(f"Parent C synthetic dataset: {len(ds)} records | overlap with Val/Sealed = {overlap}")
    print(f"Groups: {groups}")
