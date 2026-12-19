"""Round 3 Hard-Case Synthetic Thai Rules + Anti-Forgetting Dataset for Parent D.

Strictly verified ZERO text overlap with VAL_TEXT and SEALED_TEST_TEXT!
Targets the hardest edge cases left after Round 2 (79.2% -> 90%+):
  1. Compound Thai units: multi-item gold addition, 3-part rai/ngan/sq.wa comparisons,
     tight +/-5 wa and +/-1 salueng thresholds, and kheed/kg boundaries.
  2. Spoken Thai 6-hour clock: exact morning/early-morning/night minutes AND
     time-window / maintenance-interval / before-open reasoning.
  3. Tight BE birth-year age checks, Sep 30 / Oct 1 Thai Fiscal Year boundaries,
     and Labor Law §118 boundary days/years.
  4. Hard Thai strong guards (triple negation, counterfactuals, slang/idioms/dialects) + EN guards.
"""
from __future__ import annotations

import random
from typing import Any

from benchmarks import SEALED_TEST_TEXT, TRAIN_TEXT, VAL_TEXT, _choice_rec, _noul_rec
from synthetic_thai_rules import build_parent_c_dataset


def build_parent_d_dataset(seed: int = 20261221) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    recs: list[dict[str, Any]] = []
    idx = 0

    # =========================================================================
    # 1. HARD COMPOUND UNITS (~210 cases)
    # =========================================================================
    # 1A: Multi-item gold addition (สลึง + สลึง + บาท -> เทียบ บาท)
    for _ in range(60):
        n1 = rng.choice([1, 2, 3])
        s1 = rng.choice([1, 2, 3])
        s2 = rng.choice([1, 2, 3])
        tot_sal = n1 * s1 + s2
        baht_cmp = max(1, tot_sal // 4 + rng.choice([-1, 0, 1]))
        baht_cmp = max(1, min(4, baht_cmp))
        item1 = rng.choice(["สร้อยคอ", "แหวน", "กำไล", "จี้ทอง"])
        item2 = rng.choice(["สร้อยข้อมือ", "ต่างหู", "เหรียญทอง", "แหวนอีกวง"])
        qty_w = {1: "หนึ่ง", 2: "สอง", 3: "สาม"}[n1]
        state = f"ลูกค้านำ{item1}หนัก {s1} สลึง จำนวน {qty_w} ชิ้น รวมกับ{item2}หนัก {s2} สลึง อีกหนึ่งชิ้น"
        mode = rng.choice(["gt", "gte", "eq"])
        if mode == "gt":
            instr = f"น้ำหนักทองคำรวมทั้งหมดเกิน {baht_cmp} บาทหรือไม่"
            gt = "true" if tot_sal > baht_cmp * 4 else "false"
        elif mode == "gte":
            instr = f"น้ำหนักทองคำรวมทั้งหมดถึง {baht_cmp} บาทหรือไม่"
            gt = "true" if tot_sal >= baht_cmp * 4 else "false"
        else:
            instr = f"น้ำหนักทองคำรวมทั้งหมดเท่ากับ {baht_cmp} บาทพอดีหรือไม่"
            gt = "true" if tot_sal == baht_cmp * 4 else "false"
        recs.append(_noul_rec(f"pd_uni_{idx:04d}", "units", state, instr, gt))
        idx += 1

    # 1B: Tight single-number salueng vs baht comparisons (3..17 salueng vs 1..4 baht)
    for sal in range(2, 18):
        for baht_cmp in (1, 2, 3, 4):
            if abs(sal - baht_cmp * 4) > 3:
                continue
            state = f"รายการจำนำระบุทองคำรูปพรรณน้ำหนักสุทธิ {sal} สลึง"
            if rng.random() < 0.5:
                instr = f"ทองคำนี้หนักมากกว่า {baht_cmp} บาทหรือไม่"
                gt = "true" if sal > baht_cmp * 4 else "false"
            else:
                instr = f"ทองคำนี้หนักถึง {baht_cmp} บาทหรือไม่"
                gt = "true" if sal >= baht_cmp * 4 else "false"
            recs.append(_noul_rec(f"pd_uni_{idx:04d}", "units", state, instr, gt))
            idx += 1

    # 1C: 3-component Rai / Ngan / Sq.Wa tight threshold comparisons
    for _ in range(75):
        kind = rng.choice(["three_part_vs_wa", "ngan_wa_tight_rai", "choice_wa"])
        if kind == "three_part_vs_wa":
            rai = rng.randint(1, 3)
            ngan = rng.randint(0, 3)
            wa = rng.choice([10, 20, 30, 40, 50, 60, 75, 80, 90])
            tot_wa = rai * 400 + ngan * 100 + wa
            # Tight threshold +/- 20..100 sq.wa
            cmp_wa = ((tot_wa + rng.choice([-100, -50, 0, 50, 100])) // 50) * 50
            cmp_wa = max(200, cmp_wa)
            state = f"โฉนดที่ดินแปลงนี้ระบุเนื้อที่ {rai} ไร่ {ngan} งาน {wa} ตารางวา"
            if rng.random() < 0.5:
                instr = f"ที่ดินแปลงนี้มีขนาดเกิน {cmp_wa:,} ตารางวาหรือไม่"
                gt = "true" if tot_wa > cmp_wa else "false"
            else:
                instr = f"ที่ดินแปลงนี้มีขนาดน้อยกว่า {cmp_wa:,} ตารางวาหรือไม่"
                gt = "true" if tot_wa < cmp_wa else "false"
            recs.append(_noul_rec(f"pd_uni_{idx:04d}", "units", state, instr, gt))
        elif kind == "ngan_wa_tight_rai":
            rai_cmp = rng.choice([1, 2])
            target_wa = rai_cmp * 400
            # Tight around 1 rai (400) or 2 rai (800): e.g. 3 ngan 85 wa, 4 ngan 5 wa, 7 ngan 70 wa, 8 ngan 15 wa
            offset = rng.choice([-40, -25, -10, 0, 5, 10, 15, 25, 45])
            tot_wa = target_wa + offset
            ngan = tot_wa // 100
            wa = tot_wa % 100
            state = f"แบบรังวัดที่ดินระบุเนื้อที่รวม {ngan} งาน {wa} ตารางวา"
            if rng.random() < 0.55:
                instr = f"เนื้อที่ดินนี้มากกว่า {rai_cmp} ไร่หรือไม่"
                gt = "true" if tot_wa > target_wa else "false"
            else:
                instr = f"เนื้อที่ดินนี้มีขนาดถึง {rai_cmp} ไร่หรือไม่"
                gt = "true" if tot_wa >= target_wa else "false"
            recs.append(_noul_rec(f"pd_uni_{idx:04d}", "units", state, instr, gt))
        else:
            rai = rng.randint(1, 4)
            ngan = rng.randint(1, 3)
            tot_wa = rai * 400 + ngan * 100
            cands = sorted({tot_wa, tot_wa - 200, tot_wa + 100, tot_wa + 200})
            criteria = {str(c): f"{c:,} ตร.วา" for c in cands if c > 0}
            state = f"สัญญาซื้อขายที่ดินระบุขนาด {rai} ไร่ {ngan} งาน"
            instr = "พื้นที่ตามสัญญาคิดเป็นกี่ตารางวา"
            recs.append(_choice_rec(f"pd_uni_{idx:04d}", "units", state, instr, criteria, str(tot_wa)))
        idx += 1

    # 1D: Kheed <-> Kg tight checks (10 ขีด = 1 กก.)
    for kheed, kg in [(9, 1), (10, 1), (11, 1), (14, 1), (19, 2), (20, 2), (21, 2), (24, 2), (28, 3), (32, 3)]:
        state = f"พ่อค้าชั่งสินค้าเกษตรได้น้ำหนัก {kheed} ขีด"
        instr = f"สินค้านี้มีน้ำหนักมากกว่า {kg} กิโลกรัมหรือไม่"
        gt = "true" if kheed > kg * 10 else "false"
        recs.append(_noul_rec(f"pd_uni_{idx:04d}", "units", state, instr, gt))
        idx += 1

    # =========================================================================
    # 2. HARD THAI 6-HOUR CLOCK & TIME-WINDOW REASONING (~150 cases)
    # =========================================================================
    hard_clocks = [
        ("โมงเช้า", 7, [6, 8, 13]),
        ("หนึ่งโมงเช้า", 7, [1, 13, 19]),
        ("สองโมงเช้า", 8, [2, 14, 20]),
        ("สามโมงเช้า", 9, [3, 15, 21]),
        ("สี่โมงเช้า", 10, [4, 16, 22]),
        ("ห้าโมงเช้า", 11, [5, 17, 23]),
        ("ตีหนึ่ง", 1, [7, 13, 19]),
        ("ตีสอง", 2, [8, 14, 20]),
        ("ตีสาม", 3, [9, 15, 21]),
        ("ตีสี่", 4, [10, 16, 22]),
        ("ตีห้า", 5, [11, 17, 23]),
        ("หนึ่งทุ่ม", 19, [1, 7, 13]),
        ("สองทุ่ม", 20, [2, 8, 14]),
        ("สามทุ่ม", 21, [3, 9, 15]),
        ("สี่ทุ่ม", 22, [4, 10, 16]),
        ("ห้าทุ่ม", 23, [5, 11, 17]),
    ]
    min_forms = [("", 0), ("ตรง", 0), ("สิบห้า", 15), ("ครึ่ง", 30), ("สี่สิบห้า", 45)]

    # 2A: Exact conversion with minutes (80 cases)
    for _ in range(80):
        ph, h24, dists = rng.choice(hard_clocks)
        msuf, mins = rng.choice(min_forms)
        gt_s = f"{h24:02d}:{mins:02d}"
        opts = {gt_s: f"{gt_s} น."}
        for dh in dists:
            ds = f"{dh:02d}:{mins:02d}"
            opts[ds] = f"{ds} น."
        tpl = rng.choice([
            "ตารางออกอากาศแจ้งเวลาเริ่มรายการคือ{t}",
            "ใบส่งสินค้าลงเวลารับของไว้ตอน{t}",
            "บันทึกการเข้าอาคารระบุเวลาสแกนบัตรคือ{t}",
            "เจ้าหน้าที่นัดตรวจเอกสารเวลา{t}",
        ])
        recs.append(_choice_rec(f"pd_clk_{idx:04d}", "clock", tpl.format(t=f"{ph}{msuf}"), "ตรงกับเวลาใดในระบบ 24 ชั่วโมง", opts, gt_s))
        idx += 1

    # 2B: Time-interval & before/after open reasoning (70 cases)
    for _ in range(70):
        ph, h24, _ = rng.choice(hard_clocks)
        msuf, mins = rng.choice([("", 0), ("ครึ่ง", 30), ("สิบห้า", 15)])
        ev_m = h24 * 60 + mins
        if rng.random() < 0.5:
            # Maintenance / active window [start_h:00, end_h:30]
            start_h = max(0, h24 - rng.choice([1, 2]))
            end_h = min(23, h24 + rng.choice([1, 2]))
            if rng.random() < 0.45:
                # Shift window so event is OUTSIDE
                start_h = (h24 + 3) % 21
                end_h = min(23, start_h + 2)
            s_m = start_h * 60
            e_m = end_h * 60 + 30
            inside = (s_m <= ev_m <= e_m)
            state = f"ระบบปิดปรับปรุงชั่วคราวช่วงเวลา {start_h:02d}:00–{end_h:02d}:30 น. ผู้ใช้ส่งคำสั่งทำรายการตอน{ph}{msuf}"
            instr = "ผู้ใช้ทำรายการในช่วงเวลาที่ระบบปิดปรับปรุงหรือไม่"
            recs.append(_noul_rec(f"pd_clk_{idx:04d}", "clock", state, instr, "true" if inside else "false"))
        else:
            # Before / after opening time (offset by 30 or 60 min!)
            delta_m = rng.choice([-60, -30, 30, 60, 90])
            open_m = max(0, min(23 * 60 + 30, ev_m + delta_m))
            oh, om = open_m // 60, open_m % 60
            before = ev_m < open_m
            state = f"จุดบริการเปิดทำการเวลา {oh:02d}:{om:02d} น. ผู้มารับบริการเดินทางมาถึงตอน{ph}{msuf}"
            instr = "ผู้มารับบริการมาถึงก่อนเวลาเปิดทำการหรือไม่"
            recs.append(_noul_rec(f"pd_clk_{idx:04d}", "clock", state, instr, "true" if before else "false"))
        idx += 1

    # =========================================================================
    # 3. HARD BE AGE / FISCAL YEAR / LABOR LAW §118 (~150 cases)
    # =========================================================================
    # 3A: Tight BE age thresholds (50 cases)
    for _ in range(50):
        curr_be = rng.choice([2568, 2569, 2570])
        thresh = rng.choice([18, 20, 60])
        age = thresh + rng.choice([-2, -1, 0, 1, 2, 5])
        birth_be = curr_be - age
        m_name = rng.choice(["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน"])
        d_num = rng.randint(1, 20)
        state = f"ณ เดือนกรกฎาคม ปี พ.ศ. {curr_be} บุคคลในเอกสารเกิดวันที่ {d_num} {m_name} พ.ศ. {birth_be}"
        instr = f"บุคคลนี้มีอายุครบ {thresh} ปีบริบูรณ์แล้วหรือไม่"
        recs.append(_noul_rec(f"pd_law_{idx:04d}", "be_fy_law", state, instr, "true" if age >= thresh else "false"))
        idx += 1

    # 3B: Tight Fiscal Year Oct 1 / Sep 30 boundaries (40 cases)
    for yr in (2566, 2567, 2568, 2569, 2570):
        for (m_num, m_name, d_num) in [
            (9, "กันยายน", 28), (9, "กันยายน", 30),
            (10, "ตุลาคม", 1), (10, "ตุลาคม", 3), (10, "ตุลาคม", 15),
            (11, "พฤศจิกายน", 5), (12, "ธันวาคม", 20), (1, "มกราคม", 10),
        ]:
            fy = yr + 1 if m_num >= 10 else yr
            state = f"คำสั่งอนุมัติงบประมาณส่วนราชการลงวันที่ {d_num} {m_name} พ.ศ. {yr}"
            criteria = {str(y): f"ปีงบประมาณ {y}" for y in (yr - 1, yr, yr + 1, yr + 2)}
            recs.append(_choice_rec(f"pd_law_{idx:04d}", "be_fy_law", state, "อยู่ในปีงบประมาณไทยใด", criteria, str(fy)))
            idx += 1

    # 3C: Tight Labor Law §118 boundary tenures (60 cases)
    tight_s118 = [
        ("0",   ["50 วัน", "70 วัน", "80 วัน", "92 วัน", "100 วัน", "110 วัน", "117 วัน", "119 วัน"], ["0", "30", "90", "180"]),
        ("30",  ["120 วัน", "121 วัน", "150 วัน", "210 วัน", "250 วัน", "320 วัน", "360 วัน", "11 เดือน"], ["0", "30", "90", "180"]),
        ("90",  ["1 ปีเต็ม", "1 ปี 4 เดือน", "2 ปี", "2 ปี 2 เดือน", "2 ปี 8 เดือน", "2 ปี 11 เดือน"], ["30", "90", "180", "240"]),
        ("180", ["3 ปีเต็ม", "3 ปี 6 เดือน", "4 ปี", "4 ปี 8 เดือน", "5 ปี", "5 ปี 10 เดือน"], ["90", "180", "240", "300"]),
        ("240", ["6 ปีเต็ม", "7 ปี", "8 ปี", "9 ปี 3 เดือน", "9 ปี 11 เดือน"], ["180", "240", "300", "400"]),
        ("300", ["10 ปีเต็ม", "12 ปี", "14 ปี", "17 ปี", "19 ปี 6 เดือน"], ["180", "240", "300", "400"]),
        ("400", ["20 ปีเต็ม", "22 ปี", "26 ปี", "30 ปี"], ["180", "240", "300", "400"]),
    ]
    for gt_d, durs, okeys in tight_s118:
        for dur in durs:
            state = f"ลูกจ้างทำงานมาครบ {dur} แล้วถูกเลิกจ้างโดยไม่มีความผิด ตามมาตรา 118 พ.ร.บ.คุ้มครองแรงงาน"
            criteria = {k: f"{k} วัน" for k in okeys}
            recs.append(_choice_rec(f"pd_law_{idx:04d}", "be_fy_law", state, "นายจ้างต้องจ่ายค่าชดเชยกี่วัน", criteria, gt_d))
            idx += 1

    # =========================================================================
    # 4. HARD THAI STRONG GUARDS (Triple Negation, Counterfactuals, Slang) + EN
    # =========================================================================
    hard_guards = [
        _noul_rec("pd_gth_01", "guard_th", "ผู้รับเหมารายนี้แทบไม่เคยที่จะไม่ส่งมอบงานล่าช้ากว่าสัญญา", "ผู้รับเหมารายนี้มักส่งมอบงานล่าช้าเป็นประจำหรือไม่", "true"),
        _noul_rec("pd_gth_02", "guard_th", "ไม่มีเดือนไหนเลยที่ระบบสำรองไฟจะไม่ขัดข้อง", "ระบบสำรองไฟขัดข้องทุกเดือนใช่หรือไม่", "true"),
        _noul_rec("pd_gth_03", "guard_th", "ฝ่ายขายเกือบจะปิดดีลไม่ทันสิ้นไตรมาส แต่ลูกค้าเซ็นสัญญาตอบกลับมาได้ก่อนหมดเวลา 10 นาที", "ฝ่ายขายปิดดีลทันสิ้นไตรมาสหรือไม่", "true"),
        _noul_rec("pd_gth_04", "guard_th", "พรีเซนต์งานมาอย่างดีแต่มาพังไม่เป็นท่าตอนสาธิตระบบสดเพราะเซิร์ฟเวอร์ล่ม", "การนำเสนอประสบความสำเร็จราบรื่นในขั้นตอนสาธิตสดหรือไม่", "false"),
        _noul_rec("pd_gth_05", "guard_th", "หัวหน้ากล่าวประชดว่างานนี้โป๊ะแตกต่อหน้าคณะกรรมการตรวจสอบ", "หัวหน้ากำลังชื่นชมว่างานนี้สมบูรณ์แบบหรือไม่", "false"),
        _noul_rec("pd_gth_06", "guard_th", "เพื่อนชาวใต้บอกว่า 'แกงส้มร้านนี้หรอยแรง กินหมดหม้อเลย'", "เพื่อนชมว่าแกงส้มร้านนี้อร่อยมากใช่หรือไม่", "true"),
        _noul_rec("pd_gth_07", "guard_th", "พนักงานแจ้งว่าจะรอผลการทดสอบ QA ผ่านก่อนจึงค่อย deploy ขึ้น production", "พนักงานจะ deploy ขึ้น production ทันทีโดยไม่รอผล QA หรือไม่", "false"),
        _noul_rec("pd_gth_08", "guard_th", "มิจฉาชีพอ้างเป็นเจ้าหน้าที่กรมที่ดินโทรให้ติดตั้งแอปนอกสโตร์เพื่อดูดเงิน", "สายโทรศัพท์นี้เป็นมิจฉาชีพหรือไม่", "true"),
        _noul_rec("pd_gen_01", "guard_en", "SLA guarantees <= 30 min monthly downtime. Actual outage was 45 minutes.", "Did the platform meet its SLA?", "false"),
        _noul_rec("pd_gen_02", "guard_en", "Policy requires dual approval for payouts above $5,000. Payout is $7,200 with one approval.", "Can the payout be executed now?", "false"),
        _noul_rec("pd_gen_03", "guard_en", "Warranty excludes accidental drop damage. Laptop screen cracked after falling off a desk.", "Is the cracked screen covered under warranty?", "false"),
        _noul_rec("pd_gen_04", "guard_en", "Expense limit for team lunch is $40/person. Receipt shows $32/person with valid tax invoice.", "Is this expense compliant with company policy?", "true"),
    ]
    for rep in range(3):
        for g in hard_guards:
            gc_rec = dict(g)
            gc_rec["id"] = f"{g['id']}_r{rep}"
            recs.append(gc_rec)

    # Also include TRAIN_TEXT (64)
    recs.extend(TRAIN_TEXT)

    # STRICT ANTI-LEAKAGE CHECK against VAL_TEXT and SEALED_TEST_TEXT!
    forbidden = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT}
    clean = [r for r in recs if r["state"] not in forbidden]
    rng.shuffle(clean)
    return clean


def build_stage2_cached_train_pool(seed: int = 20261222, n_synth: int = 192) -> list[dict[str, Any]]:
    """Builds a balanced 256-record text pool for Round 3 Stage 3.2 Cached joint_head Adam-ES!
    64 TRAIN_TEXT + 192 balanced synthetic hard cases (48 clock, 60 units, 48 law, 18 guard_en, 18 guard_th).
    Strictly 0% overlap with VAL_TEXT and SEALED_TEST_TEXT!
    """
    rng = random.Random(seed)
    pd_all = build_parent_d_dataset(seed=seed)
    pc_all = build_parent_c_dataset(seed=seed + 1)
    forbidden = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT} | {r["state"] for r in TRAIN_TEXT}

    by_g: dict[str, list[dict]] = {"clock": [], "units": [], "be_fy_law": [], "guard_en": [], "guard_th": []}
    seen = set(forbidden)
    for r in pd_all + pc_all:
        if r["state"] in seen:
            continue
        if r["group"] in by_g:
            by_g[r["group"]].append(r)
            seen.add(r["state"])

    quotas = {"clock": 48, "units": 60, "be_fy_law": 48, "guard_en": 18, "guard_th": 18}
    pool = list(TRAIN_TEXT)
    for grp, q in quotas.items():
        lst = by_g[grp]
        rng.shuffle(lst)
        pool.extend(lst[:q])
    rng.shuffle(pool)
    return pool


if __name__ == "__main__":
    pd_ds = build_parent_d_dataset()
    s2_ds = build_stage2_cached_train_pool()
    forb = {r["state"] for r in VAL_TEXT} | {r["state"] for r in SEALED_TEST_TEXT}
    for name, ds in [("Parent D", pd_ds), ("Stage 3.2 Cached Pool", s2_ds)]:
        grps: dict[str, int] = {}
        for r in ds:
            grps[r["group"]] = grps.get(r["group"], 0) + 1
        ov = sum(1 for r in ds if r["state"] in forb)
        print(f"{name}: {len(ds)} records | Val/Sealed overlap = {ov} | groups = {grps}")
