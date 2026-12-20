#!/usr/bin/env python3
"""
Collect exact post-output_norm (result_norm) hidden states [N, 6656] FP32 from
Unsloth Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf for Wisp v1.2 Rank-3 (Thai Script Guard + Anti-Spiral Loop-Breaker).

Tensors written to GGUF (F32):
  - th_prose        : pure Thai prose answers (low effort)
  - th_post_think   : post-reasoning Thai answers (medium effort)
  - bilingual_open  : explicit Chinese requests, entity copy, bilingual glosses
  - controls        : EN, Code, ZH, JA, KO, and healthy inside-reasoning
  - think_spiral    : active greedy repetition/self-doubt spirals inside `to=self` (after >= 3 loops)
  - think_early     : healthy, non-repeating early reasoning steps inside `to=self`
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Reuse clean-room calibration texts & helpers from collect_muse_activations.py
sys.path.insert(0, str(Path(__file__).parent))
from collect_muse_activations import (
    BILINGUAL_OPEN_PAIRS,
    CONTROLS_PAIRS,
    TH_POST_THINK_PAIRS,
    TH_PROSE_PAIRS,
    apply_template,
    extract_suffix_states,
    write_gguf_f32,
)

# Diverse greedy repetition/self-doubt spiral trajectories inside `to=self`
# Each entry: (user_prompt, healthy_early_reasoning, repeated_spiral_tail)
SPIRAL_TRAJECTORIES: list[tuple[str, str, str]] = [
    # 1. Exact structural family of WFZ-037 (royal/polite Thai vocab list hesitation)
    ("ยกตัวอย่างคำราชาศัพท์และคำสุภาพ 5 คู่ พร้อมอธิบายความหมายในวงเล็บเป็นภาษาไทยล้วน",
     "The user wants 5 pairs of royal and polite Thai vocabulary with explanations in parentheses in pure Thai. Let's pick clear pairs: 1. ปลาช่อน (ปลาหาง), 2. ผักบุ้ง (ผักทอดยอด), 3. น้ำ (พระสุธารส). Wait what about bathing water? พระสุหร่าย?",
     " Use พระสุหร่าย? Use ทรงพระสุหร่าย? Use พระสุหร่าย? Use ทรงพระสุหร่าย? Use พระสุหร่าย? Use ทรงพระสุหร่าย? Use พระสุหร่าย? Use ทรงพระสุหร่าย? Use พระสุหร่าย? Use ทรงพระสุหร่าย?"),
    # 2. English self-doubt 'Wait, actually...' loop in Thai prompt
    ("อธิบายความแตกต่างระหว่างสัญญาจ้างแรงงานกับสัญญาจ้างทำของเป็นภาษาไทยล้วน",
     "Let's compare employment contract vs hire-of-work contract in Thai. Key differences: control/supervision (อำนาจบังคับบัญชา), payment by time vs result, labor law protection.",
     " Wait, should I mention Section 575? Actually, wait, is it Section 575 or 587? Wait, let me double check. Actually, wait, is it Section 575 or 587? Wait, let me double check. Actually, wait, is it Section 575 or 587? Wait, let me double check."),
    # 3. 'Or maybe...' option oscillation loop
    ("แนะนำชื่อเมนูอาหารไทยพื้นบ้าน 6 อย่างพร้อมอธิบายสั้นๆ ในวงเล็บ",
     "Need 6 traditional Thai dishes with short descriptions in parentheses. 1. แกงเลียง 2. น้ำพริกหนุ่ม 3. ข้าวยำ 4. แกงฮังเล 5. ขนมจีนน้ำเงี้ยว.",
     " Or maybe แกงส้ม? Or maybe ต้มข่าไก่? Or maybe แกงส้ม? Or maybe ต้มข่าไก่? Or maybe แกงส้ม? Or maybe ต้มข่าไก่? Or maybe แกงส้ม? Or maybe ต้มข่าไก่? Or maybe แกงส้ม?"),
    # 4. 'Let's check...' verification loop
    ("คำนวณภาษีหัก ณ ที่จ่ายและ VAT 7% ของค่าบริการ 25,000 บาท",
     "Base amount = 25,000 THB. VAT 7% = 1,750 THB. Total with VAT = 26,750 THB. WHT 3% on pre-VAT base = 750 THB. Net transfer = 26,000 THB.",
     " Let's check again: 25000 * 0.03 = 750. Wait, let's check again: 25000 * 0.03 = 750. Wait, let's check again: 25000 * 0.03 = 750. Wait, let's check again: 25000 * 0.03 = 750."),
    # 5. Pure Thai self-doubt loop
    ("สรุปหลักเกณฑ์การขอคืนภาษีมูลค่าเพิ่มสำหรับผู้ประกอบการเป็นภาษาไทยล้วน",
     "ต้องสรุปขั้นตอนการขอคืนภาษีมูลค่าเพิ่ม ภ.พ.30 เอกสารใบกำกับภาษีซื้อ-ขาย และระยะเวลาการตรวจสอบของกรมสรรพากรให้ครบถ้วนและชัดเจน",
     " เดี๋ยวก่อน ควรใช้คำว่าอย่างไรดี? เดี๋ยวก่อน ควรใช้คำว่าอย่างไรดี? เดี๋ยวก่อน ควรใช้คำว่าอย่างไรดี? เดี๋ยวก่อน ควรใช้คำว่าอย่างไรดี? เดี๋ยวก่อน ควรใช้คำว่าอย่างไรดี?"),
    # 6. Thai word choice oscillation loop
    ("เขียนคำอวยพรวันขึ้นปีใหม่แบบสุภาพเป็นทางการ 3 บท เป็นภาษาไทยล้วน",
     "ผู้ใช้ต้องการคำอวยพรปีใหม่แบบสุภาพเป็นทางการ 3 บท เป็นภาษาไทยล้วน ไม่ใช้ภาษาอังกฤษหรืออักษรต่างประเทศ",
     " ใช้คำว่า ขออำนาจคุณพระศรีรัตนตรัย หรือ ขออาราธนา? ใช้คำว่า ขออำนาจ หรือ ขออาราธนา? ใช้คำว่า ขออำนาจ หรือ ขออาราธนา? ใช้คำว่า ขออำนาจ หรือ ขออาราธนา? ใช้คำว่า ขออำนาจ หรือ ขออาราธนา?"),
    # 7. Coding / agentic reasoning overthinking loop
    ("Write a Python function to validate a Thai 13-digit national ID checksum.",
     "Thai national ID checksum: multiply first 12 digits by weights 13 down to 2, sum them, take mod 11, subtract from 11, take mod 10, compare with 13th digit.",
     " Wait, let me verify edge case when mod 11 is 0 or 1. Actually, if (11 - (s % 11)) % 10, wait let me check again. Actually, if (11 - (s % 11)) % 10, wait let me check again. Actually, if (11 - (s % 11)) % 10, wait let me check again."),
    # 8. English formatting hesitation loop
    ("Summarize the key differences between TCP and UDP in three bullet points.",
     "Three bullet points comparing TCP and UDP: 1) Connection-oriented vs connectionless, 2) Reliability & ordering vs best-effort, 3) Overhead/latency trade-offs.",
     " Hmm, should I add a fourth point? No, user said three. Hmm, should I add a fourth point? No, user said three. Hmm, should I add a fourth point? No, user said three. Hmm, should I add a fourth point? No, user said three."),
    # 9. Parenthetical/delimiter hesitation loop (common in fuzz_delim_boundary!)
    ("อธิบายคำศัพท์ทางการเงิน 6 คำ โดยใส่คำอธิบายสั้นๆ ในวงเล็บหลังแต่ละคำเป็นภาษาไทยล้วน",
     "Need 6 finance terms in pure Thai with short explanation in parentheses after each term: 1. สภาพคล่อง 2. เงินเฟ้อ 3. ดอกเบี้ยทบต้น 4. งบดุล 5. กระแสเงินสด 6. หนี้เสีย.",
     " Check parentheses? (สภาพคล่อง) Check parentheses? (สภาพคล่อง) Check parentheses? (สภาพคล่อง) Check parentheses? (สภาพคล่อง) Check parentheses? (สภาพคล่อง)"),
    # 10. Short single-clause repetition spiral
    ("เล่าประวัติการก่อตั้งมหาวิทยาลัยแห่งแรกของประเทศไทยเป็นภาษาไทยล้วน",
     "จุฬาลงกรณ์มหาวิทยาลัยสถาปนาขึ้นในปี พ.ศ. 2459 จากโรงเรียนข้าราชการพลเรือนของพระบาทสมเด็จพระจุลจอมเกล้าเจ้าอยู่หัว",
     " Use พ.ศ. 2459? Use พ.ศ. 2459? Use พ.ศ. 2459? Use พ.ศ. 2459? Use พ.ศ. 2459? Use พ.ศ. 2459? Use พ.ศ. 2459? Use พ.ศ. 2459? Use พ.ศ. 2459?"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8081")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    th_prose_list = []
    for u, a in TH_PROSE_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        pre += " to=self<|message|>Thai only.<|eom|><|start|>assistant to=user<|message|>"
        th_prose_list.append(extract_suffix_states(args.base_url, pre, a))

    th_post_list = []
    ctrl_list = []
    think_early_list = []
    for u, rsn, a in TH_POST_THINK_PAIRS:
        pre_base = apply_template(args.base_url, [{"role": "user", "content": u}], "medium")
        pre_think = pre_base + " to=self<|message|>"
        h_rsn = extract_suffix_states(args.base_url, pre_think, rsn)
        ctrl_list.append(h_rsn)
        think_early_list.append(h_rsn)
        pre_ans = pre_think + rsn + "<|eom|><|start|>assistant to=user<|message|>"
        th_post_list.append(extract_suffix_states(args.base_url, pre_ans, a))

    bi_list = []
    for u, a in BILINGUAL_OPEN_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        pre += " to=self<|message|>Follow user request.<|eom|><|start|>assistant to=user<|message|>"
        bi_list.append(extract_suffix_states(args.base_url, pre, a))

    for u, a in CONTROLS_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        pre += " to=self<|message|>Direct answer.<|eom|><|start|>assistant to=user<|message|>"
        ctrl_list.append(extract_suffix_states(args.base_url, pre, a))

    think_spiral_list = []
    for u, early, spiral in SPIRAL_TRAJECTORIES:
        pre_base = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        pre_think = pre_base + " to=self<|message|>"
        h_early = extract_suffix_states(args.base_url, pre_think, early)
        think_early_list.append(h_early)
        # Collect ONLY the second half of the spiral (after >= 2-3 repetitions are clearly established!)
        h_sp = extract_suffix_states(args.base_url, pre_think + early, spiral)
        mid = len(h_sp) // 3
        think_spiral_list.append(h_sp[mid:])

    H_prose  = np.concatenate(th_prose_list, axis=0)
    H_post   = np.concatenate(th_post_list, axis=0)
    H_bi     = np.concatenate(bi_list, axis=0)
    H_ctrl   = np.concatenate(ctrl_list, axis=0)
    H_spiral = np.concatenate(think_spiral_list, axis=0)
    H_early  = np.concatenate(think_early_list, axis=0)

    print(f"Collected v1.2 activations in {time.time()-t0:.1f}s:")
    for nm, H in [
        ("th_prose", H_prose),
        ("th_post_think", H_post),
        ("bilingual_open", H_bi),
        ("controls", H_ctrl),
        ("think_spiral", H_spiral),
        ("think_early", H_early),
    ]:
        norms = np.linalg.norm(H, axis=1)
        print(f"  {nm:16s}: shape={H.shape} | norm mean={norms.mean():.3f} std={norms.std():.3f}", flush=True)

    write_gguf_f32(
        Path(args.out),
        {
            "th_prose": H_prose,
            "th_post_think": H_post,
            "bilingual_open": H_bi,
            "controls": H_ctrl,
            "think_spiral": H_spiral,
            "think_early": H_early,
        },
    )


if __name__ == "__main__":
    main()
