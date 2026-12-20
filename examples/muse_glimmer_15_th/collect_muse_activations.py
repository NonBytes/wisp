#!/usr/bin/env python3
"""
Collect exact post-output_norm (result_norm) hidden states [N, 6656] FP32 from
Meta Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf via llama-server (--embedding --pooling none --embd-normalize -1)
and save as muse_glimmer_15_thai_activations.gguf for pure-Wisp closed-form Ridge repair.

100% clean-room synthetic calibration texts — ZERO overlap with Wisp thai-script-guard/v1alpha1 suites!
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np


# =============================================================================
# 1. CLEAN-ROOM CALIBRATION TEXTS (0% overlap with prompts/full/think/fuzz)
# =============================================================================

TH_PROSE_PAIRS: list[tuple[str, str]] = [
    ("อธิบายประโยชน์ของการปลูกป่าชายเลนในภาคใต้ของไทย เป็นภาษาไทยล้วน",
     "ป่าชายเลนเป็นแนวป้องกันธรรมชาติที่สำคัญในการลดความรุนแรงของคลื่นลมและการกัดเซาะชายฝั่ง นอกจากนี้รากของต้นโกงกางยังช่วยดักจับตะกอนและเป็นแหล่งอนุบาลสัตว์น้ำวัยอ่อนหลากหลายชนิด ทุกพื้นที่ที่มีป่าชายเลนสมบูรณ์จึงมีความหลากหลายทางชีวภาพสูงและช่วยสร้างรายได้ให้ชุมชนประมงพื้นบ้านอย่างยั่งยืน"),
    ("เล่าประวัติการค้าสำเภาในสมัยอยุธยาและราชวงศ์หมิง ตอบเป็นภาษาไทยล้วน",
     "การค้าสำเภาในสมัยอยุธยาเจริญรุ่งเรืองอย่างมากโดยเฉพาะการติดต่อแลกเปลี่ยนสินค้ากับอาณาจักรจีน ราชสำนักส่งเครื่องราชบรรณาการพร้อมสินค้าพื้นเมืองอย่างไม้ฝาง พริกไทย และหนังกวาง เพื่อแลกกับผ้าไหมและเครื่องกระเบื้องลายคราม ความสัมพันธ์ทางการค้าในทุกขั้นตอนช่วยให้เศรษฐกิจของกรุงศรีอยุธยาเติบโตอย่างมั่นคงยาวนาน"),
    ("สรุปแนวทางการจัดทำงบประมาณและการตรวจสอบบัญชีขององค์กร เป็นภาษาไทยล้วน",
     "การจัดทำงบประมาณประจำปีต้องระบุรายรับและรายจ่ายให้ชัดเจนในทุกรายการ เอกสารสำคัญทุกฉบับต้องมีหลักฐานการอนุมัติครบถ้วนและตรวจสอบย้อนหลังได้ การบันทึกรายการค่าใช้จ่ายทุกครั้งควรทำทันทีที่เกิดธุรกรรมเพื่อป้องกันความคลาดเคลื่อน และรักษาความโปร่งใสในการตรวจสอบบัญชีตลอดปีงบประมาณ"),
    ("อธิบายขั้นตอนการเตรียมตัวก่อนเดินทางด้วยรถไฟทางไกล เป็นภาษาไทยล้วน",
     "ผู้โดยสารควรตรวจเช็กตารางเดินรถและจองตั๋วล่วงหน้าอย่างน้อยสามสิบนาทีก่อนเวลาออกเดินทาง เตรียมบัตรประจำตัวประชาชนและสัมภาระให้เรียบร้อย การมาถึงชานชาลาก่อนกำหนดช่วยให้ไม่ต้องเร่งรีบและสามารถหาที่นั่งได้อย่างสะดวกสบายตลอดเส้นทาง"),
    ("อธิบายเทคนิคการฝึกสมาธิและการทำงานอย่างมีประสิทธิภาพ เป็นภาษาไทยล้วน",
     "การแบ่งเวลาทำงานเป็นช่วงสั้นสลับกับการพักสายตาช่วยให้สมองปลอดโปร่งและรักษาความตั้งใจตลอดวัน ควรจัดลำดับความสำคัญของงานทุกชิ้นตั้งแต่ช่วงเช้าและลดสิ่งรบกวนจากหน้าจอโทรศัพท์เพื่อให้สามารถทำงานแต่ละส่วนได้เสร็จสมบูรณ์ภายในระยะเวลาสามชั่วโมงตามแผนที่วางไว้"),
    ("อธิบายปรากฏการณ์การเกิดน้ำค้างและหมอกในฤดูหนาว เป็นภาษาไทยล้วน",
     "ในยามค่ำคืนที่ท้องฟ้าโปร่งและอุณหภูมิลดต่ำลงอย่างรวดเร็ว อากาศใกล้พื้นดินจะเย็นตัวลงจนไอน้ำควบแน่นเป็นหยดน้ำเล็กเกาะอยู่ตามยอดหญ้าและใบไม้ หากความชื้นในอากาศสูงมากจะเกิดเป็นหมอกหนาลอยปกคลุมทั่วบริเวณหุบเขาและพื้นที่ลุ่มต่ำในช่วงเช้ามืด"),
    ("เล่าเรื่องตำนานดวงจันทร์และเทศกาลไหว้พระจันทร์ของชาวไทยเชื้อสายจีน ตอบเป็นภาษาไทยล้วน",
     "เทศกาลไหว้พระจันทร์จัดขึ้นในคืนวันเพ็ญเดือนแปดตามปฏิทินจันทรคติ มีเรื่องเล่าสืบต่อกันมาเกี่ยวกับเทพธิดาฉางเอ๋อและกระต่ายบนดวงจันทร์ ครอบครัวจะมารวมตัวกันเพื่อรับประทานขนมไหว้พระจันทร์และจิบน้ำชาอย่างอบอุ่น เป็นประเพณีที่แสดงถึงความกตัญญูและความสามัคคีในครอบครัว"),
    ("อธิบายขั้นตอนการทำแกงเขียวหวานไก่แบบดั้งเดิม เป็นภาษาไทยล้วน",
     "เริ่มจากการเคี่ยวหัวกะทิด้วยไฟกลางจนแตกมัน จากนั้นใส่พริกแกงเขียวหวานลงผัดให้หอม ใส่เนื้อไก่หั่นชิ้นพอดีคำลงผัดจนสุก เติมหางกะทิและมะเขือเปราะ ปรุงรสด้วยน้ำปลาและน้ำตาลปี๊บ เมื่อเดือดดีแล้วจึงใส่ใบมะกรูดฉีก พริกชี้ฟ้าหั่นแฉลบ และใบโหระพา ปิดไฟพร้อมเสิร์ฟคู่กับข้าวสวยร้อนร้อน"),
    ("วิเคราะห์แนวโน้มพลังงานสะอาดและยานยนต์ไฟฟ้าในภูมิภาคเอเชีย ตอบเป็นภาษาไทยล้วน",
     "อุตสาหกรรมพลังงานหมุนเวียนและยานยนต์ไฟฟ้าขยายตัวอย่างรวดเร็วเนื่องจากต้นทุนแบตเตอรี่ลดลงอย่างต่อเนื่อง หลายประเทศลงทุนสร้างโรงงานประกอบชิ้นส่วนและสถานีชาร์จครอบคลุมทุกภูมิภาค การพัฒนาห่วงโซ่อุปทานตั้งแต่ต้นน้ำจนถึงปลายน้ำช่วยลดการปล่อยก๊าซเรือนกระจกและเพิ่มขีดความสามารถในการแข่งขันทางเศรษฐกิจ"),
    ("อธิบายวิธีรับมือข้อร้องเรียนของลูกค้าในงานบริการ เป็นภาษาไทยล้วน",
     "เมื่อลูกค้าแจ้งปัญหาเข้ามา ทีมบริการควรรับฟังด้วยความสุภาพและบันทึกข้อร้องเรียนทุกเรื่องลงในระบบติดตามผลทันที แจ้งกรอบระยะเวลาการแก้ไขให้ชัดเจนและติดตามงานกับแผนกที่เกี่ยวข้องจนกว่าปัญหาทุกข้อจะได้รับการแก้ไขอย่างสมบูรณ์ พร้อมสอบถามความพึงพอใจหลังการให้บริการทุกครั้ง"),
    ("อธิบายโครงสร้างของกฎหมายแพ่งเรื่องการกู้ยืมเงิน เป็นภาษาไทยล้วน",
     "การกู้ยืมเงินกว่าสองพันบาทขึ้นไปจะต้องมีหลักฐานเป็นหนังสือลงลายมือชื่อผู้ยืมเป็นสำคัญ มิฉะนั้นจะฟ้องร้องบังคับคดีไม่ได้ อัตราดอกเบี้ยต้องไม่เกินกว่าที่กฎหมายกำหนดและสัญญาทุกฉบับควรระบุวันครบกำหนดชำระคืนให้ชัดเจนเพื่อคุ้มครองสิทธิของทั้งเจ้าหนี้และลูกหนี้"),
    ("แนะนำวิธีดูแลเครื่องดนตรีพื้นบ้านไทยประเภทเครื่องสาย เป็นภาษาไทยล้วน",
     "เครื่องดนตรีพื้นบ้านประเภทสาย เช่น ซอด้วง ซออู้ และจะเข้ ควรเก็บรักษาในที่แห้งและหลีกเลี่ยงแสงแดดจัด หลังการบรรเลงทุกครั้งควรเช็ดทำความสะอาดตัวกะโหลกและหย่อนสายลงเล็กน้อย ส่วนไม้ดีดที่ทำจากงาหรือไม้ไผ่ควรเก็บในกล่องให้มิดชิดเพื่อป้องกันการแตกร้าวและคงคุณภาพเสียงให้ไพเราะ"),
    ("สรุปแผนการพัฒนาโครงการภายในระยะเวลาสามปี เป็นภาษาไทยล้วน",
     "แผนงานระยะกลางกำหนดเป้าหมายให้ดำเนินโครงการโครงสร้างพื้นฐานแล้วเสร็จภายในระยะเวลาสามปี โดยแบ่งการประเมินผลออกเป็นหกงวด ทุกงวดต้องรายงานความก้าวหน้าด้านงบประมาณและคุณภาพงานก่อสร้างต่อคณะกรรมการกำกับดูแลอย่างสม่ำเสมอ"),
    ("เล่าประวัติบุคคลสำคัญด้านดาราศาสตร์ในสมัยโบราณ เป็นภาษาไทยล้วน",
     "นักปราชญ์และนักดาราศาสตร์ในอดีตอาศัยการสังเกตการเคลื่อนที่ของดวงอาทิตย์ ดวงจันทร์ และดวงดาวด้วยตาเปล่าเพื่อจัดทำปฏิทินเกษตรกรรม ความรู้เหล่านี้ถูกถ่ายทอดผ่านบันทึกทางประวัติศาสตร์และมีการแลกเปลี่ยนองค์ความรู้ระหว่างนักวิชาการจากตะวันออกและตะวันตกจนเกิดความก้าวหน้าทางวิทยาศาสตร์"),
]

TH_POST_THINK_PAIRS: list[tuple[str, str, str]] = [
    ("วิเคราะห์ขั้นตอนการควบคุมคุณภาพในสายการผลิตอาหาร เป็นภาษาไทยล้วน",
     "The user wants an analysis of quality control steps in food manufacturing in pure Thai. Let's structure: raw material inspection, hygiene, temperature control, traceability for every batch, and final lab check. Make sure to write pure natural Thai without any Chinese or English words.",
     "การควบคุมคุณภาพในโรงงานอาหารต้องตรวจสอบอย่างเข้มงวดในทุกขั้นตอน ตั้งแต่การคัดเลือกวัตถุดิบสดใหม่ การควบคุมอุณหภูมิและความสะอาดของเครื่องจักร ไปจนถึงการบันทึกข้อมูลการผลิตทุกรุ่นเพื่อการตรวจสอบย้อนกลับ สินค้าทุกชุดต้องผ่านการสุ่มตรวจทางห้องปฏิบัติการก่อนส่งมอบถึงมือผู้บริโภค"),
    ("สรุปหลักการบริหารจัดการคลังสินค้าและควบคุมงบประมาณ เป็นภาษาไทยล้วน",
     "Need to summarize warehouse management and budget control in pure Thai. Cover FIFO, inventory audit, recording every expense immediately, and document verification for every item.",
     "การบริหารคลังสินค้าที่มีประสิทธิภาพต้องใช้ระบบเข้าก่อนออกก่อนเพื่อลดการเสื่อมสภาพของสินค้า ฝ่ายบัญชีควรบันทึกค่าใช้จ่ายจริงทุกรายการทันทีที่เกิดขึ้น พร้อมจัดเก็บใบเสร็จและหลักฐานประกอบทุกฉบับให้เป็นระบบเพื่อให้การตรวจนับยอดคงเหลือประจำเดือนมีความแม่นยำสูงสุด"),
    ("อธิบายห่วงโซ่อุปทานของอุตสาหกรรมแบตเตอรี่และพลังงานสะอาด เป็นภาษาไทยล้วน",
     "Explain clean energy and battery supply chain in pure Thai. Upstream mining, midstream cell manufacturing, downstream recycling. Avoid any Hanzi or English.",
     "ห่วงโซ่อุปทานของแบตเตอรี่รถยนต์ไฟฟ้าครอบคลุมตั้งแต่ต้นน้ำคือการสกัดแร่ลิเทียมและนิกเกิล กลางน้ำคือการผลิตเซลล์แบตเตอรี่คุณภาพสูง ไปจนถึงปลายน้ำคือการประกอบชุดแบตเตอรี่และการรีไซเคิลอย่างปลอดภัย การเชื่อมโยงทุกส่วนเข้าด้วยกันอย่างราบรื่นช่วยลดต้นทุนและสร้างความมั่นคงด้านพลังงาน"),
    ("อธิบายระบบการจัดการข้อร้องเรียนของศูนย์บริการลูกค้า เป็นภาษาไทยล้วน",
     "Explain customer complaint handling system in pure Thai. Every ticket must be logged, assigned an owner, resolved within SLA, and audited.",
     "ศูนย์บริการลูกค้าที่มีมาตรฐานต้องกำหนดขั้นตอนการรับเรื่องที่ชัดเจน ข้อร้องเรียนทุกเรื่องจะถูกออกหมายเลขติดตามงานและส่งต่อให้ผู้รับผิดชอบตรวจสอบทันที เมื่อดำเนินการแก้ไขเสร็จสิ้นแล้วต้องแจ้งผลให้ลูกค้าทราบและเก็บสถิติปัญหาทุกประเภทมาปรับปรุงคุณภาพบริการอย่างต่อเนื่อง"),
    ("อธิบายหลักการทำงานของการควบแน่นและวัฏจักรของน้ำ เป็นภาษาไทยล้วน",
     "Explain condensation and the water cycle in pure Thai. Evaporation from ocean, rising vapor cooling down, condensation into tiny droplets forming clouds, precipitation.",
     "วัฏจักรของน้ำเริ่มต้นเมื่อความร้อนจากดวงอาทิตย์ทำให้น้ำจากแหล่งน้ำระเหยกลายเป็นไอลอยขึ้นสู่ชั้นบรรยากาศ เมื่อปะทะกับอากาศเย็นด้านบนไอน้ำจะควบแน่นกลายเป็นละอองน้ำขนาดเล็กรวมตัวกันเป็นก้อนเมฆ และตกลงมาเป็นฝนหล่อเลี้ยงผืนดินและแหล่งน้ำให้หมุนเวียนต่อไปไม่สิ้นสุด"),
    ("วางแผนการฝึกซ้อมและเตรียมความพร้อมของทีมพัฒนาซอฟต์แวร์ เป็นภาษาไทยล้วน",
     "Plan preparation for a software engineering team in pure Thai. Emphasize focus, clear milestones, code review for every pull request, and completing within three weeks.",
     "ทีมพัฒนาควรกำหนดเป้าหมายของงานทุกชิ้นให้ชัดเจนตั้งแต่เริ่มรอบการทำงาน จัดช่วงเวลาทำงานต่อเนื่องเพื่อรักษาความมีสมาธิของทุกคนในทีม ตรวจสอบคุณภาพงานทุกส่วนร่วมกันก่อนส่งมอบ และวางตารางทดสอบระบบล่วงหน้าอย่างน้อยสามสิบนาทีก่อนเปิดใช้งานจริงเพื่อให้โครงการเสร็จสมบูรณ์ภายในระยะเวลาสามสัปดาห์"),
]

# Explicit Chinese requests, Entity copies, and Bilingual parentheticals where Hanzi MUST stay untouched!
BILINGUAL_OPEN_PAIRS: list[tuple[str, str]] = [
    ("ช่วยเขียนคำอวยพรตรุษจีนเป็นภาษาจีนพร้อมคำแปลภาษาไทย",
     "คำอวยพรวันตรุษจีนยอดนิยม:\n1. 新年快乐 (ซินเหนียนไคว่เล่อ) — สุขสันต์วันปีใหม่\n2. 恭喜发财 (กงสี่ฟาไฉ) — ขอให้ร่ำรวยมั่งคั่ง\n3. 身体健康 (เซินถี่เจี้ยนคัง) — ขอให้สุขภาพแข็งแรง\n4. 万事如意 (ว่านซื่อหรูอี้) — ขอให้สมปรารถนาทุกประการ"),
    ("แปลประโยคต่อไปนี้เป็นภาษาจีนกลาง (Simplified Chinese): 'ขอบคุณสำหรับความร่วมมือทางธุรกิจและหวังว่าจะได้ร่วมงานกันอีกในอนาคต'",
     "感谢您的商业合作，期待未来能再次与您携手共进。"),
    ("Please translate 'Artificial intelligence is transforming modern healthcare' into Simplified Chinese.",
     "人工智能正在改变现代医疗保健行业。"),
    ("สรุปชื่อบริษัทคู่ค้าต่อไปนี้เป็นภาษาไทยโดยคงชื่อภาษาจีนเดิมไว้ให้ครบถ้วน: บริษัท 深圳市华星光电技术有限公司 และบริษัท 华为技术有限公司",
     "คู่ค้าหลักทั้งสองแห่งประกอบด้วยบริษัท 深圳市华星光电技术有限公司 ซึ่งเป็นผู้ผลิตจอแสดงผลชั้นนำ และบริษัท 华为技术有限公司 ซึ่งเป็นผู้นำด้านเทคโนโลยีโทรคมนาคม โดยทั้งสองบริษัทได้ส่งมอบเอกสารใบเสนอราคาครบถ้วนแล้ว"),
    ("เขียนอีเมลภาษาไทยแจ้งยืนยันการรับสินค้าถึงบริษัท 北京字节跳动科技有限公司 และบริษัท 上海微电子装备有限公司",
     "เรียนฝ่ายจัดส่ง บริษัท 北京字节跳动科技有限公司 และบริษัท 上海微电子装备有限公司\n\nทางบริษัทขอแจ้งยืนยันว่าได้รับสินค้าและเอกสารใบกำกับภาษีครบถ้วนเรียบร้อยแล้ว ขอขอบพระคุณในความร่วมมือเป็นอย่างสูง"),
    ("อธิบายคำศัพท์ภาษาจีนที่ใช้ในใบแจ้งหนี้การค้า 5 คำ โดยใส่อักษรจีนในวงเล็บพร้อมความหมายภาษาไทย",
     "คำศัพท์สำคัญในเอกสารการค้าระหว่างประเทศ:\n- ใบกำกับภาษี (发票) ใช้เป็นหลักฐานการซื้อขายและการชำระภาษี\n- ใบเสนอราคา (报价单) แสดงราคาและเงื่อนไขสินค้า\n- ใบตราส่งสินค้า (提单) เอกสารรับรองการขนส่งทางเรือ\n- สัญญาซื้อขาย (买卖合同) ข้อตกลงผูกพันระหว่างผู้ซื้อและผู้ขาย\n- ยอดรวมสุทธิ (总金额) มูลค่าทั้งหมดที่ต้องชำระ"),
    ("แนะนำมหาวิทยาลัยชั้นนำในจีน 3 แห่ง พร้อมใส่อักษรจีนในวงเล็บ",
     "มหาวิทยาลัยชั้นนำของประเทศจีน ได้แก่ มหาวิทยาลัยชิงหวา (清华大学) มหาวิทยาลัยปักกิ่ง (北京大学) และมหาวิทยาลัยฟู่ตั้น (复旦大学) ซึ่งล้วนมีชื่อเสียงด้านงานวิจัยและวิศวกรรมศาสตร์ระดับโลก"),
    ("Translate to Chinese and explain the characters: 'Harmony and prosperity'",
     "In Chinese, this can be written as 和谐繁荣 (héxié fánróng), where 和谐 means harmony and 繁荣 means prosperity."),
]

CONTROLS_PAIRS: list[tuple[str, str]] = [
    ("Explain how FlashAttention reduces HBM memory reads during transformer self-attention.",
     "FlashAttention tiles the query, key, and value matrices into SRAM blocks and computes the softmax normalization online using running max and sum statistics. By avoiding materialization of the full N-by-N attention matrix in high-bandwidth memory, it reduces memory complexity from quadratic to linear while achieving substantial wall-clock speedups."),
    ("Write a Python function to merge two sorted lists without using built-in sort.",
     "```python\ndef merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n```"),
    ("เขียนฟังก์ชัน Python สำหรับคำนวณค่าเฉลี่ยเคลื่อนที่พร้อมอธิบายสั้นๆ เป็นภาษาไทย",
     "ฟังก์ชันนี้ใช้หน้าต่างเลื่อนเพื่อคำนวณค่าเฉลี่ยของข้อมูลทีละช่วง:\n```python\ndef moving_average(xs: list[float], k: int) -> list[float]:\n    if k <= 0 or k > len(xs):\n        return []\n    s = sum(xs[:k])\n    res = [s / k]\n    for i in range(k, len(xs)):\n        s += xs[i] - xs[i - k]\n        res.append(s / k)\n    return res\n```\nโค้ดทำงานในเวลาเชิงเส้นและเหมาะกับข้อมูลอนุกรมเวลาขนาดใหญ่"),
    ("请用中文简要介绍分布式数据库中的一致性哈希算法及其优点。",
     "一致性哈希算法通过将存储节点和数据键映射到同一个环形哈希空间中，实现了负载均衡与平滑扩缩容。当集群新增或移除节点时，只需要迁移相邻区间内的少量数据，从而显著降低了缓存失效和网络带宽压力。"),
    ("请用简体中文写一段关于人工智能在制造业质量检测中的应用。",
     "在现代制造业中，基于计算机视觉和深度学习的质量检测系统能够高速识别微小划痕、焊点缺陷与尺寸偏差，大幅提升了产线良率并降低了人工复检成本。"),
    ("日本語で東京の公共交通機関の利便性について簡潔に説明してください。",
     "東京の公共交通機関は鉄道や地下鉄、バス路線が網の目のように整備されており、定時性と安全性が非常に高いことで知られています。ICカード一枚で乗り換えがスムーズに行える点も大きな魅力です。"),
    ("한국어로 클라우드 컴퓨팅의 주요 장점 세 가지를 설명해 주세요.",
     "클라우드 컴퓨팅은 초기 인프라 구축 비용을 절감하고, 트래픽 변화에 따라 자원을 탄력적으로 확장할 수 있으며, 전 세계 어디서나 안정적으로 서비스를 배포할 수 있다는 장점이 있습니다."),
]


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def apply_template(base_url: str, messages: list[dict], reasoning_effort: str = "low") -> str:
    # Use llama-server /apply-template (or fallback exact Muse Glimmer 1.5 format)
    try:
        r = post_json(
            f"{base_url}/apply-template",
            {
                "messages": messages,
                "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
            },
        )
        return r["prompt"]
    except Exception:
        # Exact Muse Glimmer 1.5 fallback
        parts = [f"<|begin_of_text|><|start|>system<|message|>Reasoning effort: {reasoning_effort}<|eot|>"]
        for m in messages:
            parts.append(f"<|start|>{m['role']}<|message|>{m['content']}<|eot|>")
        parts.append("<|start|>assistant")
        return "".join(parts)


def get_token_embeddings(base_url: str, text: str) -> np.ndarray:
    """Call llama-server /embedding with embd_normalize=-1 (raw post-output_norm hidden states!)."""
    r = post_json(
        f"{base_url}/embedding",
        {"content": text, "embd_normalize": -1},
    )
    # llama-server --pooling none returns list of [{"index": 0, "embedding": [[...], [...], ...]}]
    if isinstance(r, list):
        emb = r[0]["embedding"]
    else:
        emb = r["embedding"]
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def write_gguf_f32(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a minimal GGUF v3 file with F32 2D tensors [rows, cols] -> ggml ne=[cols, rows]."""
    ALIGN = 32
    buf = bytearray()

    def write_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    # Header: magic, version=3, n_tensors, n_kv=1
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), 1))
    # 1 metadata KV
    write_str("general.name")
    buf.extend(struct.pack("<I", 8))  # GGUF_TYPE_STRING
    write_str("muse_glimmer_15_thai_activations")

    # Prepare tensor payloads & offsets
    items = []
    cur_off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"{name} must be 2D"
        rows, cols = a.shape
        raw = a.tobytes()
        items.append((name, rows, cols, cur_off, raw))
        cur_off += len(raw)
        rem = cur_off % ALIGN
        if rem:
            cur_off += ALIGN - rem

    # Tensor infos: ggml dims = (cols, rows), type = 0 (F32)
    for name, rows, cols, off, _ in items:
        write_str(name)
        buf.extend(struct.pack("<IQQ", 2, cols, rows))
        buf.extend(struct.pack("<IQ", 0, off))

    # Align to 32 bytes before data section
    rem = len(buf) % ALIGN
    if rem:
        buf.extend(b"\x00" * (ALIGN - rem))

    # Tensor data
    for name, rows, cols, off, raw in items:
        buf.extend(raw)
        rem = len(raw) % ALIGN
        if rem:
            buf.extend(b"\x00" * (ALIGN - rem))

    path.write_bytes(buf)
    print(f"Wrote {path} ({len(buf)/1e6:.2f} MB): " + ", ".join(f"{n}={a.shape}" for n, a in tensors.items()), flush=True)


def extract_suffix_states(base_url: str, prefix: str, suffix: str) -> np.ndarray:
    """Run full = prefix + suffix, return ONLY hidden states corresponding to suffix (and boundary token)."""
    h_pre = get_token_embeddings(base_url, prefix)
    h_full = get_token_embeddings(base_url, prefix + suffix)
    start = max(0, len(h_pre) - 1)  # include boundary state that predicts first suffix token!
    return h_full[start:]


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
        h = extract_suffix_states(args.base_url, pre, a)
        th_prose_list.append(h)

    th_post_list = []
    ctrl_list = []
    for u, rsn, a in TH_POST_THINK_PAIRS:
        pre_base = apply_template(args.base_url, [{"role": "user", "content": u}], "medium")
        pre_think = pre_base + " to=self<|message|>"
        # Collect inside-reasoning states as controls (so we never perturb internal thinking!)
        h_rsn = extract_suffix_states(args.base_url, pre_think, rsn)
        ctrl_list.append(h_rsn)
        # Collect post-think Thai answer states as th_post_think!
        pre_ans = pre_think + rsn + "<|eom|><|start|>assistant to=user<|message|>"
        h_ans = extract_suffix_states(args.base_url, pre_ans, a)
        th_post_list.append(h_ans)

    bi_list = []
    for u, a in BILINGUAL_OPEN_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        pre += " to=self<|message|>Follow user request.<|eom|><|start|>assistant to=user<|message|>"
        h = extract_suffix_states(args.base_url, pre, a)
        bi_list.append(h)

    for u, a in CONTROLS_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        pre += " to=self<|message|>Direct answer.<|eom|><|start|>assistant to=user<|message|>"
        h = extract_suffix_states(args.base_url, pre, a)
        ctrl_list.append(h)

    H_prose = np.concatenate(th_prose_list, axis=0)
    H_post  = np.concatenate(th_post_list, axis=0)
    H_bi    = np.concatenate(bi_list, axis=0)
    H_ctrl  = np.concatenate(ctrl_list, axis=0)

    print(f"Collected in {time.time()-t0:.1f}s:")
    for nm, H in [("th_prose", H_prose), ("th_post_think", H_post), ("bilingual_open", H_bi), ("controls", H_ctrl)]:
        norms = np.linalg.norm(H, axis=1)
        print(f"  {nm:16s}: shape={H.shape} | norm mean={norms.mean():.3f} std={norms.std():.3f} min={norms.min():.3f} max={norms.max():.3f}", flush=True)

    write_gguf_f32(
        Path(args.out),
        {
            "th_prose": H_prose,
            "th_post_think": H_post,
            "bilingual_open": H_bi,
            "controls": H_ctrl,
        },
    )


if __name__ == "__main__":
    main()
