# pylator_v4.py - ไลบรารีเครื่องคิดเลข + สมอง AI รวมไฟล์เดียว บีบอัดตัวเลข
#   (เดิม = numcore.py เครื่องคิดเลข + numllm.py สมอง — รวมเป็น pylator.py แล้ว)
#   100% Pure Python, รันบน CPU — ใช้ไฟล์นี้ไฟล์เดียว
#   ไม่ต้องมี numcore.py หรือ numllm.py อีกต่อไป
#
# แนวคิดหลัก: "ตัวเลขคือภาษาของคอมพิวเตอร์ ไม่ใช่ ID Token"
#   ระบบ คิดคำนวณ / ค้นหา / ต่อเรียง / เดา / ซ่อมแซม ทำงานกับตัวเลขโดยตรง
#   (AI ตัวนี้เป็น CPU-only ไม่ใช่ LLM และไม่ใช้การคูณเมทริกซ์แบบโครงข่ายประสาทเทียมทั่วไป)
#   ส่วนที่ 1-6 เป็นเครื่องคิดเลขอิสระ ส่วนที่ 7 (สมอง NumBrain) อ่านไฟล์ข้อมูล
#   ที่วางไว้ในโฟลเดอร์เดียวกับไฟล์นี้
#
# แผนผังส่วน (เทียบกับแนวคิด PyTorch):
#   ส่วนที่ 1  Tensor3D       ~ torch.Tensor    (เก็บข้อมูล 3 มิติ)
#   ส่วนที่ 2  Node           ~ torch.autograd  (จดจำประวัติการคำนวณ)
#   ส่วนที่ 3  PrecisionCalc  ~ เครื่องคิดเลขความแม่นยำสูง / เลขฐาน / เวลา / พิกัด
#   ส่วนที่ 4  PatternEngine  ~ ระบบค้นหา ต่อเรียง ก็อปปี้ ถอดรหัส สารบัญ
#   ส่วนที่ 5  SmartPredictor ~ torch.optim     (ปรับจูนตัวเลข เดาเลขถัดไป ซ่อมแซมเลข)
#   ส่วนที่ 6  AutoCalc + เครื่องมืออ่านค่า ~ ออโต้คำนวณ (จำแนกโจทย์เอง เรียกเครื่องมือให้)
#   ส่วนที่ 7  NumBrain       ~ สมองเลข (เดิม numllm.py): คำ/คู่คำ/คู่อักษร
#                           + TLD.gtld + thai_cha.safetensors
#   (ส่วน torch.nn ไม่ได้เขียน ตามที่กำหนดไว้)
#
# รายการแก้ไขจากเวอร์ชันก่อน:
#   1. Node.__pow__ กับฐานลบ+เลขชี้กำลังทศนิยม ไม่พังเป็น TypeError แล้ว (แจ้งเตือนชัดเจน)
#   2. Node.backward() รีเซ็ตค่า grad ก่อนคำนวณ ไม่สะสมซ้ำซ้อนข้ามการเรียก
#   3. PrecisionCalc.convert_base รองรับทศนิยม เลขลบ และฐาน 2-36 ทั่วไป
#   4. PrecisionCalc.parse_clock รองรับรูปแบบ HH:MM:SS
#   5. PrecisionCalc.solve_text_problem ไม่ใช้ eval ตรง ๆ แล้ว (ใช้ ast ปลอดภัยกว่า)
#   6. PatternEngine.find_missing_in_range รองรับลำดับทศนิยม (เดิมพัง)
#   7. SmartPredictor แก้ loss เป็น MSE จริง + ย่อสเกลข้อมูลก่อนฝึก
#      ทำให้ใช้ได้กับตัวเลขทุกขนาด (เลขใหญ่และทศนิยมเล็ก ๆ) และรองรับ degree>1 (รูปแบบโค้ง)
#   8. SmartPredictor ป้องกันการหารศูนย์เมื่อข้อมูลเป็น None ทั้งหมด
#   9. Tensor3D เพิ่มการคำนวณ element-wise (ทีละช่อง ไม่ใช่คูณเมทริกซ์)
#
# อัปเดตล่าสุด (เพิ่มส่วนที่ 6 — ของเดิมทุกฟังก์ชันยังอยู่ครบ ไม่แตะแม้บรรทัดเดียว):
#  10. read_number_thai   อ่านตัวเลขเป็นคำอ่านภาษาไทย (รับเลขไทย ๑-๙ ทศนิยม เลขลบ)
#  11. parse_date         อ่านเลขวัน เดือน ปี (ค.ศ./พ.ศ. ตรวจปฏิทินจริง บอกวันในสัปดาห์)
#  12. rgb_color          คำนวณเลขสี RGB (ความสว่าง ค่าเทา สีตรงข้าม ชื่อสีใกล้สุด)
#  13. read_chain / calc_chain   อ่านและคำนวณเลขสายโซ่ (สรุป ซ่อม เดา ครบในคำสั่งเดียว)
#  14. guess_missing / guess_wrong / most_likely_value
#                        เดาเลขหาย เดาเลขที่ผิด และตัวเลขน่าจะเป็นที่ถูกต้อง (+ความมั่นใจ)
#  15. AutoCalc / auto_calculate   ออโต้คำนวณ: จำแนกโจทย์เองแล้วเรียกเครื่องมือที่ถูกต้อง
#                        (นาฬิกา/สี/เลขฐาน/วันที่/เปรียบเทียบ/สมการ/สายโซ่/อ่านเลข/ค้นหาเลข)
#  16. matrix_det / parse_matrix   ดีเทอร์มิแนนต์ (det) เมทริกซ์จัตุรัสใด ๆ ขนาด n×n
#                        อัลกอริทึม Bareiss fraction-free — เมทริกซ์จำนวนเต็มได้ผล
#                        exact เป๊ะ (ไม่คลาดเคลื่อนทศนิยม) ใช้แค่ + - × ระดับสเกลาร์
#                        ไม่มีการคูณเมทริกซ์และไม่ใช้ไลบรารีเมทริกซ์ใด ๆ
#  17. NumberVision      มองตัวเลขระยะใกล้และไกล — อ่านโจทย์เลขสั้นจนถึงยาวมาก
#                        (หลักพัน-หมื่น) แบ่งหน้าต่างสรุป ใกล้/ไกล/สายตารวม/แนวโน้ม
#                        + เขียนภาษาเลขสั้นจนถึงยาว ต่อ pattern จาก seed ด้วย
#                        SmartPredictor แต่มีเพดานโทเคน (max_write เทียบ
#                        max_tokens ของ LLM) กันเขียนยาวไม่รู้จบ
#  18. [รวมไฟล์] สมอง NumBrain ทั้งชุด (เดิมอยู่ใน numllm.py) ย้ายเข้าเป็น
#                        ส่วนที่ 7 ของไฟล์นี้ — pylator.py ไฟล์เดียวจบทั้ง
#                        เครื่องคิดเลขและสมอง ไฟล์ข้อมูล (brain.db,
#                        book.json ฯลฯ) ยังอ่านจากโฟลเดอร์เดียวกันเหมือนเดิม

import re
import math
import copy
import ast
import json
import os
import struct
import time
import sqlite3
import base64
from decimal import Decimal, getcontext
from collections import Counter

getcontext().prec = 28


# =====================================================================
# ส่วนที่ 1 & 2: โครงสร้างข้อมูลหลัก 3 มิติ & ระบบ Autograd
# =====================================================================
class Node:
    """หน่วยเก็บตัวเลขที่จดจำประวัติการคำนวณได้ (หัวใจของ Autograd)

    แก้ไขจากเวอร์ชันก่อน:
    - __pow__ ตรวจจับผลลัพธ์จำนวนเชิงซ้อน (ฐานลบ + เลขชี้กำลังทศนิยม) แล้วแจ้งเตือนชัดเจน
    - 0 ** เลขชี้กำลังลบ คืน inf แทนการ crash
    - backward() รีเซ็ตค่า grad ทุก node ในกราฟก่อนคำนวณ
      (เรียกซ้ำกี่ครั้งก็ได้ผลลัพธ์เดิม ไม่สะสมซ้ำเป็นสองเท่า)
    - เพิ่ม zero_grad() ไว้รีเซ็ตค่าเองเมื่อต้องการ
    """

    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "รองรับเลขชี้กำลังที่เป็นตัวเลขเท่านั้น"
        try:
            val = self.data ** other
        except ZeroDivisionError:
            val = float('inf')  # กรณี 0 ** เลขชี้กำลังลบ
        if isinstance(val, complex):
            raise ValueError(
                f"ยกกำลังฐานลบ ({self.data}) ด้วยเลขชี้กำลังทศนิยม ({other}) "
                "ผลลัพธ์เป็นจำนวนเชิงซ้อน ซึ่งระบบไม่รองรับ")
        out = Node(val, (self,), f'**{other}')
        def _backward():
            base = self.data if self.data != 0 else 1e-12
            self.grad += (other * (base ** (other - 1))) * out.grad
        out._backward = _backward
        return out

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * (other ** -1)
    def __radd__(self, other): return self + other
    def __rsub__(self, other): return Node(other) - self
    def __rmul__(self, other): return self * other
    def __rtruediv__(self, other): return Node(other) / self

    def zero_grad(self):
        """รีเซ็ตค่า gradient ของ node นี้เป็น 0"""
        self.grad = 0.0

    def backward(self):
        """คำนวณ gradient ย้อนกลับทั้งเส้นทางการคำนวณ
        หมายเหตุ: จะรีเซ็ตค่า grad ของทุก node ในกราฟนี้เป็น 0 ก่อนคำนวณทุกครั้ง
        เพื่อไม่ให้ค่าสะสมซ้ำซ้อนเวลาเรียก backward หลาย ๆ ครั้ง"""
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        for v in topo:
            v.grad = 0.0
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    def __repr__(self):
        return f"Node(val={self.data:.4f}, grad={self.grad:.4f})"


class Tensor3D:
    """ระบบจัดการข้อมูลและตารางตัวเลข 3 มิติ (Batch x Row x Col) บน CPU

    หมายเหตุ: ตัวดำเนินการคณิตศาสตร์เป็นแบบ element-wise (คำนวณทีละช่อง)
    และ scalar ทีละค่าเท่านั้น ไม่มีการคูณเมทริกซ์ (matmul)
    ตามแนวคิด "AI ตัวเลข" ของไลบรารีนี้
    """

    def __init__(self, data):
        self.data = data

    @classmethod
    def zeros(cls, depth, rows, cols):
        return cls([[[0.0 for _ in range(cols)] for _ in range(rows)] for _ in range(depth)])

    def shape(self):
        d = len(self.data)
        r = len(self.data[0]) if d > 0 else 0
        c = len(self.data[0][0]) if r > 0 else 0
        return (d, r, c)

    def __getitem__(self, idx):
        """ตัดข้อมูล เช่น t[0] ได้ batch แรก, t[0][1] ได้แถวที่ 1 ของ batch แรก"""
        return self.data[idx]

    def _elementwise(self, other, op):
        if isinstance(other, Tensor3D):
            if self.shape() != other.shape():
                raise ValueError("ขนาดข้อมูล 2 ก้อนต้องเท่ากันจึงคำนวณทับกันได้")
            res = [[[op(a, b) for a, b in zip(r1, r2)] for r1, r2 in zip(m1, m2)]
                   for m1, m2 in zip(self.data, other.data)]
        else:
            res = [[[op(v, other) for v in row] for row in mat] for mat in self.data]
        return Tensor3D(res)

    def __add__(self, other): return self._elementwise(other, lambda a, b: a + b)
    def __sub__(self, other): return self._elementwise(other, lambda a, b: a - b)
    def __mul__(self, other): return self._elementwise(other, lambda a, b: a * b)
    def __truediv__(self, other):
        return self._elementwise(other, lambda a, b: a / b if b != 0 else float('inf'))
    def __pow__(self, other): return self._elementwise(other, lambda a, b: a ** b)
    def __neg__(self):
        return Tensor3D([[[-v for v in row] for row in mat] for mat in self.data])
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __rsub__(self, other): return self._elementwise(other, lambda a, b: b - a)
    def __rtruediv__(self, other):
        return self._elementwise(other, lambda a, b: b / a if a != 0 else float('inf'))

    def transpose(self):
        """สลับแถวกับคอลัมน์ (depth, rows, cols) -> (depth, cols, rows)"""
        d, r, c = self.shape()
        res = [[[self.data[i][j][k] for j in range(r)] for k in range(c)] for i in range(d)]
        return Tensor3D(res)

    def flatten(self):
        """รวมข้อมูลทั้งหมดเป็นลิสต์เรียงเดียว"""
        return [v for mat in self.data for row in mat for v in row]

    def apply(self, func):
        d, r, c = self.shape()
        res = [[[func(self.data[i][j][k]) for k in range(c)] for j in range(r)] for i in range(d)]
        return Tensor3D(res)

    def mean(self):
        d, r, c = self.shape()
        total_cells = d * r * c
        if total_cells == 0:
            return 0.0
        total = sum(self.data[i][j][k] for i in range(d) for j in range(r) for k in range(c))
        return total / total_cells


# =====================================================================
# ส่วนที่ 3: เครื่องคิดเลขความแม่นยำสูง & ตรรกะ & เลขฐาน & เวลา & พิกัด
# =====================================================================
def _safe_eval_expr(expr):
    """คำนวณนิพจน์คณิตศาสตร์อย่างปลอดภัย (ไม่ใช้ eval ตรง ๆ)
    อนุญาตเฉพาะ ตัวเลข + - * / ** % // ( ) เท่านั้น พอ ๆ กันโค้ดอื่นแฝงมา"""
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            op = node.op
            if isinstance(op, ast.Add): return left + right
            if isinstance(op, ast.Sub): return left - right
            if isinstance(op, ast.Mult): return left * right
            if isinstance(op, ast.Div):
                if right == 0:
                    if left > 0: return float('inf')
                    if left < 0: return float('-inf')
                    return float('nan')
                return left / right
            if isinstance(op, ast.Pow): return left ** right
            if isinstance(op, ast.Mod):
                return float('nan') if right == 0 else left % right
            if isinstance(op, ast.FloorDiv):
                return float('nan') if right == 0 else left // right
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd): return +val
            if isinstance(node.op, ast.USub): return -val
        raise ValueError("นิพจน์ไม่รองรับ")
    return _eval(ast.parse(expr, mode='eval'))


class PrecisionCalc:
    """คำนวณทศนิยมแม่นยำสูง เปรียบเทียบ คิดเลขในโจทย์ เลขฐาน เวลา และพิกัดความหมาย"""

    @staticmethod
    def exact_math(a, b, op):
        """คำนวณด้วย Decimal กันความคลาดเคลื่อนของจุดทศนิยม
        (หารด้วยศูนย์ไม่ crash: คืน inf / -inf / nan ตามเครื่องหมาย)"""
        da, db = Decimal(str(a)), Decimal(str(b))
        if op == '+': res = da + db
        elif op == '-': res = da - db
        elif op == '*': res = da * db
        elif op == '/':
            if db == 0:
                if da == 0: return float('nan')
                return float('inf') if da > 0 else float('-inf')
            res = da / db
        elif op == '**':
            try:
                res = da ** db
            except Exception:
                raise ValueError(
                    f"เลขชี้กำลัง '{op}' กับค่า {a}, {b} ไม่รองรับ "
                    "(เช่น ฐานลบกับเลขชี้กำลังทศนิยม)")
        else:
            raise ValueError(f"ไม่รองรับตัวดำเนินการ: {op}")
        return float(res)

    @staticmethod
    def compare(a, b):
        """เปรียบเทียบเลขน้อยกว่า มากกว่า เท่ากัน"""
        if a < b: return "น้อยกว่า (<)"
        if a > b: return "มากกว่า (>)"
        return "เท่ากัน (=)"

    @staticmethod
    def solve_text_problem(text):
        """คิดเลขในโจทย์ข้อความ (ปลอดภัย: ไม่ใช้ eval ตรง ๆ)
        เช่น "5 + 10 = ?" -> 15, "x -> 3 * 4" -> 12"""
        if '->' in text:
            text = text.split('->')[-1]
        elif '=' in text:
            text = text.split('=')[-1]

        expr = re.sub(r'[^0-9+\-*/().%]', '', text)
        if not expr: return None

        expr = re.sub(r'(\d)\(', r'\1*(', expr)
        expr = re.sub(r'\)(\d)', r')*\1', expr)

        try:
            result = _safe_eval_expr(expr)
        except (SyntaxError, ValueError, ZeroDivisionError):
            return None
        if isinstance(result, complex):
            return None
        return result

    @staticmethod
    def convert_base(val, from_base=10, to_base=2, precision=10):
        """แปลงเลขฐาน (รองรับฐาน 2-36, จำนวนเต็ม + ทศนิยม + เลขลบ)
        เช่น convert_base("10.5", 10, 2) -> "1010.1"
             convert_base(255, 10, 16)  -> "FF"
             convert_base("777", 8, 10) -> "511"
        """
        if not (2 <= from_base <= 36 and 2 <= to_base <= 36):
            raise ValueError("ฐานต้องอยู่ระหว่าง 2 ถึง 36")
        s = str(val).strip().replace(" ", "")
        neg = s.startswith('-')
        if neg: s = s[1:]
        int_part, _, frac_part = s.partition('.')

        # แปลงค่าเข้าเป็นเลขฐานสิบก่อน
        num = float(int(int_part, from_base)) if int_part else 0.0
        if frac_part:
            num += sum(int(ch, from_base) * (from_base ** -(i + 1))
                       for i, ch in enumerate(frac_part))
        if neg: num = -num

        # แปลงจากฐานสิบออกไปยังฐานปลายทาง
        digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        neg_out = num < 0
        num = abs(num)
        ip, fp = int(num), num - int(num)
        if ip == 0:
            out_int = "0"
        else:
            stack = []
            while ip > 0:
                stack.append(digits[ip % to_base])
                ip //= to_base
            out_int = "".join(reversed(stack))
        out_frac = ""
        if fp > 0 and precision > 0:
            fs = []
            f = fp
            for _ in range(precision):
                f *= to_base
                d = int(f)
                fs.append(digits[d])
                f -= d
                if f <= 1e-12: break
            out_frac = "." + "".join(fs)
        return ("-" if neg_out else "") + out_int + out_frac

    @staticmethod
    def parse_clock(time_str):
        """อ่านเลขนาฬิกา (รองรับทั้ง HH:MM และ HH:MM:SS)
        พร้อมคำนวณมุมระหว่างเข็มสั้นกับเข็มยาว"""
        parts = [int(p) for p in time_str.strip().split(':')]
        if len(parts) == 1:
            h, m, s = parts[0], 0, 0
        elif len(parts) == 2:
            h, m, s = parts[0], parts[1], 0
        elif len(parts) == 3:
            h, m, s = parts
        else:
            raise ValueError(f"รูปแบบเวลาไม่ถูกต้อง: {time_str}")
        if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
            raise ValueError(f"ค่าเวลาไม่ถูกต้อง: {time_str}")

        hour_angle = 30 * (h % 12) + 0.5 * m + s / 120.0   # เข็มสั้น
        minute_angle = 6 * m + 0.1 * s                      # เข็มยาว
        angle = abs(hour_angle - minute_angle)
        return {"hours": h, "minutes": m, "seconds": s,
                "total_minutes": h * 60 + m,
                "total_seconds": h * 3600 + m * 60 + s,
                "angle": round(min(angle, 360 - angle), 4)}

    @staticmethod
    def semantic_coord(vec_a, vec_b):
        """คำนวณพิกัดความหมาย: ระยะห่าง (Distance) และความใกล้เคียงเชิงความหมาย (0.0 - 1.0)
        (ใช้การคูณสเกลาร์รวมกัน ไม่ใช่การคูณเมทริกซ์)"""
        assert len(vec_a) == len(vec_b), "พิกัดต้องมีจำนวนมิติเท่ากัน"
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec_a, vec_b)))
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        mag_a = math.sqrt(sum(a ** 2 for a in vec_a))
        mag_b = math.sqrt(sum(b ** 2 for b in vec_b))
        if mag_a == 0 and mag_b == 0:
            similarity = 1.0   # เวกเตอร์ศูนย์สองตัวเหมือนกันเป๊ะ
        elif (mag_a * mag_b) == 0:
            similarity = 0.0
        else:
            similarity = dot / (mag_a * mag_b)
        return {"distance": round(dist, 4), "similarity": round(similarity, 4)}


# =====================================================================
# ส่วนที่ 4: ระบบค้นหา คัดกรอง ต่อเรียง ก็อปปี้ ถอดรหัส และจัดระเบียบ
# =====================================================================
class PatternEngine:
    """ค้นหาตัวเลข/ไม่ใช่ตัวเลข หาตัวหาย หาความถี่ ต่อเรียง ก็อปปี้ ถอดรหัส และสารบัญ"""

    @staticmethod
    def extract_numbers(text, allow_negative=False):
        """ค้นหาตัวเลข (เลือกได้ว่าจะให้นับเครื่องหมาย - หน้าตัวอักษรเป็นเลขติดลบไหม)"""
        pattern = r'-?\d+\.?\d*' if allow_negative else r'\d+\.?\d*'
        return [float(x) if '.' in x else int(x) for x in re.findall(pattern, text)]

    @staticmethod
    def extract_non_numbers(text):
        return [x.strip() for x in re.findall(r'[^0-9\s]+', text) if x.strip()]

    @staticmethod
    def find_exact(seq, target):
        """ค้นหาตัวเลขตรงตัว คืนค่าตำแหน่ง (Index) ทั้งหมดที่พบ"""
        return [i for i, val in enumerate(seq) if val == target]

    @staticmethod
    def find_closest(seq, target, n=1):
        """ค้นหาตัวเลข n ตัวที่ใกล้เคียง target ที่สุด (เรียงจากใกล้ไปไกล)
        เหมาะกับการค้นหาเลขทศนิยมขนาดเล็ก (เช่น 0.010001) ในลำดับตัวเลข"""
        if not seq: return []
        return sorted(seq, key=lambda x: abs(x - target))[:n]

    @staticmethod
    def find_missing_in_range(seq):
        """ค้นหาตัวเลขที่หายไปจากช่วงลำดับ (เช่น [1, 2, 4, 6] -> [3, 5])
        รองรับทั้งจำนวนเต็มและทศนิยม
        (ทศนิยมจะใช้ step ที่เล็กที่สุดที่พบในลำดับเป็นหลัก เช่น [1.0, 2.0, 4.0] -> [3.0])"""
        if not seq: return []
        if all(isinstance(x, int) for x in seq):
            full_set = set(range(min(seq), max(seq) + 1))
            return sorted(list(full_set - set(seq)))
        vals = sorted(set(float(x) for x in seq))
        if len(vals) < 2: return []
        steps = [round(vals[i + 1] - vals[i], 10) for i in range(len(vals) - 1)]
        step = min(steps)
        if step <= 0: return []
        missing = []
        curr = vals[0]
        end = vals[-1] + step / 2
        while curr < end:
            if not any(abs(curr - v) < step / 2 for v in vals):
                missing.append(round(curr, 10))
            curr = round(curr + step, 10)
        return missing

    @staticmethod
    def concat_numbers(*lists):
        """การต่อเรียงชุดตัวเลขหลายก้อนเข้าด้วยกัน"""
        res = []
        for lst in lists:
            res.extend(lst)
        return res

    @staticmethod
    def copy_numbers(data):
        """ก็อปปี้เลขแบบแยกขาดจากต้นฉบับ (Deep Copy)"""
        return copy.deepcopy(data)

    @staticmethod
    def frequency(seq):
        """อ่านตัวเลขความถี่"""
        return dict(Counter(seq))

    @staticmethod
    def count_sequence(start, end, step=1):
        """นับเลขเดินหน้า / นับเลขถอยหลัง (กำหนดทิศอัตโนมัติถ้าสวนกัน)"""
        if start > end and step > 0: step = -step
        res = []
        curr = start
        while (step > 0 and curr <= end) or (step < 0 and curr >= end):
            res.append(curr)
            curr += step
        return res

    @staticmethod
    def format_index(items, prefix="บทที่"):
        """จัดระเบียบตัวเลขสารบัญ เช่น ติดลำดับหน้าก่อนหลังให้รายการ"""
        return [f"{prefix} {i+1}: {item}" for i, item in enumerate(items)]

    @staticmethod
    def encode_decode(data, cipher_map, mode="encode"):
        """เข้ารหัสและถอดรหัสเลขตามตารางรหัสที่กำหนด"""
        if mode == "encode":
            return [cipher_map.get(ch, -1) for ch in data]
        rev_map = {v: k for k, v in cipher_map.items()}
        return "".join(rev_map.get(num, "?") for num in data)


# =====================================================================
# ส่วนที่ 5: สมองกลเรียนรู้รูปแบบ เดาเลขถัดไป และซ่อมแซมเลขที่ผิด/หาย
# (ทำหน้าที่เสมือน torch.optim: อัปเดตค่าตัวเลขทีละสเกลาร์ ไม่ใช่คูณเมทริกซ์)
# =====================================================================
def _median(vals):
    """มัธยฐาน (ค่ากลาง) ของลิสต์ตัวเลข — ใช้กับทุกการคำนวณแบบทนทานในไลบรารี"""
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2


class SmartPredictor:
    """ใช้ Autograd เรียนรู้ความสัมพันธ์ของตัวเลขเพื่อเดาและซ่อมแซมข้อมูล
    ใช้ได้กับทั้งตัวเลขขนาดใหญ่ (เช่น 2, 4, 6, 8) และเลขทศนิยมขนาดเล็ก (เช่น 0.010001)

    ขั้นตอนการฝึก (degree=1):
      1. หาเส้นตรงทนทานด้วย Theil-Sen (ค่ามัธยฐานของความชันทุกคู่จุด)
         เป็นสถิติล้วน ๆ ที่ค่าผิดปกติ 1-2 ตัวดึงเบี้ยวไม่ได้
      2. แยกจุดที่ผิดปกติออกจากการฝึก (จากค่าคลาดเคลื่อนเทียบเส้นทนทาน)
      3. ขัดเกลาค่าต่อด้วย Autograd (MSE) เฉพาะกับจุดปกติ

    แก้ไขจากเวอร์ชันก่อน:
    - loss เป็น MSE จริง (diff**2) แทน sqrt(diff**2) แบบเดิมซึ่งเรียนรู้ช้า
    - ย่อส่วนข้อมูล (normalize) ทั้งแกน x และ y ก่อนฝึก
      ทำให้ฝึกกับเลขทศนิยมขนาดเล็ก (เช่น 0.010001) ได้เร็วและเสถียร
    - ทนทานต่อค่าผิดปกติ (outlier) ผ่าน Theil-Sen + คัดจุดแปลกปลอมก่อนฝึก
      (แบบเดิมค่า 100 ปนอยู่ใน [2,4,6,None,10,100] จะดึงเส้นทำนาจเบี้ยวทั้งเส้น)
    - รองรับ degree > 1 สำหรับรูปแบบโค้ง (กำลังสอง สาม)
    - ป้องกันการหารศูนย์เมื่อข้อมูลเป็น None ทั้งหมด
    """

    def __init__(self, lr=0.05, degree=1):
        if degree < 1:
            raise ValueError("degree ต้องมากกว่าหรือเท่ากับ 1")
        self.degree = degree
        # params[0] = b (ค่าคงที่), params[1] = สัมประสิทธิ์เชิงเส้น,
        # params[2] = สัมประสิทธิ์กำลังสอง, ... (ตาม degree)
        self.params = [Node(0.0) for _ in range(degree + 1)]  # เริ่มที่ 0 ไม่สุ่ม
        self.lr = lr
        self._x_scale = 1
        self._y_mean = 0.0
        self._y_std = 1.0
        self._outliers = []     # จุดที่ถูกคัดออกระหว่างฝึก

    def _predict_node(self, xn):
        """y = b + w1*x + w2*x^2 + ... (คำนวณในระบบ Node เพื่อให้มี autograd)"""
        y = self.params[0]
        x = Node(xn)
        for power in range(1, self.degree + 1):
            y = y + self.params[power] * (x ** power)
        return y

    def _prepare_scales(self, valid):
        """ย่อส่วนข้อมูลให้อยู่ช่วงกลาง ๆ ก่อนฝึก (ทำให้เรียนรู้เร็วและเสถียร
        ทั้งเลขใหญ่และเลขทศนิยมเล็ก ๆ) แล้วขยายกลับตอนทำนาย"""
        self._x_scale = max(max(i for i, _ in valid), 1)
        ys = [float(v) for _, v in valid]
        self._y_mean = sum(ys) / len(ys)
        var = sum((y - self._y_mean) ** 2 for y in ys) / len(ys)
        self._y_std = var ** 0.5 or 1.0

    def _fit_epochs(self, pairs, epochs):
        """ฝึกด้วย Autograd: MSE + ปรับค่าทีละสเกลาร์ (แบบ SGD ไม่ใช่คูณเมทริกซ์)"""
        n = len(pairs)
        if n == 0:
            return
        for _ in range(epochs):
            total_loss = Node(0.0)
            for idx, val in pairs:
                xn = idx / self._x_scale
                yn = (val - self._y_mean) / self._y_std
                y_pred = self._predict_node(xn)
                diff = y_pred - Node(yn)
                total_loss = total_loss + diff ** 2      # MSE
            total_loss.backward()    # รีเซ็ตและคำนวณ gradient ใหม่ทุกรอบในตัว
            for p in self.params:
                p.data -= self.lr * (p.grad / n)

    @staticmethod
    def _theil_sen_line(points):
        """เส้นตรงทนทาน (Theil-Sen): ความชัน = มัธยฐานของความชันทุกคู่จุด
        คืน (ความชัน m, ค่าตัดแกน c) ของเส้น y = m*x + c"""
        slopes = []
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                (x1, y1), (x2, y2) = points[i], points[j]
                if x2 != x1:
                    slopes.append((y2 - y1) / (x2 - x1))
        if not slopes:
            return 0.0, (points[0][1] if points else 0.0)
        m = _median(slopes)
        c = _median([y - m * x for x, y in points])
        return m, c

    def _set_line(self, m, c):
        """วางค่าเริ่มต้นจากเส้นตรง y = m*x + c ลงในระบบพิกัดย่อส่วน"""
        self.params[0].data = (c - self._y_mean) / self._y_std
        self.params[1].data = (m * self._x_scale) / self._y_std

    def _split_outliers(self, valid, m, c):
        """แยกจุดปกติ/จุดผิดปกติ โดยเทียบกับเส้นทนทาน (Theil-Sen)
        เกณฑ์: คลาดเคลื่อนเกิน 3.5 เท่าของมัธยฐาน หรือ 10% ของพิสัยค่า
        ถ้าจุดผิดปกติเกิน 30% ของทั้งหมด จะไม่คัดออก (แสดงว่าเป็นรูปแบบที่โค้ง
        ควรลองใช้ degree สูงขึ้นแทน)"""
        res = [abs(y - (m * x + c)) for x, y in valid]
        med_res = _median(res)
        ys = [y for _, y in valid]
        spread = (max(ys) - min(ys)) if ys else 0.0
        threshold = max(med_res * 3.5, spread * 0.1, 1e-9)
        flagged = [k for k, r in enumerate(res) if r > threshold]
        if len(flagged) > len(valid) * 0.3:
            return valid, []
        flagged_set = set(flagged)
        inliers = [p for k, p in enumerate(valid) if k not in flagged_set]
        outliers = [p for k, p in enumerate(valid) if k in flagged_set]
        return inliers, outliers

    def train_pattern(self, seq, epochs=2500):
        """ฝึกรูปแบบจากลำดับตัวเลข (ค่า None คือตัวที่หายไป จะข้ามตอนฝึก)
        เช่น [2, 4, 6, None, 10] หรือ [0.010001, 0.010002, None, 0.010004]
        คืน self เพื่อโยงต่อ (chain) ได้ เช่น SmartPredictor().train_pattern(seq).predict_at(5)"""
        valid = [(i, float(v)) for i, v in enumerate(seq) if v is not None]
        if not valid:
            raise ValueError("ไม่มีข้อมูลที่ใช้ฝึกได้เลย (ทุกค่าเป็น None)")
        self._prepare_scales(valid)
        if self.degree == 1:
            # ขั้น 1: เส้นตรงทนทาน (Theil-Sen) แล้วแยกจุดผิดปกติออก
            m, c = self._theil_sen_line(valid)
            self._set_line(m, c)
            inliers, self._outliers = self._split_outliers(valid, m, c)
        else:
            inliers, self._outliers = valid, []
        # ขั้น 2: ขัดเกลาต่อด้วย Autograd กับเฉพาะจุดปกติ
        self._fit_epochs(inliers, epochs)
        return self

    def predict_at(self, index):
        """ทำนายค่าที่ตำแหน่ง index
        (คืนค่า float ดิบ ไม่ปัด เพื่อรักษาความละเอียดของเลขทศนิยมเล็ก เช่น 0.010003)"""
        xn = index / (self._x_scale or 1)
        y = self._predict_node(xn)
        return y.data * self._y_std + self._y_mean

    @staticmethod
    def _fmt(v):
        """แสดงค่าตัวเลขให้อ่านง่าย (ค่าเล็ก จะโชว์ 6 ตำแหน่งทศนิยม)"""
        if v is None: return "None"
        if abs(v) >= 1: return f"{v:.4f}"
        return f"{v:.6f}"

    def repair_and_predict_next(self, seq, tolerance=None):
        """ซ่อมแซมเลขที่หาย (None) และเลขที่ผิดปกติ แล้วเดาค่าถัดไป
        tolerance = เกณฑ์ตัดสินว่าผิดปกติ
        (ถ้าไม่ระบุ ระบบจะคำนวณให้อัตโนมัติจากค่าความคลาดเคลื่อนของข้อมูลจริง
        รวมกับ 10% ของพิสัยค่า ทำให้ใช้ได้ทั้งเลขใหญ่และเลขทศนิยมเล็ก ๆ)"""
        self.train_pattern(seq)
        valid = [(i, v) for i, v in enumerate(seq) if v is not None]
        if tolerance is None:
            residuals = sorted(abs(float(v) - self.predict_at(i)) for i, v in valid)
            med_res = residuals[len(residuals) // 2] if residuals else 0.0
            spread = (max(float(v) for _, v in valid) - min(float(v) for _, v in valid)) if valid else 0.0
            tolerance = max(med_res * 3, spread * 0.1, 1e-9)
        repaired, anomalies = [], []
        for idx, val in enumerate(seq):
            expected = self.predict_at(idx)
            if val is None:
                repaired.append(expected)
                anomalies.append((idx, "หายไป (None)", f"เติมค่า -> {self._fmt(expected)}"))
            elif abs(float(val) - expected) > tolerance:
                repaired.append(expected)
                anomalies.append((idx, f"ผิดปกติ ({self._fmt(float(val))})",
                                  f"แก้เป็น -> {self._fmt(expected)}"))
            else:
                repaired.append(val)
        next_val = self.predict_at(len(seq))
        return {"repaired_sequence": repaired,
                "anomalies_found": anomalies,
                "predicted_next": next_val,
                "tolerance_used": tolerance}


# =====================================================================
# ส่วนที่ 6 (เพิ่มใหม่): เครื่องมืออ่านค่าตัวเลข + ระบบออโต้คำนวณ
#   6.1  read_number_thai              อ่านตัวเลขเป็นคำอ่านภาษาไทย
#   6.2  parse_date                    อ่านเลขวัน เดือน ปี (ค.ศ./พ.ศ.)
#   6.3  rgb_color                     คำนวณเลขสี RGB
#   6.4  read_chain / calc_chain       อ่านและคำนวณเลขสายโซ่
#   6.5  guess_missing / guess_wrong / most_likely_value
#                                    เดาเลขหาย เดาเลขที่ผิด ค่าที่น่าจะถูกต้อง
#   6.6  AutoCalc / auto_calculate     ออโต้คำนวณ (จำแนกโจทย์ให้เอง)
# =====================================================================

_THAI_DIGIT_MAP = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def _normalize_digits(text):
    """แปลงเลขไทย ๑ ๒ ๓ เป็น 1 2 3 (ข้อความไม่มีเลขไทยก็คืนค่าเดิม)"""
    return str(text).translate(_THAI_DIGIT_MAP)


# ---------- 6.1 อ่านตัวเลขเป็นคำอ่านภาษาไทย ----------
_DIGIT_WORD = ["", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
_PLACE_WORD = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน"]


def _read_thai_chunk(s, has_prefix):
    """อ่านเลขกลุ่มละไม่เกิน 6 หลัก (หน่วยถึงแสน) เป็นคำอ่านไทย
    has_prefix = มีกลุ่มที่สูงกว่าหรือคำ 'ล้าน' นำหน้า (ทำให้หลักหน่วย 1 อ่านว่า 'เอ็ด')"""
    s = s.zfill(6)
    parts = []
    seen_nonzero = False
    for pos in range(5, -1, -1):                 # อ่านจากหลักแสนลงมาถึงหลักหน่วย
        d = int(s[5 - pos])
        if d == 0:
            continue
        word = _DIGIT_WORD[d]
        if pos == 0 and d == 1 and (seen_nonzero or has_prefix):
            word = "เอ็ด"                        # หนึ่งท้ายสายอ่านว่า เอ็ด (เช่น 101)
        elif pos == 1 and d == 1:
            word = ""                            # สิบ ไม่เอ่ยคำว่า หนึ่ง
        elif pos == 1 and d == 2:
            word = "ยี่"                         # ยี่สิบ
        parts.append(word + _PLACE_WORD[pos])
        seen_nonzero = True
    return "".join(parts)


def read_number_thai(num):
    """อ่านตัวเลขเป็นคำอ่านภาษาไทย (จำนวนเต็ม ทศนิยม เลขลบ และเลขไทย ๑-๙)
    เช่น read_number_thai(1234)      -> 'หนึ่งพันสองร้อยสามสิบสี่'
         read_number_thai("21.5")    -> 'ยี่สิบเอ็ดจุดห้า'
         read_number_thai("๑๐๐๐๐๐๑") -> 'หนึ่งล้านเอ็ด'
         read_number_thai(-0.25)     -> 'ลบศูนย์จุดสองห้า'
    (เลขที่ใหญ่กว่า 15-16 หลัก ความละเอียดของ float จะถดถอย แนะนำส่งเป็นสตริง)"""
    if isinstance(num, str):
        s = _normalize_digits(num).strip()
    else:
        s = str(num)
        if "e" in s.lower():                     # เลขวิทยาศาสตร์ แปลงเป็นทศนิยมก่อน
            s = f"{float(num):.10f}".rstrip("0").rstrip(".")
        if s.endswith(".0"):                     # float จำนวนเต็ม ตัด .0 ทิ้ง
            s = s[:-2]
    negative = s.startswith("-")
    if negative:
        s = s[1:]
    int_part, _, frac_part = s.partition(".")
    int_part = int_part.lstrip("0")
    if not int_part:
        words = ["ศูนย์"]
    else:
        groups = []
        tmp = int_part
        while tmp:                               # แบ่งกลุ่มละ 6 หลัก: หน่วย..แสน / ล้าน / ล้านล้าน
            groups.append(tmp[-6:])
            tmp = tmp[:-6]
        words = []
        for gi in range(len(groups) - 1, -1, -1):
            chunk = _read_thai_chunk(groups[gi], has_prefix=(gi != len(groups) - 1))
            if chunk:
                words.append(chunk + "ล้าน" * gi)
    text = "".join(words)
    if frac_part:
        text += "จุด" + "".join("ศูนย์" if c == "0" else _DIGIT_WORD[int(c)]
                                for c in frac_part if c.isdigit())
    return ("ลบ" if negative else "") + text


# ---------- 6.2 อ่านเลขวัน เดือน ปี ----------
_MONTH_TH = {1: "มกราคม", 2: "กุมภาพันธ์", 3: "มีนาคม", 4: "เมษายน",
             5: "พฤษภาคม", 6: "มิถุนายน", 7: "กรกฎาคม", 8: "สิงหาคม",
             9: "กันยายน", 10: "ตุลาคม", 11: "พฤศจิกายน", 12: "ธันวาคม"}
_MONTH_LOOKUP = {
    "มกราคม": 1, "กุมภาพันธ์": 2, "มีนาคม": 3, "เมษายน": 4, "พฤษภาคม": 5,
    "มิถุนายน": 6, "กรกฎาคม": 7, "สิงหาคม": 8, "กันยายน": 9, "ตุลาคม": 10,
    "พฤศจิกายน": 11, "ธันวาคม": 12,
    "มกรา": 1, "กุมภา": 2, "มีนา": 3, "เมษา": 4, "พฤษภา": 5, "มิถุนา": 6,
    "กรกฎ": 7, "สิงหา": 8, "กันยา": 9, "ตุลา": 10, "พฤศจิกา": 11, "ธันวา": 12,
    "ม.ค.": 1, "ก.พ.": 2, "มี.ค.": 3, "เม.ย.": 4, "พ.ค.": 5, "มิ.ย.": 6,
    "ก.ค.": 7, "ส.ค.": 8, "ก.ย.": 9, "ต.ค.": 10, "พ.ย.": 11, "ธ.ค.": 12,
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
for _k in list(_MONTH_LOOKUP):                   # เพิ่มรูปย่อที่ตัดจุดออก (ม.ค. -> มค)
    _MONTH_LOOKUP.setdefault(_k.replace(".", ""), _MONTH_LOOKUP[_k])
_DAY_TH = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]
_DAYS_IN_MONTH = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def is_leap_year(year):
    """ตรวจปีอธิกสุรทิน (ค.ศ. หาร 4 ลงตัว ยกเว้นหาร 100 ลงตัวแต่ไม่หาร 400 ลงตัว)
    คำนวณเองทั้งหมดตามกฎเกรกอเรียน ไม่พึ่งไลบรารีภายนอก"""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(month, year):
    """จำนวนวันของเดือน (รู้เรื่องกุมภาพันธ์ปีอธิกสุรทิน = 29 วัน)"""
    if not 1 <= month <= 12:
        raise ValueError(f"เดือน {month} ไม่ถูกต้อง (ต้องอยู่ระหว่าง 1-12)")
    if month == 2 and is_leap_year(year):
        return 29
    return _DAYS_IN_MONTH[month]


def day_of_week(year, month, day):
    """วันในสัปดาห์ (คืนชื่อวันภาษาไทย) นับวันสะสมจากจุดอ้างอิง จันทร์ 1 ม.ค. 1900
    เช่น day_of_week(2026, 12, 9) -> 'พุธ'"""
    total = (year - 1900) * 365
    total += sum(1 for y in range(1900, year) if is_leap_year(y))
    total += sum(days_in_month(m, year) for m in range(1, month))
    total += day - 1
    return _DAY_TH[total % 7]


def _resolve_year(raw_year):
    """แปลงปีดิบเป็น (ค.ศ., พ.ศ., รูปแบบที่ตีความได้)
    กติกา: ปี 2 หลัก = ค.ศ. 20xx / ปี 4 หลักตั้งแต่ 2300 ขึ้นไป = พ.ศ."""
    y = int(raw_year)
    if y < 100:
        y += 2000
    if y >= 2300:
        return y - 543, y, "พ.ศ."
    return y, y + 543, "ค.ศ."


def _lookup_month(word):
    """แปลงคำเดือน (ไทย/อังกฤษ/ย่อ) เป็นเลขเดือน 1-12 (ไม่รู้จักคืน None)"""
    w = word.strip().lower()
    for candidate in (w, w.rstrip("."), w.replace(".", "")):
        if candidate in _MONTH_LOOKUP:
            return _MONTH_LOOKUP[candidate]
    return None


def _build_date(day, month, raw_year, fmt):
    """ประกอบวันที่จากส่วนย่อย พร้อมตรวจว่าเป็นวันจริงของปฏิทินหรือไม่"""
    year_ad, year_be, era = _resolve_year(raw_year)
    if not 1 <= month <= 12:
        raise ValueError(f"เดือน {month} ไม่ถูกต้อง (ต้องอยู่ระหว่าง 1-12)")
    max_day = days_in_month(month, year_ad)
    if not 1 <= day <= max_day:
        raise ValueError(
            f"วันที่ {day}/{month}/{year_ad} ไม่มีจริงในปฏิทิน (เดือนนี้มี {max_day} วัน)")
    return {"day": day, "month": month, "month_name": _MONTH_TH[month],
            "year": year_ad, "year_thai": year_be, "era": era, "format": fmt,
            "leap_year": is_leap_year(year_ad), "days_in_month": max_day,
            "day_of_week": day_of_week(year_ad, month, day)}


def parse_date(text):
    """อ่านเลขวัน เดือน ปี จากข้อความ รองรับทั้งตัวเลขและชื่อเดือน:
      '09/12/2569' '9-12-2026' '2026-12-09' '9.12.2026' (และเลขไทย ๐๙/๑๒/๒๕๖๙)
      '9 ธันวาคม 2569' 'ธันวาคม 9 2569' 'Dec 9, 2026' '9 ม.ค. 69'
    กติกาการตีความ:
      - เลข 3 ช่วงเรียงแบบไทย วัน/เดือน/ปี ถ้าเดือนเกิน 12 จะสลับเป็น เดือน/วัน/ปี
      - ปี 4 หลักตั้งแต่ 2300 ขึ้นไป = พ.ศ. (แปลงเป็น ค.ศ. ให้) / ปี 2 หลัก = ค.ศ. 20xx
      - ตรวจวันจริงของปฏิทินเสมอ (รวม 29 ก.พ. ปีอธิกสุรทิน) ผิดจะ raise ValueError
    คืน dict: วัน เดือน ปี ค.ศ./พ.ศ. ชื่อเดือน วันในสัปดาห์ ปีอธิกสุรทิน จำนวนวันของเดือน"""
    t = _normalize_digits(str(text))
    m = re.search(r"(?<![\d.])(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})(?![\d.])", t)
    if m:
        a, _sep, b, c = m.groups()
        if len(a) == 4:                          # 2026-12-09 (ปีนำหน้า แบบ ISO)
            return _build_date(int(c), int(b), a, "yyyy-mm-dd")
        day, month, raw_year = int(a), int(b), c
        fmt = "dd/mm/yyyy"
        if month > 12 and day <= 12:             # 5/13/2026 แบบอเมริกัน -> 13 พ.ค.
            day, month = month, day
            fmt = "mm/dd/yyyy"
        return _build_date(day, month, raw_year, fmt)
    m = re.search(r"(?<!\d)(\d{1,2})\s*([ก-๙A-Za-z\.]+)\s*,?\s*(\d{2,4})(?!\d)", t)
    if m:
        month = _lookup_month(m.group(2))
        if month:
            return _build_date(int(m.group(1)), month, m.group(3), "d เดือน ปี")
    m = re.search(r"([ก-๙A-Za-z\.]+)\s*(\d{1,2})\s*,?\s*(\d{4})(?!\d)", t)
    if m:
        month = _lookup_month(m.group(1))
        if month:
            return _build_date(int(m.group(2)), month, m.group(3), "เดือน d, ปี")
    raise ValueError(f"ไม่พบรูปแบบวันที่ที่รองรับใน: {text}")


# ---------- 6.3 คำนวณเลขสี RGB ----------
COLOR_TABLE = {                                  # ตารางสีอ้างอิง (เพิ่มชื่อสีเองได้)
    "แดง": "EF4444", "ส้ม": "F97316", "เหลือง": "EAB308", "เขียว": "22C55E",
    "น้ำเงิน": "3B82F6", "ม่วง": "8B5CF6", "ชมพู": "EC4899", "ขาว": "FFFFFF",
    "ดำ": "111827", "เทา": "6B7280", "น้ำตาล": "92400E", "เขียวอ่อน": "86EFAC",
}


def rgb_color(value):
    """คำนวณเลขสี RGB — รับ '#EF4444', 'EF4444', '#F44' (ย่อ 3 หลัก),
    'rgb(239, 68, 68)' หรือ (239, 68, 68)
    คืน: R G B, เลขฐานสิบหก, ความสว่าง (สูตร luma), ค่าเทา (ค่าเฉลี่ย R G B
    ผ่าน Tensor3D.mean() — คำนวณสเกลาร์ ไม่ใช่คูณเมทริกซ์), สีตรงข้าม (complement)
    และชื่อสีจาก COLOR_TABLE ที่ระยะพิกัด 3 มิติใกล้ที่สุด (semantic_coord)"""
    if isinstance(value, (tuple, list)):
        if len(value) != 3:
            raise ValueError("ต้องรับค่า R, G, B ครบ 3 ตัว")
        r, g, b = (int(v) for v in value)
    else:
        t = _normalize_digits(value).strip().lstrip("#").replace(" ", "")
        t = re.sub(r"rgb|[()]", "", t, flags=re.IGNORECASE)
        parts = re.split(r"[,;]+", t)
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            r, g, b = (int(p) for p in parts)
        elif re.fullmatch(r"[0-9A-Fa-f]{6}", t):
            r, g, b = int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)
        elif re.fullmatch(r"[0-9A-Fa-f]{3}", t):
            r, g, b = (int(t[0] * 2, 16), int(t[1] * 2, 16), int(t[2] * 2, 16))
        else:
            raise ValueError(f"รูปแบบสีไม่ถูกต้อง: {value}")
    if not all(0 <= v <= 255 for v in (r, g, b)):
        raise ValueError("ค่า R G B ต้องอยู่ระหว่าง 0-255")
    gray = round(Tensor3D([[[r, g, b]]]).mean())
    brightness = round((299 * r + 587 * g + 114 * b) / 1000, 1)
    best_name, best_dist = None, None
    for name, hx in COLOR_TABLE.items():
        ref = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        dist = PrecisionCalc.semantic_coord((r, g, b), ref)["distance"]
        if best_dist is None or dist < best_dist:
            best_name, best_dist = name, dist
    return {"red": r, "green": g, "blue": b,
            "hex": f"#{r:02X}{g:02X}{b:02X}",
            "brightness": brightness, "grayscale": gray,
            "light_or_dark": "สีสว่าง" if brightness >= 128 else "สีเข้ม",
            "complement": f"#{255 - r:02X}{255 - g:02X}{255 - b:02X}",
            "nearest_color": best_name, "nearest_distance": best_dist}


# ---------- 6.4 อ่านและคำนวณเลขสายโซ่ ----------
def read_chain(text):
    """อ่านตัวเลขสายโซ่จากข้อความ — แยกสมาชิกด้วย , หรือช่องว่าง
    เครื่องหมาย ?, x, _ แทนตำแหน่งที่หายไป (None) รองรับเลขไทยและเลขติดลบ
    เช่น read_chain('2, 4, 6, ?, 10')   -> [2, 4, 6, None, 10]
         read_chain('10 20 999 40')     -> [10, 20, 999, 40]
         read_chain('เดาถัดไป ๑ ๓ ๕')  -> [1, 3, 5]"""
    t = _normalize_digits(text)
    t = re.sub(r"[?=\s]+$", "", t.strip())       # ตัดเครื่องหมายคำถามท้ายประโยคทิ้ง
    seq = []
    for token in re.split(r"[,;\s]+", t):
        core = token.strip("?=,;")
        if not core:
            if token:
                seq.append(None)                 # โทเคนที่เป็น ? ล้วน = ตำแหน่งหาย
            continue
        if core in ("x", "X", "_"):
            seq.append(None)
            continue
        if re.fullmatch(r"-?\d+\.?\d*", core):
            seq.append(float(core) if "." in core else int(core))
    return seq


def calc_chain(seq):
    """คำนวณตัวเลขสายโซ่แบบครบวงจร — รวมเครื่องมือของไลบรารีทำงานพร้อมกัน:
      Tensor3D.mean()                        ค่าเฉลี่ย (สเกลาร์ ไม่ใช่เมทริกซ์)
      PatternEngine.frequency                อ่านตัวเลขความถี่
      PatternEngine.find_missing_in_range    หาเลขหายในช่วง (เช่น 1 2 4 -> 3)
      SmartPredictor.repair_and_predict_next ซ่อมเลขผิด + เดาเลขถัดไป
    รับได้ทั้งลิสต์ตัวเลขและข้อความ (ถ้าเป็นข้อความจะเรียก read_chain ให้เอง)
    คืน dict สรุปทุกด้าน ถ้าสายสั้นเกินกว่าจะฝึกเดา ส่วนเดาจะเป็น None"""
    if isinstance(seq, str):
        seq = read_chain(seq)
    if not seq:
        raise ValueError("ไม่พบตัวเลขสายโซ่ในข้อความ")
    known = [float(v) for v in seq if v is not None]
    tensor = Tensor3D([[known]])                 # 1 batch x 1 แถว x n คอลัมน์
    out = {"sequence": list(seq), "count": len(seq),
           "sum": sum(tensor.flatten()),
           "mean": tensor.mean(),
           "min": min(known) if known else None,
           "max": max(known) if known else None,
           "frequency": PatternEngine.frequency(known),
           "missing_positions": [i for i, v in enumerate(seq) if v is None]}
    # หาเลขหายแบบช่องว่างในช่วง (เฉพาะไม่มีป้าย ? และช่องว่างไม่มากเกินสมควร
    # กันเลขกระจายอย่าง 10 20 999 40 ถูกตีความว่ามีเลขหายเป็นร้อย ๆ ตัว)
    if len(known) >= 2 and not out["missing_positions"]:
        gaps = PatternEngine.find_missing_in_range(known)
        if gaps and len(gaps) <= len(known):
            out["missing_in_range"] = gaps
    try:
        repaired = SmartPredictor().repair_and_predict_next(seq)
        out["repaired_sequence"] = repaired["repaired_sequence"]
        out["anomalies"] = repaired["anomalies_found"]
        out["predicted_next"] = repaired["predicted_next"]
        out["tolerance"] = repaired["tolerance_used"]
    except ValueError:
        out["repaired_sequence"] = None          # ข้อมูลน้อยเกินไป ข้ามการเดา
    return out


# ---------- 6.5 เดาเลขหาย เดาเลขที่ผิด และค่าที่น่าจะถูกต้อง ----------
def guess_missing(seq):
    """เดาเลขหายไป — ครอบคลุม 2 กรณี:
      1. จุดที่ทำเครื่องหมาย ? (ค่า None)   เช่น [2, 4, None, 8] -> ตำแหน่ง 2 เป็น 6
      2. ช่องว่างในช่วงลำดับ (ไม่มีป้ายกำกับ) เช่น [1, 2, 4]       -> เติม 3
    คืนลิสต์ (ตำแหน่ง, ค่าที่เดา, ที่มาของการเดา)"""
    if isinstance(seq, str):
        seq = read_chain(seq)
    found = []
    if any(v is None for v in seq):
        repaired = SmartPredictor().repair_and_predict_next(seq)["repaired_sequence"]
        for i, v in enumerate(seq):
            if v is None:
                found.append({"position": i, "value": repaired[i],
                              "source": "จุดที่ทำเครื่องหมาย ?"})
    else:
        known = [v for v in seq if v is not None]
        if len(known) >= 2:
            gaps = PatternEngine.find_missing_in_range(known)
            if gaps and len(gaps) <= len(known):
                for miss in gaps:
                    position = sum(1 for v in known if v < miss)
                    found.append({"position": position, "value": miss,
                                  "source": "ช่องว่างในช่วงลำดับ"})
    return found


def guess_wrong(seq):
    """เดาเลขที่ผิด — ตรวจว่าจุดไหนเบี่ยงจากแนวโน้มมากเกินสมควร
    (อาศัยเส้นทนทาน Theil-Sen ที่ค่าแปลก ๆ 1-2 ตัวดึงเบี้ยวไม่ได้)
    เช่น [10, 20, 999, 40] -> ตำแหน่ง 2 ค่า 999 ผิด น่าจะเป็น 30
    คืนลิสต์ (ตำแหน่ง, ค่าที่ผิด, ค่าที่น่าจะถูกต้อง)"""
    if isinstance(seq, str):
        seq = read_chain(seq)
    repaired = SmartPredictor().repair_and_predict_next(seq)
    wrongs = []
    for idx, note, _fix in repaired["anomalies_found"]:
        if "ผิดปกติ" in note:
            wrongs.append({"position": idx, "wrong_value": seq[idx],
                           "should_be": repaired["repaired_sequence"][idx]})
    return wrongs


def most_likely_value(seq):
    """ตัวเลขน่าจะเป็นที่ถูกต้อง — พยากรณ์ค่าที่สมเหตุสมผลของ 'ทุกตำแหน่ง'
    พร้อมคะแนนความมั่นใจ 0.0-1.0 (ยิ่งอยู่ใกล้แนวโน้มยิ่งมั่นใจสูง)
    เกณฑ์คะแนน: ความเบี่ยง = 0 ได้ 1.0 / เบี่ยงเท่า tolerance ได้ 0.5 /
    เบี่ยงเกิน 2 เท่าของ tolerance ได้ 0.0
    เช่น [10, 20, 999, 40] จะบอกว่า 999 มั่นใจ 0.0 และค่าที่น่าจะถูกคือ 30"""
    if isinstance(seq, str):
        seq = read_chain(seq)
    if not any(v is not None for v in seq):
        raise ValueError("ไม่มีค่าที่รู้จักเลย (ทุกค่าเป็น None)")
    predictor = SmartPredictor()
    tolerance = predictor.repair_and_predict_next(seq)["tolerance_used"] or 1e-9
    rows = []
    for i, actual in enumerate(seq):
        expected = predictor.predict_at(i)
        if actual is None:
            rows.append({"position": i, "actual": None, "most_likely": expected,
                         "confidence": 0.0, "verdict": "หายไป"})
            continue
        deviation = abs(float(actual) - expected)
        confidence = round(max(0.0, 1.0 - deviation / (2 * tolerance)), 4)
        rows.append({"position": i, "actual": actual, "most_likely": expected,
                     "confidence": confidence,
                     "verdict": "ถูกต้อง" if confidence >= 0.5 else "น่าจะผิด"})
    return {"values": rows,
            "predicted_next": predictor.predict_at(len(seq)),
            "overall_confidence":
                round(sum(r["confidence"] for r in rows) / len(rows), 4)}


# ---------- 6.6 ดีเทอร์มิแนนต์ (det) — Python ล้วน ไม่ใช้ไลบรารีเมทริกซ์ ----------

def _num_list(s):
    """ดึงตัวเลขทุกตัว (รวมจำนวนลบ/ทศนิยม) จากสายอักขระ"""
    out = []
    for m in re.finditer(r'-?\d+(?:\.\d+)?', s):
        t = m.group(0)
        out.append(float(t) if '.' in t else int(t))
    return out


def _isqrt(n):
    """รากที่สองจำนวนเต็ม (ปัดลง) — เขียนเองกันปัญหาเวอร์ชันเก่าไม่มี math.isqrt"""
    x = int(n ** 0.5) if n > 0 else 0
    while x * x > n:
        x -= 1
    while (x + 1) * (x + 1) <= n:
        x += 1
    return x


def parse_matrix(text):
    """แยกเมทริกซ์จากข้อความ รองรับ 3 รูปแบบ:
      [[1,2],[3,4]]   วงเล็บเหลี่ยมซ้อน (แถวละชุด)
      [1, 2, 3, 4]    แถวเดียวแบน ๆ (n^2 ตัว → ประกอบเป็นตาราง n×n)
      1, 2, 3, 4      จำนวนเปล่า ๆ (n^2 ตัว → ประกอบเป็นตาราง n×n)
    คืน list ของ list หรือ None ถ้าอ่านไม่ได้ / จำนวนไม่พอทำตารางจัตุรัส"""
    s = text.strip().strip('()').strip()
    # รูปแบบ [[..],[..]]: ผ่าที่ ] [ ก่อน แล้วเก็บตัวเลขของแต่ละแถว
    # (เจอตัวคั่น ] [ จริง 2 ท่อนขึ้นไปจึงเป็นแบบหลายแถว — ถ้ามีท่อนเดียว
    #  ให้ตกไปเส้นทางแถวแบน ที่จะประกอบ n^2 ตัวเป็นตารางจัตุรัสเอง)
    if ']' in s:
        chunks = re.split(r'\]\s*,?\s*\[', s.strip('[]'))
        if len(chunks) > 1:
            rows = []
            for chunk in chunks:
                vals = _num_list(chunk)
                if vals:
                    rows.append(vals)
            if rows:
                return rows
    # รูปแบบแถวเดียว/จำนวนเปล่า ๆ: ต้องครบ n^2 ตัวจึงประกอบเป็นตารางได้
    vals = _num_list(s)
    if not vals:
        return None
    n = _isqrt(len(vals))
    if n < 1 or n * n != len(vals):
        return None
    return [vals[i * n:(i + 1) * n] for i in range(n)]


def matrix_det(m):
    """ดีเทอร์มิแนนต์ (det) ของเมทริกซ์จัตุรัส — อัลกอริทึม Bareiss
    (fraction-free elimination) จุดเด่น:
      • เมทริกซ์จำนวนเต็ม → ผลลัพธ์ exact เป๊ะ ไม่คลาดเคลื่อนทศนิยมเลย
        (การหารทุกครั้งลงตัวพอดี จึงไม่เกิดเศษเกินจากเลขทศนิยม)
      • ใช้แค่ + - × ระดับสเกลาร์ทีละช่อง ไม่มีการคูณเมทริกซ์เลย
      • เจอ pivot เป็นศูนย์ → สลับแถวให้อัตโนมัติ (พลิกเครื่องหมาย)
        ทั้งคอลัมน์เป็นศูนย์ → det = 0 ทันที
    ตัวอย่าง: matrix_det([[1, 2], [3, 4]]) == -2
              matrix_det([[2, 0], [0, 2]]) == 4
              matrix_det([[1, 2], [2, 4]]) == 0  (แถวคู่ขนาน)
    """
    n = len(m)
    if n == 0:
        raise ValueError("เมทริกซ์ว่าง — ไม่มีดีเทอร์มิแนนต์")
    if any(len(r) != n for r in m):
        raise ValueError("ไม่ใช่เมทริกซ์จัตุรัส (จำนวนแถวไม่เท่าจำนวนหลัก)")

    a = [[v for v in row] for row in m]        # สำเนา ไม่แต้ะเมทริกซ์ต้นฉบับ
    all_int = all(isinstance(v, int) for row in a for v in row)
    sign = 1
    prev = 1
    for k in range(n - 1):
        if a[k][k] == 0:                        # pivot ศูนย์ → สลับแถวถัดไปที่ไม่ศูนย์
            for i in range(k + 1, n):
                if a[i][k] != 0:
                    a[k], a[i] = a[i], a[k]
                    sign = -sign
                    break
            else:
                return 0                        # คอลัมน์ทั้งคอลัมน์เป็นศูนย → det = 0
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                # สูตร Bareiss: a[i][j] = (a[k][k]*a[i][j] - a[i][k]*a[k][j]) / prev
                num = a[k][k] * a[i][j] - a[i][k] * a[k][j]
                a[i][j] = num // prev if all_int else num / prev
            a[i][k] = 0
        prev = a[k][k]
    return sign * a[n - 1][n - 1]


# ---------- 6.7 ออโต้คำนวณ: จำแนกโจทย์เองแล้วเรียกเครื่องมือให้ ----------
class AutoCalc:
    """ออโต้คำนวณตัวเลข — รับข้อความดิบแบบที่คนพิมพ์จริง ๆ แล้วจำแนกชนิดโจทย์เอง
    และเรียกเครื่องมือของไลบรารีนี้ที่เหมาะสมที่สุดให้อัตโนมัติ

    ลำดับการตรวจ (จากเจาะจงไปกว้าง แต่ละขั้น 'ลองทำจริง' ถ้าใช้ไม่ได้
    เช่น 32/13/2026 ไม่ใช่วันที่จริง จะไหลไปขั้นถัดไปเอง ไม่ crash ไม่ตอบผิดชนิด):
      1 นาฬิกา     09:30 / 15:45:20
      2 สี RGB     #EF4444 / rgb(239,68,68) / สี 239, 68, 68
      3 เลขฐาน     แปลง 255 เป็นฐาน 16 / 777 จากฐาน 8 เป็นฐาน 10
      4 วันที่      9/12/2569 / 2026-12-09 / 9 ธันวาคม 2569
      5 เปรียบเทียบ เทียบ 10 กับ 5 / 7 < 9 / 10 มากกว่า 5 ไหม
      6 สมการ      5 + 10 = ? / 2 ยกกำลัง 10 / 12.5 * 4 (บวก ลบ คูณ หาร รับได้)
      7 สายโซ่     2, 4, 6, ?, 10 / 10 20 999 40
      8 อ่านตัวเลข  1234 (อ่านว่าหนึ่งพันสองร้อยสามสิบสี่)
      9 สำรอง      แยกตัวเลขกับข้อความให้ (ค้นหาตัวเลข + ค้นหาไม่ใช่ตัวเลข)

    ข้อควรรู้ของเส้นแบ่งชนิด: ลำดับเลขควรคั่นด้วย , หรือช่องว่าง
    ส่วนตัวเลข 3 ช่วงที่คั่นด้วย - / . (เช่น 9-12-2026) ระบบถือเป็นวันที่ก่อนเสมอ"""

    THAI_OPS = {"ยกกำลัง": "**", "คูณด้วย": "*", "หารด้วย": "/",
                "บวก": "+", "ลบ": "-", "คูณ": "*", "หาร": "/"}

    @staticmethod
    def _normalize(text):
        """แปลงคำดำเนินการภาษาไทยเป็นสัญลักษณ์ (บวก -> + ฯลฯ) ก่อนคิดสมการ"""
        t = _normalize_digits(text)
        for word, symbol in AutoCalc.THAI_OPS.items():
            t = t.replace(word, f" {symbol} ")
        return t

    @staticmethod
    def _fmt(v):
        """แสดงเลขให้อ่านง่าย (เลขเต็มตัด .0 ทิ้ง ทศนิยมไม่เกิน 6 ตำแหน่ง)"""
        if v is None:
            return "None"
        if isinstance(v, float):
            if v == int(v) and abs(v) < 1e15:
                return str(int(v))
            return f"{v:.6f}".rstrip("0").rstrip(".")
        return str(v)

    @staticmethod
    def _try_clock(text):
        m = re.search(r"(?<!\d)(\d{1,2}:\d{2}(?::\d{2})?)(?!\d)",
                      _normalize_digits(text))
        if not m:
            return None
        try:
            return PrecisionCalc.parse_clock(m.group(1))
        except ValueError:
            return None

    @staticmethod
    def _try_color(text):
        raw = _normalize_digits(text)
        m = (re.search(r"#[0-9A-Fa-f]{6}\b|#[0-9A-Fa-f]{3}\b", raw)
             or re.search(r"rgb\s*\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)",
                          raw, re.IGNORECASE))
        if m:
            return rgb_color(m.group(0))
        if re.search(r"สี|color", raw, re.IGNORECASE):
            m = re.search(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{6}(?![0-9A-Fa-f])", raw)
            if m:
                return rgb_color(m.group(0))
            nums = PatternEngine.extract_numbers(raw)
            if len(nums) == 3:
                return rgb_color(tuple(nums))
        return None

    @staticmethod
    def _try_base(text):
        t = _normalize_digits(text)
        if not re.search(r"ฐาน|base", t, re.IGNORECASE):
            return None
        pairs = re.findall(r"ฐาน\s*(\d{1,2})|base\s*(\d{1,2})", t, re.IGNORECASE)
        bases = [int(a or b) for a, b in pairs if (a or b)]
        if not bases:
            return None
        if len(bases) == 1:
            if re.search(r"จาก|ของ|from", t, re.IGNORECASE):
                from_base, to_base = bases[0], 10
            else:
                from_base, to_base = 10, bases[0]
        else:
            from_base, to_base = bases[0], bases[-1]
        cleaned = re.sub(r"ฐาน\s*\d{1,2}|base\s*\d{1,2}", " ", t, flags=re.IGNORECASE)
        cleaned = re.sub(r"แปลง|เป็น|จาก|ของ|ไป|เลข|to|from|ช่วย|หน่อย",
                         " ", cleaned, flags=re.IGNORECASE)
        m = re.search(r"[0-9A-Fa-f]+", cleaned, re.IGNORECASE)
        if not m:
            return None
        value = m.group(0)
        if re.search(r"[A-Fa-f]", value) and from_base == 10:
            from_base = 16      # ค่ามีตัวอักษร A-F ต้องเป็นเลขฐาน 16 ขึ้นไป
        try:
            result = PrecisionCalc.convert_base(value, from_base, to_base)
        except ValueError:
            return None
        return {"value": value, "from_base": from_base,
                "to_base": to_base, "result": result}

    @staticmethod
    def _try_date(text):
        try:
            return parse_date(text)
        except ValueError:
            return None

    @staticmethod
    def _try_compare(text):
        t = _normalize_digits(text)
        if re.search(r"[+*/]", t) or re.search(r"\d\s*-\s*\d", t):
            return None    # มีเครื่องหมายคำนวณปนอยู่ = เป็นสมการ ไม่ใช่การเปรียบเทียบ
        m = re.search(r"(-?\d+\.?\d*)\s*(น้อยกว่า|มากกว่า|เท่ากับ|เท่ากัน|<|>|=)"
                      r"\s*(-?\d+\.?\d*)", t)
        if m:
            a, b = float(m.group(1)), float(m.group(3))
            return {"left": a, "operator": m.group(2), "right": b,
                    "result": PrecisionCalc.compare(a, b)}
        m = re.search(r"(-?\d+\.?\d*)\s*(?:กับ|and)\s*(-?\d+\.?\d*)", t)
        if m and re.search(r"น้อยกว่า|มากกว่า|เท่าก|เทียบ", t):
            a, b = float(m.group(1)), float(m.group(2))
            return {"left": a, "operator": "เทียบกับ", "right": b,
                    "result": PrecisionCalc.compare(a, b)}
        return None

    @staticmethod
    def _try_math(text):
        t = AutoCalc._normalize(text)
        if not re.search(r"\d", t) or not re.search(r"[+\-*/]", t):
            return None
        if re.search(r"[<>]", t):
            return None                       # เป็นการเปรียบเทียบ ไม่ใช่สมการ
        if re.search(r"(?<![\d.])(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})(?![\d.])", t):
            return None                       # หน้าตาเป็นวันที่ (9/12/2569) ไม่คิดเป็นเศษส่วน
        core = t
        if "=" in core:            # '5 + 10 = ?' คิดฝั่งซ้าย / 'x = 3*4' คิดฝั่งขวา
            left, _, right = core.partition("=")
            if re.search(r"\d", left) and not re.search(r"\d", right):
                core = left
        answer = PrecisionCalc.solve_text_problem(core)
        if answer is None:
            return None
        return {"expression": " ".join(core.split()), "answer": answer}

    @staticmethod
    def _try_chain(text):
        t = AutoCalc._normalize(text)
        nums = PatternEngine.extract_numbers(t)
        if len(nums) < 2:
            return None
        words = re.findall(r"[A-Za-zก-๙]+", _normalize_digits(text))
        if len(words) > len(nums):            # ประโยคทั่วไปที่มีเลขปน ไม่ใช่สายโซ่
            return None
        seq = read_chain(text)
        if len(seq) >= 2:
            return calc_chain(seq)
        return None

    @staticmethod
    def _try_read(text):
        t = _normalize_digits(text)
        nums = PatternEngine.extract_numbers(t, allow_negative=True)
        if len(nums) != 1:
            return None
        if len(PatternEngine.extract_non_numbers(t)) > 3:
            return None                       # คำเยอะเกิน = ไม่ใช่การขออ่านตัวเลข
        return {"value": nums[0], "thai_reading": read_number_thai(nums[0])}

    @staticmethod
    def _try_fallback(text):
        t = _normalize_digits(text)
        return {"numbers": PatternEngine.extract_numbers(t, allow_negative=True),
                "non_numbers": PatternEngine.extract_non_numbers(t),
                "hint": "ไม่พบรูปแบบที่รู้จัก จึงแยกตัวเลขกับข้อความให้แทน"}

    _PRIORITY = ("clock", "color", "base", "date", "compare",
                 "math", "chain", "read", "fallback")

    @staticmethod
    def run(text):
        """ออโต้คำนวณ 1 คำสั่งครบวงจร — คืน dict:
        {'type': ชนิดโจทย์, 'input': ข้อความต้นฉบับ, 'result': ผลลัพธ์เต็ม,
         'summary': ประโยคสรุปภาษาไทย (เอาไปพิมพ์ตอบผู้ใช้ได้ทันที)}"""
        for kind in AutoCalc._PRIORITY:
            handler = getattr(AutoCalc, "_try_" + kind)
            try:
                res = handler(text)
            except (ValueError, ZeroDivisionError):
                res = None
            if res is not None:
                return {"type": kind, "input": str(text).strip(),
                        "result": res, "summary": AutoCalc._summarize(kind, res)}
        return {"type": "fallback", "input": str(text).strip(),
                "result": AutoCalc._try_fallback(text),
                "summary": AutoCalc._summarize("fallback",
                                               AutoCalc._try_fallback(text))}

    @staticmethod
    def detect(text):
        """จำแนกชนิดโจทย์ (คืนชื่อชนิด) — ใช้เมื่ออยากรู้ว่าระบบตีความข้อความเป็นอะไร"""
        return AutoCalc.run(text)["type"]

    @staticmethod
    def _summarize(kind, r):
        if kind == "clock":
            hms = f"{r['hours']:02d}:{r['minutes']:02d}"
            if r["seconds"]:
                hms += f":{r['seconds']:02d}"
            return (f"{hms} = {r['total_minutes']:,} นาที ({r['total_seconds']:,} วินาที) "
                    f"มุมระหว่างเข็ม {r['angle']} องศา")
        if kind == "color":
            return (f"{r['hex']} = RGB({r['red']}, {r['green']}, {r['blue']}) "
                    f"สีใกล้เคียง: {r['nearest_color']} ความสว่าง {r['brightness']} "
                    f"({r['light_or_dark']}) สีตรงข้าม {r['complement']}")
        if kind == "base":
            return (f"{r['value']} ฐาน {r['from_base']} "
                    f"= {r['result']} ฐาน {r['to_base']}")
        if kind == "date":
            return (f"{r['day']} {r['month_name']} ค.ศ. {r['year']} "
                    f"(พ.ศ. {r['year_thai']}) วัน{r['day_of_week']} "
                    f"เดือนนี้มี {r['days_in_month']} วัน"
                    + (" ปีอธิกสุรทิน" if r["leap_year"] else ""))
        if kind == "compare":
            return (f"เปรียบเทียบ {AutoCalc._fmt(r['left'])} กับ "
                    f"{AutoCalc._fmt(r['right'])} -> {r['result']}")
        if kind == "math":
            return f"คำตอบ: {AutoCalc._fmt(r['answer'])}"
        if kind == "chain":
            parts = [f"สายโซ่ {r['count']} ตัว ผลรวม {AutoCalc._fmt(r['sum'])} "
                     f"ค่าเฉลี่ย {AutoCalc._fmt(r['mean'])}"]
            if r.get("predicted_next") is not None:
                parts.append(f"เดาตัวถัดไป = {AutoCalc._fmt(r['predicted_next'])}")
            if r.get("missing_in_range"):
                parts.append(f"เลขหายในช่วง: {r['missing_in_range']}")
            if r.get("missing_positions"):
                parts.append(f"ตำแหน่งหาย: {r['missing_positions']}")
            if r.get("anomalies"):
                n_wrong = sum(1 for a in r["anomalies"] if "ผิดปกติ" in a[1])
                n_lost = sum(1 for a in r["anomalies"] if "หายไป" in a[1])
                notes = []
                if n_wrong:
                    notes.append(f"เลขผิดปกติ {n_wrong} จุด")
                if n_lost:
                    notes.append(f"จุดหายถูกเติมแล้ว {n_lost} จุด")
                parts.append("พบ" + " และ".join(notes)
                             + " (ดูรายละเอียดใน anomalies / repaired_sequence)")
            return " | ".join(parts)
        if kind == "read":
            return f"{AutoCalc._fmt(r['value'])} อ่านว่า {r['thai_reading']}"
        return (f"ตัวเลขที่พบ: {r['numbers']} | ข้อความที่พบ: {r['non_numbers']}")


def auto_calculate(text):
    """ออโต้คำนวณ (ฟังก์ชันหลักของส่วนใหม่) — จำแนกข้อความแล้วคำนวณให้เอง
    ตัวอย่าง:  auto_calculate('5 + 10 = ?')['summary']  -> 'คำตอบ: 15'
               auto_calculate('09/12/2569')['type']      -> 'date'
    (ออกแบบให้ลูปคุยของ chat เรียกทุกข้อความที่เข้ามาได้ทันที เช่น
     print(auto_calculate(msg)['summary']) แล้วค่อยส่งต่อให้สมองเดินโซ่)"""
    return AutoCalc.run(text)


# ---------- 6.8 มองเลขระยะใกล้-ไกล: อ่านโจทย์ยาว + เขียนภาษาเลข ----------

def _vision_fmt(v):
    """จัดรูปเลขให้อ่านง่ายสำหรับรายงาน (จำนวนเต็มมีลูกน้ำ)"""
    if v is None:
        return '—'
    if isinstance(v, int):
        return f'{v:,}'
    if isinstance(v, float) and math.isfinite(v) and v == int(v) and abs(v) < 1e15:
        return f'{int(v):,}'
    return f'{v:g}'


class NumberVision:
    """มองตัวเลขระยะใกล้และไกล — เทียบแนวคิดกับ LLM 2 ด้าน:

    อ่าน (ฝั่งรับ) = context ไม่จำกัดความยาว:
        อ่านโจทย์เลขสั้น (1-2 ตัว) จนถึงยาวมาก (หลักพัน-หมื่น) โดยแบ่ง
        เป็นหน้าต่าง ๆ ละ `window` ตัวเลข ทำงานทีละหน้าต่าง O(n)
        • ระยะใกล้ = หน้าต่างท้ายสุด (เลขใหม่ล่าสุด สำคัญที่สุด)
        • ระยะไกล  = หน้าต่างแรก (ต้นโจทย์ ยังมองเห็น แต่น้ำหนักเบากว่า)
        • สายตารวม = ค่าเฉลี่ยถ่วงน้ำหนัก 1/(1+ระยะจากท้าย) เลียนแรงดึงดูด
          ของระบบ — ยิ่งใกล้ยิ่งเห็นชัด เหมือน attention เน้น token ใหม่

    เขียน (ฝั่งส่ง) = มีเพดานโทเคน (เทียบ max_tokens ของ LLM):
        เขียนภาษาเลขสั้น ๆ จนถึงยาว ต่อ pattern จาก seed ด้วย SmartPredictor
        แต่หยุดที่ `max_write` โทเคนเสมอ — กันเขียนยาวไม่รู้จบจนระบบค้าง
        (เหมือน LLM เขียนครบโควตาความยาวแล้วต้องหยุด)

    ทุกอย่าง Python ล้วน ไม่มีเมทริกซ์ ไม่มีไลบรารีเสริม

    ตัวอย่าง:
        NumberVision().read('2, 4, 6, ... ยาว 1000 เลข')['summary']
        NumberVision().write([2, 4, 6], length=1000)['capped']  -> True
    """

    DEFAULT_WINDOW = 64       # เลขต่อหน้าต่าง (ระยะสายตา 1 ก้าว)
    DEFAULT_MAX_WRITE = 512   # เพดานโทเคนของการเขียน (เทียบ max_tokens)

    def __init__(self, window=None, max_write=None):
        self.window = max(1, int(window) if window else self.DEFAULT_WINDOW)
        self.max_write = max(1, int(max_write) if max_write else
                             self.DEFAULT_MAX_WRITE)

    # ---------- ฝั่งรับ: อ่านโจทย์เลข (สั้นจนถึงยาวไม่จำกัด) ----------

    def read(self, text):
        """อ่านข้อความ/โจทย์ที่มีตัวเลข (สั้นหรือยาวก็ได้) แล้วสรุปเป็นรายงาน
        ระยะใกล้ (ท้ายโจทย์) / ระยะไกล (ต้นโจทย์) / สายตารวม / แนวโน้ม
        คืน dict: found, windows, window_size, near, far,
                  weighted_mean, trend, numbers, summary"""
        s = _normalize_digits(str(text))          # รับเลขไทย ๑๒๓ ได้ด้วย
        nums = []
        for m in re.finditer(r'-?\d+(?:\.\d+)?', s):
            t = m.group(0)
            nums.append(float(t) if '.' in t else int(t))
        found = len(nums)
        if found == 0:
            return {'found': 0, 'windows': 0, 'window_size': self.window,
                    'near': None, 'far': None, 'weighted_mean': None,
                    'trend': 'ไม่มีเลข', 'numbers': [],
                    'summary': 'ไม่พบตัวเลขในโจทย์'}
        # แบ่งหน้าต่าง — อ่านทีละช่วงสายตา ไม่ต้องโหลดทั้งก้อนในครั้งเดียว
        wins = []
        for i in range(0, found, self.window):
            chunk = nums[i:i + self.window]
            wins.append({'count': len(chunk),
                         'sum': sum(chunk),
                         'mean': sum(chunk) / len(chunk),
                         'min': min(chunk),
                         'max': max(chunk),
                         'first': chunk[0],
                         'last': chunk[-1]})
        near, far = wins[-1], wins[0]             # ใกล้=ท้ายโจทย์ ไกล=ต้นโจทย์
        # สายตารวม: ถ่วงน้ำหนัก 1/(1+ระยะจากท้าย) — ใกล้หนัก ไกลจาง
        acc = total_w = 0.0
        for i, w in enumerate(wins):
            weight = 1.0 / (1 + (len(wins) - 1 - i))
            acc += weight * w['mean']
            total_w += weight
        weighted_mean = acc / total_w
        # แนวโน้ม: เทียบต้นโจทย์กับท้ายโจทย์ + ตรวจผันผวนของกลาง ๆ
        means = [w['mean'] for w in wins]
        growth = (near['mean'] - far['mean']) / (abs(far['mean']) or 1)
        if growth > 0.05:
            trend = 'เพิ่มขึ้น'
        elif growth < -0.05:
            trend = 'ลดลง'
        else:
            trend = 'คงที่'
        if len(means) >= 3:
            up = all(means[i + 1] >= means[i] for i in range(len(means) - 1))
            down = all(means[i + 1] <= means[i] for i in range(len(means) - 1))
            if not (up or down):
                trend = 'ผันผวน'
        size_word = ('เลขเดียว' if found == 1 else
                     'โจทย์สั้น' if found <= 8 else
                     'โจทย์ปานกลาง' if found < self.window else 'โจทย์ยาวมาก')
        summary = (f"มองเลขระยะใกล้-ไกล: อ่านได้ {found:,} ตัวเลข ({size_word}) "
                   f"แบ่ง {len(wins)} หน้าต่าง — "
                   f"ระยะใกล้ (ท้ายโจทย์) เฉลี่ย {_vision_fmt(near['mean'])} "
                   f"สูงสุด {_vision_fmt(near['max'])} ต่ำสุด {_vision_fmt(near['min'])} | "
                   f"ระยะไกล (ต้นโจทย์) เฉลี่ย {_vision_fmt(far['mean'])} | "
                   f"สายตารวม (ถ่วงใกล้หนักกว่าไกล) {_vision_fmt(weighted_mean)} | "
                   f"แนวโน้ม{trend}")
        return {'found': found, 'windows': len(wins), 'window_size': self.window,
                'near': near, 'far': far, 'weighted_mean': round(weighted_mean, 6),
                'trend': trend, 'numbers': nums, 'summary': summary}

    # ---------- ฝั่งส่ง: เขียนภาษาเลข (สั้น→ยาว แต่มีเพดาน) ----------

    def write(self, seed=None, length=16, style='chain'):
        """เขียนภาษาเลขต่อจาก seed — ยิ่งขอยาวยิ่งเขียนเยอะ แต่หยุดที่
        max_write โทเคนเสมอ (เทียบ max_tokens ของ LLM)
        seed   : ลิสต์เลขตั้งต้น (ถ้าว่างใช้ [1, 2])
        length : จำนวนโทเคนที่ขอ (รวม seed) — เกินเพดานจะถูกจำกัด
        style  : 'chain' เขียนเป็นสายเลขต่อเนื่อง / 'words' อ่านเป็นคำไทย
        คืน dict: text, tokens, requested, capped, max, seed, style, summary"""
        length = max(1, int(length) if length else 16)
        capped = length > self.max_write
        n = min(length, self.max_write)
        seed = list(seed) if seed else []
        seq = list(seed[:n]) or [1, 2]            # เข้าใจ context เริ่มต้น
        # ขั้น 1: ฝึก SmartPredictor จาก seed แล้วต่อทำนาย (เหมือน LLM อ่าน
        # context แล้วเขียนต่อ — เทรนครั้งเดียว ทำนายถัดไปทีละตำแหน่ง)
        if len(seq) < n:
            try:
                pred = SmartPredictor()
                pred.train_pattern(seq)
                for i in range(len(seq), n):
                    v = pred.predict_at(i)
                    if v is None or not math.isfinite(v):
                        raise ValueError('ทำนายไม่ได้')
                    if isinstance(v, float) and abs(v - round(v)) < 1e-9:
                        v = int(round(v))         # 8.0 → 8 ให้อ่านสะอาด
                    seq.append(v)
            except Exception:
                pass
        # ขั้น 2: สำรอง — predictor ใช้ไม่ได้/เติมไม่ครบ → ต่อแบบเลขคณิต
        if len(seq) < n:
            step = (seq[-1] - seq[-2]) if len(seq) >= 2 else (abs(seq[-1]) or 1)
            while len(seq) < n:
                seq.append(seq[-1] + step)
        # ขั้น 3: เรียงเป็นภาษาเลขตามสไตล์ที่ขอ
        if style == 'words':
            try:
                text = ' | '.join(read_number_thai(v) for v in seq)
            except Exception:
                text = ', '.join(_vision_fmt(v) for v in seq)
        else:
            text = ', '.join(_vision_fmt(v) for v in seq)
        note = (f" (ขอ {length:,} โทเคน ถูกจำกัดที่เพดาน {self.max_write:,} "
                f"— เหมือน LLM เขียนครบ max_tokens)" if capped else '')
        return {'text': text, 'tokens': len(seq), 'requested': length,
                'capped': capped, 'max': self.max_write, 'seed': seed,
                'style': style,
                'summary': f"เขียนภาษาเลข {len(seq)} โทเคน{note} "
                           f"ต่อ pattern จาก seed {seed} ด้วย SmartPredictor"}


def read_number_vision(text, window=NumberVision.DEFAULT_WINDOW):
    """อ่านโจทย์เลข (สั้นจนถึงยาวไม่จำกัด) — ดูรายละเอียดใน class NumberVision"""
    return NumberVision(window=window).read(text)


def write_number_language(seed=None, length=16, style='chain',
                          max_write=NumberVision.DEFAULT_MAX_WRITE):
    """เขียนภาษาเลข (สั้นจนถึงยาว มีเพดานเหมือน max_tokens)
    ดูรายละเอียดใน class NumberVision"""
    return NumberVision(max_write=max_write).write(seed, length, style)


# =====================================================================
# ส่วนที่ 7: แกนสมองเลข NumBrain (ย้ายมาจาก numllm.py — รวมเป็นไฟล์เดียว)
# =====================================================================
# ระบบเดียวกับ TinyGPT ตัวอย่าง แต่เปลี่ยนวิธีคิดมาใช้ไลบรารีส่วนตัว:
#
#   ตัวอย่าง PyTorch                 |  ระบบนี้ (เลขคือภาษา)
#   ---------------------------------+----------------------------------------
#   stoi/itos + encode/decode        |  book.json + dict_code.json (โซนเลข)
#   nn.Embedding(vocab, 32)          |  รหัสเลขของคำ = ตัวตนของคำในสมอง
#   TransformerDecoder เดาคำถัดไป    |  ตาราง pairs — จับคู่คำให้หากัน
#   Loss + AdamW (เกรเดียนต์)        |  นับความถี่ + ปรับคะแนน (ไม่มีเกรเดียนต์)
#   argmax วน 25 รอบ                 |  เดินโซ่จากคำที่คู่บ่อยสุด
#   checkpoint .pt                   |  brain.db + TLD.gtld + thai_cha.safetensors
#
# รันบน CPU ล้วน — Python มาตรฐาน 100% (json, sqlite3, struct, math)
#
# ไฟล์ 5 ชิ้นที่เชื่อมโยงกัน (วางไว้ในโฟลเดอร์เดียวกับ pylator.py):
#   book.json            ตารางอักษร + โซนเลข 8 โซน (อ่านอย่างเดียว)
#   brain.db             สมองหลัก SQLite (คำ + คู่คำ + คู่อักษร)
#   TLD.gtld             checkpoint แบบ GGUF (pure_numeric_v2)
#   thai_cha.safetensors น้ำหนัก 8 โซน ละ 3 ค่า
#   dict_code.json       ไฟล์ภาษา 21,799 คำ — โหลดเข้าสมองตอนเทรน

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
BOOK_PATH  = os.path.join(BASE_DIR, 'book.json')
DICT_PATH  = os.path.join(BASE_DIR, 'dict_code.json')
DB_PATH    = os.path.join(BASE_DIR, 'brain.db')
GGUF_PATH  = os.path.join(BASE_DIR, 'TLD.gtld')
SAFE_PATH  = os.path.join(BASE_DIR, 'thai_cha.safetensors')

CHAR_BASE = 100_000_000          # อักษรที่สมองพบใหม่ = 100,000,000 + ord(อักษร)
SPECIALS  = {'<PAD>', '<MASK>', '<UNK>', '<BOS>', '<EOS>'}
DEFAULT_ZONES = [('SYS', 0, 99), ('NUM', 100, 999), ('SYM', 1000, 1999),
                 ('COLOR', 2000, 4999), ('CODE', 5000, 14999),
                 ('CHAT', 15000, 24999), ('TH', 25000, 44999), ('EN', 45000, 64999)]


# ================= ส่วนที่ 2-A: อ่าน/เขียน GGUF (TLD.gtld) =================
# ตามสเปก GGUF v3 เหมือนไฟล์ TLD.gtld เดิมของคุณ (Python มาตรฐานล้วน)

def write_gguf(path, kv_pairs, tensors):
    """kv_pairs = [(key, str)], tensors = [(ชื่อ, [x, y, z])] F32"""
    buf = bytearray()
    buf += b'GGUF'
    buf += struct.pack('<I', 3)                    # version 3
    buf += struct.pack('<Q', len(tensors))         # จำนวน tensor
    buf += struct.pack('<Q', len(kv_pairs))        # จำนวน metadata
    for k, v in kv_pairs:                          # ค่าทุกชิ้นเป็น string (type 8)
        kb = k.encode('utf-8')
        buf += struct.pack('<Q', len(kb)) + kb
        buf += struct.pack('<I', 8)
        vb = str(v).encode('utf-8')
        buf += struct.pack('<Q', len(vb)) + vb
    offset = 0
    for name, coords in tensors:                   # หัว tensor
        nb = name.encode('utf-8')
        buf += struct.pack('<Q', len(nb)) + nb
        buf += struct.pack('<I', 1)                # มิติ 1 ระดับ
        buf += struct.pack('<Q', 3)                # ยาว 3
        buf += struct.pack('<I', 0)                # type 0 = F32
        buf += struct.pack('<Q', offset)
        offset += 12
    while len(buf) % 32:                           # ชดเชยขอบ 32 ไบต์ (สเปก GGUF)
        buf += b'\x00'
    for name, coords in tensors:
        buf += struct.pack('<3f', *coords)
    with open(path, 'wb') as f:
        f.write(bytes(buf))


def read_gguf(path):
    """คืน (dict ของ metadata, dict ชื่อtensor -> [x,y,z])"""
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF':
            raise ValueError('ไม่ใช่ไฟล์ GGUF')
        struct.unpack('<I', f.read(4))             # version
        n_tensor = struct.unpack('<Q', f.read(8))[0]
        n_kv = struct.unpack('<Q', f.read(8))[0]

        def rstr():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8')

        kvs = {}
        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack('<I', f.read(4))[0]
            if t == 8:
                kvs[k] = rstr()
            elif t == 4:
                kvs[k] = struct.unpack('<I', f.read(4))[0]
            elif t == 5:
                kvs[k] = struct.unpack('<i', f.read(4))[0]
            elif t == 10:
                kvs[k] = struct.unpack('<Q', f.read(8))[0]
            elif t == 6:
                kvs[k] = struct.unpack('<f', f.read(4))[0]
            else:
                raise ValueError(f'ชนิดค่า GGUF {t} ยังไม่รองรับ')
        tensors = {}
        for _ in range(n_tensor):
            name = rstr()
            nd = struct.unpack('<I', f.read(4))[0]
            dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
            struct.unpack('<I', f.read(4))          # type (0 = F32)
            struct.unpack('<Q', f.read(8))          # offset
            tensors[name] = dims
        while f.tell() % 32:
            f.read(1)
        for name in tensors:
            tensors[name] = list(struct.unpack('<3f', f.read(12)))
    return kvs, tensors


# ============ ส่วนที่ 2-B: อ่าน/เขียน .safetensors (thai_cha) ============
# ตามสเปกสากล เหมือนวิธีเขียนของระบบเก่าของคุณ (Python มาตรฐานล้วน)

def write_safetensors(path, tensors, metadata):
    """tensors = [(ชื่อ, [ค่า float])] — เก็บ F32 shape [1, n]"""
    header, blobs, offset = {}, [], 0
    for name, vals in tensors:
        raw = struct.pack(f'<{len(vals)}f', *vals) if vals else b''
        header[name] = {'dtype': 'F32', 'shape': [1, len(vals)],
                        'data_offsets': [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    header['__metadata__'] = metadata
    js = json.dumps(header, ensure_ascii=False).encode('utf-8')
    pad = (8 - (len(js) % 8)) % 8                  # ชดเชยให้ข้อมูลเริ่มชิดขอบ 8 ไบต์
    js += b' ' * pad
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(js)))        # 8 ไบต์: ความยาว header
        f.write(js)
        for b in blobs:
            f.write(b)


def read_safetensors(path):
    """คืน dict ชื่อ -> ค่า list (อ่านไฟล์เดิมของคุณได้เป๊ะ)"""
    with open(path, 'rb') as f:
        head_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(head_len).decode('utf-8'))
        base = 8 + head_len
        out = {}
        for name, info in header.items():
            if name == '__metadata__':
                continue
            a, b = info['data_offsets']
            f.seek(base + a)
            raw = f.read(b - a)
            n = len(raw) // 4
            out[name] = list(struct.unpack(f'<{n}f', raw))
        return out


# ======================= ส่วนที่ 2-C: ตัวสมองเลข =======================

class NumBrain:

    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.db = sqlite3.connect(db_path)
        self.zones = self._zones_from_book()
        self._create_schema()
        self.PAD, self.MASK, self.UNK, self.BOS, self.EOS = 0, 1, 2, 3, 4
        self._load_maps()

    # ---------- โซนจาก book.json ----------
    def _zones_from_book(self):
        try:
            book = json.load(open(BOOK_PATH, encoding='utf-8'))
            toc = book.get('_TOC', {})
            zs = []
            for idx in sorted(toc, key=int):
                z = toc[idx]
                zs.append((z['name'], z['id_start'], z['id_end']))
            return zs if zs else list(DEFAULT_ZONES)
        except Exception:
            return list(DEFAULT_ZONES)

    # ---------- โครงสร้างฐานข้อมูล (คงตารางเดิมของคุณไว้ทั้งหมด) ----------
    def _create_schema(self):
        c = self.db
        # ตารางเดิมของคุณ: สารบัญโซน + พื้นที่ทดลอง exp_* ต่อโซน (สงวนไว้)
        c.execute("""CREATE TABLE IF NOT EXISTS _toc_index (
            toc_id TEXT, category TEXT, table_name TEXT,
            id_start INTEGER, id_end INTEGER)""")
        for name, s, e in self.zones:
            tn = 'exp_' + name.lower()
            c.execute(f"""CREATE TABLE IF NOT EXISTS {tn} (
                id INTEGER, seq TEXT, result TEXT, score REAL)""")
        if c.execute("SELECT COUNT(*) FROM _toc_index").fetchone()[0] == 0:
            for i, (name, s, e) in enumerate(self.zones):
                c.execute("INSERT INTO _toc_index VALUES (?,?,?,?,?)",
                          (str(i), name, 'exp_' + name.lower(), s, e))
        # ตารางของระบบเลข
        c.execute("""CREATE TABLE IF NOT EXISTS vocab (
            id INTEGER PRIMARY KEY, token TEXT, kind TEXT, zone TEXT,
            code TEXT, freq INTEGER DEFAULT 0)""")
        c.execute("""CREATE TABLE IF NOT EXISTS pairs (
            cur INTEGER, nxt INTEGER, freq INTEGER,
            PRIMARY KEY (cur, nxt))""")
        c.execute("""CREATE TABLE IF NOT EXISTS char_pairs (
            cur INTEGER, nxt INTEGER, freq INTEGER,
            PRIMARY KEY (cur, nxt))""")
        c.execute("""CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY, value TEXT)""")
        c.commit()

    # ---------- โหลดแผนที่คำเข้า RAM ----------
    def _load_maps(self):
        self.itos = {}
        self.stoi = {}          # ใช้ตอนตัดคำ (คำจาก dict + โทเคนจาก book)
        self.char_stoi = {}
        self.word_maxlen = 1
        for tid, token, kind in self.db.execute(
                'SELECT id, token, kind FROM vocab'):
            self.itos[tid] = token
            if kind == 'char':
                self.char_stoi[token] = tid
            elif token not in SPECIALS:
                self.stoi[token] = tid
                self.word_maxlen = max(self.word_maxlen, len(token))
        # รหัสพิเศษจาก book.json
        try:
            book = json.load(open(BOOK_PATH, encoding='utf-8'))
            sv = book['SYS']['vocab']
            self.PAD = sv['<PAD>']; self.MASK = sv['<MASK>']
            self.UNK = sv['<UNK>']; self.BOS = sv['<BOS>']; self.EOS = sv['<EOS>']
        except Exception:
            pass

    # ============ ส่วนที่ 1: เตรียมข้อมูล (ไลบรารีส่วนตัว) ============

    def load_language(self):
        """โหลด book.json + dict_code.json เข้าสมอง (dict_code = ไฟล์ภาษา)
        id ภายในสมอง = รหัสเลขเดิมของคุณ x 10^8 → เลขของคุณยังเป็นเลขของสมอง"""
        t0 = time.time()
        rows = []
        try:
            book = json.load(open(BOOK_PATH, encoding='utf-8'))
            for sec, c in book.items():
                if sec == '_TOC':
                    continue
                for tok, tid in c['vocab'].items():
                    rows.append((int(tid), tok, 'book', sec.lower(), str(tid)))
        except FileNotFoundError:
            print('!! ไม่พบ book.json — วางไว้ข้าง ๆ ไฟล์นี้')
            return 0
        n_book = len(rows)
        n_dict = 0
        if os.path.exists(DICT_PATH):
            d = json.load(open(DICT_PATH, encoding='utf-8'))
            for w, code in d.items():
                tid = int(round(float(code) * 100_000_000))
                rows.append((tid, w, 'word', 'th', str(code)))
            n_dict = len(d)
        self.db.executemany(
            'INSERT OR IGNORE INTO vocab (id, token, kind, zone, code) '
            'VALUES (?,?,?,?,?)', rows)
        self.db.commit()
        after = self.db.execute('SELECT COUNT(*) FROM vocab').fetchone()[0]
        self._load_maps()
        dt = time.time() - t0
        print(f'โหลดไฟล์ภาษาเข้าสมอง: book.json {n_book} โทเคน + '
              f'dict_code.json {n_dict:,} คำ → สมองมีคำรวม {after:,} คำ ({dt:.2f} วินาที)')
        return after

    # ---------- ตัดคำ (อินพุตที่ดัดแปลงให้เข้ากับไลบรารีส่วนตัว) ----------

    def _char_id(self, ch, register=True):
        if ch in self.char_stoi:
            return self.char_stoi[ch]
        # ตัวเลข/สัญลักษณ์ที่อยู่ใน book.json ใช้รหัสของ book ตรง ๆ
        row = self.db.execute(
            "SELECT id FROM vocab WHERE token=? AND kind='book'", (ch,)).fetchone()
        if row:
            return row[0]
        if not register:
            return self.UNK
        zone = 'th' if '\u0e00' <= ch <= '\u0e7f' else 'en'
        cid = CHAR_BASE + ord(ch)
        self.db.execute(
            'INSERT OR IGNORE INTO vocab (id, token, kind, zone, code) '
            'VALUES (?,?,?,?,?)', (cid, ch, 'char', zone, str(ord(ch))))
        self.db.commit()
        self.char_stoi[ch] = cid
        self.itos[cid] = ch
        return cid

    def _encode_sentence(self, s):
        s = ''.join(s.split())                    # ภาษาไทย: ช่องว่างคือตัวคั่นวรรค
        ids, i, n = [], 0, len(s)
        while i < n:
            hit = None
            for L in range(min(self.word_maxlen, n - i), 0, -1):
                tid = self.stoi.get(s[i:i + L])
                if tid is not None:
                    hit = (tid, L)
                    break
            if hit:
                ids.append(hit[0])
                i += hit[1]
            else:
                ids.append(self._char_id(s[i]))
                i += 1
        return ids

    def encode(self, text, add_be=True):
        """ข้อความ → ลำดับเลข (BOS/EOS ครบทุกประโยค เหมือน LLM จริง)"""
        ids = []
        for part in re.split(r'[\n\r]+|[.!?]+', text):
            part = part.strip()
            if not part:
                continue
            sids = self._encode_sentence(part)
            if not sids:
                continue
            if add_be:
                ids.append(self.BOS)
            ids += sids
            if add_be:
                ids.append(self.EOS)
        return ids

    def decode_tokens(self, ids):
        """ลำดับเลข → รายการคำ (ข้ามรหัสพิเศษ)"""
        out = []
        for i in ids:
            if i in (self.BOS, self.EOS, self.PAD, self.MASK):
                continue
            t = self.itos.get(i)
            if t and not (t.startswith('<') and t.endswith('>')):
                out.append(t)
        return out

    def decode(self, ids):
        return ''.join(self.decode_tokens(ids))

    # ============ ส่วนที่ 3: เทรน (จับคู่คำ + เรียนสะกด) ============

    def _bump(self, table, cur, nxt):
        self.db.execute(
            f'INSERT INTO {table} (cur, nxt, freq) VALUES (?, ?, 1) '
            f'ON CONFLICT (cur, nxt) DO UPDATE SET freq = freq + 1',
            (cur, nxt))

    def train_text(self, text):
        """เทรน 1 ข้อความ: จับคู่คำให้หากัน + เรียนสะกดคำตัวต่อตัว"""
        p0 = self.db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]
        c0 = self.db.execute('SELECT COUNT(*) FROM char_pairs').fetchone()[0]
        ids = self.encode(text)
        # จับคู่คำ (รวม BOS→คำแรก และ คำสุดท้าย→EOS)
        for a, b in zip(ids, ids[1:]):
            if a == self.EOS:                    # ตัดคู่รบกวน EOS→BOS ระหว่างประโยค
                continue
            self._bump('pairs', a, b)
        for i in ids:
            if i not in (self.BOS, self.EOS, self.PAD, self.MASK):
                self.db.execute('UPDATE vocab SET freq = freq + 1 WHERE id=?', (i,))
        # เรียนสะกด: คู่อักษรภายในคำทุกคำ
        for i in ids:
            if i in (self.BOS, self.EOS, self.PAD, self.MASK):
                continue
            w = self.itos.get(i, '')
            if len(w) >= 2:
                cids = [self._char_id(c, register=True) for c in w]
                for a, b in zip(cids, cids[1:]):
                    self._bump('char_pairs', a, b)
        self.db.commit()
        p1 = self.db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]
        c1 = self.db.execute('SELECT COUNT(*) FROM char_pairs').fetchone()[0]
        return {'tokens': len([i for i in ids if i not in (self.BOS, self.EOS)]),
                'new_pairs': p1 - p0, 'total_pairs': p1,
                'new_char_pairs': c1 - c0, 'total_char_pairs': c1}

    def train_folder(self, folder):
        files = []
        for root, _, fns in os.walk(folder):
            for fn in sorted(fns):
                if fn.lower().endswith(('.txt', '.th', '.text')):
                    files.append(os.path.join(root, fn))
        total = {'tokens': 0, 'new_pairs': 0, 'total_pairs': 0,
                 'new_char_pairs': 0, 'total_char_pairs': 0}
        for fp in files:
            print(f'   อ่านไฟล์: {os.path.basename(fp)}')
            text = open(fp, encoding='utf-8', errors='ignore').read()
            r = self.train_text(text)
            for k in total:
                total[k] += r[k]
        return total, len(files)

    # ============ ส่วนที่ 4: ให้ AI พิมพ์ต่อ (เดินโซ่) ============

    def walk(self, start_id, max_words=12, sample=False, avoid_eos=False):
        """เดินโซ่เลือกคำคู่ที่พบบ่อยสุด — ไม่มีคู่ก็หยุด (รู้ว่าตัวเองไม่รู้)
        avoid_eos=True ใช้ตอนคุย: ไม่เลือก <EOS> ตราบที่ยังมีคำจริงต่อได้"""
        seq = [start_id]
        cur = start_id
        for _ in range(max_words):
            rows = self.db.execute(
                'SELECT nxt, freq FROM pairs WHERE cur=? '
                'ORDER BY freq DESC, nxt LIMIT 20', (cur,)).fetchall()
            if avoid_eos:
                rows = [(n, f) for n, f in rows if n != self.EOS]
            if not rows:
                break
            # ไม่สุ่ม: ความถี่สูงสุดก่อน เสมอกันเลือกรหัสน้อย (sample ถูกเมินไว้เพื่อให้โค้ดเดิมเรียกได้)
            nxt = rows[0][0]
            cur = nxt
            seq.append(cur)
            if cur == self.EOS:
                break
        return seq

    def next_word_of(self, token):
        """คำถัดไปที่มั่นใจสุดของคำนี้ (พร้อมความถี่) — ข้าม <EOS>"""
        tid = self.stoi.get(token) or self.char_stoi.get(token)
        if tid is None:
            return None
        rows = self.db.execute(
            'SELECT nxt, freq FROM pairs WHERE cur=? '
            'ORDER BY freq DESC LIMIT 5', (tid,)).fetchall()
        if not rows:
            return None
        non_eos = [(n, f) for n, f in rows if n != self.EOS]
        if non_eos:
            n, f = non_eos[0]
            return self.itos.get(n), f
        return '(จบประโยค)', rows[0][1]

    def has_pair(self, tid):
        return self.db.execute(
            'SELECT 1 FROM pairs WHERE cur=? LIMIT 1', (tid,)).fetchone() is not None

    # ---------- สะกดคำ ----------
    def spell(self, word):
        """สะกดคำตัวต่อตัว + บอกว่าสมองเคยเห็นคู่อักษรไหนบ้าง"""
        chars = list(word)
        cids = [self._char_id(c, register=True) for c in chars]
        info, known = [], 0
        for a, b in zip(cids, cids[1:]):
            row = self.db.execute(
                'SELECT freq FROM char_pairs WHERE cur=? AND nxt=?',
                (a, b)).fetchone()
            f = row[0] if row else 0
            if f > 0:
                known += 1
            info.append((self.itos.get(a, '?'), self.itos.get(b, '?'), f))
        return chars, info, known

    # ---------- ใกล้เคียง (คำที่จับหากันในโซ่เดียวกัน) ----------
    def nearby(self, token, max_hops=3, top=8):
        tid = self.stoi.get(token) or self.char_stoi.get(token)
        if tid is None:
            return None
        special = {self.BOS, self.EOS, self.PAD, self.MASK, self.UNK}
        scores, frontier, visited = {}, {tid: 1.0}, {tid}
        for hop in range(1, max_hops + 1):
            new_frontier = {}
            for node in list(frontier):
                for b, f in self.db.execute(
                        'SELECT nxt, freq FROM pairs WHERE cur=?', (node,)):
                    if b not in special:
                        scores[b] = scores.get(b, 0) + f / (10 ** hop)
                    new_frontier[b] = max(new_frontier.get(b, 0), f)
                for a, f in self.db.execute(
                        'SELECT cur, freq FROM pairs WHERE nxt=?', (node,)):
                    if a not in special:
                        scores[a] = scores.get(a, 0) + f / (10 ** hop)
                    new_frontier[a] = max(new_frontier.get(a, 0), f)
            frontier = {k: v for k, v in new_frontier.items() if k not in visited}
            visited |= set(frontier)
        scores.pop(tid, None)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top]
        return [(self.itos.get(i, '<ไร้รหัส>'), round(s * 1000, 1))
                for i, s in ranked]

    # ---------- ค่าความไม่แน่นอน (แทน Loss ของ LLM) ----------
    def perplexity(self):
        H, N = 0.0, 0
        for (cur,) in self.db.execute('SELECT DISTINCT cur FROM pairs'):
            rows = self.db.execute(
                'SELECT freq FROM pairs WHERE cur=?', (cur,)).fetchall()
            tot = sum(f for (f,) in rows)
            for (f,) in rows:
                H += f * math.log(tot / f)
            N += tot
        if N == 0:
            return float('inf')
        return math.exp(H / N)

    # ---------- สถิติ ----------
    def counts(self):
        q = lambda w: self.db.execute(
            f'SELECT COUNT(*) FROM vocab {w}').fetchone()[0]
        return {'vocab': q(''), 'words': q("WHERE kind='word'"),
                'chars': q("WHERE kind='char'"),
                'pairs': self.db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0],
                'char_pairs': self.db.execute(
                    'SELECT COUNT(*) FROM char_pairs').fetchone()[0]}

    def top_pairs(self, n=5):
        rows = self.db.execute(
            'SELECT cur, nxt, freq FROM pairs '
            'WHERE cur NOT IN (3) AND nxt NOT IN (4) '
            'ORDER BY freq DESC LIMIT ?', (n,)).fetchall()
        return [(self.itos.get(a, '?'), self.itos.get(b, '?'), f)
                for a, b, f in rows]

    # ---------- พิกัด 3 ค่าของแต่ละโซน (น้ำหนักที่เทรนแล้วขยับ) ----------
    def zone_coords(self):
        n_vocab = self.db.execute('SELECT COUNT(*) FROM vocab').fetchone()[0]
        n_pairs = self.db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]
        out = []
        for i, (name, s, e) in enumerate(self.zones):
            zl = name.lower()
            nv = self.db.execute(
                'SELECT COUNT(*) FROM vocab WHERE zone=?', (zl,)).fetchone()[0]
            npr = self.db.execute(
                'SELECT COUNT(*) FROM pairs JOIN vocab ON pairs.cur = vocab.id '
                'WHERE vocab.zone=?', (zl,)).fetchone()[0]
            x = float(i)                              # รหัสโซน (ค่าเดิมของคุณ)
            y = (nv / n_vocab) if n_vocab else 0.0     # สัดส่วนคำในสมอง
            z = (npr / n_pairs) if n_pairs else 0.0    # สัดส่วนที่โซนนี้ถูกใช้จับคู่
            out.append((name, [x, round(y, 6), round(z, 6)]))
        return out

    # ---------- บันทึกสมองทั้งชุด (สองฟอร์แมตเหมือนของคุณเดิม) ----------
    def save_all(self):
        self.db.commit()
        c = self.counts()
        ppl = self.perplexity()
        # --- TLD.gtld (GGUF pure_numeric_v2) ---
        kv = [('general.architecture', 'pure_numeric_v2'),
              ('general.name', 'TLD_Numeric_Brain')]
        for i, (name, s, e) in enumerate(self.zones):
            kv.append((f'toc.{i}.{name.lower()}', f'{s}:{e}'))
        kv += [('brain.vocab.count', str(c['vocab'])),
               ('brain.pairs.count', str(c['pairs'])),
               ('brain.char.pairs', str(c['char_pairs'])),
               ('brain.perplexity',
                f'{ppl:.4f}' if ppl != float('inf') else 'inf'),
               ('brain.trained.at', time.strftime('%Y-%m-%d %H:%M:%S'))]
        tensors = [(f'blk.{i}.{name.lower()}.coords', xyz)
                   for i, (name, xyz) in enumerate(self.zone_coords())]
        write_gguf(GGUF_PATH, kv, tensors)
        # --- thai_cha.safetensors ---
        st = [(f'{i}.{name.lower()}.weight', xyz)
              for i, (name, xyz) in enumerate(self.zone_coords())]
        write_safetensors(SAFE_PATH, st, {
            'โครงการ': 'สมอง AI ภาษาตัวเลข TLD (Numeric LLM)',
            'ปรัชญา': 'เลขคือภาษา อักษรคือเปลือกนอก — ไม่ใช้ PyTorch ไม่ใช้ GPU',
            'โครงสร้าง': '8 โซน book.json + จับคู่คำ (pairs) + เรียนสะกด (char_pairs)',
            'บันทึกเมื่อ': time.strftime('%Y-%m-%d %H:%M:%S')})
        return c, ppl

    def report_files(self):
        """รายงานสถานะไฟล์สมอง (พิสูจน์ว่าเชื่อมโยงกับของเดิมเป๊ะ)"""
        lines = []
        if os.path.exists(GGUF_PATH):
            try:
                kvs, tensors = read_gguf(GGUF_PATH)
                lines.append(f"  TLD.gtld (GGUF {kvs.get('general.architecture')}) "
                             f'tensor โซน {len(tensors)} ชิ้น')
                for k in ('brain.vocab.count', 'brain.pairs.count',
                          'brain.char.pairs', 'brain.perplexity', 'brain.trained.at'):
                    if k in kvs:
                        lines.append(f'    {k} = {kvs[k]}')
            except Exception as e:
                lines.append(f'  TLD.gtld อ่านไม่ได้ ({e})')
        if os.path.exists(SAFE_PATH):
            try:
                data = read_safetensors(SAFE_PATH)
                th = data.get('6.th.weight')
                if th:
                    lines.append('  thai_cha.safetensors: โซน TH = '
                                 f'[{th[0]:.0f}, {th[1]:.4f}, {th[2]:.4f}] '
                                 '(x=รหัสโซน, y=สัดส่วนคำ, z=สัดส่วนใช้จับคู่)')
            except Exception as e:
                lines.append(f'  thai_cha.safetensors อ่านไม่ได้ ({e})')
        return lines


# =====================================================================
# ตัวอย่างการใช้งาน (รันไฟล์นี้ตรง ๆ ด้วย: python pylator.py)
# =====================================================================
def run_demo():
    """ตัวอย่างคอนโซลของทั้งไลบรารี เน้นของใหม่ในส่วนที่ 6"""
    print("=" * 66)
    print(" ออโต้คำนวณ: พิมพ์โจทย์แบบธรรมดา ระบบจำแนกชนิดและคำนวณเอง")
    print("=" * 66)
    questions = [
        "5 + 10 = ?",
        "2 ยกกำลัง 10 = ?",
        "12.5 * 4 = ?",
        "100 หาร 5 = ?",
        "ตอน 15:30 มุมเข็มนาฬิกาเท่าไร",
        "เวลา 15:45:20",
        "09/12/2569",
        "9 ธันวาคม 2026",
        "#EF4444 สีอะไร",
        "แปลง 255 เป็นฐาน 16",
        "แปลง 777 จากฐาน 8 เป็นฐาน 10",
        "เทียบ 10 กับ 5",
        "2, 4, 6, ?, 10",
        "10, 20, 999, 40",
        "๑๒๓๔.๕",
        "สั่งซื้อ 3 ชิ้น ราคา 150 บาท",
    ]
    for q in questions:
        out = auto_calculate(q)
        print(f"\nถาม  : {q}")
        print(f"ชนิด : {out['type']}")
        print(f"ตอบ  : {out['summary']}")

    print("\n" + "=" * 66)
    print(" เครื่องมือเดี่ยว (เรียกใช้ตรง ๆ)")
    print("=" * 66)
    print("read_chain('2, 4, 6, ?, 10')    ->", read_chain("2, 4, 6, ?, 10"))
    print("guess_missing('1, 2, 4, 6')     ->", guess_missing("1, 2, 4, 6"))
    print("guess_wrong([10, 20, 999, 40])  ->", guess_wrong([10, 20, 999, 40]))
    print("read_number_thai(1000001)       ->", read_number_thai(1000001))
    print("rgb_color((239, 68, 68))['hex'] ->", rgb_color((239, 68, 68))["hex"])
    print("\ndet + มองเลขระยะใกล้-ไกล (อ่าน/เขียนภาษาเลข)")
    print("matrix_det([[1,2],[3,4]])       ->", matrix_det([[1, 2], [3, 4]]))
    print("parse_matrix('1,2,3,4')         ->", parse_matrix('1,2,3,4'))
    long_q = ', '.join(str(i * 3) for i in range(1, 301))   # โจทย์ยาว 300 เลข
    rv = read_number_vision(long_q)
    print("read_number_vision(โจทย์ 300 เลข) ->", rv['summary'])
    w = write_number_language([2, 4, 6], length=1000)       # ขอเกินเพดาน
    print("write_number_language([2,4,6], 1000) ->", w['summary'])
    print("   ตัวอย่างข้อความ:", w['text'][:80], '...')
    print("\nmost_likely_value([10, 20, 999, 40])  ตัวเลขน่าจะเป็นที่ถูกต้อง:")
    ml = most_likely_value([10, 20, 999, 40])
    print(f"   ตัวถัดไปที่ควรเป็น: {ml['predicted_next']:.2f} "
          f"ความมั่นใจรวม {ml['overall_confidence']}")
    for row in ml["values"]:
        print(f"   ตำแหน่ง {row['position']}: ค่าจริง {row['actual']} "
              f"น่าจะเป็น {row['most_likely']:.2f} "
              f"มั่นใจ {row['confidence']} ({row['verdict']})")

# =====================================================================
# ส่วนที่ 8 (เพิ่มต่อท้าย): ระบบตัดคำและเข้ารหัส/ถอดรหัสจาก dict_code.json
# =====================================================================
_DICT_CACHE = None
_REV_DICT_CACHE = None
_MAX_DICT_LEN = 1

def _ensure_dict_loaded(dict_path=None):
    global _DICT_CACHE, _REV_DICT_CACHE, _MAX_DICT_LEN
    if _DICT_CACHE is not None:
        return
    target = dict_path or DICT_PATH
    if os.path.exists(target):
        with open(target, "r", encoding="utf-8") as f:
            _DICT_CACHE = json.load(f)
        _REV_DICT_CACHE = {str(v): k for k, v in _DICT_CACHE.items()}
        _MAX_DICT_LEN = max((len(w) for w in _DICT_CACHE.keys()), default=1)
    else:
        _DICT_CACHE = {}
        _REV_DICT_CACHE = {}
        _MAX_DICT_LEN = 1


def word_tokenize(text, engine="newmm"):
    """ตัดคำภาษาไทย-อังกฤษ (คืนลิสต์คำศัพท์ ใช้แทน pythainlp.tokenize.word_tokenize ได้ทันที)"""
    _ensure_dict_loaded()
    n = len(text)
    dp = [(float('inf'), float('inf'), None)] * (n + 1)
    dp[n] = (0, 0, None)

    for i in range(n - 1, -1, -1):
        for length in range(1, min(_MAX_DICT_LEN, n - i) + 1):
            sub = text[i : i + length]
            matched = None
            if sub in _DICT_CACHE:
                matched = sub
            elif length > 1 and sub.lower() in _DICT_CACHE:
                matched = sub.lower()

            if matched:
                unknowns, words_count, _ = dp[i + length]
                candidate = (unknowns, words_count + 1, matched)
                if candidate[:2] < dp[i][:2]:
                    dp[i] = candidate

        unknowns, words_count, _ = dp[i + 1]
        fallback = (unknowns + 1, words_count + 1, None)
        if fallback[:2] < dp[i][:2]:
            dp[i] = fallback

    tokens = []
    i = 0
    while i < n:
        matched = dp[i][2]
        if matched:
            tokens.append(matched)
            i += len(matched)
        else:
            if text[i].strip():
                tokens.append(text[i])
            i += 1
    return tokens


def encode_dict_text(user_text):
    """เข้ารหัสข้อความเป็นรหัสทศนิยมจาก dict_code.json พร้อมแยกก้อนสมการคณิตศาสตร์ (จาก source 8)"""
    _ensure_dict_loaded()
    math_pattern = r'([0-9๐-๙]+(?:[.,][0-9๐-๙]+)*(?:\s*[+\-*/xX%=()]\s*[0-9๐-๙]+(?:[.,][0-9๐-๙]+)*)*\s*[+\-*/xX%=()]?)'
    parts = re.split(math_pattern, user_text)
    final_results = []

    for part in parts:
        if not part:
            continue
        if re.match(r'^[0-9๐-๙]', part):
            clean_math = re.sub(r'\s+', '', part.replace(",", "")).replace("x", "X")
            final_results.append(clean_math)
        else:
            for tok in word_tokenize(part):
                final_results.append(_DICT_CACHE.get(tok, f"[ไม่พบ '{tok}']"))
    return final_results


def decode_dict_codes(code_text):
    """ถอดรหัสทศนิยมคั่นด้วยลูกน้ำกลับเป็นข้อความภาษาไทย (จาก source 10)"""
    _ensure_dict_loaded()
    code_list = [item.strip() for item in str(code_text).split(",")]
    return "".join(_REV_DICT_CACHE.get(code, code) for code in code_list)

# =====================================================================
# ส่วนที่ 9 (เพิ่มต่อท้าย): ระบบบีบอัดตัวเลขและบันทึกประสบการณ์ (NumCompressor)
# =====================================================================
CHUNK_BASE = 200_000_000  # ช่วงรหัสประสบการณ์ที่บีบอัดแล้ว (ไม่ชนกับ CHAR_BASE 100,000,000)


class NumCompressor:
    """บีบอัดลำดับรหัสตัวเลขให้สั้นลงและบันทึกลงตารางประสบการณ์ exp_* ใน brain.db"""

    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.db = sqlite3.connect(db_path)
        self._init_memory_table()

    def _init_memory_table(self):
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS compressed_chunks (
                chunk_id INTEGER PRIMARY KEY,
                sub_ids BLOB,
                freq INTEGER DEFAULT 1,
                zone TEXT DEFAULT 'sys'
            )
        """)
        self.db.commit()

    @staticmethod
    def pack_ids(id_list):
        """แปลงลิสต์ตัวเลขเป็นไบนารีขนาดเล็ก (4 ไบต์ต่อตัว)"""
        if not id_list:
            return b""
        return struct.pack(f"<{len(id_list)}I", *[int(x) for x in id_list])

    @staticmethod
    def unpack_ids(blob_data):
        """แตกไบนารีกลับเป็นลิสต์ตัวเลข"""
        if not blob_data:
            return []
        count = len(blob_data) // 4
        return list(struct.unpack(f"<{count}I", blob_data))

    @staticmethod
    def to_compact_str(id_list):
        """แปลงลิสต์ตัวเลขเป็นข้อความสั้น Base85 สำหรับเก็บลงคอลัมน์ TEXT"""
        raw = NumCompressor.pack_ids(id_list)
        return base64.b85encode(raw).decode("ascii")

    @staticmethod
    def from_compact_str(compact_str):
        """ถอดข้อความสั้น Base85 กลับเป็นลิสต์ตัวเลข"""
        raw = base64.b85decode(compact_str.encode("ascii"))
        return NumCompressor.unpack_ids(raw)

    def learn_chunks(self, min_freq=5, max_new_chunks=50):
        """สแกนคู่รหัสที่พบบ่อยในตาราง pairs เพื่อยุบเป็นรหัสประสบการณ์ใหม่ 1 ตัว"""
        rows = self.db.execute(
            "SELECT cur, nxt, freq FROM pairs WHERE freq >= ? ORDER BY freq DESC LIMIT ?",
            (min_freq, max_new_chunks)
        ).fetchall()

        created = 0
        for cur_id, nxt_id, freq in rows:
            packed = self.pack_ids([cur_id, nxt_id])
            exists = self.db.execute(
                "SELECT chunk_id FROM compressed_chunks WHERE sub_ids = ?", (packed,)
            ).fetchone()

            if exists:
                self.db.execute(
                    "UPDATE compressed_chunks SET freq = ? WHERE chunk_id = ?",
                    (freq, exists[0])
                )
            else:
                last = self.db.execute("SELECT MAX(chunk_id) FROM compressed_chunks").fetchone()[0]
                new_id = (last + 1) if last else CHUNK_BASE
                self.db.execute(
                    "INSERT INTO compressed_chunks (chunk_id, sub_ids, freq) VALUES (?, ?, ?)",
                    (new_id, packed, freq)
                )
                created += 1
        self.db.commit()
        return created

    def compress_sequence(self, id_list):
        """บีบอัดลำดับตัวเลขยาว ๆ ให้สั้นลงด้วยรหัสประสบการณ์ที่เรียนรู้ไว้"""
        if len(id_list) < 2:
            return list(id_list)

        chunk_map = {}
        for cid, blob in self.db.execute("SELECT chunk_id, sub_ids FROM compressed_chunks"):
            pair = tuple(self.unpack_ids(blob))
            chunk_map[pair] = cid

        if not chunk_map:
            return list(id_list)

        compressed = []
        i = 0
        n = len(id_list)
        while i < n:
            if i + 1 < n and (id_list[i], id_list[i + 1]) in chunk_map:
                compressed.append(chunk_map[(id_list[i], id_list[i + 1])])
                i += 2
            else:
                compressed.append(id_list[i])
                i += 1
        return compressed

    def decompress_sequence(self, id_list):
        """ขยายรหัสประสบการณ์กลับเป็นลำดับตัวเลขเต็ม"""
        rev_map = {}
        for cid, blob in self.db.execute("SELECT chunk_id, sub_ids FROM compressed_chunks"):
            rev_map[cid] = self.unpack_ids(blob)

        expanded = []
        for x in id_list:
            if x in rev_map:
                expanded.extend(rev_map[x])
            else:
                expanded.append(x)
        return expanded

    def save_experience(self, zone_table, seq_ids, result_ids, score=1.0):
        """บีบอัดและบันทึกลำดับประสบการณ์ลงตาราง exp_* (เช่น exp_th, exp_code, exp_num)"""
        comp_seq = self.to_compact_str(self.compress_sequence(seq_ids))
        comp_res = self.to_compact_str(self.compress_sequence(result_ids))
        last_id = self.db.execute(f"SELECT MAX(id) FROM {zone_table}").fetchone()[0]
        next_id = (last_id + 1) if last_id else 1

        self.db.execute(
            f"INSERT INTO {zone_table} (id, seq, result, score) VALUES (?, ?, ?, ?)",
            (next_id, comp_seq, comp_res, score)
        )
        self.db.commit()
        return next_id

# =====================================================================
# ส่วนที่ 10 (เพิ่มต่อท้าย): แทนที่ numpy สำหรับ BPE, Brain และ safetensors
# 100% Pure Python — ใช้ Counter, list, abs และ struct เท่านั้น
# =====================================================================
INT64 = "I64"
FLOAT32 = "F32"
_FMT_OF_DTYPE = {INT64: "q", FLOAT32: "f"}


def _flatten_any(data):
    """คลี่ list ซ้อนหลายชั้นให้เป็นลิสต์แบน 1 มิติ"""
    out = []
    for item in data:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten_any(item))
        else:
            out.append(item)
    return out


def _shape_of(data):
    """คืนขนาด (shape) ของ list 1 มิติ หรือ 2 มิติ"""
    if not isinstance(data, (list, tuple)):
        return ()
    if len(data) == 0:
        return (0,)
    if isinstance(data[0], (list, tuple)):
        return (len(data), len(data[0]))
    return (len(data),)


def _reshape_list(flat, shape):
    """ประกอบลิสต์แบนกลับเป็นรูปร่าง 1 มิติ หรือ 2 มิติ"""
    if len(shape) == 1:
        return list(flat[: shape[0]])
    if len(shape) == 2:
        rows, cols = shape
        return [list(flat[r * cols : (r + 1) * cols]) for r in range(rows)]
    raise ValueError(f"รองรับเฉพาะ 1 มิติ และ 2 มิติ (ได้รับ shape={shape})")


# ---------- 10.1 แทนที่ Tokenizer.learn และ _merge_all ----------
def count_adjacent_pairs(seq, min_valid_id=5):
    """นับความถี่คู่ตัวเลขติดกัน (แทน np.unique + argmax)
    คืน ((left_id, right_id), count) ของคู่ที่พบบ่อยที่สุด หรือ (None, 0)"""
    pair_counts = Counter()
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        if a >= min_valid_id and b >= min_valid_id:
            pair_counts[(a, b)] += 1
    if not pair_counts:
        return None, 0
    return pair_counts.most_common(1)[0]


def merge_pair_seq(seq, a, b, out_id):
    """ยุบคู่ (a, b) ทุกจุดในสายจากซ้ายไปขวา (แทน np.where + np.delete)"""
    merged = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            merged.append(out_id)
            i += 2
        else:
            merged.append(seq[i])
            i += 1
    return merged


# ---------- 10.2 แทนที่การทำงานของ Brain (บวกลบเท่านั้น) ----------
def zeros_1d(length, fill=0):
    """สร้างลิสต์ 1 มิติ (แทน np.zeros)"""
    return [fill] * int(length)


def apply_slot_mask(vec, mask):
    """พลิกเครื่องหมายตามหน้ากากตำแหน่ง (แทน np.where(mask > 0, v, -v))"""
    return [v if m > 0 else -v for v, m in zip(vec, mask)]


def clip_vec_inplace(vec, low, high):
    """คุมเพดานค่าในช่วง [low, high] แบบแก้ค่าเดิมทันที (แทน np.clip(..., out=c))"""
    for i, v in enumerate(vec):
        if v < low:
            vec[i] = low
        elif v > high:
            vec[i] = high
    return vec


def manhattan_distances(table_2d, ctx_vec):
    """ระยะแมนฮัตตันของทุกแถวเทียบกับบริบท (แทน np.abs(E - c).sum(axis=1))"""
    return [sum(abs(e - c) for e, c in zip(row, ctx_vec)) for row in table_2d]


def sign_diff(ctx_vec, target_vec):
    """ทิศทางขยับ +1 / 0 / -1 ทีละช่อง (แทน np.sign(c - e))"""
    out = []
    for c, e in zip(ctx_vec, target_vec):
        diff = c - e
        if diff > 0:
            out.append(1)
        elif diff < 0:
            out.append(-1)
        else:
            out.append(0)
    return out


def argsort_asc(values):
    """คืนลำดับ index จากค่าน้อยไปมาก (แทน np.argsort)"""
    return sorted(range(len(values)), key=lambda i: values[i])


def count_table_changes(table_old, table_new):
    """คืน (จำนวนแถวที่ขยับ, ผลรวม |new - old| ทั้งตาราง) แทน count_nonzero + abs.sum"""
    moved_rows = 0
    total_delta = 0
    for old_row, new_row in zip(table_old, table_new):
        row_delta = sum(abs(b - a) for a, b in zip(old_row, new_row))
        if row_delta > 0:
            moved_rows += 1
            total_delta += row_delta
    return moved_rows, total_delta


# ---------- 10.3 แทนที่ tobytes / frombuffer / reshape / astype / array_equal ----------
def pack_tensor_bytes(data, dtype=INT64):
    """แปลงลิสต์ 1D/2D เป็นไบต์ดิบพร้อม shape (แทน arr.tobytes() + astype)"""
    fmt_char = _FMT_OF_DTYPE[dtype]
    shape = _shape_of(data)
    flat = _flatten_any(data)
    casted = [float(x) if dtype == FLOAT32 else int(x) for x in flat]
    raw = struct.pack(f"<{len(casted)}{fmt_char}", *casted) if casted else b""
    return raw, list(shape)


def unpack_tensor_bytes(raw_bytes, shape, dtype=INT64):
    """อ่านไบต์ดิบกลับเป็นลิสต์ 1D/2D ตาม shape (แทน np.frombuffer + reshape)"""
    fmt_char = _FMT_OF_DTYPE[dtype]
    elem_size = struct.calcsize(f"<{fmt_char}")
    count = len(raw_bytes) // elem_size
    flat = list(struct.unpack(f"<{count}{fmt_char}", raw_bytes)) if count else []
    return _reshape_list(flat, shape)


def cast_tensor(data, dtype=FLOAT32):
    """แปลงชนิดข้อมูลทั้ง 1D/2D (แทน arr.astype)"""
    conv = float if dtype == FLOAT32 else int
    if data and isinstance(data[0], (list, tuple)):
        return [[conv(v) for v in row] for row in data]
    return [conv(v) for v in data]


def tensors_equal(a, b):
    """เทียบข้อมูล 1D/2D ว่าตรงกันทุกช่องไหม (แทน np.array_equal)"""
    return _shape_of(a) == _shape_of(b) and _flatten_any(a) == _flatten_any(b)


if __name__ == "__main__":
    run_demo()
