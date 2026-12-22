Ai_สร้างตัวเลข 4 (Automatic Number-Generating AI for Thai & English)

A lightweight, deterministic language AI model powered by automatic 32-dimensional numerical encoding. Designed to train and interact in both Thai and English, running efficiently on standard CPUs and mobile devices.

Key Features

• Zero Heavy Dependencies: Does not require numpy or matrix multiplication.
• Deterministic: Generates consistent results without randomness.
• CPU & Mobile Friendly: Lightweight architecture ideal for mobile CPUs and further development.

Required Files

Ensure all of the following files are placed in the same directory:
1. Ai_สร้างตัวเลข4.py (Main script)
2. pylator.py (Helper library)
3. thai_words.txt (Vocabulary list)

Usage

1. Training
Prepare a corpus file (e.g., corpus_th.txt) formatted as "question|answer" per line or plain sentences:
bash
# Continue training from existing brain
python Ai_สร้างตัวเลข4.py train --corpus corpus_th.txt

# Recalculate numbers from scratch (keeping existing word codes)
python Ai_สร้างตัวเลข4.py train --corpus corpus_th.txt --fresh
ใช้โค้ดอย่างระมัดระวัง
2. Chat & Text Generation
bash
# Interactive chat mode
python Ai_สร้างตัวเลข4.py chat

# Generate text from a prompt
python Ai_สร้างตัวเลข4.py generate --text "สวัสดี"
ใช้โค้ดอย่างระมัดระวัง
3. Evaluation & Utilities
bash
python Ai_สร้างตัวเลข4.py eval
python Ai_สร้างตัวเลข4.py info
python Ai_สร้างตัวเลข4.py selftest

# Migrate from an older database version
python Ai_สร้างตัวเลข4.py migrate --old brain_v2_old.db --out corpus_th.txt
ใช้โค้ดอย่างระมัดระวัง

คู่มือภาษาไทย (Thai Documentation)

โมเดล AI ประมวลผลภาษาที่ทำงานด้วยระบบการสร้างและคำนวณรหัสตัวเลขอัตโนมัติ (32 มิติ) รองรับการเทรนและโต้ตอบทั้ง ภาษาไทยและภาษาอังกฤษ ออกแบบมาให้ทำงานได้อย่างรวดเร็วบน CPU ทั่วไปและอุปกรณ์พกพา

จุดเด่นของระบบ

• ไม่ต้องพึ่งพาไลบรารีหนัก: ไม่ใช้ numpy และไม่ใช้การคูณเมทริกซ์ (ใช้การคำนวณพื้นฐานที่เบาและเร็ว)
• ทำงานแบบกำหนดค่าได้ (Deterministic): ไม่ใช้การสุ่มคำตอบ
• รันบน CPU ได้ทันที: เหมาะสำหรับนำไปพัฒนาต่อหรือใช้งานบนมือถือและคอมพิวเตอร์ทั่วไป

ไฟล์ที่ต้องมีในโฟลเดอร์เดียวกัน

1. Ai_สร้างตัวเลข4.py (ไฟล์โปรแกรมหลัก)
2. pylator.py (ไลบรารีเสริม)
3. thai_words.txt (คลังคำศัพท์)


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ai_สร้างตัวเลข 4 : ไม่สุ่ม ไม่ใช้ numpy ไม่คูณเมทริกซ์ 32 มิติ รันบน CPU
ต้องมีในโฟลเดอร์เดียวกัน: pylator.py และ thai_words.txt

  python Ai_สร้างตัวเลข4.py train --corpus corpus_th.txt   (เทรนต่อจากสมองเดิม)
  python Ai_สร้างตัวเลข4.py train --corpus corpus_th.txt --fresh  (คิดเลขใหม่ รหัสคำเดิม)
  python Ai_สร้างตัวเลข4.py chat | generate --text "สวัสดี" | eval | info | selftest
  python Ai_สร้างตัวเลข4.py migrate --old brain_v2_old.db --out corpus_th.txt
คลังความรู้: บรรทัดละ "คำถาม|คำตอบ" หรือประโยคธรรมดา
"""
import argparse
import json
import os
import re
import shutil
import sqlite3
import struct
import sys
import zlib
from operator import add, sub

import pylator as pl

WORKDIR = os.path.dirname(os.path.abspath(__file__))
WORDS_FILE = os.path.join(WORKDIR, "thai_words.txt")

DIM = 32
WINDOW = 4
RECENCY = (1, 2, 4, 8)      # บวกซ้ำแทนการคูณ
CAP = 127
ETA0 = 8
GEN_MAX = 30
MAX_MERGES = 200            # กฎรวมอักษร ใช้เฉพาะส่วนที่พจนานุกรมไม่รู้จัก
MIN_PAIR_FREQ = 3

SPECIALS = ["<pad>", "<bos>", "<eos>", "<sep>", "<unk>"]
PAD, BOS, EOS, SEP, UNK = range(5)
GTLD_MAGIC = b"GTLD32D\x06"


# ========== 1. ตัดคำ: thai_words.txt เป็นหลัก รวมอักษรเป็นตัวเสริม ==========
class Tokenizer:
    def __init__(self, words_file=WORDS_FILE):
        if not os.path.exists(words_file):
            raise SystemExit(f"ไม่พบ {words_file}")
        with open(words_file, encoding="utf-8-sig") as f:
            self.words = {w.strip(): 1 for w in f if w.strip()}
        # ให้ pylator.word_tokenize ใช้พจนานุกรมนี้แทน dict_code.json
        pl._DICT_CACHE = self.words
        pl._MAX_DICT_LEN = max(map(len, self.words), default=1)
        self.id2piece = list(SPECIALS)
        self.stoi = {p: i for i, p in enumerate(SPECIALS)}
        self.merges = []            # (ซ้าย, ขวา, ผลลัพธ์) เป็นสตริง

    def add(self, piece):
        """ออกรหัสถาวร: คำเก่าได้เลขเดิม คำใหม่ต่อท้ายเสมอ"""
        if piece not in self.stoi:
            self.stoi[piece] = len(self.id2piece)
            self.id2piece.append(piece)
        return self.stoi[piece]

    def _segment(self, text):
        """คืน [(เป็นคำที่รู้จักไหม, ชิ้น หรือ ลิสต์อักษรที่ตกหล่น)]"""
        out = []
        for part in re.split(r"(\s+|[A-Za-z]+|\d+(?:\.\d+)?)", text.strip()):
            if not part:
                continue
            if part.isspace():
                out.append((True, " "))
            elif re.fullmatch(r"[A-Za-z]+|\d+(?:\.\d+)?", part):
                out.append((True, part))
            else:
                for tok in pl.word_tokenize(part):
                    if tok in self.words:
                        out.append((True, tok))
                    elif out and not out[-1][0]:
                        out[-1][1].append(tok)
                    else:
                        out.append((False, [tok]))
        return out

    def learn(self, texts):
        """รวมคู่อักษรที่พบบ่อย เฉพาะช่วงที่ไม่อยู่ในพจนานุกรม"""
        flat = []
        for t in texts:
            for known, x in self._segment(t):
                if not known:
                    flat.extend(x)
                    flat.append(None)       # กันรวมข้ามช่วง
        ids = {None: 0}
        for ch in flat:
            ids.setdefault(ch, len(ids))
        names = list(ids)
        seq = [ids[c] for c in flat]
        while len(self.merges) < MAX_MERGES:
            pair, count = pl.count_adjacent_pairs(seq, min_valid_id=1)
            if count < MIN_PAIR_FREQ:
                break
            a, b = pair
            new = len(names)
            names.append(names[a] + names[b])
            self.merges.append((names[a], names[b], names[new]))
            seq = pl.merge_pair_seq(seq, a, b, new)

    def pieces(self, text):
        out = []
        for known, x in self._segment(text):
            if known:
                out.append(x)
                continue
            for a, b, ab in self.merges:
                x = pl.merge_pair_seq(x, a, b, ab)
            out.extend(x)
        return out

    def encode(self, text, grow=False):
        """grow=True เฉพาะตอนเทรน/สอน นอกนั้นคำใหม่เป็น <unk>"""
        f = self.add if grow else (lambda p: self.stoi.get(p, UNK))
        return [f(p) for p in self.pieces(text)]

    def decode(self, ids):
        return "".join(self.id2piece[i] for i in ids if i >= len(SPECIALS)).strip()


# ========== 2. ลายนิ้วมือ: เลขตั้งต้นจากรหัสคำ + อักษร (บวกลบล้วน) ==========
def _wrap(x, m):
    while x >= m:
        x -= m
    return x


def fingerprint(piece, word_id, dim=DIM):
    ring = [0] * dim
    pos = _wrap(word_id, dim)
    for k in range(dim):                      # โรยรหัสคำลงทุกช่อง
        ring[k] = _wrap(word_id + k + k + k + 1, 251)
    for order, ch in enumerate(piece):        # อักษรและลำดับอักษร
        code = _wrap(ord(ch), 251)
        pos = _wrap(pos + code + order + 1, dim)
        ring[pos] = _wrap(ring[pos] + code + order, 251)
    carry = word_id
    for _ in range(3):                        # กวนให้กระจายทั่ว 32 ช่อง
        for k in range(dim):
            carry = _wrap(_wrap(carry, 251) + ring[k] + ring[k - 1], 251)
            ring[k] = carry
    return [_wrap(v, 7) - 3 for v in ring]    # ช่วง [-3, 3]


# ========== 3. สมอง ==========
class Brain:
    def __init__(self, tok):
        self.tok = tok
        self.E, self.counts = [], []
        self.M = [[1 if v >= 0 else -1 for v in fingerprint(f"slot{r}", r + 1)]
                  for r in range(WINDOW)]

    def grow(self):
        """สร้างตัวเลขให้คำที่เพิ่งได้รหัส (เรียกตอนเทรนเท่านั้น)"""
        for i in range(len(self.E), len(self.tok.id2piece)):
            self.E.append(fingerprint(self.tok.id2piece[i], i))
            self.counts.append(0)

    def context(self, ids):
        c = [0] * DIM
        for r, tid in enumerate(reversed(ids[-WINDOW:])):
            v = pl.apply_slot_mask(self.E[tid], self.M[r])
            for _ in range(RECENCY[r]):
                c = [a + b for a, b in zip(c, v)]
        return pl.clip_vec_inplace(c, -CAP, CAP)

    def best(self, ids, banned=()):
        return self.best_from_vec(self.context(ids), banned)

    def best_from_vec(self, c, banned=()):
        """ใกล้สุด; เสมอกันเลือกความถี่สูง แล้วรหัสน้อย"""
        counts = self.counts
        found, near, freq = 0, None, 0
        for i, row in enumerate(self.E):
            dist = sum(map(abs, map(sub, row, c)))
            if (near is None or dist < near or (dist == near and counts[i] > freq)) \
                    and i not in banned:
                found, near, freq = i, dist, counts[i]
        return found

    def _move(self, tid, direction, times):
        row = self.E[tid]
        for _ in range(times):
            row = list(map(add, row, direction))
        self.E[tid] = pl.clip_vec_inplace(row, -CAP, CAP)

    def step(self, ctx, target, eta):
        c = self.context(ctx)
        pred = self.best_from_vec(c, (PAD, BOS, SEP, UNK))
        if pred == target:
            return True                        # ถูกแล้วไม่ขยับ
        self._move(target, pl.sign_diff(c, self.E[target]), eta)
        away = pl.sign_diff(c, self.E[pred])
        self._move(pred, [-d for d in away], eta)
        return False

    def train_stream(self, s, eta):
        return sum(self.step(s[max(0, i - WINDOW):i], s[i], eta)
                   for i in range(1, len(s)))

    def evaluate(self, streams):
        hit = n = 0
        for s in streams:
            for i in range(1, len(s)):
                hit += self.best(s[max(0, i - WINDOW):i], (PAD, BOS, SEP, UNK)) == s[i]
                n += 1
        return hit / n if n else 0.0

    def exact(self, streams):
        """จำนวนคู่ถาม-ตอบที่สร้างคำตอบได้ตรงทั้งประโยค"""
        ok = 0
        for s in streams:
            if SEP in s:
                k = s.index(SEP)
                ok += self.generate(s[1:k], expect=s[k + 1:-1]) == s[k + 1:-1]
        return ok

    def train(self, streams, epochs, eta0=ETA0, log=print, stop_exact=False):
        for s in streams:
            for t in s:
                self.counts[t] += 1
        pairs = sum(SEP in s for s in streams)
        best = ((self.exact(streams), self.evaluate(streams)), [r[:] for r in self.E])
        for ep in range(1, epochs + 1):
            eta = max(1, eta0 - _wrap(ep - 1, eta0))     # ก้าว 8..1 แล้ววนใหม่
            k = _wrap(ep - 1, len(streams))
            order = streams[k:] + streams[:k]            # หมุนลำดับแบบตายตัว
            for s in order:
                self.train_stream(s, eta)
            score = (self.exact(streams), self.evaluate(streams))
            if score > best[0]:
                best = (score, [r[:] for r in self.E])
            log(f"  ยุค {ep:3d}/{epochs} | คำถัดไป {score[1]:6.1%} | ตอบตรง {score[0]}/{pairs}")
            if score == (pairs, 1.0) or (stop_exact and score[0] == pairs):
                break
        self.E = best[1]
        return best[0][1]

    def generate(self, q_ids, max_len=GEN_MAX, expect=None):
        ids = [BOS] + [i for i in q_ids if i != UNK] + [SEP]
        out = []
        for _ in range(max_len):
            banned = {PAD, BOS, SEP, UNK}
            banned.update(t for t in out if out.count(t) >= 3)
            pick = self.best(ids, banned)
            if pick == EOS:
                break
            out.append(pick)
            ids.append(pick)
            if expect is not None and out != expect[:len(out)]:
                break                              # ผิดแล้ว ไม่ต้องสร้างต่อ
        return out


def stream_of(tok, q, a=None, grow=False):
    if a is None:
        return [BOS] + tok.encode(q, grow) + [EOS]
    return [BOS] + tok.encode(q, grow) + [SEP] + tok.encode(a, grow) + [EOS]


# ========== 4. บันทึก / โหลด ==========
def save_all(br, qa, taught, trained, d=WORKDIR):
    tok = br.tok
    conn = sqlite3.connect(os.path.join(d, "brain.db"))
    with conn:
        for t, cols in (("v4_tokens", "id INTEGER PRIMARY KEY, piece TEXT, count INTEGER"),
                        ("v4_merges", "rank INTEGER PRIMARY KEY, a TEXT, b TEXT, ab TEXT"),
                        ("v4_qa", "q TEXT PRIMARY KEY, a TEXT, taught INTEGER"),
                        ("v4_vectors", "id INTEGER PRIMARY KEY, vec TEXT"),
                        ("v4_meta", "key TEXT PRIMARY KEY, value TEXT")):
            conn.execute(f"DROP TABLE IF EXISTS {t}")
            conn.execute(f"CREATE TABLE {t} ({cols})")
        conn.executemany("INSERT INTO v4_tokens VALUES (?,?,?)",
                         [(i, p, br.counts[i]) for i, p in enumerate(tok.id2piece)])
        conn.executemany("INSERT INTO v4_merges VALUES (?,?,?,?)",
                         [(r, *m) for r, m in enumerate(tok.merges)])
        conn.executemany("INSERT INTO v4_qa VALUES (?,?,?)",
                         [(q, a, int(q in taught)) for q, a in qa.items()])
        conn.executemany("INSERT INTO v4_vectors VALUES (?,?)",
                         [(i, json.dumps(v)) for i, v in enumerate(br.E)])
        conn.execute("INSERT INTO v4_meta VALUES ('accuracy', ?)", (str(trained),))
    conn.close()

    with open(os.path.join(d, "trained_vectors.json"), "w", encoding="utf-8") as f:
        json.dump({"words": dict(zip(tok.id2piece, br.E)), "slot_masks": br.M},
                  f, ensure_ascii=False)
    dump = json.dumps({"pieces": tok.id2piece, "vectors": br.E, "slot_masks": br.M},
                      ensure_ascii=False).encode("utf-8")
    with open(os.path.join(d, "brain.gtld"), "wb") as f:
        f.write(GTLD_MAGIC + zlib.compress(dump, 9))

    header, blob = {}, b""
    for name, data in (("embeddings_int", br.E), ("token_counts", br.counts),
                       ("slot_masks", br.M)):
        raw, shape = pl.pack_tensor_bytes(data, pl.INT64)
        header[name] = {"dtype": "I64", "shape": shape,
                        "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) & 7)
    with open(os.path.join(d, "brain.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + blob)


def load_all(d=WORKDIR):
    """คืน (สมอง, qa, ชุดที่สอนสด, ความแม่น) หรือ None ถ้ายังไม่เคยเทรน"""
    path = os.path.join(d, "brain.db")
    if not os.path.exists(path):
        return None
    conn = sqlite3.connect(path)
    try:
        toks = conn.execute("SELECT piece, count FROM v4_tokens ORDER BY id").fetchall()
        merges = conn.execute("SELECT a, b, ab FROM v4_merges ORDER BY rank").fetchall()
        rows = conn.execute("SELECT q, a, taught FROM v4_qa ORDER BY rowid").fetchall()
        vecs = [json.loads(v) for (v,) in
                conn.execute("SELECT vec FROM v4_vectors ORDER BY id")]
        acc = float(conn.execute("SELECT value FROM v4_meta").fetchone()[0])
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()
    tok = Tokenizer()
    tok.id2piece = [p for p, _ in toks]
    tok.stoi = {p: i for i, p in enumerate(tok.id2piece)}
    tok.merges = merges
    br = Brain(tok)
    br.E, br.counts = vecs, [c for _, c in toks]
    return (br, {q: a for q, a, _ in rows}, {q for q, _, t in rows if t}, acc)


def need_brain():
    got = load_all()
    if not got:
        raise SystemExit("ยังไม่มีสมอง v4 ให้รัน train ก่อนครับ")
    return got


# ========== 5. คำสั่ง ==========
def train_lines(lines, epochs, fresh=False, d=WORKDIR, log=print):
    old = load_all(d)
    if old:
        br, old_qa, taught, _ = old
    else:
        br, old_qa, taught = Brain(Tokenizer()), {}, set()
    tok = br.tok
    qa, plain = {}, []
    for ln in lines:
        if "|" in ln:
            q, a = (x.strip() for x in ln.split("|", 1))
            qa[q] = a
        else:
            plain.append(ln)
    qa.update({q: old_qa[q] for q in taught})        # คำที่สอนสดไม่หาย
    texts = plain + [x for pair in qa.items() for x in pair]
    if not tok.merges:                               # ล็อกกฎไว้ คำเก่าจะตัดเหมือนเดิม
        tok.learn(texts)
    streams = [stream_of(tok, q, a, True) for q, a in qa.items()]
    streams += [stream_of(tok, s, grow=True) for s in plain]
    if not streams:
        raise SystemExit("คลังความรู้ว่างเปล่า")
    if fresh:
        br.E, br.counts = [], []
    else:
        br.counts = [0] * len(br.counts)
    br.grow()
    log(f"[train] {len(streams):,} สาย | คลังคำ {len(br.E):,} x {DIM} มิติ")
    acc = br.train(streams, epochs, log=log)
    save_all(br, qa, taught, acc, d)
    return br, qa, acc


def teach(br, qa, taught, q, a):
    """สอนสด + ทบทวนของเก่าสลับกัน กันลืม"""
    qa[q] = a
    taught.add(q)
    streams = [stream_of(br.tok, k, v, True) for k, v in qa.items()]
    br.grow()
    br.counts = [0] * len(br.E)
    br.train(streams, 120, log=lambda s: None, stop_exact=True)  # หยุดเมื่อตอบตรงครบทุกคู่
    save_all(br, qa, taught, br.evaluate(streams))
    return br.tok.decode(br.generate(br.tok.encode(q)))


def answer(br, text):
    calc = pl.auto_calculate(text)
    if calc["type"] in ("math", "clock", "date", "base", "compare"):
        return f"(เครื่องคิดเลข) {calc['summary']}"
    q = br.tok.encode(text)
    if all(i == UNK or br.tok.id2piece[i] == " " for i in q):
        return "ยังไม่รู้จักคำในประโยคนี้ พิมพ์ สอน:คำตอบ ได้ครับ"
    return br.tok.decode(br.generate(q)) or "(ยังตอบไม่ออก)"


def cmd_chat():
    br, qa, taught, _ = need_brain()
    print("พิมพ์คำถาม | สอน:คำตอบ | ตัวเลข:คำ | ออก")
    last = ""
    while True:
        try:
            text = input("คุณ: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("ออก", "exit", "q"):
            break
        if not text:
            continue
        if text.startswith("สอน:"):
            a = text[4:].strip()
            if last and a:
                print("AI ตอนนี้ตอบว่า:", teach(br, qa, taught, last, a))
        elif text.startswith("ตัวเลข:"):
            for i in br.tok.encode(text[7:].strip()):
                print(f"  [{i}] {br.tok.id2piece[i]}",
                      br.E[i] if i != UNK else "ยังไม่มีเลข")
        else:
            last = text
            print("AI:", answer(br, text))


def cmd_eval():
    br, qa, _, _ = need_brain()
    streams = [stream_of(br.tok, q, a) for q, a in qa.items()]
    if not qa:
        raise SystemExit("ไม่มีคู่ถาม-ตอบให้วัด")
    ok = sum(br.generate(br.tok.encode(q)) == br.tok.encode(a) for q, a in qa.items())
    print(f"ทายคำถัดไปถูก {br.evaluate(streams):.1%} | ตอบตรงทั้งประโยค {ok}/{len(qa)}")


def cmd_info():
    br, qa, taught, acc = need_brain()
    print(f"คลังคำ {len(br.E):,} | {DIM} มิติ | คู่ถาม-ตอบ {len(qa):,} "
          f"(สอนสด {len(taught)}) | ความแม่นล่าสุด {acc:.1%}")


def cmd_migrate(old, out):
    if not os.path.exists(old):
        raise SystemExit(f"ไม่พบ {old}")
    conn = sqlite3.connect(old)
    rows = conn.execute("SELECT q, a FROM qa_memory ORDER BY rowid").fetchall()
    conn.close()
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(f"{q}|{a}\n" for q, a in rows)
    print(f"ย้าย {len(rows)} คู่ -> {out}")


SAMPLE = ["สวัสดี|สวัสดีครับ ยินดีที่ได้รู้จักครับ",
          "สบายดีไหม|สบายดีครับ ขอบคุณมากครับ",
          "อากาศวันนี้เป็นอย่างไร|อากาศดีมาก แดดอบอุ่นสบายดี",
          "ชอบกินอะไร|ชอบกินผลไม้ไทยมากครับ",
          "ไปไหนมา|ไปตลาดมาครับ ซื้อผลไม้มาด้วยเยอะเลย",
          "สมองเป็นอย่างไร|สมองเรียนรู้ทุกวันและปรับตัวเองตลอดครับ"]


def cmd_selftest():
    dirs = [os.path.join(WORKDIR, f"_selftest{i}") for i in (1, 2)]
    results = []
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        br, qa, acc = train_lines(SAMPLE, 120, d=d, log=lambda s: None)
        results.append((br.E, acc))
    assert results[0] == results[1], "เทรน 2 รอบต้องได้เลขเท่ากันทุกช่อง"
    br2 = load_all(dirs[0])[0]
    assert br2.E == results[0][0], "โหลดกลับต้องเหมือนเดิม"
    ok = sum(br2.generate(br2.tok.encode(q)) == br2.tok.encode(a) for q, a in qa.items())
    for d in dirs:
        shutil.rmtree(d)
    assert "random" not in globals() and "numpy" not in sys.modules
    assert "random" not in vars(pl)
    print(f"PASS: เทรนซ้ำได้ผลเท่ากัน | ทายคำถัดไปถูก {results[0][1]:.1%} "
          f"| ตอบตรงทั้งประโยค {ok}/{len(qa)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("train")
    p.add_argument("--corpus", default="corpus_th.txt")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--fresh", action="store_true")
    sub.add_parser("generate").add_argument("--text", required=True)
    p = sub.add_parser("migrate")
    p.add_argument("--old", default="brain_v2_old.db")
    p.add_argument("--out", default="corpus_th.txt")
    for name in ("chat", "eval", "info", "selftest"):
        sub.add_parser(name)
    a = ap.parse_args()
    if a.cmd == "train":
        if not os.path.exists(a.corpus):
            raise SystemExit(f"ไม่พบ {a.corpus}")
        with open(a.corpus, encoding="utf-8-sig") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        _, _, acc = train_lines(lines, a.epochs, a.fresh)
        print(f"[train] บันทึกแล้ว ความแม่น {acc:.1%}")
    elif a.cmd == "generate":
        print(answer(need_brain()[0], a.text))
    elif a.cmd == "migrate":
        cmd_migrate(a.old, a.out)
    elif a.cmd == "eval":
        cmd_eval()
    elif a.cmd == "info":
        cmd_info()
    elif a.cmd == "selftest":
        cmd_selftest()
    else:
        cmd_chat()


if __name__ == "__main__":
    main()
