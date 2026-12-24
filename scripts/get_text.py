#!/usr/bin/env python3
"""長文テスト用の文章を作る。青空文庫の『吾輩は猫である』から、ルビ・注記・前書き・奥付を外す。
usage: get_text.py 789_ruby_5639.zip neko.txt"""
import re, sys, zipfile

z = zipfile.ZipFile(sys.argv[1])
t = z.read(z.namelist()[0]).decode("cp932").replace("\r\n", "\n")
t = re.split(r"-{20,}\n", t)[2]                 # 記号の説明より後ろ
t = t.split("\n底本：")[0]                       # 奥付より前
t = re.sub(r"《[^》]*》|［＃[^］]*］|｜", "", t).strip()
open(sys.argv[2], "w", encoding="utf-8", newline="").write(t)
print(len(t), "文字")
