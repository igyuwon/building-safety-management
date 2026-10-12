"""STT 없이 05~08 단계를 검증하기 위한 더미 인식 결과 생성."""
import json, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = yaml.safe_load((ROOT/"config/script.yaml").read_text(encoding="utf-8"))
segs=[]
for i,u in enumerate(S["utterances"]):
    m,s = u["t"].split(":")
    segs.append({"start": int(m)*60+int(s), "end": int(m)*60+int(s)+3, "text": u["text"]})
(ROOT/"out/json/stt.json").write_text(json.dumps(segs,ensure_ascii=False,indent=2),encoding="utf-8")
print(f"[smoke] 대본 {len(segs)}문장을 stt.json 으로 기록")
