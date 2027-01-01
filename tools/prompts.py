"""Generate public synthetic contexts. The collector keeps the first tokens plus the full question."""
from pathlib import Path
import sys

def prompts():
    # Arithmetic expressions, not random seeds, make these fixtures portable.
    yield "inventory", "".join(
        f"Day {i}, store {chr(65+i%6)}: received {5+37*i%43} notebooks, "
        f"sold {1+17*i%31}, damaged {i%3}.\n" for i in range(1, 200)
    ), ("Use the first 24 complete entries only. Each store starts with 80 notebooks. "
        "Write a day-by-day audit with opening stock, arithmetic, closing stock, "
        "and explanations. Then give a table by store and check the totals.")
    yield "systems", "".join(
        f"Request {i}: shard={i%7} status={503 if i%11==0 else 200} "
        f"queue_ms={13*i%61} service_ms={3+19*i%83} bytes={64*(1+i%18)}\n"
        for i in range(1, 200)
    ), ("Write a Python 3 program to parse this log, ignoring incomplete lines. "
        "Compute per-shard latency percentiles and error rates. Explain the data structures, "
        "provide complete unit tests, and discuss backpressure and retries.")
    places = ["溪口", "樹林", "草坡", "池塘", "山腰", "果園", "河岸"]
    yield "nature", "".join(
        f"第{i}天在{places[i%7]}觀察，氣溫{15+i*7%14}度，風速{i*3%8}公尺每秒，"
        f"記錄到{1+i*13%17}隻鳥和{i*5%13}隻蝴蝶。\n" for i in range(1, 160)
    ), ("請用繁體中文為國小高年級學生寫一篇自然觀察故事，根據上面前十六天的完整紀錄，"
        "每天各寫一段有情節的日記，加入對話與觀察細節，最後設計一堂戶外課和五個附解答的問題。")

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    for name, context, question in prompts():
        (out / (name + ".txt")).write_text(question + "\n" + context, encoding="utf-8")
