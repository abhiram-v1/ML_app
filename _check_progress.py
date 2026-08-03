import json
from collections import Counter

rows = []
with open("optimization_memory/xgboost_trials.jsonl") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

task_counts = Counter(r["task_id"] for r in rows)
print(f"Total rows: {len(rows)}")
print(f"Total tasks: {len(task_counts)}")
print(f"Latest timestamp: {rows[-1]['created_at']}")
print()
print("Rows per task:")
for tid, cnt in sorted(task_counts.items()):
    print(f"  task {tid}: {cnt} rows")
