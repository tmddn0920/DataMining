"""실험 결과 CSV 저장 공통 함수."""
import csv

def write_csv(path, rows):
    if rows:
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
