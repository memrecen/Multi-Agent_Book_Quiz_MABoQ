MODEL = "qwen3:8b"        # eval/run_eval.py bunu --model ile değiştirir
NUM_CTX = 6144
NUM_QUESTIONS = 8
MAX_FOLLOWUPS = 1         # soru başına takip hakkı
EVAL_VOTES = 1            # 3 yaparsan değerlendirici 3 kez çalışır, medyan alınır
OUTPUT_LANGUAGE = "English"  # rapor dili ("Turkish" yapabilirsin)
CANDIDATES_PER_CHUNK = 5   # her bölümden kaç aday soru üretilsin