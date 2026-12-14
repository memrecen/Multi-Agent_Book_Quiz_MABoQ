MODEL = "qwen3:8b"        # eval/run_eval.py bunu --model ile değiştirir
NUM_CTX = 6144
NUM_QUESTIONS = 8
MAX_FOLLOWUPS = 1         # soru başına takip hakkı
EVAL_VOTES = 1            # 3 yaparsan değerlendirici 3 kez çalışır, medyan alınır
OUTPUT_LANGUAGE = "English"  # rapor dili ("Turkish" yapabilirsin)
CANDIDATES_PER_CHUNK = 5   # her bölümden kaç aday soru üretilsin

# Uzun kitap Analyzer ayarları (FAZ 1)
CHUNK_MAX_WORDS = 550              # alt parça başına hedef kelime sınırı (~500-600)
ANALYZER_MERGE_GROUP_SIZE = 5      # Map-Reduce ara birleştirme grup boyutu
ANALYZER_MAX_INPUT_TOKENS = 3072   # NUM_CTX=6144 için %50 güvenli girdi token bütçesi
ROLLING_CONTEXT_MAX_CHARS = 900    # önceki parça bağlamı karakter tavanı
KEY_DETAIL_MIN_COVERAGE = 0.70     # key_details kelime kapsama eşiği (eval_pipeline ile aynı)