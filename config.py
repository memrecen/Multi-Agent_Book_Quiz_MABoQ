MODEL = "qwen3:8b"        # eval/run_eval.py bunu --model ile değiştirir
NUM_CTX = 6144
NUM_QUESTIONS = 8
MAX_FOLLOWUPS = 1         # soru başına takip hakkı
EVAL_VOTES = 1            # 3 yaparsan değerlendirici 3 kez çalışır, medyan alınır
OUTPUT_LANGUAGE = "English"  # rapor dili ("Turkish" yapabilirsin)
CANDIDATES_PER_CHUNK = 5   # her bölümden kaç aday soru üretilsin

# Uzun kitap Analyzer ayarları (FAZ 1 + FAZ 4.5)
CHUNK_MAX_WORDS = 550              # alt parça başına hedef kelime sınırı (~500-600)
ANALYZER_MERGE_GROUP_SIZE = 5      # Map-Reduce ara birleştirme grup boyutu
ANALYZER_MAX_INPUT_TOKENS = 3072   # NUM_CTX=6144 için %50 güvenli girdi token bütçesi
ROLLING_CONTEXT_MAX_CHARS = 900    # önceki parça bağlamı karakter tavanı
KEY_DETAIL_MIN_COVERAGE = 0.70     # key_details kelime kapsama eşiği (eval_pipeline ile aynı)
ANALYZER_MIN_FRONTMATTER_WORDS = 80   # ch 0 ön-metin alt sınırı (kapak/baskı/içindekiler filtresi)
ANALYZER_MIN_TAIL_CHUNK_WORDS = 50    # bölüm sonu minik kuyruk parça birleştirme eşiği

# LLM dayanıklılık ayarları (FAZ 4.5)
LLM_JSON_RETRY_TEMPERATURE = 0.25  # chat_json retry turlarında temperature=0.0 takılmasını kırma tabanı

# Planner ön filtre, tekilleştirme, round-trip ve uzun kitap bütçe ayarları (FAZ 2)
PLANNER_TARGET_CANDIDATES = 28     # orta/uzun kitaplarda hedef toplam aday havuzu (~24-32)
PLANNER_MAX_CHUNKS = 10            # ilk turda örneklenecek azami parça sayısı
PLANNER_SHORT_CHUNK_WORDS = 120    # bu kelime sayısının altındaki parçalarda aday tavanı düşürülür
PLANNER_SHORT_CHUNK_MAX_CANDIDATES = 2
PLANNER_MIN_EVIDENCE_WORDS = 5     # kanıt için minimum kelime sayısı (eval_pipeline ile aynı)
PLANNER_MAX_REF_WORDS = 15         # (optional: ...) hariç çekirdek referans cevap kelime sınırı
PLANNER_MAX_REF_WORDS_TOTAL = 22   # (optional: ...) dahil toplam referans cevap kelime tavanı
PLANNER_DEDUP_EVIDENCE_JACCARD = 0.60   # kanıt tekilleştirme Jaccard eşiği (eval_pipeline ile aynı)
PLANNER_DEDUP_QUESTION_JACCARD = 0.70   # soru metni tekilleştirme Jaccard eşiği
PLANNER_MAX_RETRY_ROUNDS = 2       # eksik seviyeler için azami hedefli retry turu
PLANNER_ROUNDTRIP_MIN_OVERLAP = 0.40    # round-trip hızlı geçiş için content-token kapsama eşiği

# Evaluator bağlam ve varsayılan mod ayarları (FAZ 3.5 A/B sonrası FAZ 4 terfisi)
EVAL_MODE = "checklist"            # "rubric" veya "checklist" (FAZ 3.5: Acc 0.86, κ 0.77, Wκ 0.88)
EVAL_USE_PARAGRAPH = True          # True ise evidence_paragraph bağlamı kullanılır (yoksa evidence fallback)
EVAL_PARAGRAPH_TARGET_WORDS = 120  # kısa paragraflarda komşu paragraf ekleme hedef kelime sayısı
EVAL_PARAGRAPH_MAX_WORDS = 200     # uzun paragraflarda bağlam kırpma kelime tavanı