import copy
import os
import sys


def _load_dotenv_if_available() -> None:
    if os.getenv("MABQ_DISABLE_DOTENV", "").strip().lower() in ("1", "true", "yes", "on"):
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        project_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
        cwd_env = os.path.join(os.getcwd(), ".env")
        if os.path.isfile(project_env) or os.path.isfile(cwd_env):
            print(
                "WARNING: .env file found, but python-dotenv is not installed; .env will not be loaded. "
                "Install it with: pip install python-dotenv",
                file=sys.stderr,
            )
        return

    # .env dosyasını yükle; mevcut OS ortam değişkenleri her zaman öncelikli kalır
    load_dotenv(override=False)


_load_dotenv_if_available()


def _env_str(name: str, default: str) -> str:
    val = os.getenv(name)
    return default if val is None or not val.strip() else val.strip()


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return float(val.strip())


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# Sağlayıcıdan bağımsız (hibrit) LLM ayarları — varsayılan: lokal Ollama
LLM_PROVIDER = _env_str("LLM_PROVIDER", "ollama").lower()   # "ollama" | "openai_compat"
MODEL = _env_str("LLM_MODEL", "qwen3:8b")                   # eval/run_eval.py bunu --model ile değiştirir
NUM_CTX = _env_int("LLM_NUM_CTX", 6144)

# OpenAI-uyumlu API ayarları (NVIDIA NIM, DeepSeek, OpenRouter vb.)
LLM_BASE_URL = _env_str("LLM_BASE_URL", "")
LLM_API_KEY = _env_str("LLM_API_KEY", "")
LLM_TIMEOUT_SEC = _env_float("LLM_TIMEOUT_SEC", 120.0)
LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 4)
LLM_BACKOFF_BASE_SEC = _env_float("LLM_BACKOFF_BASE_SEC", 2.0)
LLM_BACKOFF_MAX_SEC = _env_float("LLM_BACKOFF_MAX_SEC", 60.0)
LLM_REQUEST_DELAY_SEC = _env_float("LLM_REQUEST_DELAY_SEC", 0.0)
LLM_MAX_TOKENS = max(0, _env_int("LLM_MAX_TOKENS", 0))      # 0 -> istekte max_tokens gönderme (sağlayıcı varsayılanı)
LLM_MAX_WORKERS = max(1, _env_int("LLM_MAX_WORKERS", 1))    # lokal Ollama varsayılanı 1; bulut preset'leri 3
LLM_ENABLE_THINKING = _env_str("LLM_ENABLE_THINKING", "").lower()  # "" (preset varsayılanı) | "true" | "false"
LLM_LOG_CALLS = _env_bool("LLM_LOG_CALLS", False)           # True ise çağrı başına gizli-bilgisiz özet satırı yaz
LLM_JSON_MODE = _env_str("LLM_JSON_MODE", "auto").lower()   # "auto" | "json_object" | "json_schema" | "none"
LLM_HTTP_REFERER = _env_str("LLM_HTTP_REFERER", "")
LLM_APP_TITLE = _env_str("LLM_APP_TITLE", "MABQ")
LLM_PRESET = _env_str("LLM_PRESET", "")
ACTIVE_LLM_PRESET = ""
LLM_EXTRA_BODY: dict = {}
ALLOW_CLOUD_QUIZ = _env_bool("ALLOW_CLOUD_QUIZ", False)     # Canlı quiz'de bulut API kilidi (varsayılan kapalı)
SESSIONS_DIR = _env_str("MABQ_SESSIONS_DIR", "data/sessions")
# "Ready Books" listesinde aynı kitabın eski/deney test sürümlerini gizle (dosyalar silinmez)
HIDDEN_READY_BOOK_SLUGS: frozenset[str] = frozenset({
    "peter_rabbit_auto",
    "peter_rabbit_faz2",
    "vr_ds_flash",
    "vr_ds_flash_2",
    "vr_nim3",
})
SHOW_ALL_READY_BOOKS = _env_bool("MABQ_SHOW_ALL_READY_BOOKS", False)

# İsimli LLM model kısayolları (şifresiz katalog; anahtarlar yalnızca ortam değişkenlerinden okunur)
LLM_PRESETS: dict[str, dict] = {
    "local": {
        "provider": "ollama",
        "base_url": "",
        "model": "qwen3:8b",
        "api_key_env": "",
        "request_delay_sec": 0.0,
        "max_workers": 1,
        "max_tokens": 0,
        "extra_body": {},
    },
    "ds-flash": {
        "provider": "openai_compat",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "api_key_env": "DEEPSEEK_API_KEY",
        "request_delay_sec": 0.2,
        "max_workers": 3,
        "max_tokens": 2048,
        "extra_body": {},
    },
    "ds-pro": {
        "provider": "openai_compat",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-v4-pro",
        "api_key_env": "DEEPSEEK_API_KEY",
        "request_delay_sec": 0.2,
        "max_workers": 3,
        "max_tokens": 4096,
        "extra_body": {},
    },
    "nvidia1": {
        "provider": "openai_compat",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "api_key_env": "NVIDIA_API_KEY",
        "request_delay_sec": 1.6,
        "max_workers": 3,
        "max_tokens": 2048,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    "nvidia2": {
        "provider": "openai_compat",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "deepseek-ai/deepseek-v4.1-flash",
        "api_key_env": "NVIDIA_API_KEY",
        "request_delay_sec": 1.6,
        "max_workers": 3,
        "max_tokens": 2048,
        # DENEYSEL: NVIDIA NIM 2.1.7 dokümanı (DeepSeek-V4.1-Flash bölümü) chat_template_kwargs {"thinking": false}
        # kullanır; enable_thinking ile birlikte gönderilmez, LLM_ENABLE_THINKING=true ile kapatılabilir.
        "extra_body": {"chat_template_kwargs": {"thinking": False}},
        "experimental_extra_body": True,
    },
    "nvidia3": {
        "provider": "openai_compat",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "api_key_env": "NVIDIA_API_KEY",
        "request_delay_sec": 1.6,
        "max_workers": 3,
        "max_tokens": 2048,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
}

_PROFILE_FIELD_MAP: tuple[tuple[str, str, type], ...] = (
    ("PROVIDER", "LLM_PROVIDER", str),
    ("MODEL", "MODEL", str),
    ("NUM_CTX", "NUM_CTX", int),
    ("BASE_URL", "LLM_BASE_URL", str),
    ("API_KEY", "LLM_API_KEY", str),
    ("TIMEOUT_SEC", "LLM_TIMEOUT_SEC", float),
    ("MAX_RETRIES", "LLM_MAX_RETRIES", int),
    ("BACKOFF_BASE_SEC", "LLM_BACKOFF_BASE_SEC", float),
    ("BACKOFF_MAX_SEC", "LLM_BACKOFF_MAX_SEC", float),
    ("REQUEST_DELAY_SEC", "LLM_REQUEST_DELAY_SEC", float),
    ("MAX_TOKENS", "LLM_MAX_TOKENS", int),
    ("MAX_WORKERS", "LLM_MAX_WORKERS", int),
    ("ENABLE_THINKING", "LLM_ENABLE_THINKING", str),
    ("LOG_CALLS", "LLM_LOG_CALLS", bool),
    ("JSON_MODE", "LLM_JSON_MODE", str),
    ("HTTP_REFERER", "LLM_HTTP_REFERER", str),
    ("APP_TITLE", "LLM_APP_TITLE", str),
)


def _resolve_preset_api_key(api_key_env: str, profile: str | None = None) -> str:
    """Bulut preset'i için API anahtarını ortam değişkeninden (geriye dönük fallback ile) oku."""
    env_name = api_key_env.strip()
    if not env_name:
        return ""
    candidates = [env_name]
    if profile and profile.strip():
        candidates.append(f"LLM_{profile.strip().upper()}_API_KEY")
    candidates.append("LLM_API_KEY")
    for var_name in candidates:
        val = os.getenv(var_name)
        if val is not None and val.strip():
            return val.strip()
    return ""


def apply_llm_preset(preset_name: str, profile: str | None = None) -> dict:
    """İsimli LLM kısayolunu aktif config değerlerine uygula."""
    key = preset_name.strip().lower()
    if key not in LLM_PRESETS:
        valid = ", ".join(LLM_PRESETS.keys())
        raise ValueError(f"Unknown LLM preset {preset_name!r}. Valid presets: {valid}")
    preset = LLM_PRESETS[key]
    globals()["LLM_PROVIDER"] = str(preset["provider"]).strip().lower()
    globals()["MODEL"] = str(preset["model"]).strip()
    globals()["LLM_BASE_URL"] = str(preset["base_url"]).strip()
    globals()["LLM_API_KEY"] = _resolve_preset_api_key(str(preset["api_key_env"]), profile=profile)
    globals()["LLM_REQUEST_DELAY_SEC"] = float(preset["request_delay_sec"])
    globals()["LLM_EXTRA_BODY"] = copy.deepcopy(preset.get("extra_body", {}))
    # Açıkça env ile verilmişse LLM_MAX_WORKERS / LLM_MAX_TOKENS preset değerini ezebilir
    env_workers = os.getenv("LLM_MAX_WORKERS")
    if env_workers is not None and env_workers.strip():
        globals()["LLM_MAX_WORKERS"] = max(1, int(env_workers.strip()))
    else:
        globals()["LLM_MAX_WORKERS"] = max(1, int(preset.get("max_workers", 1)))
    env_max_tokens = os.getenv("LLM_MAX_TOKENS")
    if env_max_tokens is not None and env_max_tokens.strip():
        globals()["LLM_MAX_TOKENS"] = max(0, int(env_max_tokens.strip()))
    else:
        globals()["LLM_MAX_TOKENS"] = max(0, int(preset.get("max_tokens", 0)))
    env_thinking = os.getenv("LLM_ENABLE_THINKING")
    if env_thinking is not None and env_thinking.strip():
        globals()["LLM_ENABLE_THINKING"] = env_thinking.strip().lower()
    globals()["ACTIVE_LLM_PRESET"] = key
    return copy.deepcopy(preset)


def format_llm_presets() -> str:
    """Mevcut LLM kısayollarını anahtar değeri sızdırmadan tablo metni olarak döndür."""
    headers = ("ad", "sağlayıcı", "model", "delay", "anahtar_değişkeni", "durum")
    rows: list[tuple[str, str, str, str, str, str]] = []
    for name, spec in LLM_PRESETS.items():
        env_name = str(spec["api_key_env"]).strip()
        if not env_name:
            key_col = "-"
            status_col = "-"
        else:
            key_col = env_name
            raw = os.getenv(env_name)
            status_col = "set" if (raw is not None and raw.strip()) else "missing"
        rows.append((
            name,
            str(spec["provider"]),
            str(spec["model"]),
            f"{float(spec['request_delay_sec']):.1f}s",
            key_col,
            status_col,
        ))
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]
    fmt = lambda cols: " | ".join(cols[i].ljust(widths[i]) for i in range(len(cols)))
    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([fmt(headers), sep, *(fmt(r) for r in rows)])


def apply_llm_profile(profile: str, *, ignore_preset: bool = False) -> bool:
    """Opsiyonel LLM_<PROFILE>_PRESET ve LLM_<PROFILE>_* ortam değişkenlerini aktif config'e uygula."""
    prefix = f"LLM_{profile.strip().upper()}_"
    applied = False
    if not ignore_preset:
        preset_raw = os.getenv(prefix + "PRESET")
        if preset_raw is not None and preset_raw.strip():
            apply_llm_preset(preset_raw, profile=profile)
            applied = True
    for suffix, attr, caster in _PROFILE_FIELD_MAP:
        raw = os.getenv(prefix + suffix)
        if raw is None or not raw.strip():
            continue
        cleaned = raw.strip()
        if attr in ("LLM_PROVIDER", "LLM_JSON_MODE", "LLM_ENABLE_THINKING"):
            val = cleaned.lower()
        elif caster is bool:
            val = cleaned.lower() in ("1", "true", "yes", "on")
        elif caster is int:
            val = int(cleaned)
            if attr == "LLM_MAX_WORKERS":
                val = max(1, val)
            elif attr == "LLM_MAX_TOKENS":
                val = max(0, val)
        elif caster is float:
            val = float(cleaned)
        else:
            val = cleaned
        globals()[attr] = val
        applied = True
    return applied


if LLM_PRESET:
    apply_llm_preset(LLM_PRESET)


NUM_QUESTIONS = 9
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
PLANNER_DEDUP_REF_CONTAINMENT = 0.50    # referans cevap kapsama (containment) tekilleştirme eşiği
PLANNER_DEDUP_REF_MIN_SHARED = 2        # referans containment için en az ortak (karakter adı dışı) kelime
PLANNER_CROSS_LEAK_OVERLAP = 0.50       # bir sorunun başka sorunun yeni cevap kelimelerini ele verme eşiği
PLANNER_CROSS_LEAK_MIN_NOVEL = 2        # cross-leak hesabı için referanstaki minimum yeni anlamlı kelime
PLANNER_MAX_RETRY_ROUNDS = 2       # eksik seviyeler için azami hedefli retry turu
PLANNER_ROUNDTRIP_MIN_OVERLAP = 0.40    # round-trip hızlı geçiş için content-token kapsama eşiği

# Evaluator bağlam ve varsayılan mod ayarları (FAZ 3.5 A/B sonrası FAZ 4 terfisi)
EVAL_MODE = "checklist"            # "rubric" veya "checklist" (FAZ 3.5: Acc 0.86, κ 0.77, Wκ 0.88)
EVAL_USE_PARAGRAPH = True          # True ise evidence_paragraph bağlamı kullanılır (yoksa evidence fallback)
EVAL_PARAGRAPH_TARGET_WORDS = 120  # kısa paragraflarda komşu paragraf ekleme hedef kelime sayısı
EVAL_PARAGRAPH_MAX_WORDS = 200     # uzun paragraflarda bağlam kırpma kelime tavanı