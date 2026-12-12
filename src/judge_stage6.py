"""Stage 6 (Optional): Local LLM-as-a-Judge (Few-Shot Multiple-Choice Arbiter) via LM Studio API.

Sends ONLY ambiguous/disputed dialogues (gray-zone probability or active span conflict)
to a local OpenAI-compatible LLM server (e.g., Qwen4-35B-A3B in LM Studio at http://127.0.0.1:1234)
in strict Multiple-Choice mode (selecting strictly from {NONE} U {model_candidates}).

Features:
- Per-vertical few-shot examples sourced strictly from train.csv (zero val.csv leakage).
- Concise reasoning prompt to keep latency low on thinking models.
- Supports both `content` and `reasoning_content` fields returned by LM Studio.
- Resumable JSONL response cache keyed by (prompt_version, chat_id, model, options);
  failed/unparsed responses are NOT cached so they automatically retry on re-run.
- Automatic ablation report on val.csv (Baseline vs Gray-only vs Conflict-only vs Both + per-vertical).
- Optional test.csv inference using saved Stage 5 artifacts -> submissions/stage6_judge_lgb_4fam/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.ensemble_stage3 import (
    _fmt,
    apply_platt_per_vertical,
    build_qwen_5fold_consensus,
    extract_dialogue_features,
)
from src.ensemble_stage4 import write_versioned_submission
from src.ensemble_stage5 import (
    apply_nfamily_predictions,
    build_nfamily_meta_features,
    repostprocess_llm_df,
)
from src.llm_utils import format_dialogue_for_llm
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, load_csv_strict

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_VERSION = "mc_judge_v3_fewshot"

JUDGE_SYSTEM_PROMPT = """Ты — строгий эксперт-разметчик диалогов Авито.
Твоя задача: выбрать ОДИН правильный вариант ответа из пронумерованного списка для максимальной цены, которую ПОКУПАТЕЛЬ [B] сам предложил или явно обозначил как приемлемую для оплаты.

Правила разметки:
1. Если покупатель [B] назвал несколько сумм — выбирай максимальную (даже если более позднее предложение меньше!). Для диапазона (например, «от 5000 до 7000») — верхнюю границу («7000»).
2. Предложение покупателя [B] засчитывается, даже если продавец [S] отказался или не ответил.
3. Если цену назвал только продавец [S], а покупатель [B] просто спросил о торге, промолчал или сказал «дорого» — это NONE.
4. НЕ считаются ценой (выбирай NONE):
   - размер скидки («скиньте 500»), стоимость доставки, залог/депозит, ЖКУ, комиссия посредника;
   - доплата при обмене («доплачу 20к»);
   - сумма кредита, желаемый доход/зарплата, пробег, площадь/сотки, год, дата, количество штук;
   - ситуация, когда [B] предлагает СВОЙ товар скупщику/на выкуп («за 1500 заберёте?», «меньше 150 не продам») — это не покупка услуги, а продажа своего товара.
5. В категории Services реальный бюджет из анкеты («Бюджет на услугу до: 3500») или явно названная сумма, которую [B] готов заплатить за услугу, — это цена. Вопрос про состав пакета продавца, сумма кредита или продажа вещи скупщику — NONE.
6. Если разница между вариантами только в границе («4000» vs «4000 р»), выбирай вариант, наиболее точно отражающий саму цену без лишних предлогов и знаков вопроса.

Формат ответа:
Рассуждай ОЧЕНЬ кратко (строго 2–3 коротких предложения, без пересказа диалога).
В самом конце ответа верни строго JSON-объект вида {"choice": N}, где N — целое число (номер выбранного варианта из списка)."""

# Strictly sourced from train.csv (EDA & Error Analysis); ZERO examples from val.csv
FEW_SHOT_BY_VERTICAL: dict[str, str] = {
    "Services": """Примеры разметки для категории Services (из обучающей выборки):

Пример 1:
Категория: Services
[B] Задача составлена по ответам клиента в анкете. Бюджет на услугу от: 2000. Бюджет на услугу до: 3500. Площадь 38 м2.
[S] Могу сделать за 5000 или под ключ за 10 000.
Варианты: 0) NONE | 1) 3500 | 2) 5000
Ответ: {"choice": 1} (верхняя граница бюджета покупателя в анкете — 3500; цены продавца 5000 и 10 000 игнорируются).

Пример 2:
Категория: Services
[B] Есть холодильник рабочий. За 1500 руб заберёте? 1000?
[S] Нет, не интересно.
Варианты: 0) NONE | 1) 1500 руб | 2) 1000
Ответ: {"choice": 0} (покупатель на самом деле продаёт свой товар скупщику — это не бюджет на покупку услуги).

Пример 3:
Категория: Services
[B] Здравствуйте, вы кредитный брокер? Нужно 150000.
[S] Добрый день, давайте обсудим условия.
Варианты: 0) NONE | 1) 150000
Ответ: {"choice": 0} (150000 — желаемая сумма кредита, а не оплата услуги брокера).

Пример 4:
Категория: Services
[S] Расценки разные, зависит от объёма.
[B] Меня интересует общая цена до 40 тыс рублей.
Варианты: 0) NONE | 1) 40 тыс рублей
Ответ: {"choice": 1} (покупатель прямо назвал свой максимальный бюджет на услугу).

Пример 5:
Категория: Services
[B] Здравствуйте, а что входит в бюджет 800000 р.?
[S] В эту сумму входит проект и базовые работы.
Варианты: 0) NONE | 1) 800000 р
Ответ: {"choice": 0} (вопрос по прайсу/пакету продавца, а не собственное ценовое предложение покупателя).""",

    "Realty": """Примеры разметки для категории Realty (из обучающей выборки):

Пример 1:
Категория: Realty
[B] Хотел бы снять квартиру до конца 2027 года, за 55к сдадите?
[S] Подумаю.
Варианты: 0) NONE | 1) 55к | 2) 2027
Ответ: {"choice": 1} (55к — предложенная цена аренды; 2027 — год).

Пример 2:
Категория: Realty
[B] А цена в 35 тысяч уже не актуальна? Рассматриваю 35-40 тыс.
[S] Сейчас дороже.
Варианты: 0) NONE | 1) 40 | 2) 35
Ответ: {"choice": 1} (для диапазона 35-40 берётся верхняя граница — 40).

Пример 3:
Категория: Realty
[B] Я посредник, стоимость + моя комиссия. От вашей +200К.
[S] Нет, спасибо.
Варианты: 0) NONE | 1) 200К
Ответ: {"choice": 0} (200К — комиссия/наценка посредника, не цена покупки).

Пример 4:
Категория: Realty
[B] Подскажите, УК около 5 тыс и 1000 руб в мес вода? И площадь 11 кв.м., торг уместен?
[S] Да, всё верно.
Варианты: 0) NONE | 1) 5 тыс | 2) 1000 руб
Ответ: {"choice": 0} (ЖКУ, коммуналка и площадь не считаются ценой; свою цену покупатель не назвал).

Пример 5:
Категория: Realty
[S] Какой у вас бюджет вообще на месяц?
[B] 160.000
Варианты: 0) NONE | 1) 160.000
Ответ: {"choice": 1} (прямой ответ покупателя о своём бюджете).""",

    "Goods": """Примеры разметки для категории Goods (из обучающей выборки):

Пример 1:
Категория: Goods
[B] За 30 заберу сегодня. Или обмен на мой Xr и 22тыс доплаты.
[S] Подумаю.
Варианты: 0) NONE | 1) 30 | 2) 22тыс
Ответ: {"choice": 1} (30 — полная цена покупки; 22тыс — доплата при обмене, её игнорируем).

Пример 2:
Категория: Goods
[B] Могу предложить 1500.
[S] Мало.
[B] Ну макс 2000, больше нет.
Варианты: 0) NONE | 1) 2000 | 2) 1500
Ответ: {"choice": 1} (из двух предложений покупателя выбирается максимальное — 2000).

Пример 3:
Категория: Goods
[B] 500 р не сбросите на доставку?
[S] Нет, без торга.
Варианты: 0) NONE | 1) 500 р
Ответ: {"choice": 0} (500 р — размер скидки/доставки, а не итоговая цена покупки).

Пример 4:
Категория: Goods
[B] Готов забрать за 12000?
[S] Нет, 15000 минимум.
Варианты: 0) NONE | 1) 12000 | 2) 15000
Ответ: {"choice": 1} (предложение покупателя 12000 засчитывается, даже если продавец отказался).""",

    "Transport": """Примеры разметки для категории Transport (из обучающей выборки):

Пример 1:
Категория: Transport
[B] Могу предложить 400.
[S] Надо подумать.
[B] Посмотрел фото ещё раз, готов предложить 350.
Варианты: 0) NONE | 1) 400 | 2) 350
Ответ: {"choice": 1} (покупатель назвал две цены 400 и 350 — всегда выбирается максимум 400, даже если 350 было позже).

Пример 2:
Категория: Transport
[B] В рассрочку отдадите? Ежемесячный платеж готов по 15 тр.
[S] Только за наличные.
Варианты: 0) NONE | 1) 15 тр
Ответ: {"choice": 0} (ежемесячный платёж/кредит — это не полная цена покупки).

Пример 3:
Категория: Transport
[B] 250000 рублей есть на руках.
[S] Маловато.
[B] Ладно, 265 край.
Варианты: 0) NONE | 1) 265 | 2) 250000 рублей
Ответ: {"choice": 1} (265 тыс > 250000 рублей, выбирается более высокое предложение).

Пример 4:
Категория: Transport
[B] Там ремонта минимум на 350 тыс и пробег 200000. Торг есть?
[S] Небольшой у капота.
Варианты: 0) NONE | 1) 350 тыс
Ответ: {"choice": 0} (350 тыс — оценка стоимости ремонта, а не предложенная цена покупки авто).""",
}

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_JSON_CHOICE_RE = re.compile(r'\{\s*"choice"\s*:\s*(\d+)\s*\}')
_FALLBACK_CHOICE_RE = re.compile(r"(?:choice|выбор|вариант|ответ)[^\d]{0,12}(\d+)", flags=re.IGNORECASE)


def fetch_lmstudio_model_id(base_url: str, timeout: float = 10.0) -> str:
    """Auto-detect the currently loaded model ID from LM Studio /v1/models."""
    url = base_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Cannot connect to LM Studio at {url}. Make sure Local Server is running and a model is loaded."
        ) from exc

    models = data.get("data", [])
    if not models:
        raise RuntimeError(f"LM Studio at {url} returned no loaded models.")
    return str(models[0]["id"])


def build_candidate_options(
    spans_row: dict[str, str],
    probs_row: dict[str, float],
    fam_order: list[str],
    baseline_pred: str,
) -> list[str]:
    """Build deterministic Multiple-Choice options: [NONE, unique non-NONE spans in priority order]."""
    opts: list[str] = [NONE_LABEL]
    seen = {NONE_LABEL}

    if baseline_pred not in ("", NONE_LABEL) and baseline_pred not in seen:
        opts.append(baseline_pred)
        seen.add(baseline_pred)

    for min_p in (0.50, 0.15):
        for fam in fam_order:
            sp = str(spans_row.get(fam, NONE_LABEL))
            pr = float(probs_row.get(fam, 0.0))
            if sp not in ("", NONE_LABEL) and sp not in seen and pr >= min_p:
                opts.append(sp)
                seen.add(sp)

    if len(opts) == 1:
        for fam in fam_order:
            sp = str(spans_row.get(fam, NONE_LABEL))
            if sp not in ("", NONE_LABEL) and sp not in seen:
                opts.append(sp)
                seen.add(sp)
    return opts


def classify_dispute(
    p_lgb: float,
    spans_row: dict[str, str],
    probs_row: dict[str, float],
    fam_order: list[str],
    low_p: float = 0.20,
    high_p: float = 0.80,
    active_thr: float = 0.50,
) -> tuple[bool, bool]:
    """Return (is_gray_zone, is_span_conflict) flags for a single dialogue."""
    is_gray = low_p <= float(p_lgb) <= high_p
    active_spans = {
        str(spans_row[f])
        for f in fam_order
        if str(spans_row[f]) not in ("", NONE_LABEL) and float(probs_row[f]) >= active_thr
    }
    is_conflict = (float(p_lgb) >= 0.50) and (len(active_spans) >= 2)
    return is_gray, is_conflict


def build_judge_user_prompt(
    payload_json: str,
    vertical: str,
    options: list[str],
    use_few_shot: bool = True,
    max_chars: int = 7000,
) -> str:
    dialogue_text, _ = format_dialogue_for_llm(payload_json, vertical)
    if len(dialogue_text) > max_chars:
        head = dialogue_text[:2000]
        tail = dialogue_text[-(max_chars - 2050) :]
        dialogue_text = f"{head}\n...\n{tail}"

    opts_block = "\n".join(f"{idx}) {opt}" for idx, opt in enumerate(options))
    few_shot_block = FEW_SHOT_BY_VERTICAL.get(vertical, "") if use_few_shot else ""
    prefix = f"{few_shot_block}\n\n---\n\nТеперь разбери реальный диалог:\n" if few_shot_block else ""
    return (
        f"{prefix}Диалог:\n{dialogue_text}\n\n"
        f"Варианты ответа (выбери ровно один номер):\n{opts_block}\n\n"
        f'Подумай максимально кратко (2–3 предложения) и верни строго JSON вида {{"choice": N}}.'
    )


def parse_choice_index(raw_content: str, n_options: int, reasoning_content: str = "") -> tuple[int | None, str]:
    """Parse integer choice index from content first, then fallback to reasoning_content."""
    def _extract(text: str) -> int | None:
        if not text:
            return None
        cleaned = _THINK_RE.sub("", text).strip()
        matches = _JSON_CHOICE_RE.findall(cleaned)
        if matches:
            val = int(matches[-1])
            if 0 <= val < n_options:
                return val

        fenced = cleaned.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            obj = json.loads(fenced)
            if isinstance(obj, dict) and "choice" in obj:
                val = int(obj["choice"])
                if 0 <= val < n_options:
                    return val
        except Exception:
            pass

        fb = _FALLBACK_CHOICE_RE.findall(cleaned)
        if fb:
            val = int(fb[-1])
            if 0 <= val < n_options:
                return val

        if cleaned.isdigit():
            val = int(cleaned)
            if 0 <= val < n_options:
                return val
        return None

    idx = _extract(raw_content)
    if idx is not None:
        return idx, "content"

    if reasoning_content:
        idx_r = _extract(reasoning_content[-600:])
        if idx_r is not None:
            return idx_r, "reasoning_fallback"

    return None, "failed"


def call_lmstudio_judge(
    base_url: str,
    model_id: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 180.0,
) -> tuple[str, str, float]:
    """Call LM Studio OpenAI-compatible /v1/chat/completions endpoint."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LM Studio HTTP {exc.code}: {err_body}") from exc
    elapsed = time.time() - t0
    msg = res["choices"][0]["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    return content, reasoning, elapsed


def make_cache_key(prompt_version: str, chat_id: str, model_id: str, options: list[str]) -> str:
    raw = json.dumps([prompt_version, chat_id, model_id, options], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load only successfully parsed cached judge responses."""
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.is_file():
        return cache
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "cache_key" in rec and rec.get("chosen_span") is not None:
                    cache[rec["cache_key"]] = rec
            except Exception:
                continue
    return cache


def append_cache(cache_path: Path, rec: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_val_stage5_lgb_frame(
    data_dir: Path,
    preds_dir: Path,
    models_dir: Path,
) -> tuple[pd.DataFrame, list[str]]:
    """Load val.csv merged with Stage 5 spans/probs and exact 4-Fam LGBM baseline predictions."""
    val_df = load_csv_strict(data_dir / "val.csv")
    val_meta = extract_dialogue_features(val_df)
    s5_val = load_csv_strict(preds_dir / "ensemble_stage5_best_val.csv")

    with open(models_dir / "config.json", "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    fam_names = list(cfg_all.get("families", ["avibe", "q3", "q25", "rmb"]))
    lgb_cfg = cfg_all["lgb_config_4fam"]

    merged = val_df[["chat_id", "vertical", "payload", "target"]].merge(
        s5_val.drop(columns=["vertical", "target"], errors="ignore"),
        on="chat_id",
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == len(val_df), "val_df and ensemble_stage5_best_val.csv mismatch"

    spans = {f: merged[f"{f}_span"].to_numpy() for f in fam_names}
    probs = {f: merged[f"p_{f}_cal"].astype(np.float64).to_numpy() for f in fam_names}
    p_lgb = merged["p_lgb"].astype(np.float64).to_numpy()
    nb = val_meta["n_buyer"].to_numpy()

    base_lgb_preds = apply_nfamily_predictions(
        fam_names, merged["vertical"].to_numpy(), spans, probs, nb, lgb_cfg, p_gate=p_lgb
    )
    merged["baseline_pred"] = base_lgb_preds
    merged["n_buyer"] = nb
    return merged, fam_names


def load_test_stage5_lgb_frame(
    data_dir: Path,
    preds_dir: Path,
    models_dir: Path,
) -> tuple[pd.DataFrame, list[str]]:
    """Reconstruct exact Stage 5 4-Fam LGBM spans, probs, and baseline predictions on test.csv."""
    test_df = load_csv_strict(data_dir / "test.csv")
    test_meta = extract_dialogue_features(test_df)

    with open(models_dir / "config.json", "r", encoding="utf-8") as f:
        cfg_all = json.load(f)
    with open(models_dir / "platt_scalers.json", "r", encoding="utf-8") as f:
        raw_scalers = json.load(f)

    fam_names = list(cfg_all.get("families", ["avibe", "q3", "q25", "rmb"]))
    lgb_cfg = cfg_all["lgb_config_4fam"]
    do_repost = bool(cfg_all.get("repostprocessed", True))
    scalers = {
        fam: {v: (float(vals[0]), float(vals[1])) for v, vals in vmap.items()}
        for fam, vmap in raw_scalers.items()
    }

    nb_test = test_meta["n_buyer"].to_numpy()
    v_test = test_df["vertical"].to_numpy()

    def _load_5f_test_cons(prefix: str, fam_key: str) -> pd.DataFrame:
        parts = []
        for k in range(5):
            df_k = load_csv_strict(preds_dir / f"{prefix}_fold{k}_test.csv")
            if do_repost:
                df_k, _ = repostprocess_llm_df(df_k, test_df)
            parts.append(df_k)
        return build_qwen_5fold_consensus(parts, test_df, scalers[fam_key], nb_test, 0.50)

    av_cons = _load_5f_test_cons("avibe_8b_qlora_v1", "avibe")
    q3_cons = _load_5f_test_cons("qwen3_8b_qlora_v1", "q3")
    q25_cons = _load_5f_test_cons("qwen25_7b_qlora_v1", "q25")

    rmb_test = test_df[["chat_id", "vertical"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_test_probs.csv")[
            ["chat_id", "pred_span", "qa_margin", "cls_logit", "score"]
        ],
        on="chat_id",
        how="left",
        validate="one_to_one",
    )
    p_r, l_r = apply_platt_per_vertical(rmb_test["score"].astype(np.float64).to_numpy(), v_test, scalers["rmb"])

    probs = {
        "avibe": av_cons["p_qwen_cal"].to_numpy(),
        "q3": q3_cons["p_qwen_cal"].to_numpy(),
        "q25": q25_cons["p_qwen_cal"].to_numpy(),
        "rmb": p_r,
    }
    logits = {
        "avibe": av_cons["logit_qwen_cal"].to_numpy(),
        "q3": q3_cons["logit_qwen_cal"].to_numpy(),
        "q25": q25_cons["logit_qwen_cal"].to_numpy(),
        "rmb": l_r,
    }
    spans = {
        "avibe": av_cons["best_span"].to_numpy(),
        "q3": q3_cons["best_span"].to_numpy(),
        "q25": q25_cons["best_span"].to_numpy(),
        "rmb": rmb_test["pred_span"].to_numpy(),
    }

    X_test = build_nfamily_meta_features(
        fam_names,
        probs,
        logits,
        spans,
        rmb_test["qa_margin"].astype(np.float64).to_numpy(),
        rmb_test["cls_logit"].astype(np.float64).to_numpy(),
        test_meta,
    )
    boosters = [lgb.Booster(model_file=str(models_dir / f"lgb_fold_{k}.txt")) for k in range(5)]
    p_lgb = np.mean([b.predict(X_test) for b in boosters], axis=0)

    base_lgb_preds = apply_nfamily_predictions(fam_names, v_test, spans, probs, nb_test, lgb_cfg, p_gate=p_lgb)

    out = test_df[["chat_id", "vertical", "payload"]].copy()
    for f in fam_names:
        out[f"{f}_span"] = spans[f]
        out[f"p_{f}_cal"] = probs[f]
    out["p_lgb"] = p_lgb
    out["baseline_pred"] = base_lgb_preds
    out["n_buyer"] = nb_test
    return out, fam_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--split", type=str, choices=["val", "test"], default="val")
    parser.add_argument("--base_url", type=str, default="http://127.0.0.1:1234")
    parser.add_argument("--model", type=str, default="", help="Model ID in LM Studio (auto-detected if empty)")
    parser.add_argument("--mode", type=str, choices=["both", "gray_only", "conflict_only"], default="both")
    parser.add_argument("--low_p", type=float, default=0.20, help="Lower bound of gray-zone p_lgb")
    parser.add_argument("--high_p", type=float, default=0.80, help="Upper bound of gray-zone p_lgb")
    parser.add_argument("--verticals", type=str, nargs="*", default=list(VERTICALS), help="Verticals eligible for judge")
    parser.add_argument("--no_few_shot", action="store_true", help="Disable per-vertical train.csv few-shot examples")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--limit", type=int, default=0, help="Max API calls for quick smoke test (0 = unlimited)")
    parser.add_argument("--dry_run", action="store_true", help="Only count triggered rows without calling LM Studio")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    data_dir = root / "data"
    preds_dir = root / "preds"
    models_dir = root / "models" / "ensemble_stage5"
    subs_dir = root / "submissions"
    use_few_shot = not args.no_few_shot
    p_ver = PROMPT_VERSION if use_few_shot else "mc_judge_v2"

    if args.split == "val":
        df, fam_names = load_val_stage5_lgb_frame(data_dir, preds_dir, models_dir)
    else:
        df, fam_names = load_test_stage5_lgb_frame(data_dir, preds_dir, models_dir)

    allowed_verts = set(args.verticals)
    rows_info: list[dict[str, Any]] = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        if int(row["n_buyer"]) == 0:
            rows_info.append({"trigger": False, "is_gray": False, "is_conflict": False, "options": [NONE_LABEL]})
            continue
        spans_row = {f: str(row[f"{f}_span"]) for f in fam_names}
        probs_row = {f: float(row[f"p_{f}_cal"]) for f in fam_names}
        p_lgb = float(row["p_lgb"])
        is_gray, is_conflict = classify_dispute(
            p_lgb, spans_row, probs_row, fam_names, low_p=args.low_p, high_p=args.high_p
        )
        opts = build_candidate_options(spans_row, probs_row, fam_names, str(row["baseline_pred"]))

        if args.mode == "gray_only":
            trig = is_gray
        elif args.mode == "conflict_only":
            trig = is_conflict
        else:
            trig = is_gray or is_conflict

        trig = trig and (len(opts) >= 2) and (str(row["vertical"]) in allowed_verts)
        rows_info.append({"trigger": trig, "is_gray": is_gray, "is_conflict": is_conflict, "options": opts})

    trig_indices = [i for i, r in enumerate(rows_info) if r["trigger"]]
    per_v_trig = {
        v: sum(1 for i in trig_indices if str(df.iloc[i]["vertical"]) == v) for v in VERTICALS
    }
    n_gray = sum(1 for i in trig_indices if rows_info[i]["is_gray"])
    n_conf = sum(1 for i in trig_indices if rows_info[i]["is_conflict"])
    print(
        f"=== Stage 6 Judge ({args.split.upper()}, {p_ver}, mode={args.mode}, gray=[{args.low_p:.2f}, {args.high_p:.2f}]) ==="
    )
    print(f"Total rows: {len(df)} | Triggered: {len(trig_indices)} (gray={n_gray}, conflict={n_conf}) | per_v={per_v_trig}")

    if args.split == "val":
        base_m = compute_macro_f1(
            df[["chat_id", "vertical", "target"]],
            pd.DataFrame({"chat_id": df["chat_id"], "target_price": df["baseline_pred"]}),
        )
        print(f"Baseline 4-Fam LGBM VAL: {_fmt(base_m)}")

    if args.dry_run:
        print("Dry-run complete (no API calls made).")
        return

    model_id = args.model.strip() or fetch_lmstudio_model_id(args.base_url)
    print(f"Connected to LM Studio at {args.base_url} | model={model_id} | max_tokens={args.max_tokens} | few_shot={use_few_shot}", flush=True)

    cache_path = preds_dir / f"judge_stage6_cache_{args.split}.jsonl"
    cache = load_cache(cache_path)
    print(f"Loaded {len(cache)} valid cached judge responses from {cache_path}", flush=True)

    api_calls = 0
    cache_hits = 0
    parse_failures = 0
    reasoning_fallbacks = 0
    t_start = time.time()

    judge_preds = df["baseline_pred"].astype(str).to_numpy().copy()
    judge_choices: dict[int, str] = {}

    for pos_in_trig, row_idx in enumerate(trig_indices, start=1):
        row = df.iloc[row_idx]
        chat_id = str(row["chat_id"])
        opts = rows_info[row_idx]["options"]
        ckey = make_cache_key(p_ver, chat_id, model_id, opts)

        if ckey in cache:
            rec = cache[ckey]
            cache_hits += 1
        else:
            if args.limit > 0 and api_calls >= args.limit:
                continue
            user_prompt = build_judge_user_prompt(
                str(row["payload"]), str(row["vertical"]), opts, use_few_shot=use_few_shot
            )
            raw_content, reasoning_content, elapsed = call_lmstudio_judge(
                base_url=args.base_url,
                model_id=model_id,
                user_prompt=user_prompt,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            choice_idx, parse_src = parse_choice_index(raw_content, len(opts), reasoning_content=reasoning_content)
            chosen_span = opts[choice_idx] if choice_idx is not None else None
            rec = {
                "cache_key": ckey,
                "prompt_version": p_ver,
                "chat_id": chat_id,
                "vertical": str(row["vertical"]),
                "model_id": model_id,
                "options": opts,
                "choice_idx": choice_idx,
                "chosen_span": chosen_span,
                "parse_source": parse_src,
                "elapsed_s": round(elapsed, 2),
                "raw_response": raw_content,
                "reasoning_len": len(reasoning_content),
            }
            if chosen_span is not None:
                append_cache(cache_path, rec)
                cache[ckey] = rec
            api_calls += 1

            if api_calls % 10 == 0 or pos_in_trig == len(trig_indices):
                avg_s = (time.time() - t_start) / max(1, api_calls)
                rem = len(trig_indices) - pos_in_trig
                print(
                    f"  Progress {pos_in_trig}/{len(trig_indices)} | api_calls={api_calls}, hits={cache_hits}, "
                    f"fail={parse_failures} | avg={avg_s:.1f}s/call | eta~{rem * avg_s / 60:.1f}m",
                    flush=True,
                )

        if rec.get("chosen_span") is not None:
            if rec.get("parse_source") == "reasoning_fallback":
                reasoning_fallbacks += 1
            judge_choices[row_idx] = str(rec["chosen_span"])
            judge_preds[row_idx] = str(rec["chosen_span"])
        else:
            parse_failures += 1

    print(
        f"\nJudge finished: api_calls={api_calls}, cache_hits={cache_hits}, "
        f"reasoning_fallbacks={reasoning_fallbacks}, parse_failures={parse_failures}, "
        f"changed_from_baseline={int(np.sum(judge_preds != df['baseline_pred'].to_numpy()))}"
    )

    if args.split == "val":
        t_arr = df["target"].to_numpy()
        v_arr = df["vertical"].to_numpy()
        b_arr = df["baseline_pred"].to_numpy()
        p_arr = df["p_lgb"].astype(np.float64).to_numpy()

        def _eval_subset(label: str, cond_fn) -> None:
            preds_sub = b_arr.copy()
            for idx_i, ch_sp in judge_choices.items():
                if cond_fn(idx_i):
                    preds_sub[idx_i] = ch_sp
            m = compute_macro_f1(
                df[["chat_id", "vertical", "target"]],
                pd.DataFrame({"chat_id": df["chat_id"], "target_price": preds_sub}),
            )
            fix = int(np.sum((preds_sub == t_arr) & (b_arr != t_arr)))
            brk = int(np.sum((preds_sub != t_arr) & (b_arr == t_arr)))
            print(f"  {label:<34s}: {_fmt(m)} | +{fix} / -{brk} (net {fix - brk:+d})")

        print("\n=== Stage 6 Judge Ablation on VAL.CSV ===")
        _eval_subset("Baseline 4-Fam LGBM", lambda i: False)
        _eval_subset("Judge: ALL triggered", lambda i: True)
        _eval_subset("Judge: gray_only [low, high]", lambda i: rows_info[i]["is_gray"])
        _eval_subset("Judge: conflict_only", lambda i: rows_info[i]["is_conflict"])
        _eval_subset("Judge: tight gray [0.25, 0.75]", lambda i: 0.25 <= p_arr[i] <= 0.75)
        _eval_subset("Judge: tight gray [0.30, 0.70]", lambda i: 0.30 <= p_arr[i] <= 0.70)
        _eval_subset("Judge: tight [0.30,0.70]+conflict", lambda i: (0.30 <= p_arr[i] <= 0.70) or rows_info[i]["is_conflict"])

        print("\n=== Per-Vertical Fixed vs Broken (ALL triggered vs Baseline 4-Fam LGBM) ===")
        for v in VERTICALS:
            vm = v_arr == v
            fix = int(np.sum(vm & (judge_preds == t_arr) & (b_arr != t_arr)))
            brk = int(np.sum(vm & (judge_preds != t_arr) & (b_arr == t_arr)))
            print(f"  {v:<9s}: +{fix} / -{brk} (net {fix - brk:+d})")

        diff_rows = []
        for idx_i, ch_sp in judge_choices.items():
            if ch_sp != b_arr[idx_i]:
                diff_rows.append(
                    {
                        "chat_id": str(df.iloc[idx_i]["chat_id"]),
                        "vertical": str(v_arr[idx_i]),
                        "target": str(t_arr[idx_i]),
                        "baseline_pred": str(b_arr[idx_i]),
                        "judge_pred": ch_sp,
                        "p_lgb": round(float(p_arr[idx_i]), 4),
                        "is_gray": rows_info[idx_i]["is_gray"],
                        "is_conflict": rows_info[idx_i]["is_conflict"],
                        "outcome": "FIXED" if ch_sp == t_arr[idx_i] else ("BROKEN" if b_arr[idx_i] == t_arr[idx_i] else "BOTH_WRONG"),
                    }
                )
        diff_path = preds_dir / f"judge_stage6_val_diffs_{p_ver}.csv"
        pd.DataFrame(diff_rows).to_csv(diff_path, index=False, encoding="utf-8", lineterminator="\n")
        print(f"Saved {len(diff_rows)} judge-changed val cases to {diff_path}")
    else:
        if args.limit > 0:
            print("Skipping submission export because --limit > 0 (smoke test mode).")
            return
        sub_df = pd.DataFrame({"chat_id": df["chat_id"].to_numpy(), "target_price": judge_preds})
        s5_meta_path = subs_dir / "stage5_lgb_4fam" / "metadata.json"
        if s5_meta_path.is_file():
            with open(s5_meta_path, "r", encoding="utf-8") as f:
                s5_meta = json.load(f)
            val_metrics_stub = {
                "macro_f1": s5_meta.get("val_macro_f1", 0.0),
                "per_vertical": {v: {"f1": s5_meta.get("val_per_vertical_f1", {}).get(v, 0.0)} for v in VERTICALS},
            }
            nested_oof = s5_meta.get("nested_oof_macro_f1")
        else:
            val_metrics_stub = {"macro_f1": 0.0, "per_vertical": {v: {"f1": 0.0} for v in VERTICALS}}
            nested_oof = None

        write_versioned_submission(
            sub_dir=subs_dir / "stage6_judge_lgb_4fam",
            df_sub=sub_df,
            test_df=load_csv_strict(data_dir / "test.csv"),
            test_csv_path=data_dir / "test.csv",
            model_version=f"stage6_lgb_4fam_{p_ver}_{args.mode}",
            folds=[0, 1, 2, 3, 4],
            nested_oof_f1=nested_oof,
            val_metrics=val_metrics_stub,
            extra_meta={
                "judge_model": model_id,
                "prompt_version": p_ver,
                "use_few_shot": use_few_shot,
                "judge_mode": args.mode,
                "judge_low_p": args.low_p,
                "judge_high_p": args.high_p,
                "judge_verticals": sorted(allowed_verts),
                "n_triggered": len(trig_indices),
                "n_changed_from_lgb_4fam": int(np.sum(judge_preds != df["baseline_pred"].to_numpy())),
            },
        )


if __name__ == "__main__":
    main()
