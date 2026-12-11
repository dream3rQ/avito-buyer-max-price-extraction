# Avito Buyer Max Price Extraction

Решение задачи извлечения максимальной цены, которую покупатель готов заплатить за товар или услугу по тексту переписки на Авито (Exact-Match Extraction).

## Постановка задачи и метрика

По JSON-диалогу покупателя (`side=false`) и продавца (`side=true`) в одной из 4 вертикалей (`Goods`, `Transport`, `Realty`, `Services`) необходимо вернуть:
- **точный фрагмент текста** из сообщения с максимальной ценой, которую покупатель назвал сам или обозначил как приемлемую (с сохранением регистра, пробелов, валюты и разрядности; без предлогов `за`/`до`/`максимум`, крайних пробелов и `?`), либо
- **`NONE`**, если покупатель цену не предлагал (или упоминались только цена продавца, скидка, доставка, доплата при обмене, залог/ЖКУ/комиссия).

Оценка — **Exact-Match Macro-F1** с равным весом **25%** на каждую вертикаль:

$$
F1_v = \frac{2 \cdot C_v}{P_v + T_v}, \qquad \text{Macro-F1} = \frac{1}{4}\sum_{v} F1_v
$$

---

## Итоговые результаты

Все ансамбли, Platt-калибровка и мета-модели обучались и отбирались на 5-fold `StratifiedGroupKFold` OOF (`train.csv`, 19 863 чата после дедупликации); `val.csv` (3 621 чат) использовался как holdout.

| Этап | Модель / Ансамбль | Nested-OOF / OOF | Goods (val) | Transport (val) | Realty (val) | Services (val) | **Macro-F1 (val)** | **Stepik Test** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `deepvk/RuModernBERT-base` (5-fold, `tau=0.0`) | `0.8645` | `0.9367` | `0.9439` | `0.8562` | `0.7778` | `0.8787` | `0.87254` |
| 2 | `Qwen2.5-7B-Instruct` QLoRA (Fold 0, `ep=1`) | `0.8714` | `0.9430` | `0.9459` | `0.9003` | `0.7727` | `0.8905` | — |
| 3a | `Qwen2.5-7B-Instruct` QLoRA (5-fold consensus, `ep=1`) | `0.8898` | `0.9512` | `0.9542` | `0.8818` | `0.8085` | `0.8989` | — |
| 3b | 2-Family LightGBM Meta-Ensemble (`5f Qwen2.5 + 5f RuModernBERT`, `thr=0.50`) | `0.8940` | `0.9495` | `0.9540` | `0.8931` | **`0.8298`** | **`0.9066`** | `0.92552` |
| 4a | `Qwen3-8B` QLoRA (5-fold consensus, `ep=1`, `enable_thinking=False`) | `0.8902` | **`0.9527`** | `0.9480` | **`0.9016`** | `0.7447` | `0.8867` | — |
| 4b | **3-Family LightGBM Meta-Ensemble** (`5f Qwen3 + 5f Qwen2.5 + 5f RuModernBERT`, `thr=0.50`) | **`0.9004`** *(LogLoss `0.0665`)* | `0.9497` | **`0.9547`** | `0.8994` | `0.8163` | `0.9050` | **`0.93111`** |


*(Попытка 2 на Stepik (`0.92552`): `Goods=0.944`, `Transport=0.962`, `Realty=0.936`, `Services=0.860` — прирост `+5.30 п.п.` относительно 5-fold RuModernBERT и `+15.3 п.п.` на `Services`.)*

*(Попытка 3 на Stepik — **`0.93111`**: `Goods=0.950`, `Transport=0.959`, `Realty=0.924`, `Services=0.891` — прирост `+5.86 п.п.` относительно 5-fold RuModernBERT (`0.87254`) и `+18.4 п.п.` на `Services`. Выбор 3-семейного ансамбля строго по `Nested-OOF` (`0.8940 -> 0.9004`) подтвердился на тесте, несмотря на дисперсию в 47 позитивных диалогах `Services` на `val.csv`.)*

---

## Ключевые инсайты EDA и инженерные решения

Подробные разборы приведены в [`reports/eda_report.md`](reports/eda_report.md), [`reports/experiments.md`](reports/experiments.md) и [`reports/error_analysis.md`](reports/error_analysis.md).

* **Дисбаланс и сдвиг распределений в `Services`:** при весе 25% в Macro-F1 вертикаль `Services` содержит всего 47 позитивных диалогов в `val.csv` (`7.93%` против `12.86%` в `train.csv`), а медианная длина переписки в 2.5–3 раза выше остальных категорий. Ошибка на 1 диалоге сдвигает `Macro-F1` на `~0.25–0.53 п.п.`. Для балансировки введено повертикальное взвешивание лосса (равное для `price` и `NONE` внутри вертикали).
* **Очистка и честная валидация:** в `train.csv` обнаружены 10 дубликатов `chat_id` (3 с конфликтующей разметкой `NONE` vs цена) — конфликты исключены до разбиения. Применён 5-fold `StratifiedGroupKFold` с группировкой по хэшу нормализованного текста длинных реплик покупателя.
* **Точная работа с текстом и артефактами:** `99.69%` цен в `train` присутствуют как точная подстрока у покупателя. Реализовано схлопывание серий `<IMAGE>` (`<IMAGE> xN`), декодирование двойного экранирования `\uXXXX` с сохранением точной символьной карты (`char_map`) для энкодера и постобработка генераций LLM с проверкой границ чисел (`hallucination_rejected <= 0.11%`).
* **Что сработало и что не сработало (абляции):**
  * **1 эпоха vs 2 эпохи QLoRA:** 2-я эпоха улучшила `Goods`/`Transport`/`Realty`, но переобучила `Services` (`-6.01 п.п.` на `val`) и ухудшила калибровку вероятностей — для всех 5 фолдов зафиксирована 1 эпоха (`lr=2e-4`, `r=16, alpha=32`, sliced `lm_head` loss только на токенах ответа).
  * **Platt-калибровка + фиксированный порог `0.50`:** у `RuModernBERT` сырые логиты были завышены в ~3.1× (`OOF LogLoss: 0.2406 -> 0.1030`). Жёсткий подбор порогов на OOF стабильно проигрывал фиксированному `thr=0.50` на Nested-OOF и на `val` из-за сдвига prior в `Services`.
  * **Контекст `2048` vs `1024` для `Qwen2.5-7B`:** точечный переинференс всех диалогов длиннее 1024 токенов (`98` train / `20` val / `13` test) не изменил метрику (`0/20` изменений на `val`), поскольку `head+tail` обрезка уже сохраняла анкету в начале и торг в конце.

---

## Структура репозитория

```text
├── src/
│   ├── metrics.py                     # Точная метрика Stepik Macro-F1, строгий CSV I/O и валидатор сабмита
│   ├── data_utils.py                  # Дедупликация, StratifiedGroupKFold, символьная карта спанов
│   ├── llm_utils.py                   # Промпт, head+tail обрезка, постпроцессинг без галлюцинаций
│   ├── model.py                       # Архитектура RuModernBERT (QA + CLS) и декодер спанов
│   ├── train.py                       # 5-fold обучение и оценка RuModernBERT-base
│   ├── train_qwen_qlora.py            # QLoRA SFT (sliced lm_head) и батчевый инференс Qwen
│   ├── run_qwen_5fold.py              # 5-fold раннер для Qwen2.5-7B-Instruct-bnb-4bit
│   ├── run_qwen3_5fold.py             # 5-fold раннер для Qwen3-8B-unsloth-bnb-4bit (enable_thinking=False)
│   ├── ensemble_stage3.py             # 2-семейный ансамбль (Platt + LightGBM stacker)
│   ├── ensemble_stage4.py             # Строго вложенный 3-семейный ансамбль (Platt + LightGBM stacker)
│   ├── infer_stage4_from_artifacts.py # Инференс Stage 4 из сохранённых Platt/LightGBM артефактов
│   ├── predict.py                     # Standalone-инференс RuModernBERT
│   ├── eda.py                         # Воспроизводимый скрипт EDA
│   └── analyze_errors.py              # Декомпозиция ошибок (FP / FN / Boundary / WrongPrice)
├── tests/                             # Юнит-тесты метрики, выравнивания спанов, постпроцессинга и ансамбля
├── reports/
│   ├── eda_report.md                  # Отчёт EDA
│   ├── experiments.md                 # Журнал экспериментов
│   └── error_analysis.md              # Анализ ошибок по всем этапам
├── requirements.txt
└── README.md
```

---

## Быстрый старт и воспроизведение

**Оборудование:** обучение и инференс выполнялись локально на одной **NVIDIA RTX 5060 Ti 16GB** (`bf16`, Python 3.13).

### 1. Установка зависимостей
```bash
pip install -r requirements.txt
```

Положите исходные файлы датасета (`train.csv`, `val.csv`, `test.csv`) в папку `data/`.

### 2. Запуск тестов
```bash
pytest -v tests/
```

### 3. Основные этапы пайплайна
```bash
# EDA
python -m src.eda

# Этап 1: 5-fold RuModernBERT-base
python -m src.train --run_eval

# Этап 3: 5-fold Qwen2.5-7B QLoRA + 2-семейный мета-ансамбль
python -m src.run_qwen_5fold
python -m src.ensemble_stage3

# Этап 4: 5-fold Qwen3-8B QLoRA + 3-семейный мета-ансамбль
python -m src.run_qwen3_5fold
python -m src.ensemble_stage4
```