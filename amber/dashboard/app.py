"""Amber dashboard — monitoring and control UI.

Run from the project root:
    streamlit run amber/dashboard/app.py
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from amber.dashboard import control as C
from amber.dashboard import data as D

st.set_page_config(page_title="Amber", page_icon="🟡", layout="wide")

# Visual system: amber accent, theme-agnostic translucent cards, tabular
# numerals for metrics. Works on both Streamlit light and dark base themes.
st.markdown(
    """
    <style>
      :root{
        --amb-accent:#E8A33D; --amb-ok:#2E9E6B; --amb-bad:#D64545; --amb-warn:#D97706;
        --amb-card:rgba(128,128,128,.08); --amb-line:rgba(128,128,128,.22);
      }
      .block-container{padding-top:2.2rem; max-width:1200px;}

      /* status band */
      .amb-band{display:flex; align-items:center; gap:14px; padding:16px 20px;
                border:1px solid var(--amb-line); border-left:6px solid var(--amb-accent);
                border-radius:14px; background:var(--amb-card); margin-bottom:14px;}
      .amb-band.ok{border-left-color:var(--amb-ok);} .amb-band.bad{border-left-color:var(--amb-bad);}
      .amb-dot{width:14px; height:14px; border-radius:50%; flex:none;}
      .amb-band.ok .amb-dot{background:var(--amb-ok); box-shadow:0 0 10px var(--amb-ok);}
      .amb-band.bad .amb-dot{background:var(--amb-bad); box-shadow:0 0 10px var(--amb-bad);}
      .amb-band.none .amb-dot{background:#9aa0a6;}
      .amb-band h1{font-size:19px; font-weight:700; margin:0; letter-spacing:.01em;}
      .amb-band .sub{opacity:.72; font-size:13px; margin-top:2px;}
      .amb-band .when{margin-left:auto; font-size:12px; opacity:.6; font-variant-numeric:tabular-nums;}

      /* KPI cards */
      .amb-kpis{display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin-bottom:6px;}
      @media (max-width:900px){ .amb-kpis{grid-template-columns:repeat(2,1fr);} }
      .amb-kpi{border:1px solid var(--amb-line); border-radius:12px; background:var(--amb-card);
               padding:12px 14px;}
      .amb-kpi .k{font-size:11px; text-transform:uppercase; letter-spacing:.09em; opacity:.62;}
      .amb-kpi .v{font-size:24px; font-weight:700; margin-top:3px; font-variant-numeric:tabular-nums;}
      .amb-kpi .s{font-size:12px; opacity:.65; margin-top:1px;}
      .amb-kpi.good .v{color:var(--amb-ok);} .amb-kpi.bad .v{color:var(--amb-bad);}
      .amb-kpi.accent .v{color:var(--amb-accent);}

      /* tabs */
      button[data-baseweb="tab"]{font-weight:600;}
      button[data-baseweb="tab"][aria-selected="true"]{color:var(--amb-accent) !important;}
      div[data-baseweb="tab-highlight"]{background-color:var(--amb-accent) !important;}

      /* native metrics -> cards */
      div[data-testid="stMetric"]{border:1px solid var(--amb-line); border-radius:12px;
        background:var(--amb-card); padding:10px 14px;}
      div[data-testid="stMetricValue"]{font-size:24px; font-variant-numeric:tabular-nums;}
      div[data-testid="stMetricLabel"] p{font-size:12px; opacity:.75;}

      .amb-h{display:flex; align-items:baseline; gap:10px; margin:18px 0 8px;}
      .amb-h .t{font-size:17px; font-weight:700;}
      .amb-h .c{font-size:12.5px; opacity:.6;}
      .amb-chip{display:inline-block; padding:2px 10px; border-radius:999px;
                font-size:12px; font-weight:600;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=15)
def _load_everything(root_str: str) -> dict:
    from pathlib import Path

    root = Path(root_str)
    config = D.load_config(root)
    storage = D.storage_paths(config, root)
    monitoring = config.get("monitoring", {})
    report, err = D.safe_system_report(
        storage,
        model_eval_fresh_sec=int(monitoring.get("model_eval_fresh_sec", 21600)),
        require_model_eval=bool(monitoring.get("require_model_eval_for_overall_ok", True)),
    )
    symbols = config.get("exchange", {}).get("bybit", {}).get("symbols", [])
    model = D.load_latest_model(storage["models_dir"])
    return {
        "config": config,
        "storage": storage,
        "symbols": symbols,
        "report": report,
        "report_error": err,
        "model": model,
        "dataset": D.dataset_info(storage["datasets_dir"]),
        "signals": D.load_signals(storage["logs_dir"], limit=100),
        "candle_stats": D.candle_stats(storage["raw_dir"], symbols),
        "drift": D.drift_report(storage["features_dir"], model, symbols),
        "ledger": D.ledger_summary(storage["logs_dir"]),
        "ignition": D.ignition_view(storage["logs_dir"]),
    }


def _fmt_age(minutes: float | None) -> str:
    if minutes is None:
        return "—"
    if minutes < 90:
        return f"{minutes:.0f} мин"
    if minutes < 60 * 48:
        return f"{minutes / 60:.1f} ч"
    return f"{minutes / 1440:.1f} дн"


def _num(value, fmt="{:.3f}", dash="—"):
    try:
        if value is None:
            return dash
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return dash


def _fmt_span(ds: dict | None) -> str:
    """Period the rolling training window covers.

    The row count is fixed by `max_candles_per_symbol`, so showing it made the
    dataset look frozen even while it was rebuilt hourly on fresh candles. The
    covered period is what actually moves.
    """
    hours = (ds or {}).get("span_hours")
    if not hours:
        return _num((ds or {}).get("rows"), "{:,.0f}", "—").replace(",", " ")
    return f"{hours:.0f} ч" if hours < 48 else f"{hours / 24:.1f} дн"


def _ds_sub(ds: dict | None) -> str:
    rows = (ds or {}).get("rows")
    if not rows:
        return "нет данных"
    txt = f"{rows:,}".replace(",", " ")
    return f"{txt} строк · скользящее окно" if (ds or {}).get("span_hours") else f"{txt} строк для обучения"


def _kpi(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (
        f"<div class='amb-kpi {tone}'><div class='k'>{label}</div>"
        f"<div class='v'>{value}</div><div class='s'>{sub}</div></div>"
    )


def _section(title: str, caption: str = "") -> None:
    cap = f"<span class='c'>{caption}</span>" if caption else ""
    st.markdown(f"<div class='amb-h'><span class='t'>{title}</span>{cap}</div>", unsafe_allow_html=True)


_VERDICT_RU = {
    "underpowered": "мало данных",
    "profitable": "в плюсе (доказано)",
    "not_shown_profitable": "плюс не доказан",
    "model_better": "модель лучше правила",
    "rule_better": "правило лучше модели",
    "indistinguishable": "не различимы",
}


def _ledger_panel(summary: dict | None) -> None:
    """Forward ledger (CLAUDE.md section 11): would acting on alerts pay?"""
    _section("Журнал сделок", "каждый алерт оценён после горизонта · вход через 1 свечу · комиссия 0.09%")
    if not summary:
        st.info("Журнал пуст: алерты оцениваются через 15–20 минут после появления.")
        return
    rows = []
    for source, s in summary["sources"].items():
        name = "модель" if source == "model" else "правило ATR"
        for rule, r in s["rules"].items():
            rows.append({
                "источник": name,
                "стратегия": "по свече" if rule == "momentum" else "против свечи",
                "сделок": r["trades"],
                "эпизодов": r["episodes"],
                "дней": s.get("days"),
                "ход 1%": s["move_hit_rate"],
                "выигрышей": r["win_rate"],
                "средн., bps": None if r["mean_net"] is None else round(r["mean_net"] * 1e4, 1),
                "нижн. граница, bps": None if r["mean_net_low"] is None else round(r["mean_net_low"] * 1e4, 1),
                "итог, %": round(r["total_net"] * 100, 2),
                "вывод": _VERDICT_RU.get(r["verdict"], r["verdict"]),
            })
    st.dataframe(
        pd.DataFrame(rows), width="stretch", hide_index=True,
        column_config={
            "ход 1%": st.column_config.NumberColumn(format="percent"),
            "выигрышей": st.column_config.NumberColumn(format="percent"),
        },
    )
    st.caption(
        f"Модель против правила ATR по частоте хода: **{_VERDICT_RU.get(summary['model_vs_rule'], '?')}**. "
        f"Вывод выдаётся только от {summary['min_episodes']} независимых эпизодов за "
        f"{summary.get('min_days', 7)}+ разных дней: алерты в пределах "
        "одного горизонта на любых монетах — один эпизод. «По свече» и «против свечи» — два механических "
        "правила, зафиксированных заранее; это бухгалтерия, Amber ордера не ставит."
    )


def _ignition_panel(view: dict | None) -> None:
    """Ignition warnings: calm now, a sharp move likely. Shadow channel."""
    _section("Предупреждения о зарождении", "проверка вперёд: опережают ли ходы, и окупается ли брекет")
    if not view:
        st.info("Записей пока нет: модель зарождения обучается раз в сутки, сканер начинает после первого обучения.")
        return
    s = view["summary"]
    verdict_ru = {
        "no_alerts_yet": "предупреждений ещё не было",
        "underpowered": f"мало данных (нужно ≥{s.get('min_days')} дней и ≥{s.get('min_move_episodes')} ходов)",
        "confirmed": "подтверждено",
        "not_confirmed": "не подтверждено",
        "pending": "сводка появится в течение 30 мин",
    }
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Дней проверки", f"{s.get('days', 0)}")
    c2.metric("Предупреждений (показано)", f"{s.get('alerts', 0)} ({s.get('notified', 0)})")
    c3.metric(
        "Ход после предупреждения",
        "—" if s.get("precision") is None else f"{s['precision'] * 100:.1f}%",
        delta=None if s.get("expected_precision") is None else f"обычно {s['expected_precision'] * 100:.1f}%",
        delta_color="off",
    )
    c4.metric("Вывод", verdict_ru.get(s.get("verdict"), s.get("verdict", "—")))
    if s.get("lift") is not None:
        st.caption(
            f"lift {s['lift']:.2f}, нижняя граница {s['lift_low']:.2f} по {s.get('alert_episodes', 0)} эпизодам. "
            "«Обычно» — частота хода у обычных спокойных баров тех же монет, так что выбор монеты не засчитывается."
        )
    e = s.get("extended") or {}
    ext_ru = {"underpowered": "мало данных (нужно ≥7 дней и ≥30 эпизодов)", "confirmed": "подтверждено",
              "not_confirmed": "не подтверждено"}
    if e.get("alerts"):
        lift = "" if e.get("lift") is None else f", lift {e['lift']:.2f} (нижняя граница {e['lift_low']:.2f})"
        st.caption(
            f"По расширенным порогам (монеты, где в последние дни мало тишины): {e['alerts']} предупреждений"
            f"{lift} — проверяются отдельно, в вывод выше не входят: "
            f"{ext_ru.get(e.get('verdict'), e.get('verdict'))}"
        )
    b = s.get("bracket")
    if b:
        bracket_ru = {"underpowered": "мало данных", "profitable": "прибыльно",
                      "not_shown_profitable": "прибыльность не показана"}
        mean = "—" if b.get("mean_net") is None else f"{b['mean_net'] * 1e4:+.1f} bps"
        low = "—" if b.get("mean_net_low") is None else f"{b['mean_net_low'] * 1e4:+.1f} bps"
        st.caption(
            f"Брекет ±{b['trigger'] * 100:.1f}% на показанных: сработал {b['filled']} из {b['shown_scored']}, "
            f"на сделку {mean} (нижняя граница {low}), {b['episodes']} эпизодов за {b['days']} дн. — "
            f"{bracket_ru.get(b['verdict'], b['verdict'])}"
        )
    if view["recent"]:
        st.dataframe(
            pd.DataFrame([
                {"время": datetime.fromtimestamp(r["event_ts"] / 1000, tz=timezone.utc).strftime("%m-%d %H:%M"),
                 "символ": r["symbol"], "P(ход)": round(r["prob"], 3),
                 "обычно": None if r.get("coin_base") is None else round(r["coin_base"], 3),
                 "факторы": ", ".join(r.get("factors") or [])}
                for r in view["recent"]
            ]),
            width="stretch", hide_index=True,
        )


root = D.find_project_root()

with st.sidebar:
    st.markdown("## 🟡 Amber")
    st.caption("ML-сканер Bybit · вероятность начала движения (направление — за вами, roadmap D10)")
    st.markdown(f"<span style='font-size:12px;opacity:.7'>Проект: <code>{root}</code></span>", unsafe_allow_html=True)
    if st.button("🔄 Обновить данные", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.caption("Кэш 15 сек — «Обновить» пересчитывает всё сразу.")

state = _load_everything(str(root))
report = state["report"]

# --- Status band -------------------------------------------------------------
now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
if report is None:
    st.markdown(
        f"<div class='amb-band none'><div class='amb-dot'></div><div>"
        f"<h1>Нет данных для отчёта</h1>"
        f"<div class='sub'>{state['report_error'] or 'запусти сбор и обучение на вкладке «Управление»'}</div>"
        f"</div><div class='when'>{now_str}</div></div>",
        unsafe_allow_html=True,
    )
else:
    ok = bool(report.get("overall_ok"))
    cls, label = ("ok", "Система готова") if ok else ("bad", "Требует внимания")
    reason = report.get("overall_reason", "")
    failed = ", ".join(report.get("readiness_failed_components", []))
    sub = "все проверки пройдены" if ok else f"проблемные компоненты: {failed or reason}"
    st.markdown(
        f"<div class='amb-band {cls}'><div class='amb-dot'></div><div>"
        f"<h1>{label}</h1><div class='sub'>{sub}</div>"
        f"</div><div class='when'>{now_str}</div></div>",
        unsafe_allow_html=True,
    )

# --- KPI strip ---------------------------------------------------------------
checks = (report or {}).get("health", {}).get("checks", {})
raw_age = checks.get("raw_age_sec")
model_status = (report or {}).get("model_eval_status", "missing")
ds = state["dataset"]
ev = (report or {}).get("model_eval", {})

age_txt = _fmt_age(None if raw_age is None else raw_age / 60)
age_tone = "good" if checks.get("raw_fresh") else ("bad" if raw_age is not None else "")
model_txt = {"fresh": "свежая", "stale": "устарела", "missing": "нет"}.get(model_status, model_status)
model_tone = {"fresh": "good", "stale": "bad", "missing": ""}.get(model_status, "")
# The gating head when the model has one; pump only for older models.
pr_up = ev.get("model_pr_auc_move_cal", ev.get("model_pr_auc_up_cal"))
pr_lift = ev.get("model_pr_auc_move_lift", ev.get("model_pr_auc_up_lift"))
pr_sub = f"lift ×{_num(pr_lift, '{:.2f}')}" if pr_lift else "нужно обучение"

st.markdown(
    "<div class='amb-kpis'>"
    + _kpi("Свежесть данных", age_txt, "последняя свеча", age_tone)
    + _kpi("Модель (eval)", model_txt, "статус метрик", model_tone)
    + _kpi("Символов", str(len(state["symbols"])), "в конфиге")
    + _kpi("Датасет", _fmt_span(ds), _ds_sub(ds))
    + _kpi("PR-AUC move" if "model_pr_auc_move_cal" in ev else "PR-AUC↑", _num(pr_up), pr_sub, "accent")
    + "</div>",
    unsafe_allow_html=True,
)

tab_overview, tab_model, tab_data, tab_symbol, tab_control = st.tabs(
    ["📊 Обзор", "🧠 Модель", "🗂 Данные и дрифт", "📈 По символу", "⚙️ Управление"]
)

# --- Overview: live signals --------------------------------------------------
with tab_overview:
    _section("Живые сигналы", "последние 100, свежие сверху")
    signals = state["signals"]
    if not signals:
        st.info("Сигналов пока нет. Обучи модель и запусти сканер на вкладке «Управление».")
    else:
        rows = []
        for s in signals:
            rows.append(
                {
                    "время": str(s.get("event_ts", ""))[:19].replace("T", " "),
                    "символ": s.get("symbol", ""),
                    "P(движение)": D.signal_move_prob(s),
                    "склон": D.signal_lean(s),
                    "spread": round(float(s.get("market_context", {}).get("spread_bps", 0) or 0), 2),
                    "драйверы": D.signal_top_drivers(s),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            column_config={
                "P(движение)": st.column_config.ProgressColumn(
                    "P(движение)", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "spread": st.column_config.NumberColumn("spread, bps"),
            },
        )
        # Direction is shown as a lean, never as a call. Measured on live data:
        # 0.590 precision against a 0.587 base rate, i.e. +0.3pp over saying
        # "up" every time. Presenting it as a prediction would be the single
        # most misleading thing this dashboard could do.
        st.caption(
            "**P(движение)** — вероятность, что цена пройдёт целевые "
            f"{float(signals[0].get('target_up_pct', 0.01) or 0.01) * 100:.1f}% "
            "в любую сторону за горизонт. Это то, что модель предсказывает и на чём стоит гейт.\n\n"
            "**Склон** — куда модель слегка кренится. Это НЕ прогноз направления: на живых данных "
            "направление дало точность 0.590 при базовой частоте 0.587, то есть +0.3 п.п. к наивному "
            "«всегда вверх». Направление определяете вы по графику (roadmap D10)."
        )

    _ledger_panel(state.get("ledger"))
    _ignition_panel(state.get("ignition"))

# --- Model quality -----------------------------------------------------------
with tab_model:
    model = state["model"]
    if model is None:
        st.info("Модель ещё не обучена — вкладка «Управление» → «Обучение».")
    else:
        cv = model.get("cv", {})
        labeling = model.get("labeling", {})
        _section(
            "Модель",
            f"сплит {model.get('split_mode', '?')} · горизонт {labeling.get('horizon_steps', '?')} свечей · "
            f"target ≈ {_num(labeling.get('avg_up_pct'), '{:.3%}')}",
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Тип", model.get("model_type", "—"))
        m2.metric("Строк обучения", _num(model.get("train_rows"), "{:.0f}"))
        m3.metric("CV Brier", _num(cv.get("brier_mean")))
        m4.metric("CV AUC", _num(cv.get("auc_mean")))

    if report is not None:
        q = report.get("quality", {})
        bt = report.get("backtest", {})
        window = int(q.get("window_max_signals", 0) or 0)
        _section(
            "Качество на реальных исходах",
            f"только подтверждённые события · скользящее окно последних {window:,} сигналов".replace(",", " ")
            if window else "только подтверждённые события",
        )
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Rolling AUC", _num(q.get("rolling_auc")))
        # Deliberately "в окне": both monitors are 200-wide, so a cumulative
        # count here would describe rows neither number is computed from.
        q2.metric("Подтв. исходов в окне", _num(q.get("auc_confirmed_outcomes"), "{:.0f}", "0"))
        q3.metric("Bias (pump−dump)", _num(q.get("prediction_bias")))
        q4.metric("PSI дрифт", str(q.get("psi", {}).get("level", "—")))

        _section("Out-of-sample метрики", "test-сегмент · голова move, по которой стоит гейт")
        # The move head decides every alert. These four showed the pump head
        # for three weeks after the gate moved, i.e. a head that decides
        # nothing; pump/dump stay in the caption as context only.
        e1, e2, e3, e4 = st.columns(4)
        e1.metric(
            "PR-AUC move",
            _num(ev.get("model_pr_auc_move_cal")),
            delta=(f"lift ×{_num(ev.get('model_pr_auc_move_lift'), '{:.2f}')}" if ev.get("model_pr_auc_move_lift") else None),
        )
        e2.metric("AUC move", _num(ev.get("model_auc_move_cal")))
        e3.metric("Precision move @порог", _num(ev.get("model_precision_move_at_threshold")))
        e4.metric("Brier move", _num(ev.get("model_brier_move_cal")))
        st.caption(
            f"Контекст, не гейт: PR-AUC pump {_num(ev.get('model_pr_auc_up_cal'))}, "
            f"dump {_num(ev.get('model_pr_auc_down_cal'))}. Precision на test-сегменте — это несколько часов "
            "окна; решающий замер — журнал сделок на вкладке «Обзор»."
        )

        _section("Бэктест", "гейт move · сделка по свече алерта · вход с лагом 1 бар · test-сегмент")
        if bt.get("error"):
            st.warning(f"Бэктест недоступен: {bt['error']}")
        elif bt.get("status") == "pending":
            st.info("Бэктест ещё не считался — он выполняется при очередном переобучении модели.")
        else:
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Сделок", _num(bt.get("signals"), "{:.0f}", "0"))
            # Win rate counts only trades that reached a barrier (TP/(TP+SL)),
            # while profit factor is over every trade — a timeout pays the
            # round-trip cost and shows up in neither the wins nor the losses of
            # that ratio. Reading them side by side without the resolution rate
            # made a 62.5% win rate look like it cleared a 56.6% break-even when
            # 70% of trades were expiring flat and paying the spread.
            b2.metric("Win rate (по дошедшим)", _num(bt.get("win_rate")))
            b3.metric("Дошли до барьера", _num(bt.get("resolution_rate")))
            b4.metric("Profit factor", _num(bt.get("profit_factor"), "{:.2f}"))
            b5.metric("Max drawdown", _num(bt.get("max_drawdown"), "{:.4f}"))
            tp = int(bt.get("tp", 0) or 0)
            sl = int(bt.get("sl", 0) or 0)
            to = int(bt.get("timeout", 0) or 0)
            exp_bps = float(bt.get("expectancy", 0.0) or 0.0) * 10_000
            st.caption(
                f"TP {tp} · SL {sl} · таймаут {to} (каждый платит комиссию) · "
                f"матожидание {exp_bps:+.2f} bps/сделку · Sharpe {_num(bt.get('sharpe'))} · "
                f"режим: {bt.get('mode', '—')} · сегмент: {bt.get('segment', '—')} · "
                f"лаг входа: {bt.get('entry_lag_bars', 0)} бар"
                + (f" · против свечи: {float(bt.get('fade_expectancy', 0.0)) * 1e4:+.2f} bps/сделку"
                   if bt.get("mode") == "move_momentum" else "")
            )
            if to > tp + sl:
                st.warning(
                    f"Таймаутов больше, чем разрешённых сделок ({to} против {tp + sl}). "
                    "Win rate считается только по дошедшим до барьера, поэтому он выглядит "
                    "лучше, чем экономика: при текущей доле дошедших PF не превысит 1, "
                    "даже если направление угадывается верно."
                )

        # --- Calibration health (M5) -----------------------------------------
        _section("Калибровка", "насколько «30%» действительно означает 30% · перекалибровка между переобучениями")
        health = D.load_calibration_health(state["storage"]["logs_dir"])
        if health is None or health.get("status") != "ok":
            st.info("Проверка калибровки ещё не запускалась (идёт по расписанию pipeline.recal_min).")
        else:
            cols = st.columns(len(health.get("heads", {})) * 2 or 2)
            i = 0
            for target, rep in health.get("heads", {}).items():
                before = rep.get("before", {})
                after = rep.get("after") if rep.get("refit") else None
                label = target
                cols[i].metric(
                    f"ECE {label}",
                    _num((after or before).get("ece"), "{:.4f}"),
                    delta=(f"было {before.get('ece', 0):.4f}" if after else None),
                    delta_color="inverse",
                )
                cols[i + 1].metric(
                    f"Смещение {label}",
                    _num((after or before).get("bias"), "{:+.4f}"),
                    delta=(f"было {before.get('bias', 0):+.4f}" if after else None),
                    delta_color="inverse",
                )
                i += 2
            if health.get("refit"):
                st.success("Калибровка отставала от текущего режима и была пересчитана на свежих данных.")
            else:
                st.caption("Калибровка соответствует текущему режиму — пересчёт не потребовался.")
            st.caption(
                f"строк: {health.get('rows', 0):,} · порог ECE {health.get('ece_threshold')} · "
                f"обновлено {str(health.get('computed_at', ''))[:16].replace('T', ' ')} UTC".replace(",", " ")
            )

        # --- Feature importance (M3) -----------------------------------------
        _section("Важность признаков", "перестановочный тест на test-сегменте · что модель реально использует")
        imp = D.load_feature_importance(state["storage"]["logs_dir"])
        if imp is None or imp.get("status") != "ok":
            st.info("Важность признаков считается при очередном переобучении.")
        else:
            i1, i2, i3 = st.columns(3)
            i1.metric("Несут сигнал", f"{imp.get('carrying_count', 0)} / {len(imp.get('scores', []))}")
            i2.metric("Доля топ-5", f"{imp.get('top5_share_pct', 0):.0f}%")
            i3.metric("Бесполезных", str(len(imp.get("useless_features", []))))
            st.dataframe(
                pd.DataFrame([
                    {"признак": s["feature"], "важность": round(s["importance"], 5),
                     "% от базы": round(s["importance_pct"], 2),
                     "статус": "не используется" if s["useless"] else ""}
                    for s in imp.get("scores", [])
                ]),
                width="stretch", hide_index=True, height=320,
            )
            pairs = imp.get("correlated_pairs", [])
            if pairs:
                txt = ", ".join(f"{p['a']}~{p['b']} ({p['corr']:+.2f})" for p in pairs[:5])
                st.caption(f"Дублирующие друг друга признаки: {txt}")

        # --- Threshold sweep -------------------------------------------------
        _section("Подбор порогов", "отбор на калибровочном сегменте · проверка на тестовом")
        sweep = D.load_threshold_sweep(state["storage"]["logs_dir"])
        if sweep is None:
            st.info("Развёртка порогов ещё не запускалась — она выполняется по расписанию (pipeline.tune_min).")
        elif sweep.get("status") != "ok":
            st.info(f"Развёртка недоступна: {sweep.get('reason', sweep.get('status'))}")
        else:
            verdict = sweep.get("verdict")
            text = sweep.get("verdict_text", "")
            (st.success if verdict == "holds" else st.warning)(text)
            best = sweep.get("best")
            if best:
                v, s = best["validation"], best["selection"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("prob_lift_min", f"{best['prob_lift_min']:.1f}")
                c2.metric("directional_min", f"{best['directional_score_min']:.2f}")
                c3.metric("PF на проверке", _num(v.get("profit_factor"), "{:.2f}"))
                c4.metric("Матожидание", f"{v.get('expectancy', 0) * 1e4:+.2f} bps")
                st.caption(
                    f"отбор: {s['trades']:,} сделок, PF {s['profit_factor']:.2f} · "
                    f"проверка: {v['trades']:,} сделок, PF {v['profit_factor']:.2f} · "
                    f"посчитано {sweep.get('computed_at', '')[:16].replace('T', ' ')} UTC"
                )
                if verdict == "holds":
                    if st.button("Применить эти пороги", type="primary"):
                        saved = C.apply_thresholds(root, best["prob_lift_min"], best["directional_score_min"])
                        st.success(f"Записано в config/thresholds.local.yaml: {saved}. Перезапусти сканер.")
                        st.cache_data.clear()
                else:
                    st.caption(
                        "Кнопка применения намеренно скрыта: точка не подтвердилась на данных, "
                        "которых не видела."
                    )
            with st.expander("Вся сетка"):
                st.dataframe(
                    pd.DataFrame([
                        {
                            "lift": g["prob_lift_min"],
                            "dir": g["directional_score_min"],
                            "отбор: сделок": g["selection"]["trades"],
                            "отбор: PF": round(g["selection"]["profit_factor"], 2),
                            "проверка: сделок": g["validation"]["trades"],
                            "проверка: PF": round(g["validation"]["profit_factor"], 2),
                            "проверка: bps": round(g["validation"]["expectancy"] * 1e4, 2),
                        }
                        for g in sweep.get("grid", [])
                    ]),
                    width="stretch",
                    hide_index=True,
                )

# --- Data & drift ------------------------------------------------------------
with tab_data:
    _section("Собранные данные", "нормализованные свечи по символам")
    cs = state["candle_stats"]
    if not any(r["candles"] for r in cs):
        st.info("Нормализованных свечей пока нет. Вкладка «Управление» → запусти WS-коллектор и «Нормализацию».")
    else:
        df = pd.DataFrame(cs)
        df["synthetic_pct"] = df["synthetic_pct"].map(lambda v: f"{v:.1f}%")
        df["last_update_min"] = df["last_update_min"].map(_fmt_age)
        df = df.rename(
            columns={
                "symbol": "символ",
                "candles": "свечей",
                "synthetic_pct": "синтетика (недавние)",
                "last_update_min": "обновлено",
            }
        )
        st.dataframe(df, width="stretch", hide_index=True)

    _section("Дрифт признаков", "PSI против обучающей выборки · low < 0.1 · medium 0.1–0.2 · high > 0.2")
    drift = state["drift"]
    ddf = pd.DataFrame(drift)
    if not ddf.empty:
        level_icon = {"low": "🟢 low", "medium": "🟡 medium", "high": "🔴 high"}
        ddf["level"] = ddf["level"].map(lambda v: level_icon.get(v, v))
        ddf["max_psi"] = ddf["max_psi"].map(lambda v: _num(v, "{:.3f}"))
        ddf = ddf.rename(
            columns={
                "symbol": "символ",
                "level": "уровень",
                "max_psi": "max PSI",
                "drifting_features": "поплывшие фичи",
                "reference": "эталон",
            }
        )
        st.dataframe(ddf, width="stretch", hide_index=True)

# --- Per-symbol chart --------------------------------------------------------
with tab_symbol:
    symbols = state["symbols"]
    if not symbols:
        st.info("В config/amber.yaml не заданы символы.")
    else:
        symbol = st.selectbox("Символ", symbols)
        candles = D.load_candles(state["storage"]["raw_dir"], symbol, limit=500)
        if not candles:
            st.info(f"Нет нормализованных свечей для {symbol}.")
        else:
            import plotly.graph_objects as go

            def _dt(ms: int) -> datetime:
                return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)

            xs = [_dt(int(c.get("ts", 0) or 0)) for c in candles]
            fig = go.Figure(
                data=[
                    go.Candlestick(
                        x=xs,
                        open=[c.get("open") for c in candles],
                        high=[c.get("high") for c in candles],
                        low=[c.get("low") for c in candles],
                        close=[c.get("close") for c in candles],
                        increasing_line_color="#2E9E6B",
                        decreasing_line_color="#D64545",
                        name=symbol,
                    )
                ]
            )
            sig_x, sig_y, sig_txt = [], [], []
            for s in state["signals"]:
                if s.get("symbol") != symbol:
                    continue
                try:
                    ts = datetime.fromisoformat(str(s.get("event_ts")).replace("Z", "+00:00"))
                except ValueError:
                    continue
                sig_x.append(ts)
                sig_y.append(float(s.get("market_context", {}).get("mid_price", 0) or 0))
                sig_txt.append(D.signal_direction(s))
            if sig_x:
                fig.add_trace(
                    go.Scatter(
                        x=sig_x,
                        y=sig_y,
                        mode="markers",
                        marker={"size": 12, "symbol": "triangle-up", "color": "#E8A33D",
                                "line": {"width": 1, "color": "rgba(0,0,0,0.33)"}},
                        name="сигналы",
                        text=sig_txt,
                    )
                )
            fig.update_layout(
                height=520,
                xaxis_rangeslider_visible=False,
                margin={"t": 24, "b": 10, "l": 10, "r": 10},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(128,128,128,0.05)",
                legend={"orientation": "h", "y": 1.06},
            )
            st.plotly_chart(fig, width="stretch")

# --- Control panel -----------------------------------------------------------
with tab_control:
    from pathlib import Path

    pm = C.ProcessManager(Path(state["storage"]["state_dir"]) / "procs", root)

    _section("Символы для сбора", "по одному на строку; сохранение делает бэкап конфига")
    current = "\n".join(state["symbols"])
    edited = st.text_area("Символы", value=current, height=140, label_visibility="collapsed")
    if st.button("💾 Сохранить символы"):
        try:
            saved = C.set_symbols(root, edited.splitlines())
            st.success(f"Сохранено {len(saved)} символов (бэкап: config/amber.yaml.bak). Перезапусти коллектор.")
            st.cache_data.clear()
        except Exception as exc:
            st.error(f"Не удалось сохранить: {exc}")

    _section("Живые процессы", "работают в фоне и переживают перезапуск дашборда")
    for name, svc in C.SERVICES.items():
        stt = pm.status(name)
        col_lbl, col_state, col_btn = st.columns([2, 2, 1])
        col_lbl.markdown(f"**{svc['label']}**")
        if stt["running"] and stt.get("external"):
            # Run by systemd on the VPS: stopping it from here would only be
            # undone by systemd's restart policy, and starting would duplicate it.
            col_state.markdown(
                f"<span class='amb-chip' style='background:rgba(46,158,107,.15);color:#2E9E6B'>"
                f"● работает · PID {stt['pid']} · systemd</span>",
                unsafe_allow_html=True,
            )
        elif stt["running"]:
            up = stt["uptime_sec"] or 0
            col_state.markdown(
                f"<span class='amb-chip' style='background:rgba(46,158,107,.15);color:#2E9E6B'>"
                f"● работает · PID {stt['pid']} · {up/60:.0f} мин</span>",
                unsafe_allow_html=True,
            )
            if col_btn.button("⏹ Стоп", key=f"stop_{name}"):
                pm.stop(name)
                st.rerun()
        else:
            col_state.markdown(
                "<span class='amb-chip' style='background:rgba(128,128,128,.15);opacity:.8'>○ остановлен</span>",
                unsafe_allow_html=True,
            )
            if col_btn.button("▶ Старт", key=f"start_{name}"):
                pm.start(name, svc["argv"])
                st.rerun()
        log = pm.tail_log(name, lines=15)
        if log:
            with st.expander(f"Лог: {svc['label']}"):
                st.code(log)

    _section("Конвейер по шагам", "backfill/normalize → features → dataset → train → backtest")
    cols = st.columns(3)
    for i, step in enumerate(C.PIPELINE_STEPS):
        if cols[i % 3].button(step["label"], key=f"step_{step['key']}", width="stretch"):
            with st.spinner(f"{step['label']}…"):
                rc, out = pm.run_once(step["argv"])
            st.session_state["last_step_out"] = (step["label"], rc, out)
            st.cache_data.clear()

    st.divider()
    if st.button("🚀 Полный цикл: backfill → normalize → features → dataset → train → backtest", type="primary"):
        results = []
        progress = st.progress(0.0)
        for i, step in enumerate(C.FULL_CYCLE):
            with st.spinner(f"{step['label']}…"):
                rc, out = pm.run_once(step["argv"])
            results.append((step["label"], rc, out))
            progress.progress((i + 1) / len(C.FULL_CYCLE))
            if rc == C.NOT_ENOUGH_DATA_CODE:
                st.warning(f"Пока недостаточно данных для обучения — {step['label']} отложен. Детали ниже.")
                break
            if rc != 0:
                st.error(f"Шаг «{step['label']}» завершился с ошибкой — цикл остановлен. Детали ниже.")
                break
        st.session_state["full_cycle_out"] = results
        st.cache_data.clear()

    if "last_step_out" in st.session_state:
        label, rc, out = st.session_state["last_step_out"]
        (st.success if rc == 0 else st.error)(f"{label}: код возврата {rc}")
        with st.expander("Вывод последнего шага", expanded=True):
            st.code(out[-4000:] or "(пусто)")

    if "full_cycle_out" in st.session_state:
        with st.expander("Вывод полного цикла", expanded=True):
            for label, rc, out in st.session_state["full_cycle_out"]:
                st.markdown(f"**{label}** — код {rc}")
                st.code(out[-1500:] or "(пусто)")
