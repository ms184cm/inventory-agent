"""
Hugging Face smolagents 기반 재고관리 AI 에이전트
- 재고 조회 후 부족 시 이벤트 발송
- 수요예측: 통계 안전재고 + AI(매출/매입/재고/날씨/환율)로 추천 재고 산출 → 발주서만 생성(실제 매입 없음)
- 발주서만 있고 미입고인 수량도 포함해 재고 관리12111111
"""
import hashlib
import json
import os
import sys
import time
import uuid
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

# pad token = eos token 일 때 나오는 attention_mask 경고 (smolagents 내부 호출이라 직접 수정 불가)
warnings.filterwarnings("ignore", message=".*attention mask.*pad token.*eos token.*", category=UserWarning)

from smolagents import tool, CodeAgent

# 이 수량 이하면 "재고 부족"으로 판단
LOW_STOCK_THRESHOLD = 5
EVENTS_LOG = Path(__file__).parent / "low_stock_events.jsonl"
DATA_DIR = Path(__file__).parent / "data"
INVENTORY_FILE = DATA_DIR / "inventory.json"
PO_FILE = DATA_DIR / "purchase_orders.jsonl"
SAFETY_STOCK_FILE = DATA_DIR / "safety_stock.json"
RECEIVE_LOG = DATA_DIR / "receive_log.jsonl"
DEMAND_HISTORY_FILE = DATA_DIR / "demand_history.jsonl"
AGENT_MEMORY_FILE = DATA_DIR / "agent_memory.json"

# 수요예측: 최소 이만큼 일별 데이터가 있어야 예측 사용 (그 미만이면 예측 0)
MIN_HISTORY_DAYS = 3
# 수요예측: 최근 N일 매출로 일평균 산출 후, 이 일수만큼 수요 예측
FORECAST_DAYS = 7
# 실시간 보정: 배치 학습(예: 지난주 10년치) 이후 누적된 최근 N일 실제 매출을 반영. 이 일수만큼 최근 데이터로 보정
RECENT_CORRECTION_DAYS = 7
# 실시간 보정 시 최근 실제 매출이 예측에 차지하는 비중 (0~1). 크면 최근 데이터에 더 민감
RECENT_WEIGHT = 0.35
# 파일 감시(--watch): 재고 파일 폴링 간격(초), 같은 변경에 대해 에이전트 재실행 방지 디바운스(초)
WATCH_POLL_INTERVAL = 3
WATCH_DEBOUNCE_SECONDS = 60

# 기본 데이터 (파일 없을 때 사용)
DEFAULT_INVENTORY = {"노트북": 15, "키보드": 42, "마우스": 0, "모니터": 8}
DEFAULT_SAFETY_STOCK = {"노트북": 10, "키보드": 10, "마우스": 10, "모니터": 10}


def _ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_inventory():
    """현재 재고(실제 입고된 수량)"""
    _ensure_data_dir()
    if not INVENTORY_FILE.exists():
        with open(INVENTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_INVENTORY, f, ensure_ascii=False, indent=2)
        return dict(DEFAULT_INVENTORY)
    with open(INVENTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_inventory(inv: dict):
    _ensure_data_dir()
    with open(INVENTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(inv, f, ensure_ascii=False, indent=2)


def _load_purchase_orders():
    """발주서 목록 (status: created=발주만 함 미입고, received=입고 완료)"""
    if not PO_FILE.exists():
        return []
    out = []
    with open(PO_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _append_purchase_order(po: dict):
    _ensure_data_dir()
    with open(PO_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(po, ensure_ascii=False) + "\n")


def _save_purchase_orders(pos: list):
    """발주서 전체를 다시 저장 (입고 처리 시 status 갱신용)"""
    _ensure_data_dir()
    with open(PO_FILE, "w", encoding="utf-8") as f:
        for po in pos:
            f.write(json.dumps(po, ensure_ascii=False) + "\n")


def _get_on_order(item_name: str) -> int:
    """해당 품목의 발주서만 있고 아직 미입고인 수량 합계"""
    total = 0
    for po in _load_purchase_orders():
        if po.get("item_name") == item_name and po.get("status") == "created":
            total += int(po.get("qty", 0))
    return total


def _load_safety_stock():
    """통계 기반 안전재고 수량 (품목별)"""
    _ensure_data_dir()
    if not SAFETY_STOCK_FILE.exists():
        with open(SAFETY_STOCK_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_SAFETY_STOCK, f, ensure_ascii=False, indent=2)
        return dict(DEFAULT_SAFETY_STOCK)
    with open(SAFETY_STOCK_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_demand_history(item_name: str = None):
    """
    일별 수요 이력 로드. item_name이 있으면 해당 품목만, 없으면 전체.
    각 레코드: date, item_name, sales, purchase, stock [, exchange_rate, temperature(선택)]
    """
    _ensure_data_dir()
    if not DEMAND_HISTORY_FILE.exists():
        _seed_demand_history()
    out = []
    with open(DEMAND_HISTORY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if item_name is None or rec.get("item_name") == item_name:
                out.append(rec)
    out.sort(key=lambda r: r.get("date", ""))
    return out


def _append_demand_record(record: dict):
    """수요 이력 한 건 추가 (date, item_name, sales, purchase, stock)"""
    _ensure_data_dir()
    with open(DEMAND_HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _seed_demand_history():
    """demand_history가 없을 때 기본 품목별 과거 14일 치 시드 생성 (날짜·환율·날씨 기온 포함, 학습용)"""
    inv = _load_inventory()
    today = datetime.now(UTC).date()
    for day_offset in range(14, 0, -1):
        d = (today - timedelta(days=day_offset)).strftime("%Y-%m-%d")
        exchange_rate = 1370 + (day_offset % 7) * 5 - 15
        temperature = 5.0 + (day_offset % 10) * 1.5  # 일평균 기온(°C) 시뮬레이션
        for name in inv:
            sales = (day_offset % 3) + 1
            purchase = 2 if day_offset % 5 == 0 else 0
            base = int(inv.get(name, 0))
            stock = max(0, base - day_offset + (day_offset // 5) * 2)
            _append_demand_record({
                "date": d,
                "item_name": name,
                "sales": sales,
                "purchase": purchase,
                "stock": stock,
                "exchange_rate": exchange_rate,
                "temperature": temperature,
            })


def _ols_3x3(XtX, Xty):
    """3x3 정규방정식 해 (순수 파이썬). beta = XtX^-1 @ Xty"""
    a, b, c = XtX[0], XtX[1], XtX[2]
    det = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if abs(det) < 1e-10:
        return None
    inv = [
        [
            (b[1] * c[2] - b[2] * c[1]) / det,
            (a[2] * c[1] - a[1] * c[2]) / det,
            (a[1] * b[2] - a[2] * b[1]) / det,
        ],
        [
            (b[2] * c[0] - b[0] * c[2]) / det,
            (a[0] * c[2] - a[2] * c[0]) / det,
            (a[2] * b[0] - a[0] * b[2]) / det,
        ],
        [
            (b[0] * c[1] - b[1] * c[0]) / det,
            (a[1] * c[0] - a[0] * c[1]) / det,
            (a[0] * b[1] - a[1] * b[0]) / det,
        ],
    ]
    return [inv[i][0] * Xty[0] + inv[i][1] * Xty[1] + inv[i][2] * Xty[2] for i in range(3)]

 
def _apply_recent_correction(model_forecast: float, history: list, sales_list: list) -> float:
    """
    배치 학습 이후 누적된 최근 N일 실제 매출로 예측을 실시간 보정.
    지난주에 10년치로 학습해 두었어도, 최근 1주일 실제 데이터가 반영되도록 블렌딩.
    """
    if len(history) < RECENT_CORRECTION_DAYS or RECENT_WEIGHT <= 0:
        return model_forecast
    recent = sales_list[-RECENT_CORRECTION_DAYS:]
    recent_avg = sum(recent) / len(recent)
    recent_forecast = recent_avg * FORECAST_DAYS
    blended = (1.0 - RECENT_WEIGHT) * model_forecast + RECENT_WEIGHT * recent_forecast
    return max(0.0, blended)


def _get_forecast_demand(item_name: str) -> float:
    """
    시계열 수요 예측. 날짜(일순), 환율, 날씨(기온)를 특징으로 선형 회귀 학습 후
    다음 FORECAST_DAYS일 예측 합계 반환. 그 다음 최근 RECENT_CORRECTION_DAYS일
    실제 매출로 실시간 보정(블렌딩)해 배치 학습 이후 누락분을 반영.
    """
    history = _load_demand_history(item_name)
    if len(history) < MIN_HISTORY_DAYS:
        return 0.0
    n = len(history)
    sales_list = [float(int(r.get("sales", 0))) for r in history]
    # 환율·기온 수집 (None이면 미기입)
    fx_vals = []
    temp_vals = []
    for r in history:
        try:
            fx_vals.append(float(r["exchange_rate"]) if r.get("exchange_rate") is not None else None)
        except (TypeError, ValueError, KeyError):
            fx_vals.append(None)
        try:
            temp_vals.append(float(r["temperature"]) if r.get("temperature") is not None else None)
        except (TypeError, ValueError, KeyError):
            temp_vals.append(None)
    has_fx = any(x is not None for x in fx_vals)
    has_temp = any(x is not None for x in temp_vals)
    if has_fx:
        fx_mean = sum(x for x in fx_vals if x is not None) / max(1, sum(1 for x in fx_vals if x is not None))
        fx_filled = [fx_vals[i] if fx_vals[i] is not None else fx_mean for i in range(n)]
    if has_temp:
        temp_mean = sum(x for x in temp_vals if x is not None) / max(1, sum(1 for x in temp_vals if x is not None))
        temp_filled = [temp_vals[i] if temp_vals[i] is not None else temp_mean for i in range(n)]
    model_forecast = 0.0
    # 특징 행렬 X: [1, day_index, exchange_rate?, temperature?] — numpy로 일괄 계산
    try:
        import numpy as np
        cols = [[1.0] * n, list(range(n))]
        if has_fx:
            cols.append(fx_filled)
        if has_temp:
            cols.append(temp_filled)
        X = np.column_stack(cols)
        y = np.array(sales_list, dtype=float)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        last_fx = fx_filled[-1] if has_fx else 0.0
        last_temp = temp_filled[-1] if has_temp else 0.0
        for k in range(FORECAST_DAYS):
            row = [1.0, n + k]
            if has_fx:
                row.append(last_fx)
            if has_temp:
                row.append(last_temp)
            model_forecast += float(np.dot(row, beta))
        return _apply_recent_correction(max(0.0, model_forecast), history, sales_list)
    except ImportError:
        pass
    # numpy 없을 때: 기존 2/3변수 OLS
    XtX = [[0.0] * 3 for _ in range(3)]
    Xty = [0.0, 0.0, 0.0]
    for i in range(n):
        x0, x1 = 1.0, float(i)
        x2 = (fx_filled[i] if has_fx else 0.0)
        y = sales_list[i]
        XtX[0][0] += x0 * x0
        XtX[0][1] += x0 * x1
        XtX[0][2] += x0 * x2
        XtX[1][0] += x1 * x0
        XtX[1][1] += x1 * x1
        XtX[1][2] += x1 * x2
        XtX[2][0] += x2 * x0
        XtX[2][1] += x2 * x1
        XtX[2][2] += x2 * x2
        Xty[0] += x0 * y
        Xty[1] += x1 * y
        Xty[2] += x2 * y
    if has_fx:
        beta = _ols_3x3(XtX, Xty)
        if beta is not None:
            last_fx = fx_filled[-1]
            model_forecast = sum(beta[0] + beta[1] * (n + k) + beta[2] * last_fx for k in range(FORECAST_DAYS))
            return _apply_recent_correction(max(0.0, model_forecast), history, sales_list)
    XtX2 = [[XtX[0][0], XtX[0][1]], [XtX[1][0], XtX[1][1]]]
    Xty2 = [Xty[0], Xty[1]]
    det2 = XtX2[0][0] * XtX2[1][1] - XtX2[0][1] * XtX2[1][0]
    if abs(det2) >= 1e-10:
        b0 = (XtX2[1][1] * Xty2[0] - XtX2[0][1] * Xty2[1]) / det2
        b1 = (-XtX2[1][0] * Xty2[0] + XtX2[0][0] * Xty2[1]) / det2
        model_forecast = sum(b0 + b1 * (n + k) for k in range(FORECAST_DAYS))
        return _apply_recent_correction(max(0.0, model_forecast), history, sales_list)
    model_forecast = (sum(sales_list) / n) * FORECAST_DAYS
    return _apply_recent_correction(model_forecast, history, sales_list)


def _stock_db():
    """현재 재고(입고된 수량) — 하위 호환용"""
    return _load_inventory()


def _print_summary():
    """재고·발주 요약을 콘솔에 출력 (모델 없이 실행 가능)"""
    inv = _load_inventory()
    safety = _load_safety_stock()
    pos = _load_purchase_orders()
    created = [p for p in pos if p.get("status") == "created"]
    received = [p for p in pos if p.get("status") == "received"]
    print("=== 재고·발주 요약 ===\n")
    print(f"{'품목':<10} {'실제재고':>8} {'발주중':>8} {'가용예정':>8} {'안전재고':>8} {'상태':<12}")
    print("-" * 58)
    for name in inv:
        on_hand = int(inv[name])
        on_order = _get_on_order(name)
        total = on_hand + on_order
        safe = safety.get(name, 0)
        status = "부족" if on_hand <= LOW_STOCK_THRESHOLD else "정상"
        print(f"{name:<10} {on_hand:>8} {on_order:>8} {total:>8} {safe:>8} {status:<12}")
    print(f"\n발주서: 미입고(created) {len(created)}건, 입고완료(received) {len(received)}건")
    if created:
        print("\n[미입고 발주서]")
        for p in created[:10]:
            print(f"  {p.get('id')} | {p.get('item_name')} {p.get('qty')}개 | {p.get('created_at', '')[:10]}")
    print(f"\n데이터 경로: {DATA_DIR}")


@tool
def get_stock(item_name: str) -> str:
    """
    재고를 조회합니다. 실제 입고된 수량(on_hand), 발주서만 있고 미입고 수량(on_order), 합계(가용 예정)를 반환합니다.
    재고 부족 판단은 실제 보유(on_hand)가 5개 이하이면 부족으로 보면 됩니다.

    Args:
        item_name: 품목 이름 (예: 노트북, 키보드, 마우스, 모니터)

    Returns:
        실제재고, 발주중(미입고), 가용예정(실제+발주중), 안전재고, 상태를 설명하는 문자열
    """
    inv = _load_inventory()
    safety = _load_safety_stock()
    name = item_name.strip()
    if name not in inv:
        return f"품목 '{name}'은(는) 등록되지 않았습니다."
    on_hand = int(inv[name])
    on_order = _get_on_order(name)
    total = on_hand + on_order
    safe_qty = safety.get(name, 0)
    low = "재고 부족. 발주 검토 필요." if on_hand <= LOW_STOCK_THRESHOLD else "정상"
    return (
        f"'{name}': 실제재고(입고됨)={on_hand}개, 발주중(미입고)={on_order}개, "
        f"가용 예정 합계={total}개, 통계 안전재고={safe_qty}개. 상태: {low}"
    )


@tool
def list_products() -> str:
    """
    재고를 점검할 수 있는 품목 목록을 반환합니다.
    에이전트가 전체 재고를 점검할 때 먼저 이 도구로 품목 목록을 확인한 뒤, 각 품목에 대해 get_stock을 호출하면 됩니다.

    Returns:
        품목 이름들이 나열된 문자열
    """
    return "품목 목록: " + ", ".join(_load_inventory().keys())


@tool
def add_product(item_name: str, initial_stock: int = 0, safety_stock: int = 10) -> str:
    """
    새 품목을 등록합니다. 재고 목록과 안전재고에 추가되며, 이후 발주·재고 조회 대상이 됩니다.

    Args:
        item_name: 품목 이름 (중복이면 등록 불가)
        initial_stock: 초기 재고 수량 (기본 0)
        safety_stock: 통계 안전재고 수량 (기본 10)

    Returns:
        등록 결과 메시지
    """
    name = item_name.strip()
    if not name:
        return "품목 이름을 입력하세요."
    inv = _load_inventory()
    if name in inv:
        return f"품목 '{name}'은(는) 이미 등록되어 있습니다."
    inv[name] = max(0, int(initial_stock))
    _save_inventory(inv)
    safe = _load_safety_stock()
    safe[name] = max(0, int(safety_stock))
    _ensure_data_dir()
    with open(SAFETY_STOCK_FILE, "w", encoding="utf-8") as f:
        json.dump(safe, f, ensure_ascii=False, indent=2)
    return f"품목 '{name}' 등록됨. 초기 재고={inv[name]}개, 안전재고={safe[name]}개."


@tool
def get_safety_stock(item_name: str) -> str:
    """
    통계에서 산출된 안전재고 수량을 조회합니다. (통계 기반 권장 보유량)

    Args:
        item_name: 품목 이름

    Returns:
        해당 품목의 안전재고 수량 설명 문자열
    """
    safety = _load_safety_stock()
    name = item_name.strip()
    qty = safety.get(name)
    if qty is None:
        return f"품목 '{name}'의 안전재고가 설정되지 않았습니다."
    return f"'{name}' 통계 안전재고: {qty}개"


@tool
def get_demand_context(item_name: str) -> str:
    """
    수요예측에 쓸 수 있는 맥락 정보를 조회합니다. 실제 저장된 매출/매입/재고 시계열에서 집계합니다.
    (record_demand_snapshot으로 일별 데이터 적재 시 반영됨)

    Args:
        item_name: 품목 이름

    Returns:
        최근 매출/매입/재고 추이, 일평균 매출, 예측 수요(다음 7일) 요약 문자열
    """
    name = item_name.strip()
    inv = _load_inventory()
    if name not in inv:
        return f"품목 '{name}'이 없습니다."
    history = _load_demand_history(name)
    if not history:
        return f"'{name}' 수요 이력이 없습니다. record_demand_snapshot으로 일별 데이터를 넣어주세요."
    recent = history[-14:] if len(history) >= 14 else history
    sales_list = [int(r.get("sales", 0)) for r in recent]
    purchase_list = [int(r.get("purchase", 0)) for r in recent]
    stock_list = [int(r.get("stock", 0)) for r in recent]
    total_sales = sum(sales_list)
    total_purchase = sum(purchase_list)
    days = len(recent)
    avg_sales = total_sales / days if days else 0
    forecast_7d = _get_forecast_demand(name)
    trend = "증가" if len(stock_list) >= 2 and stock_list[-1] > stock_list[0] else ("감소" if len(stock_list) >= 2 and stock_list[-1] < stock_list[0] else "유지")
    has_fx = any(r.get("exchange_rate") is not None for r in recent)
    has_temp = any(r.get("temperature") is not None for r in recent)
    if has_fx and has_temp:
        used = "날짜+환율+날씨(기온) 학습"
    elif has_fx:
        used = "날짜+환율 학습"
    elif has_temp:
        used = "날짜+날씨(기온) 학습"
    else:
        used = "날짜 추세 학습"
    return (
        f"'{name}' 수요 맥락 (실제 시계열, 최근 {days}일) — "
        f"매출 합계: {total_sales}개, 매입 합계: {total_purchase}개, "
        f"일평균 매출: {avg_sales:.1f}개, 재고 추이: {trend}. "
        f"예측(다음 {FORECAST_DAYS}일): {forecast_7d:.1f}개 ({used})."
    )


@tool
def get_ai_recommended_order_qty(item_name: str) -> str:
    """
    AI 추천 발주 수량을 조회합니다. 통계 안전재고 + 시계열 수요예측(일평균 매출*7일)을 반영한
    목표 재고에서 현재 보유·발주중을 뺀 값으로 추천합니다.

    Args:
        item_name: 품목 이름

    Returns:
        추천 발주 수량과 근거(안전재고, 예측수요, 목표재고) 요약 문자열
    """
    name = item_name.strip()
    inv = _load_inventory()
    safety = _load_safety_stock()
    if name not in inv:
        return f"품목 '{name}'이 없습니다."
    on_hand = int(inv[name])
    on_order = _get_on_order(name)
    safe = int(safety.get(name, 0))
    # 수요예측: demand_history 시계열에서 일평균 매출 * FORECAST_DAYS
    forecast_demand = _get_forecast_demand(name)
    forecast_int = int(round(forecast_demand))
    # 목표 재고 = 안전재고 + 예측 수요(다음 7일), 추천 = 목표 - 실제 - 발주중
    target_stock = safe + forecast_int
    recommended = max(0, target_stock - on_hand - on_order)
    return (
        f"'{name}' AI 추천 발주 수량: {recommended}개. "
        f"(근거: 목표재고=안전재고 {safe} + 예측수요 {forecast_int} = {target_stock}개, "
        f"실제재고 {on_hand} + 발주중 {on_order} 보유 → 발주 {recommended}개)"
    )


@tool
def record_demand_snapshot(
    date: str,
    item_name: str,
    sales: int,
    purchase: int,
    stock: int,
    exchange_rate: float = None,
    temperature: float = None,
) -> str:
    """
    일별 수요 이력을 적재합니다. date, sales/purchase/stock과 선택적으로 exchange_rate(환율), temperature(일 평균 기온, °C)를 넣으면
    시계열 모델이 날짜·환율·날씨(기온)를 특징으로 학습해 수요예측에 반영합니다.

    Args:
        date: 일자 (YYYY-MM-DD)
        item_name: 품목 이름
        sales: 해당 일 매출(판매) 수량
        purchase: 해당 일 매입 수량
        stock: 해당 일 말 재고 수량
        exchange_rate: 해당 일 환율 (선택, 예: 1380.5)
        temperature: 해당 일 평균 기온 °C (선택, 예: 12.5). 있으면 날씨 특징으로 학습됨.

    Returns:
        적재 결과 메시지
    """
    name = item_name.strip()
    inv = _load_inventory()
    if name not in inv:
        return f"품목 '{name}'이 없습니다. add_product로 먼저 등록하세요."
    try:
        d = datetime.strptime(date.strip(), "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        return "date는 YYYY-MM-DD 형식이어야 합니다."
    record = {
        "date": d,
        "item_name": name,
        "sales": max(0, int(sales)),
        "purchase": max(0, int(purchase)),
        "stock": max(0, int(stock)),
    }
    if exchange_rate is not None:
        try:
            record["exchange_rate"] = float(exchange_rate)
        except (TypeError, ValueError):
            pass
    if temperature is not None:
        try:
            record["temperature"] = float(temperature)
        except (TypeError, ValueError):
            pass
    _append_demand_record(record)
    extra = []
    if "exchange_rate" in record:
        extra.append(f"환율={record['exchange_rate']}")
    if "temperature" in record:
        extra.append(f"기온={record['temperature']}°C")
    extra_msg = " " + " ".join(extra) if extra else ""
    return f"수요 이력 적재됨: {d} {name} 매출={record['sales']} 매입={record['purchase']} 재고={record['stock']}{extra_msg}."


@tool
def create_purchase_order(item_name: str, qty: int, reason: str) -> str:
    """
    발주서를 생성합니다. 실제 매입(입고)은 하지 않고, 발주 문서만 만들고 발주중 수량으로 관리합니다.
    나중에 입고 처리 시 재고에 반영할 수 있습니다.

    Args:
        item_name: 품목 이름
        qty: 발주 수량 (양수)
        reason: 발주 사유 (예: 'AI 추천 발주', '안전재고 확보')

    Returns:
        발주서 생성 결과 (발주서 ID 포함)
    """
    name = item_name.strip()
    inv = _load_inventory()
    if name not in inv:
        return f"품목 '{name}'이 없습니다."
    qty = max(0, int(qty))
    if qty == 0:
        return "발주 수량은 1 이상이어야 합니다."
    po_id = "PO-" + datetime.now(UTC).strftime("%Y%m%d") + "-" + str(uuid.uuid4())[:8]
    po = {
        "id": po_id,
        "item_name": name,
        "qty": qty,
        "status": "created",
        "created_at": datetime.now(UTC).isoformat() + "Z",
        "reason": reason.strip(),
    }
    _append_purchase_order(po)
    return f"발주서 생성됨(실제 매입 없음). ID={po_id}, 품목={name}, 수량={qty}, 사유={reason}. 발주중(미입고)으로 관리됩니다."


@tool
def list_purchase_orders(item_name: str = "") -> str:
    """
    발주서 목록을 조회합니다. 품목을 지정하면 해당 품목만, 비우면 전체.
    status: created=발주만 함(미입고), received=입고 완료.

    Args:
        item_name: 품목 이름 (선택, 비우면 전체)

    Returns:
        발주서 목록 요약 문자열
    """
    pos = _load_purchase_orders()
    if item_name and item_name.strip():
        pos = [p for p in pos if p.get("item_name") == item_name.strip()]
    if not pos:
        return "발주서가 없습니다." if not item_name else f"'{item_name}' 발주서가 없습니다."
    lines = []
    for p in pos:
        lines.append(
            f"  {p.get('id')} | {p.get('item_name')} | {p.get('qty')}개 | {p.get('status')} | {p.get('created_at', '')[:10]} | {p.get('reason', '')}"
        )
    return "발주서 목록:\n" + "\n".join(lines)


@tool
def receive_purchase_order(po_id: str) -> str:
    """
    발주서를 입고 처리합니다. 해당 발주서의 수량을 실제 재고에 더하고, 발주서 상태를 received로 바꿉니다.
    (실제 매입이 완료됐을 때 호출)

    Args:
        po_id: 발주서 ID (예: PO-20260310-abc12345)

    Returns:
        입고 처리 결과 메시지
    """
    po_id = po_id.strip()
    pos = _load_purchase_orders()
    found = None
    for i, p in enumerate(pos):
        if p.get("id") == po_id:
            found = i
            break
    if found is None:
        return f"발주서 ID '{po_id}'를 찾을 수 없습니다."
    po = pos[found]
    if po.get("status") == "received":
        return f"발주서 '{po_id}'는 이미 입고 완료된 상태입니다."
    item_name = po.get("item_name", "").strip()
    qty = int(po.get("qty", 0))
    inv = _load_inventory()
    if item_name not in inv:
        return f"품목 '{item_name}'이 재고 목록에 없습니다."
    inv[item_name] = int(inv[item_name]) + qty
    _save_inventory(inv)
    po["status"] = "received"
    po["received_at"] = datetime.now(UTC).isoformat() + "Z"
    pos[found] = po
    _save_purchase_orders(pos)
    # 입고 이력 로그 (감사 추적)
    _ensure_data_dir()
    log_entry = {
        "event": "receive",
        "po_id": po_id,
        "item_name": item_name,
        "qty": qty,
        "timestamp": po["received_at"],
    }
    with open(RECEIVE_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    return f"입고 완료. 발주서 {po_id}: {item_name} {qty}개 재고 반영됨. 현재 {item_name} 재고={inv[item_name]}개."


@tool
def emit_low_stock_event(item_name: str, current_qty: int, reason: str) -> str:
    """재고 부족 시 이벤트 발송. get_stock 결과가 5개 이하일 때 호출.

    Args:
        item_name: 재고 부족한 품목 이름
        current_qty: 현재 재고 수량
        reason: 부족 사유 (예: 재고 0개, 기준 이하)
    """
    event = {
        "event_type": "low_stock",
        "item_name": item_name.strip(),
        "current_qty": int(current_qty),
        "reason": reason.strip(),
        "timestamp": datetime.now(UTC).isoformat() + "Z",
    }
    # 로컬 로그 적재 (자동 모니터링 결과 추적용)
    EVENTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(EVENTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

    # 선택: 웹훅으로 외부 시스템에 이벤트 전달
    webhook_url = os.environ.get("LOW_STOCK_WEBHOOK_URL")
    if webhook_url:
        try:
            import urllib.request
            req = urllib.request.Request(
                webhook_url,
                data=json.dumps(event).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as _:
                pass
        except Exception as e:
            return f"이벤트 로그 저장됨. 웹훅 발송 실패: {e}"
    return f"low_stock 이벤트 발송 완료: {item_name} (현재 {current_qty}개, 사유: {reason})"






def create_agent(use_local_model: bool = False):
    """사용할 백엔드에 따라 에이전트 생성."""
    if use_local_model:
        # 로컬 모델: 기본 SmolLM2-1.7B (smolagents·huggingface-hub 호환). Qwen2.5-VL은 최신 transformers 필요
        from smolagents import TransformersModel
        default_local = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
        model_id = os.environ.get("HF_LOCAL_MODEL_ID", default_local)
        hf_token = os.environ.get("HF_TOKEN")
        model_kwargs = {"token": hf_token} if hf_token else {}
        model = TransformersModel(
            model_id=model_id,
            max_new_tokens=1024,
            model_kwargs=model_kwargs,
        )
    else:
        # Hugging Face Inference API (HF_TOKEN 필요)
        from smolagents import InferenceClientModel
        model_id = os.environ.get("HF_MODEL_ID", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
        model = InferenceClientModel(model_id=model_id)
    # 프로젝트 루트를 path에 넣어 에이전트 실행 시 web_search 스텁 등 로컬 모듈 import 가능
    _project_root = Path(__file__).resolve().parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))
    return CodeAgent(
        tools=[
            list_products,
            add_product,
            get_stock,
            get_safety_stock,
            get_demand_context,
            record_demand_snapshot,
            get_ai_recommended_order_qty,
            create_purchase_order,
            list_purchase_orders,
            receive_purchase_order,
            emit_low_stock_event,
        ],
        model=model,
        additional_authorized_imports=["web_search", "json", "pathlib"],
    )


# 지능형 에이전트: 목표 기반으로 스스로 판단해 행동
INTELLIGENT_AGENT_GOAL = (
    "재고 건전성을 유지하는 것이 너의 목표다. "
    "재고 부족 품목은 알리고(emit_low_stock_event), 수요예측을 반영해 부족할 품목은 발주서를 만들고(create_purchase_order), "
    "이미 발주중인 건은 중복 발주하지 말 것. 필요 없으면 아무것도 안 해도 된다."
)


def _load_agent_memory():
    """지능형 에이전트의 마지막 실행 요약 (기억)"""
    if not AGENT_MEMORY_FILE.exists():
        return {"last_run": None, "summary": ""}
    try:
        with open(AGENT_MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"last_run": None, "summary": ""}


def _save_agent_memory(summary: str):
    _ensure_data_dir()
    with open(AGENT_MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {"last_run": datetime.now(UTC).isoformat() + "Z", "summary": summary[:500]},
            f,
            ensure_ascii=False,
            indent=2,
        )


def _get_current_state_summary() -> str:
    """현재 재고·발주 상태를 짧은 문장으로 (지능형 에이전트에게 전달용)"""
    inv = _load_inventory()
    pos = _load_purchase_orders()
    created = [p for p in pos if p.get("status") == "created"]
    lines = []
    for name in inv:
        on_hand = int(inv[name])
        on_order = sum(int(p.get("qty", 0)) for p in pos if p.get("item_name") == name and p.get("status") == "created")
        lines.append(f"{name}: 실제재고 {on_hand}, 발주중 {on_order}")
    return "현재 상태: " + "; ".join(lines) + f". 미입고 발주서 {len(created)}건."


# 자동 모니터링: 재고 부족 시 스스로 이벤트 발송
MONITOR_TASK = (
    "list_products로 품목 목록을 확인한 뒤, 각 품목에 대해 get_stock으로 재고를 조회해. "
    "재고가 부족한 품목(실제재고 기준 이하)이 있으면 그 품목마다 emit_low_stock_event를 호출해서 이벤트를 발송해. "
    "부족한 품목이 없으면 그냥 '전체 재고 정상'이라고만 답해."
)

# 자동 발주: 수요예측 반영 — 통계 안전재고 + AI 추천으로 발주서만 생성(실제 매입 없음)
AUTO_ORDER_TASK = (
    "list_products로 품목 목록을 확인한 뒤, 각 품목에 대해: "
    "get_stock으로 실제재고·발주중(미입고)·안전재고를 보고, "
    "get_safety_stock으로 통계 안전재고를 확인하고, "
    "get_demand_context로 매출/매입/재고/날씨/환율 맥락을 보고, "
    "get_ai_recommended_order_qty로 AI 추천 발주 수량을 받아. "
    "추천 수량이 1개 이상인 품목만 create_purchase_order로 발주서를 생성해. "
    "실제 매입은 하지 말고 발주서만 만들면 됨. 발주서만 있고 미입고인 수량은 get_stock의 '발주중'에 포함돼 관리돼. "
    "처리 결과를 요약해서 알려줘."
)


def _has_any_low_stock() -> bool:
    """현재 재고 파일 기준으로 부족 품목이 하나라도 있으면 True"""
    inv = _load_inventory()
    for name, qty in inv.items():
        try:
            if int(qty) <= LOW_STOCK_THRESHOLD:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _run_intelligent_agent_once(agent) -> str:
    """지능형 에이전트 과제 1회 실행 후 메모리 저장, 결과 문자열 반환"""
    print("에이전트 실행 중... (로컬 모델이라 1~2분 걸릴 수 있음. 중단하지 마세요.)", flush=True)
    task = _build_intelligent_task()
    result = agent.run(task)
    _save_agent_memory(str(result)[:500])
    return result


def _build_intelligent_task() -> str:
    """목표 + 현재 상태 + 마지막 실행 기억을 넣어 지능형 에이전트용 과제 문자열 생성"""
    state = _get_current_state_summary()
    mem = _load_agent_memory()
    last_info = f"마지막 실행: {mem['last_run'] or '없음'}. 요약: {mem['summary'] or '없음'}." if mem else ""
    return (
        f"너의 목표: {INTELLIGENT_AGENT_GOAL}\n\n"
        f"{state}\n\n"
        f"{last_info}\n\n"
        "위 목표와 현재 상태를 보고, 필요한 행동만 골라서 도구를 사용해. "
        "재고 부족이면 emit_low_stock_event, 발주가 필요하면 get_ai_recommended_order_qty 확인 후 create_purchase_order. "
        "이미 발주중이면 중복 발주하지 말 것. 할 일 없으면 '할 일 없음'이라고만 답해. "
        "한 번 실행한 뒤 무엇을 했는지 짧게 요약해서 마지막에 알려줘."
    )


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="재고관리 AI 에이전트: 이벤트 발송, 수요예측 기반 발주서 생성(실제 매입 없음), 미입고 포함 재고 관리"
    )
    parser.add_argument("--local", action="store_true", help="로컬 Transformers 모델 사용")
    parser.add_argument("--task", type=str, default=None, help="에이전트에게 할 질문 (미입력 시 기본 질문)")
    parser.add_argument(
        "--monitor",
        action="store_true",
        help="자동 모니터링: 전체 재고 점검 후 부족한 품목에 대해 스스로 이벤트 발송",
    )
    parser.add_argument(
        "--auto-order",
        action="store_true",
        help="자동 발주: 수요예측(안전재고+매출/매입/날씨/환율) 반영해 AI 추천으로 발주서만 생성(실제 매입 없음)",
    )
    parser.add_argument(
        "--receive",
        type=str,
        metavar="PO_ID",
        help="발주서 입고 처리 (예: --receive PO-20260310-abc12345). 모델 없이 도구만 실행 가능.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="재고·발주 요약만 출력 (모델 없이 실행 가능)",
    )
    parser.add_argument(
        "--intelligent",
        action="store_true",
        help="지능형 에이전트: 목표 기반으로 스스로 판단해 모니터링·발주 수행 (한 번 실행)",
    )
    parser.add_argument(
        "--daemon",
        type=int,
        nargs="?",
        metavar="MINUTES",
        const=30,
        default=None,
        help="지능형 에이전트를 N분마다 반복 실행 (예: --daemon 30). 중단하려면 Ctrl+C.",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="실시간 파일 감시: data/inventory.json 변경 시 재고 부족이 있으면 지능형 에이전트 1회 실행. 디바운스 적용. 중단: Ctrl+C.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="대화 모드: 입력할 때마다 모델이 답변. 빈 줄 또는 '종료' 입력 시 끝.",
    )
    args = parser.parse_args()

    # 입고 처리만 할 때는 HF_TOKEN 없이 실행 가능
    if args.receive:
        print(receive_purchase_order(args.receive))
        return
    if args.summary:
        _print_summary()
        return

    if not args.local and not os.environ.get("HF_TOKEN"):
        print("Inference API 사용 시 HF_TOKEN 환경 변수를 설정하세요.")
        print("또는 --local 로 로컬 모델을 사용할 수 있습니다.")
        print("\n예: 재고·발주 도구만 테스트")
        print(get_stock("마우스"))
        print(get_ai_recommended_order_qty("마우스"))
        return

    agent = create_agent(use_local_model=args.local)
    if args.watch:
        last_content_hash = None
        last_agent_run = 0.0
        did_initial_check = False
        watch_path = INVENTORY_FILE.resolve()
        print(f"재고 파일 감시 중: {watch_path}")
        print(f"내용 변경 시 재고 부족이 있으면 지능형 에이전트 실행 (디바운스 {WATCH_DEBOUNCE_SECONDS}초). 중단: Ctrl+C\n", flush=True)
        poll_count = 0
        while True:
            try:
                if INVENTORY_FILE.exists():
                    try:
                        content = INVENTORY_FILE.read_text(encoding="utf-8")
                        content_hash = hashlib.md5(content.encode()).hexdigest()
                    except Exception as e:
                        content_hash = None
                        if poll_count % 20 == 1:
                            print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 파일 읽기 오류: {e}", flush=True)
                    now = time.time()
                    # 시작 시 한 번: 현재 재고에 부족이 있으면 바로 1회 실행
                    if not did_initial_check:
                        did_initial_check = True
                        last_content_hash = content_hash
                        if _has_any_low_stock():
                            print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 시작 시 재고 부족 있음 → 지능형 에이전트 실행...", flush=True)
                            result = _run_intelligent_agent_once(agent)
                            print(f"결과: {result}\n", flush=True)
                            last_agent_run = now
                            if EVENTS_LOG.exists():
                                print(f"이벤트 로그: {EVENTS_LOG}", flush=True)
                            if PO_FILE.exists():
                                print(f"발주서: {PO_FILE}", flush=True)
                        else:
                            print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 시작 시 재고 부족 품목 없음. 파일 저장 시 변경 감지합니다.", flush=True)
                    # 파일 내용이 바뀌었을 때 (모니터 재고 등 수정 후 저장하면 여기서 감지)
                    elif content_hash is not None and last_content_hash is not None and content_hash != last_content_hash:
                        print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 재고 파일 내용 변경 감지.", flush=True)
                        if (now - last_agent_run) < WATCH_DEBOUNCE_SECONDS:
                            left = int(WATCH_DEBOUNCE_SECONDS - (now - last_agent_run))
                            print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 디바운스 {left}초 남음, 스킵.", flush=True)
                        elif not _has_any_low_stock():
                            print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 재고 부족 품목 없음 (기준: {LOW_STOCK_THRESHOLD}개 이하), 스킵.", flush=True)
                        else:
                            print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 재고 부족 있음 → 지능형 에이전트 실행...", flush=True)
                            result = _run_intelligent_agent_once(agent)
                            print(f"결과: {result}\n", flush=True)
                            last_agent_run = now
                            if EVENTS_LOG.exists():
                                print(f"이벤트 로그: {EVENTS_LOG}", flush=True)
                            if PO_FILE.exists():
                                print(f"발주서: {PO_FILE}", flush=True)
                    if content_hash is not None:
                        last_content_hash = content_hash
                else:
                    last_content_hash = None
                poll_count += 1
                if poll_count % 20 == 0:
                    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 감시 중... (저장하면 변경 감지)", flush=True)
            except KeyboardInterrupt:
                print("\n파일 감시 종료.", flush=True)
                break
            except Exception as e:
                print(f"감시 중 오류: {e}", flush=True)
            time.sleep(WATCH_POLL_INTERVAL)
        return
    if args.daemon is not None:
        interval_sec = max(60, args.daemon * 60)
        print(f"지능형 에이전트 데몬: {args.daemon}분마다 실행. 중단: Ctrl+C\n")
        while True:
            try:
                task = _build_intelligent_task()
                print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] 실행 중...")
                result = agent.run(task)
                print(f"결과: {result}\n")
                _save_agent_memory(str(result)[:500])
                if EVENTS_LOG.exists():
                    print(f"이벤트 로그: {EVENTS_LOG}")
                print(f"다음 실행까지 {args.daemon}분 대기...\n")
            except KeyboardInterrupt:
                print("\n데몬 종료.")
                break
            except Exception as e:
                print(f"실행 오류: {e}\n")
            time.sleep(interval_sec)
        return
    if args.intelligent:
        task = args.task or _build_intelligent_task()
        print("모드: 지능형 에이전트 (목표 기반 자율 판단)\n")
        result = agent.run(task)
        print(f"결과: {result}")
        _save_agent_memory(str(result)[:500])
    elif args.auto_order:
        task = args.task or AUTO_ORDER_TASK
        print("모드: 자동 발주 (수요예측 반영, 발주서만 생성)\n")
        result = agent.run(task)
        print(f"결과: {result}")
    elif args.monitor:
        task = args.task or MONITOR_TASK
        print("모드: 자동 모니터링 (재고 부족 시 이벤트 발송)\n")
        result = agent.run(task)
        print(f"결과: {result}")
    elif args.chat:
        print("대화 모드 (재고 에이전트). 빈 줄 또는 '종료' 입력 시 끝.\n", flush=True)
        while True:
            try:
                user = input("You> ").strip()
                if not user or user in ("종료", "quit", "exit", "q"):
                    print("대화 종료.")
                    break
                result = agent.run(user)
                print(f"\nAgent> {result}\n", flush=True)
            except KeyboardInterrupt:
                print("\n대화 종료.")
                break
            except EOFError:
                break
        return
    else:
        task = args.task or "노트북이랑 키보드 재고가 각각 몇 개야?"
        print(f"질문: {task}\n")
        result = agent.run(task)
        print(f"결과: {result}")
    if EVENTS_LOG.exists():
        print(f"\n발송된 이벤트 로그: {EVENTS_LOG}")
    if PO_FILE.exists():
        print(f"발주서 파일: {PO_FILE}")


if __name__ == "__main__":
    main()
