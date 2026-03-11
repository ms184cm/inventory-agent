# 재고관리 AI 에이전트 (Hugging Face smolagents)

- 재고 조회 후 **부족 시 스스로 이벤트 발송**
- **수요예측**: 통계 안전재고 + AI(매출/매입/재고/날씨/환율)로 더 정확한 발주량 추천 → **발주서만 생성(실제 매입 없음)**
- **발주서만 있고 미입고인 수량**도 포함해 재고 관리 (실제재고 + 발주중 = 가용 예정)

## 구조

- **simple_agent.py**
  - `list_products` – 품목 목록
  - `get_stock` – 실제재고(입고됨) + 발주중(미입고) + 가용 예정 + 안전재고
  - `get_safety_stock` – 통계 기반 안전재고 수량
  - `get_demand_context` – **실제 시계열**에서 매출/매입/재고 추이·일평균 매출·예측 수요(7일) 요약
  - `record_demand_snapshot` – 일별 수요 이력 적재 (date, 품목, 매출, 매입, 재고). 적재된 데이터로 수요예측 계산
  - `get_ai_recommended_order_qty` – **목표재고(안전재고 + 시계열 예측수요) − 실제 − 발주중** 으로 추천 발주량 산출
  - `create_purchase_order` – 발주서만 생성(실제 매입 없음), 발주중으로 관리
  - `list_purchase_orders` – 발주서 목록 (created=미입고, received=입고완료)
  - `receive_purchase_order` – 발주서 입고 처리: 해당 수량을 재고에 반영하고 status를 received로 변경 (입고 시 `data/receive_log.jsonl`에 이력 기록)
  - `add_product` – 새 품목 등록 (초기 재고·안전재고 설정)
  - `emit_low_stock_event` – 재고 부족 이벤트 발송
- **data/** – 첫 실행 시 생성
  - `inventory.json` – 품목별 실제 재고(입고된 수량)
  - `safety_stock.json` – 품목별 통계 안전재고
  - `purchase_orders.jsonl` – 발주서 목록 (발주서만 있고 미입고인 건도 여기서 관리)
  - `receive_log.jsonl` – 입고 처리 이력 (감사 추적)
  - `demand_history.jsonl` – 일별 수요 시계열 (date, item_name, sales, purchase, stock). 없으면 14일 치 시드 자동 생성
- **low_stock_events.jsonl** – 재고 부족 이벤트 로그
- **requirements.txt** – `smolagents[toolkit]`, 로컬 실행 시 transformers/torch

재고 부족 기준은 `LOW_STOCK_THRESHOLD`(기본 5개 이하, 실제재고 기준)입니다.

## 설치

```bash
cd d:\Util\2033.AI\20260310
pip install -r requirements.txt
```

로컬 모델만 쓸 경우:

```bash
pip install "smolagents[toolkit,transformers]"
```

## 실행

### 1) 도구만 테스트 (API/모델 없이)

```bash
python simple_agent.py
```

`HF_TOKEN`이 없으면 재고 도구만 실행해 보여줍니다.

### 2) Hugging Face Inference API 사용

[허깅페이스](https://huggingface.co/settings/tokens)에서 토큰 발급 후:

```bash
set HF_TOKEN=your_token_here
python simple_agent.py --task "마우스 재고가 얼마나 있어?"
```

### 3) 로컬 모델 사용 (GPU 권장)

```bash
python simple_agent.py --local --task "노트북과 모니터 재고 알려줘"
```

### 4) 자동 모니터링 (재고 부족 시 스스로 이벤트 발송)

에이전트가 전체 품목 재고를 점검하고, 부족한 품목에 대해 **스스로 판단해** `emit_low_stock_event`를 호출합니다.

```bash
set HF_TOKEN=your_token_here
python simple_agent.py --monitor
```

발송된 이벤트는 `low_stock_events.jsonl`에 기록됩니다.  
외부 시스템 연동이 필요하면 `LOW_STOCK_WEBHOOK_URL` 환경 변수에 웹훅 URL을 설정하면 해당 URL로 POST됩니다.

### 5) 지능형 에이전트 (목표 기반 자율 판단)

에이전트에게 **목표**(재고 건전성 유지)와 **현재 상태·마지막 실행 기억**을 주고, 스스로 판단해 모니터링·발주를 수행합니다. 한 번만 실행:

```bash
set HF_TOKEN=your_token
python simple_agent.py --intelligent
```

**계속 실행**(N분마다 반복, Ctrl+C로 중단):

```bash
python simple_agent.py --daemon 30
```

마지막 실행 요약은 `data/agent_memory.json`에 저장되어 다음 실행 시 참고됩니다.

### 6) 자동 발주 (수요예측 반영, 발주서만 생성)

통계 안전재고와 매출/매입/재고/날씨/환율 맥락을 반영해 AI가 추천 발주량을 산출하고, **발주서만 생성**합니다. 실제 매입은 하지 않으며, 발주서만 있고 미입고인 수량은 `get_stock`의 "발주중"으로 관리됩니다.

```bash
set HF_TOKEN=your_token_here
python simple_agent.py --auto-order
```

### 7) 발주서 입고 처리 (실제 매입 완료 시)

발주서 ID를 지정하면 해당 수량을 재고에 반영하고, 발주서 상태를 `received`로 바꿉니다. 모델 없이 실행 가능합니다.

```bash
python simple_agent.py --receive PO-20260310-abc12345
```

에이전트에게 요청할 수도 있습니다: `--task "발주서 목록 보고 미입고 건 중 PO-xxx 입고 처리해줘"`

### 8) 재고·발주 요약 (모델 없이)

현재 재고, 발주중, 안전재고, 발주서 현황을 한 번에 볼 수 있습니다.

```bash
python simple_agent.py --summary
```

### 9) 새 품목 등록

에이전트에게 `add_product` 도구로 등록하거나, `--task "새 품목 USB케이블 초기재고 5, 안전재고 10으로 등록해줘"` 처럼 요청할 수 있습니다.

### 10) 다른 질문으로 실행

```bash
python simple_agent.py --task "재고 부족한 품목 있어?"
python simple_agent.py --task "마우스 AI 추천 발주량과 발주서 목록 알려줘"
```

## 재고·발주 확장

- **실제 재고/안전재고**: `data/inventory.json`, `data/safety_stock.json`을 실제 DB/API와 연동하거나, `_load_inventory()`, `_load_safety_stock()`을 수정하면 됩니다.
- **수요 시계열**: `record_demand_snapshot(날짜, 품목, 매출, 매입, 재고)`으로 일별 데이터를 넣으면, `get_demand_context`·`get_ai_recommended_order_qty`가 이 데이터로 예측합니다. ERP/배치에서 일 마감 시 호출하면 됩니다.
- **수요예측 계산**: 시계열(날짜·환율·기온) 학습 후 **최근 7일 실제 매출로 실시간 보정**(`RECENT_WEIGHT` 블렌딩). 배치로 지난주에 10년치 학습해 두었어도, 그 이후 1주일 누락분이 최근 데이터 보정으로 반영됩니다. 목표재고 = 안전재고 + 예측수요, 추천 발주 = 목표재고 − 실제재고 − 발주중.
- 에이전트는 `get_stock`으로 실제재고·발주중을 보고, 부족 시 이벤트를 보내고, `--auto-order` 시 추천량으로 발주서만 생성합니다. 실제 입고가 완료되면 `receive_purchase_order(po_id)`로 입고 처리하면 재고에 반영됩니다.

## 참고

- [smolagents 문서](https://huggingface.co/docs/smolagents)
- [Agents on the Hub](https://huggingface.co/docs/hub/agents)
