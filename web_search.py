"""
스텁: 에이전트가 import web_search 를 시도할 때 실패하지 않도록.
실제 검색 없이 안내만 반환. 재고 에이전트는 get_stock 등 제공 도구만 사용.
"""

def search(query: str) -> str:
    return (
        "[web_search 미지원] 이 에이전트에서는 웹 검색을 쓰지 않습니다. "
        "재고/발주는 get_stock, get_ai_recommended_order_qty, create_purchase_order 등 제공된 도구만 사용하세요."
    )
