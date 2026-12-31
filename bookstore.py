from contracts import ToolSpec

BOOKS = {
    "linear algebra": {"price": 30, "stock": 5},
    "calculus": {"price": 40, "stock": 3},
    "python programming": {"price": 25, "stock": 10},
    "statistics": {"price": 35, "stock": 0},
}


def get_price(title: str) -> dict:
    book = BOOKS.get(title.strip().lower())

    if book is None:
        return {"error": f"Book '{title}' not found"}

    return {
        "title": title,
        "price": book["price"],
        "currency": "USD"
    }


def get_stock(title: str) -> dict:
    book = BOOKS.get(title.strip().lower())

    if book is None:
        return {"error": f"Book '{title}' not found"}

    return {
        "title": title,
        "stock": book["stock"]
    }



def search_books(query: str) -> dict:

    matches = [
        title
        for title in BOOKS
        if query.lower() in title
    ]

    return {
        "query": query,
        "matches": matches
    }



GET_PRICE_TOOL = ToolSpec(
    name="get_price",
    description="Returns the current price of a book in USD.",
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Exact book title"
            }
        },
        "required": ["title"],
        "additionalProperties": False
    }
)


GET_STOCK_TOOL = ToolSpec(
    name="get_stock",
    description="Returns the available quantity of a book.",
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Exact book title"
            }
        },
        "required": ["title"],
        "additionalProperties": False
    }
)


SEARCH_BOOKS_TOOL = ToolSpec(
    name="search_books",
    description=(
        "Search the bookstore catalog for books "
        "whose titles contain the supplied query."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Partial book title"
            }
        },
        "required": ["query"],
        "additionalProperties": False
    }
)
