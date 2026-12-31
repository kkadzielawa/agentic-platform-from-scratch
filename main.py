
from model import OpenAICompatibleProvider
from contracts import Message

from bookstore import (
    get_price,
    get_stock,
    search_books,
    GET_PRICE_TOOL,
    GET_STOCK_TOOL,
    SEARCH_BOOKS_TOOL
)

from tool_registry import ToolRegistry
from agent import Agent
from session_state import InMemorySessionStore
from model_registry import ModelRegistry
from model_gateway import ModelGateway


SYSTEM_PROMPT = """
You are a helpful bookstore assistant.

You have access to tools for searching the catalog,
checking prices and checking inventory.

Rules:
1. Use search_books to discover book titles when
   the user provides a partial title or search term.
2. Use get_price to obtain current book prices.
3. Use get_stock to obtain current availability.
4. You may call tools repeatedly and use their
   results to decide which tools to call next.
5. Never invent bookstore prices, titles or stock quantities.
6. Only report inventory information obtained from tools.
7. Explain tool errors to the user.
8. For general knowledge questions unrelated to the
   bookstore, answer directly using your own knowledge.
9. Do not call tools when they are unnecessary.
"""


def main():

    # 1. Initialize the tool registry.

    registry = ToolRegistry()

    registry.register(GET_PRICE_TOOL, get_price)
    registry.register(GET_STOCK_TOOL, get_stock)
    registry.register(SEARCH_BOOKS_TOOL, search_books)

    # 2. Configure the inference provider.

    local_provider = OpenAICompatibleProvider(
        model="qwen3:4b",
        url="http://localhost:11434/v1/chat/completions",
        temperature=0.0,
        timeout=120,
        debug=False
    )

    # 3. Register available model providers.

    model_registry = ModelRegistry()

    model_registry.register(
        "local-small",
        local_provider
    )

    # 4. Configure the model gateway.

    gateway = ModelGateway(
        registry=model_registry,
        route=("local-small",),
        max_retries=1,
        base_delay=0.5
    )

    # 5. Initialize the agent.

    agent = Agent(
        model=gateway,
        registry=registry,
        max_model_calls=6,
        max_tool_calls=12
    )

    # 6. Initialize system instructions.

    system_messages = [
        Message(
            role="system",
            content=SYSTEM_PROMPT
        )
    ]

    # 7. Initialize the session store.

    store = InMemorySessionStore()

    session = store.create()

    print("Bookstore Agent")
    print("Commands: /new, /state, exit")
    print(f"Session: {session.session_id}\n")

    # 8. Start the CLI.

    while True:

        user_input = input("User: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        # Create a new independent session.

        if user_input == "/new":

            session = store.create()

            print(
                f"\nNew session: "
                f"{session.session_id}\n"
            )

            continue

        # Inspect current session state.

        if user_input == "/state":

            print(f"\nSession: {session.session_id}")
            print(f"Messages: {len(session.history)}")
            print(f"Active run: {session.active_run_id}")

            for message in session.history:
                print(f"[{message.role}] {message.content}")

            print()

            continue

        # 9. Initialize a new run.

        run = session.begin_turn(user_input)

        # 10. Execute the agent.

        try:

            answer = agent.execute_turn(
                session=session,
                run=run,
                system_messages=system_messages
            )

            print(f"\nAssistant: {answer.content}\n")

        except (RuntimeError, OSError, ValueError) as error:

            print(f"\nError: {error}\n")

        finally:

            # 11. Inspect execution state.

            print(f"[SESSION] {session.session_id}")
            print(f"[RUN] {run.run_id}")
            print(f"[PHASE] {run.phase.value}")
            print(f"[MODEL CALLS] {run.model_calls}")
            print(f"[TOOL CALLS] {run.tool_calls}")
            print(f"[HISTORY] {len(session.history)}")

            if run.error:
                print(f"[ERROR] {run.error}")

            print()


if __name__ == "__main__":
    main()
