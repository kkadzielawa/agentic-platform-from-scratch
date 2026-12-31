from state import SessionState


class InMemorySessionStore:

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def create(self) -> SessionState:

        session = SessionState()

        self._sessions[
            session.session_id
        ] = session

        return session

    def get(self, session_id: str) -> SessionState:

        return self._sessions[session_id]