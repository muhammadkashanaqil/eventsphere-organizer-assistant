# EventSphere Organizer Assistant (separate service)

Folders
- Python service (this folder): app.py, main.py, agent.py, tools.py, policy.py, javaclient.py, guide.py, models.py, config.py
- java/        -> 3 NEW Java files + 2 lines for application.properties
- frontend/    -> organizerAssistant.js + AssistantChat.jsx
- tests/       -> `python -m pytest -q` (30 tests, fake Java + fake Gemini, no internet needed)

Security in one picture
  Dashboard -> Java /api/organizer/assistant/chat (ORGANIZER role only, rate limit)
            -> this service (secret key + organizer token) -> Gemini
            -> read tools: GET only, fixed allow-list, organizer's own token
            -> prepare_* tools: build a proposal only
  Dashboard shows Confirm -> dashboard calls your EXISTING endpoint with the organizer's login.
  This service has no database key and no write method. Admin/user/organization-admin routes are not in policy.py.
