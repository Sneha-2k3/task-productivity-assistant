# Task Productivity Assistant

A chat-based task manager powered by a local LLM and a multi-agent LangGraph workflow. Describe what you want in plain English ("add a high-priority task to finish the report by Friday", "what's overdue?") and a supervisor agent plans the work, delegates it to specialist agents, and reads and writes a MySQL database. The model runs locally through Ollama, so your task data stays on your machine.

## Features

- **Task management:** create, search, filter, update and summarize tasks (priority, due date, status, overdue tracking)
- **Multi-agent design:** a supervisor plans, a read-only query agent and a write-enabled management agent execute
- **Safe deletion:** the LLM can only request a delete; it runs after you explicitly confirm
- **Persistent conversations:** multiple chats, auto-titled, stored in MySQL and kept across restarts
- **Long-term memory:** explicit commands plus automatic extraction of preferences and goals
- **Two interfaces:** terminal chat and a Streamlit web app

## Tech stack

Layer	Technology
Language	Python 3
LLM runtime	Ollama (default qwen3:4b)
Agent framework	LangChain, LangGraph, langchain-ollama
Structured output	Pydantic with JSON-schema output
Database	MySQL (mysql-connector-python, PyMySQL checkpointer)
UI	Streamlit
Config	python-dotenv


| Layer | Technology |
|---|---|
| Language | Python 3 |
| LLM runtime | Ollama (default `qwen3:4b`) |
| Agent framework | LangChain, LangGraph, `langchain-ollama` |
| Structured output | Pydantic with JSON-schema output |
| Database | MySQL (`mysql-connector-python`, PyMySQL checkpointer) |
| UI | Streamlit |
| Config | python-dotenv |

## System workflow

<img width="2578" height="2738" alt="9d95f5a5-f6b8-4ac0-a1e2-0fade23c104e" src="https://github.com/user-attachments/assets/86118126-2d8d-47dd-ae9d-5f4caf82ae78" />



## Project structure

```
app/
├── config.py              environment settings
├── application.py         shared workflow (process_message)
├── main.py                terminal chat
├── streamlit_app.py       web UI
├── database/              connection, schema, task / conversation / memory SQL
├── tools/                 LLM tools and permission registry
└── agent/                 supervisor, specialist agents, prompts, memory manager
```

## Database

| Table | Purpose | Key columns |
|---|---|---|
| `tasks` | Task data | `task_id`, `title`, `description`, `priority`, `due_date`, `status`, `created_at`, `updated_at` |
| `conversations` | One row per chat; `conversation_id` is also the LangGraph thread id | `conversation_id`, `title`, `pending_delete_task_id`, `created_at`, `updated_at` |
| `memories` | Long-term memory | `memory_id`, `memory_text`, `memory_type` (`explicit` / `automatic`), `source_conversation_id`, timestamps |
| `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` | Chat history, created by the LangGraph MySQL checkpointer | managed automatically |

`priority` is `Low` / `Medium` / `High`. `status` is `Pending` / `In Progress` / `Completed`.

## Memory

| Kind | Stored in | Holds |
|---|---|---|
| Conversation history | Checkpoint tables | Messages of each chat |
| Long-term memory | `memories` | Durable facts about the user |
| Task data | `tasks` | The task list the agents read |

- **Explicit:** `Remember that I prefer morning deadlines`, `Forget memory 4`, `What do you remember about me?`
- **Automatic:** after each message, a second LLM call saves stable preferences, goals and ongoing projects. It skips secrets and one-off details, and failures never block task operations.
- **Retrieval:** keyword-overlap scoring; the top 3 matches are added to the planner prompt.

## Setup

Requires Python 3.10+, MySQL 8 and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
pip install pymysql langgraph-checkpoint-mysql
ollama pull qwen3:4b
cp .env.example .env              # fill in values
python -m app.database.schema     # creates the tasks table
```

`schema.py` creates only `tasks`. Create the other two tables:

```sql
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id VARCHAR(36) PRIMARY KEY,
    title VARCHAR(255),
    pending_delete_task_id INT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS memories (
    memory_id INT AUTO_INCREMENT PRIMARY KEY,
    memory_text TEXT NOT NULL,
    memory_type VARCHAR(20) NOT NULL,
    source_conversation_id VARCHAR(36) NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);
```

The checkpoint tables are created automatically on first run.

## Run

From the project root:

```bash
python -m app.main                             # terminal chat
python -m streamlit run app/streamlit_app.py   # web UI
```

## Configuration

Set in `.env` (defaults in parentheses):

| Variable | Meaning |
|---|---|
| `APP_NAME`, `APP_ENV` | App label and environment |
| `OLLAMA_BASE_URL` | Ollama server (`http://localhost:11434`) |
| `OLLAMA_MODEL` | Model name (`qwen3:4b`) |
| `DB_HOST`, `DB_PORT` | MySQL address (`127.0.0.1`, `3306`) |
| `DB_NAME`, `DB_USER` | Database and user (`task_assistant_db`, `task_agent`) |
| `DB_PASSWORD` | Database password (required) |

Never commit `.env`; it is listed in `.gitignore`.
