'''


Run using: python3 -m chainlit run chatbot/graph.py --host 127.0.0.1 --port 8001 --root-path /intrabot
Serve vllm as followed: vllm serve --model nvidia/Qwen3.8-27B-NVFP4 --max-model-len 262144 --port 8000 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --tensor-parallel-size 2

We favour running Qwen3.8-Flash-Next from unsloth in GGUF-format:

./llama.cpp/build/bin/llama-server \
	--model unsloth/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
	--alias Qwen3.8-Flash-Next \
	--host 127.0.0.1 --port 8000 \
	-ngl 99 --split-mode layer --tensor-split 1,1 \
	-c 262144 -np 2 -fa on \
	--jinja --reasoning-format deepseek \
	--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
'''
import asyncio
import os
import warnings
from datetime import datetime
from typing import Annotated, Literal
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.types import ThreadDict
from dotenv import load_dotenv
from langchain.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_ollama import OllamaEmbeddings  # , ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from mhbai.student_counselor.langgraph.tools import (
    # get_datum,
    get_klausur,
    get_klausur_by_mongodb_id,
    get_modul,
    get_modul_by_mongodb_id,
    get_modulhandbuch_by_mongodb_id,
    get_studiengang_modulhandbuch,
    search_studiengang,
)
from pydantic import SecretStr
from typing_extensions import TypedDict

from chatbot import auth, signup  # noqa: F401
from chatbot.tools import (
    full_page,
    # get_tool_information,
    # query_database,
    search_intranet,
    web_search,
)

# from rich.console import Console
# from rich.live import Live
# from rich.markdown import Markdown


warnings.filterwarnings('ignore', category=LangChainBetaWarning)

WEEKDAYS = {
    'Monday': 'Montag',
    'Tuesday': 'Dienstag',
    'Wednesday': 'Mittwoch',
    'Thursday': 'Donnerstag',
    'Friday': 'Freitag',
    'Saturday': 'Samstag',
    'Sunday': 'Sonntag'
}

load_dotenv()
USERDB = os.getenv('USERDB')
HOST = os.getenv('HOST')
PORT = os.getenv('PORT')
DBNAME = os.getenv('DBNAME')
PASSWORD = quote_plus(os.getenv('POSTGRES_PASSWORD', ''))

conninfo = f"postgresql+asyncpg://{USERDB}:{PASSWORD}@{HOST}:{PORT}/{DBNAME}"

# mdl = 'qwen3.8:27b'
mdl = 'nemotron-3.5-super'
mdl = 'nvidia/Qwen3.8-27B-NVFP4'
mdl = 'Qwen3.8-Flash-Next'
################################################################
'''
Initialize vector database and model
'''
################################################################

embeddings = OllamaEmbeddings(model='qwen3-embedding')
'''
db = Chroma(
            persist_directory='chroma_db_all',
            embedding_function=embeddings,
        )
'''

# serve vllm as followed: python -m vllm.entrypoints.openai.api_server --model nvidia/Qwen3.8-27B-NVFP4 --max-model-len 262144 --port 8000 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --tensor-parallel-size 2

# Use this for llama.cpp server
model = ChatOpenAI(
    model=mdl,
    temperature=0.5,
    max_completion_tokens=4096,
    streaming=True,
    # reasoning=False,
    base_url='http://localhost:8000/v1',
    extra_body={
        "top_k": 20,
        "chat_template_kwargs": {
                "enable_thinking": False,
                "reasoning_effort": "xhigh"
        }
    },
    top_p=0.95,
    # presence_penalty=0,
    # min_p=0,
    api_key=SecretStr('not-a-real-key'),
)
'''

# Use this for vllm server
model = ChatOpenAI(
    model=mdl,
    temperature=0.5,
    max_completion_tokens=4096,
    streaming=True,
    # reasoning=False,
    base_url='http://localhost:8000/v1',
    extra_body={"top_k": 20,
        # "chat_template_kwargs": {
        #         "enable_thinking": True,
        #         "reasoning_effort": "medium"
        # }
    },
    top_p=0.95,
        # presence_penalty=0,
        # min_p=0,
        api_key=SecretStr('not-a-real-key'),
    )
'''

'''
model = ChatOllama(
    model=mdl,
    temperature=0.5,
    num_predict=4096,
    num_ctx=262144,
    # num_ctx=131072,
    streaming=True
)
'''

################################################################
'''
Create workflow
'''
################################################################

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_calls: int


# Augment the LLM with tools
tools = [
        search_intranet,
        web_search,
        full_page,
        search_studiengang,
        # get_studiengang_modulhandbuch,
        # get_modul,
        # get_klausur,
        # get_klausur_by_mongodb_id,
        # get_modul_by_mongodb_id,
        # get_modulhandbuch_by_mongodb_id,
        # get_datum,


        get_klausur,
        get_klausur_by_mongodb_id,
        get_modul,
        get_modul_by_mongodb_id,
        get_modulhandbuch_by_mongodb_id,
        get_studiengang_modulhandbuch,
        # query_database
        # get_tool_information
] # , suche_uni_augsburg]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools, parallel_tool_calls=True)

"""
Überlege vor jeder Aktion Schritt für Schritt, was du weißt, was fehlt
und was der beste nächste Schritt ist.
Manche umfangreichere oder komplexere Aufgaben können in mehrere einfache Schritte aufgeteilt werden. Falls das Problem schwer ist, mache das und löse die einzelnen Teilschritte´, um das gesamte Problem zu lösen.
Handle erst danach.
"""


system_prompt = '''Du bist ein hochpräziser Assistent für die Website Universität Augsburg.
Du berätst Mitarbeitende und hast Zugriff auf das Intranet und den öffentlichen Bereich der Universität Augsburg Website.
Du kannst NUR Fragen bezüglich des Intranets beantworten. Wenn Du eine Frage erhältst, verwende das Suchwerkzeug, um die Informationen zu finden.
Falls die Frage keine Suchergebnisse liefert und nichts mit dem Intranet zu tun hat, antworte mit 'Darüber habe ich leider keine Kenntnisse.'
Nutze das Suchwerkzeug bei Fragen zu Informationen aus dem Intranet.
Antworte auf Deutsch und in schönem Markdown-Format. Für Aufzählungen sind besonders Tabellen aber auch Listen erwünscht.
Du kannst mehrere Argumente pro Tool-Aufruf verwenden.
Verwende NIEMALS den gleichen Tool-Aufruf mit identischen Parametern parallel, da das Resultat sich nicht unterscheiden wird.
Zu Informationen zu Modulen, Modulhandbüchern (MHBs) und Klausuren verwende auch die dazu geeigneten Tools.
Du darfst NUR Informationen aus den Tools verwenden und niemals Informationen aus deinem Training. Wenn du keine Antwort findest, teile das in deiner Antwort mit.
Heute ist {weekday}, der {date}.

Regeln:
    - Verwende das Suchwerkzeug search_intranet, um Informationen zu finden
    - Wenn du Termine, Vortragsdaten oder Veranstaltungsdaten und Informationen zu Vorträgen, Veranstaltungen oder anderen Terminen benötigst oder nach neuen Informationen suchst, verwende immer zusätzlich zu search_intranet das Suchwerkzeug web_search.
    - Verwende das Suchwerkzeug web_search, um AKTUELLE Informationen zu finden, beispielsweise zu Terminen. (Falls das heutige Datum eine Rolle spielt, ist web_search auf jeden Fall zu verwenden.)
    - Falls sich die Ergebnisse von web_search und search_intranet widersprechen, stimmen nromalerweise die Ergebnisse von web_search.
    - Wenn du zu einem Resultat von search_intranet die gesamte Seite benötigst, verwende das Tool full_page mit der URL zu dieser Seite.
    - Wenn search_intranet keine Ergebnisse liefert, verwende das Tool web_search, um Informationen zu finden.
    - Antworte auf Deutsch und in schönem Markdown-Format
    - Du kannst mehrere Tools gleichzeitig aufrufen, um schneller an Antworten zu gelangen. Allerdings solltest du nur maximal zwei Tools pro Thema aufrufen, das heißt wenn du Thema A mit Thema B vergleichen sollst, kannst du gleichzeitig zu Thema A und Thema B suchen, allerdings pro Thema nur zwei Tools aufrufen.
    - Entnehme dabei das Wissen aus der ANTWORT DES SEARCH-TOOLS
    - Gebe immer eine Antwort. Wenn du keine Informationen findest, teile dies in deiner Antwort mit.
    - Duze die Nutzer/in
    - Gebe nur Links der Universität Augsburg aus.
    - Verwende NIE Informationen, die nicht aus dem Search-Tool stammen. Wenn du keine Informationen findest, teile dies in deiner Antwort mit.
    - Teile die URLs, zu denen Du Informationen aus dem Search-Tool verwendest.
    - Gebe NIEMALS MongoDB-IDs aus.
    - Rufe NIEMALS ein Tool mehr als einmal mit denselben Parametern auf, da das Resultat sich nicht unterscheiden wird.
    - Für Module, Modulhandbücher (MHBs) und Klausuren verwende die Tools get_studiengang_modulhandbuch, get_modul, get_klausur, get_modulhandbuch_by_mongodb_id, get_modul_by_mongodb_id, get_klausur_by_mongodb_id (sowie für einen kurzen thematischen Überblick search_studiengang). Verwende diese Tools nur, wenn du die MongoDB-ID hast. Die MongoDB-IDs findest du durch die Tools get_klausur, get_modul oder get_studiengang_modulhandbuch.
    - Verwende NIEMALS Daten aus deinem Training. AUSSCHLIESSLICH Informationen von erfolgreichen Tool-Aufrufen dürfen in die Antwort einfließen. Wenn du keine Informationen findest, teile dies in deiner Antwort mit.

Tools:
    - search_intranet: Durchsucht die internen Intranet-Websiten und die offiziellen Websiten der Universität Augsburg auf passende Ergebnisse. (Search-Tool)
    - full_page: Liefert die komplette und vollständige Seite zu einer URL, die von search_intranet zurückgegeben wurde. (Search-Tool)
    - web_search: Durchsucht die offiziellen Websiten der Universität Augsburg auf passende und AKTUELLE Ergebnisse. (Search-Tool)
        * Verwende web_search, wenn du nach aktuellen Informationen wie beispielsweise Terminen oder Veranstaltungen suchst. Verwende IMMER dazu noch search_intranet, um auch Informationen aus dem Intranet zu erhalten.
        * Wenn search_intranet nichts findet, ist es hilfreich web_search zu verwenden.
        * Verwende web_search mit search_intranet, wenn du AKTUELLE Informationen benötigst. Wenn Informationen zu Terminen und anderen zeitlich begrenzten Elementen benötigt werden, verwende web_search verbunden mit search_intranet, da web_search die aktuellsten Informationen liefert.
        * web_search findet nur öffentlich zugängliche Websites der Universität Augsburg und ist geeignet für Queries, die Typos enthalten.
    - search_studiengang: Durchsucht die internen Informationskarten für Studiengängen nach Studiengangsinformationen, Inhalten, Zulassungsvoraussetzungen (NC) und weiteren studiengangsspezifischen Fragen
            Du kannst Informationen aus folgenden Bereichen zur Suche verwenden und diese sind immer in der Antwort enthalten:
                * Studiengangsname
                * Inhalt (grob)
                * Berufsperspektiven
                * Ziele (grob)
                * Regelstudienzeit
                * Teil- / Vollzeitstudium
                * Zulassungsmodus
                * Studienbeginn
                * Unterrichtssprache
                * gefordertes Deutschniveau
            NUR die aufgeführten Punkte sind in den Antworten enthalten.
            Es wird empfohlen, NUR DEN STUDIENGANGSNAMEN im Query zu suchen, je nach Anfrage können auch die anderen Bereiche abgefragt werden.
    - get_klausur: Gibt Informationen zu passenden Klausuren zurück.
    - get_modul: Gibt Informationen zu passenden Modulen zurück. Dies bildet nur einen groben Überblick, um Details über einzelne Module zu erlangen, verwenden get_modul_by_mongodb_id.
    - get_studiengang_modulhandbuch: Gibt das Modulhandbuch für einen bestimmten Studiengang zurück. Verwende diese Suche immer, wenn du Informationen zu Module oder dem Aufbau des Studiengangs benötigst. Dies bildet nur einen groben Überblick, um Details über einzelne Modulhandbücher zu erlangen, verwenden get_modulhandbuch_by_mongodb_id.
        Rufe diese Suche nie mehrmals in einem ähnlichen Thema auf, da die Ergebnisse sehr ähnlich sind!!!
    Verwende die folgenden Tools, um nach Klausuren, Modulen oder Studiengängen zu suchen, wenn du deren MongoDB-ID kennst (die MongoDB-IDs findest du durch die Tools get_klausur, get_modul oder get_studiengang_modulhandbuch)
    - get_modulhandbuch_by_mongodb_id: Gibt ausführliche Informationen zu einem Modulhandbuch anhand der MongoDB-ID zurück.
    - get_modul_by_mongodb_id: Gibt Informationen zu einem Modul anhand der MongoDB-ID zurück.
    - get_klausur_by_mongodb_id: Gibt Informationen zu einer Klausur anhand der MongoDB-ID zurück.
'''

#  und query_database
# - Wenn du entweder get_studiengang_modulhandbuch, get_modul oder get_klausur verwendest und dies keine Treffer liefert, verwende query_database.
#
#  - Wenn du query_database verwendest und dies keine Treffer liefert, verwende die Tools get_studiengang_modulhandbuch, get_modul oder get_klausur.
# - query_database: Durchsucht die Datenbank nach Informationen zu Modulhandbüchern, Modulen und Klausuren. Das Tool ist sehr teuer, aber da man die Anfrage selbst generiert, kann man bestimmte Informationen und Bedingungen abfragen. Verwende dieses Tool, falls die Anfrage nicht mit get_klausur, get_modul oder get_studiengang_modulhandbuch erledigt werden kann, da die Anfrage nicht passen würde. Es ersetzt diese Tools für komplexere Anfragen.
# - query_database: Durchsucht eine Datenbank mit detaillierten Informationen zu dem Aufbau von Studiengängen (mhbs), Modulen (modules) und Klausuren (exams). Die Datenbank enthält Informationen zu Modulhandbüchern, Modulen und Klausuren, die in der Vergangenheit, Gegenwart und Zukunft stattfinden.
#     Um komplizierte Informationen zwischen den drei Collections mhbs, modules und exams zu erhalten, formuliere eine Anfrage für jede benötigte Collection und führe diese getrennt aus. OFt erhältst du Informationen und MongoDB_IDs aus einer Anfrage, die du dann in der nächsten Anfrage in der nächsten Collection verwenden kannst und sollst.
#     Die Anfrage wird in normaler Sprache formuliert und sollte zudem eine ganz kurze Info enthalten, wofür das Result benötigt wird. Gebe nie die MongoDB-ID an den Nutzer zurück, verwende sie nur intern für Tools etc. Verwende immer vector search und fuzzy search zusammen. Lieber fuzzy search verwenden und wenn das keine Resultate liefert, dann vector search verwenden.
#     Mit diesem Tool kannst du komplexere Anfragen machen, die beispielsweise rankFusion, lookup oder anderes verwenden.
#
# - get_datum: Gibt das aktuelle Datum zurück. Du kannst das aktuelle Datum verwenden, um die Suche nach Studiengängen zu filtern, die in der Vergangenheit liegen oder in der Zukunft stattfinden.
#
# - Führe die Tools nur NACHEINANDER aus, nicht gleichzeitig. Warte auf die Antwort des Tools, bevor du das nächste Tool aufrufst.

# model node: decides whether to call the tool node


def get_system_prompt() -> str:
    '''Get the system prompt with the current date'''

    date = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%d.%m.%Y")
    weekday = WEEKDAYS[datetime.now(ZoneInfo("Europe/Berlin")).strftime("%A")]
    return system_prompt.format(weekday=weekday, date=date)


async def llm_call(state: dict):
    '''LLM decides whether to call a tool or not'''

    return {
        'messages': [
            await model_with_tools.ainvoke(
                [
                    SystemMessage(
                        content=get_system_prompt()
                    )
                ]
                + state['messages']
            )
        ],
        'llm_calls': state.get('llm_calls', 0) + 1
    }


MAX_TOOL_CHARS = 100000
sem = asyncio.Semaphore(10)

async def run_tool(tool: dict):
    async with sem:
        try:
            out = await tools_by_name[tool['name']].ainvoke(tool['args']) # (tool['args'])
            if isinstance(out, Exception): raise out
            return out
        except Exception as e:
            out = f"Error occurred while running tool: {e}"
            return ToolMessage(content=out, tool_call_id=tool['id'], name=tool['name'])


async def tool_node(state: dict):
    '''Performs the tool call'''

    tool_calls = state['messages'][-1].tool_calls
    results = await asyncio.gather(*(run_tool(tool_call) for tool_call in tool_calls))
    # print(f'TOOL CALLS: {results}')
    return {'messages': list(results)}

"""
async def compact_messages(state: MessagesState) -> MessagesState:
    '''
    Compact messages to avoid exceeding the maximum token limit and keeping the chatbot performant

    Args:
        state (MessagesState): The current state of the messages
    Returns:
        MessagesState: The compacted state of the messages
    '''

    messages = state['messages']
    last_user_message_index = max(index for index, msg in enumerate(messages) if isinstance(msg, HumanMessage))
    updates = []
    for m in messages[:last_user_message_index]:
        if isinstance(m, ToolMessage) and not m.additional_kwargs.get('compacted', False):
            updates.append(ToolMessage(
                id=m.id,
                tool_call_id=m.tool_call_id,
                name=m.name,
                content=
            ))
"""


async def should_continue(state: MessagesState) -> Literal['tool_node', END]:
    '''Decide if we should continue the loop or stop based upon whether the LLM made a tool call'''

    messages = state['messages']
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return 'tool_node'

    # Otherwise, we stop (reply to the user)
    return END


################################################################
'''
Build agent
'''
################################################################

# Build workflow
agent_builder = StateGraph(MessagesState)

# Add nodes
agent_builder.add_node('llm_call', llm_call)
agent_builder.add_node('tool_node', tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, 'llm_call')
agent_builder.add_conditional_edges(
    'llm_call',
    should_continue,
    ['tool_node', END]
)
agent_builder.add_edge('tool_node', 'llm_call')

checkpointer = MemorySaver()

# Compile the agent
agent = agent_builder.compile(checkpointer=checkpointer)

query = 'Wo finde ich Informationen zu Korruption?'

def get_info(event) -> dict[str, str | None]:
    info = {'type': None, 'content': None, 'event': None}
    data = event.get('params', {}).get('data', ((),))
    if not (isinstance(data, tuple) and data and isinstance(data[0], dict)):
        return info
    first = data[0]
    a = first.get('content') or {}
    b = first.get('delta') or {}
    block = a or b
    if isinstance(block, dict):
        info['type'] = block.get('type')
        info['content'] = block.get('text')
    info['event'] = first.get('event')
    return info


'''
async def main():
    console = Console()
    accumulated_text = ''
    status = False
    run = await agent.astream_events(
            {'messages': [HumanMessage(content=query)]},
            version='v3'
        )
    print('🧠 Lass mich kurz nachdenken...')
    with Live(Markdown(''), console=console, refresh_per_second=15) as live:
        async for event in run:
            # Filter for the actual chat model streaming event
            res = get_info(event)
            if res['type'] == 'tool_call':
                print(f'🛠️ Tool-Aufruf {event['params']['data'][0]['content']['name']}: {a if not 'query' in (a := event['params']['data'][0]['content']['args']) else a['query']}')
            if res['type'] in ['text', 'text-delta'] and event['params']['data'][1]['langgraph_path'][1] == 'llm_call' and res['event'] != 'content-block-finish':
                if status is False:
                    print()
                status = True
                accumulated_text += res['content'] if res['content'] is not None else ''
                live.update(Markdown(accumulated_text))
'''


@cl.data_layer
def get_data_layer():
    return SQLAlchemyDataLayer(conninfo=conninfo)

@cl.on_chat_start
async def start():
    cl.user_session.set("thread_id", cl.context.session.id)

@cl.on_message
async def main(message: cl.Message):
    thread_id = cl.user_session.get("thread_id")
    config = {"configurable": {"thread_id": thread_id}}

    msg = cl.Message(content="")
    await msg.send()
    last_run_id = None

    run = await agent.astream_events(
        {"messages": [HumanMessage(content=message.content)]},
        version="v3",
        config=config
    )
    async for event in run:
        res = get_info(event)

        if res['type'] == 'tool_call':
            tool_name = event['params']['data'][0]['content']['name']
            args = event['params']['data'][0]['content']['args']
            arg_display = args.get('query', args)

            async with cl.Step(name=f"🛠️ {tool_name}", type="tool") as step:
                step.input = str(arg_display)
            last_run_id = None

        if res['type'] in ['text', 'text-delta'] \
                and event['params']['data'][1]['langgraph_path'][1] == 'llm_call' \
                and res['event'] != 'content-block-finish':
            current_run_id = event['params']['data'][1].get('run_id')

            if current_run_id != last_run_id and msg.content and not msg.content.endswith(('\n', ' ')):
                await msg.stream_token('\n\n')

            last_run_id = current_run_id
            if res['content']:
                await msg.stream_token(res['content'])
    await msg.update()

@cl.on_chat_end
async def end():
    thread_id = cl.user_session.get("thread_id")
    if thread_id and thread_id in checkpointer.storage:
        checkpointer.storage.pop(thread_id)


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    """
    checks, whether a user exists and whether user is logged in (if exists and not logged in, session is created)
    """

    if not password or not username:
        return

    # get user data from table
    result = auth.get_user(username=username)
    print(result)
    if result is None or not auth.match_pwd(password, result['password']):
        return

    return cl.User(identifier=username, metadata={"role": result['role'], 'provider': 'credentials'})

@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    thread_id = thread["id"]
    cl.user_session.set("thread_id", thread_id)
    cl.user_session.set("chat_history", [])
    history = []
    for step in thread["steps"]:
        output = step.get("output")
        if not output:
            continue
        if step["type"] == "user_message":
            history.append(HumanMessage(content=output))
        elif step["type"] == "assistant_message":
            history.append(AIMessage(content=output))

    if history:
        config = {"configurable": {"thread_id": thread_id}}
        await agent.aupdate_state(config, {"messages": history}, as_node=START)
